#!/usr/bin/env python3
"""Puzzle-only supervised tsume pretraining for Dai Shogi AlphaZero (Stage 3).

Trains `az/model.py`'s `DaiNet` solely on the training split of a verified
puzzle dataset (`az/make_puzzles.py`) with NO `--games-dirs`, MCTS games, or
self-play workers required.

Default loss weights weight policy higher than value (`--policy-weight 1.0`,
`--value-weight 0.25`), following the `az/README.md` (`puzzle_exp`) finding that
policy training helped while overconfident value heads predicted P(win) ~ 0.97
on puzzle-like non-mates.

Evaluates held-out metrics (before and after pretraining) on `<dataset>/val`
(and optionally `<dataset>/eval`) without search or forced moves:
  - WDL cross-entropy loss (overall, win, loss, by source, by depth)
  - Policy top-1 accuracy against the accepted shortest solution set
  - Total policy mass on the accepted shortest solution set
  - Mean P(win) on the held-out near-miss set (overconfidence metric)

Saves a clean weights-only checkpoint (`step: 0`, no optimizer state) ready for
fresh self-play initialization, plus a structured JSON report.
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import buffer as B  # noqa: E402
import model as M  # noqa: E402
from optimizers import Optimizers  # noqa: E402
import puzzle_eval as PE  # noqa: E402
import train as TR  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DAISHOGI = str(ROOT / "daishogi")


def pretrain_on_puzzles(a: argparse.Namespace) -> dict:
    if a.steps <= 0 or a.batch <= 0:
        raise ValueError("--steps and --batch must be positive")
    if a.lr <= 0 or not math.isfinite(a.lr):
        raise ValueError("--lr must be finite and positive")
    if a.policy_weight < 0 or a.value_weight < 0:
        raise ValueError("--policy-weight and --value-weight must be nonnegative")
    if a.policy_weight == 0 and a.value_weight == 0:
        raise ValueError("at least one of --policy-weight or --value-weight must be positive")

    dataset_dir = Path(a.dataset).resolve()
    manifest_path = dataset_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"puzzle dataset manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    dataset_id = str(manifest.get("dataset_id", ""))
    train_dir = dataset_dir / "train"
    if not train_dir.is_dir():
        raise FileNotFoundError(f"puzzle dataset train split not found: {train_dir}")

    device = "cpu" if a.cpu or not torch.cuda.is_available() else "cuda"
    torch.manual_seed(a.seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(a.seed)

    # Load base model (if --init-from) or create a fresh one, transferring all
    # parameters and buffers while always starting pretraining with fresh
    # optimizer, scheduler, and step counter = 0.
    state = {}
    d_model, blocks, heads = int(a.d_model), int(a.blocks), int(a.heads)
    if a.init_from:
        init_path = Path(a.init_from).resolve()
        if not init_path.exists():
            raise FileNotFoundError(f"--init-from checkpoint not found: {init_path}")
        state = torch.load(init_path, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "config" in state:
            cfg = M.net_config(state)
            d_model, blocks, heads = cfg["d_model"], cfg["blocks"], cfg["heads"]
    net = M.DaiNet(d_model, blocks, heads).to(device)
    if state:
        M.load_weights(net, state["model"] if "model" in state else state)
    base_weight_hash = M.weights_hash(net)

    # Load ONLY the training split supervised puzzle buffer (never val/eval/near_miss).
    buf = B.Buffer([str(train_dir)], max_positions=a.max_positions, skip_plies=0)
    if len(buf) == 0:
        raise RuntimeError(f"no training puzzles loaded from {train_dir}")
    wdl_targets = buf.value_targets("z", 0.0)
    n_unmasked_total = int((buf.pol_mask > 0.0).sum())
    print(
        f"[pretrain] dataset={dataset_id[:16]} train_puzzles={len(buf)} "
        f"(unmasked_policy={n_unmasked_total}/{len(buf)}, "
        f"pw={a.policy_weight}, vw={a.value_weight}, steps={a.steps}, batch={a.batch}, "
        f"device={device})",
        flush=True,
    )

    # Baseline held-out evaluation before any pretraining update (step 0).
    eval_before = PE.evaluate_puzzle_dataset(
        net, dataset_dir, split=a.eval_split, device=device,
        batch_size=max(64, a.batch), gen_bin=a.gen,
    )
    print(
        f"[pretrain] before ({a.eval_split}): wdl_loss={eval_before['wdl_loss']} "
        f"pol_top1={eval_before['policy_top1']} pol_mass={eval_before['policy_mass']} "
        f"near_miss_p_win={eval_before['near_miss_mean_p_win']}",
        flush=True,
    )

    # Fresh optimizer and cosine LR schedule over `a.steps`.
    opt = Optimizers(net, a.optimizer, a.lr, a.wd, a.muon_lr_scale, a.muon_warmup_steps)
    min_lr = min(a.min_lr, a.lr)

    def lr_at(step: int) -> float:
        if a.warmup_steps > 0 and step < a.warmup_steps:
            return a.lr * float(step + 1) / float(a.warmup_steps)
        t = (step - a.warmup_steps) / max(a.steps - a.warmup_steps, 1)
        return min_lr + 0.5 * (a.lr - min_lr) * (1.0 + math.cos(math.pi * min(max(t, 0.0), 1.0)))

    def amp():
        return torch.autocast("cuda", dtype=torch.bfloat16,
                              enabled=(a.amp == "bf16" and device == "cuda"))

    rng = np.random.default_rng(a.seed)
    net.train()
    t0 = time.time()
    all_masked_batches = 0
    history = []
    last_loss = last_lp = last_lv = 0.0

    for step in range(a.steps):
        opt.set_lr(float(lr_at(step)))
        idx = rng.choice(len(buf), size=a.batch, replace=(len(buf) < a.batch))
        packed, prog, (pol_idx, pol_p) = buf.batch(idx)
        pmask = buf.pol_mask[idx]
        tv = wdl_targets[idx]

        planes = M.unpack_batch_device(packed.tobytes(), prog, device)
        target_v = torch.from_numpy(tv).to(device)

        with amp():
            policy, wdl = net(planes)

        logp = F.log_softmax(policy.float(), dim=1)
        loss_p, n_pol = TR.masked_policy_ce(
            logp, pol_idx, pol_p, pmask, normalize_by_unmasked=True
        )
        if n_pol == 0:
            all_masked_batches += 1

        per_v = -(target_v * F.log_softmax(wdl.float(), dim=1)).sum(1)
        loss_v = per_v.mean()
        loss = a.policy_weight * loss_p + a.value_weight * loss_v

        if not torch.isfinite(loss):
            raise RuntimeError(f"nonfinite pretrain loss at step {step}")

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()

        last_loss = float(loss.item())
        last_lp = float(loss_p.item())
        last_lv = float(loss_v.item())

        if step == 0 or (step + 1) % a.log_every == 0 or step + 1 == a.steps:
            print(
                f"[pretrain] step {step + 1}/{a.steps} loss={last_loss:.4f} "
                f"(p={last_lp:.4f} v={last_lv:.4f} unmasked={n_pol}/{a.batch}) "
                f"lr={lr_at(step):.2e}",
                flush=True,
            )
            history.append({
                "step": step + 1,
                "loss": round(last_loss, 6),
                "policy_loss": round(last_lp, 6),
                "value_loss": round(last_lv, 6),
                "unmasked_policy_rows": int(n_pol),
                "lr": float(lr_at(step)),
            })

        if a.eval_every > 0 and (step + 1) % a.eval_every == 0 and (step + 1) < a.steps:
            ev_mid = PE.evaluate_puzzle_dataset(
                net, dataset_dir, split=a.eval_split, device=device,
                batch_size=max(64, a.batch), gen_bin=a.gen,
            )
            history[-1]["val"] = {
                "wdl_loss": ev_mid["wdl_loss"],
                "policy_top1": ev_mid["policy_top1"],
                "policy_mass": ev_mid["policy_mass"],
                "near_miss_mean_p_win": ev_mid["near_miss_mean_p_win"],
            }
            net.train()

    elapsed = time.time() - t0
    net.eval()
    pretrained_weight_hash = M.weights_hash(net)

    eval_after = PE.evaluate_puzzle_dataset(
        net, dataset_dir, split=a.eval_split, device=device,
        batch_size=max(64, a.batch), gen_bin=a.gen,
    )
    print(
        f"[pretrain] after  ({a.eval_split}): wdl_loss={eval_after['wdl_loss']} "
        f"pol_top1={eval_after['policy_top1']} pol_mass={eval_after['policy_mass']} "
        f"near_miss_p_win={eval_after['near_miss_mean_p_win']} ({elapsed:.2f}s)",
        flush=True,
    )

    eval_final = None
    if a.also_eval_final and a.eval_split != "eval":
        eval_final = PE.evaluate_puzzle_dataset(
            net, dataset_dir, split="eval", device=device,
            batch_size=max(64, a.batch), gen_bin=a.gen,
        )
        print(
            f"[pretrain] final  (eval): wdl_loss={eval_final['wdl_loss']} "
            f"pol_top1={eval_final['policy_top1']} pol_mass={eval_final['policy_mass']} "
            f"near_miss_p_win={eval_final['near_miss_mean_p_win']}",
            flush=True,
        )

    # Atomic publish of clean weights-only checkpoint (step=0, no optimizer state
    # so every downstream self-play run initializes cleanly with fresh optimizer).
    out_path = Path(a.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_payload = {
        "model": {k: v.detach().cpu() for k, v in net.state_dict().items()},
        "step": 0,
        "pretrain_steps": int(a.steps),
        "weights_sha256": pretrained_weight_hash,
        "config": {
            "d_model": d_model,
            "blocks": blocks,
            "heads": heads,
            "pretrain": {
                "dataset_id": dataset_id,
                "dataset_dir": str(dataset_dir),
                "base_weight_hash": base_weight_hash,
                "pretrained_weight_hash": pretrained_weight_hash,
                "steps": int(a.steps),
                "batch": int(a.batch),
                "lr": float(a.lr),
                "policy_weight": float(a.policy_weight),
                "value_weight": float(a.value_weight),
                "optimizer": a.optimizer,
                "wd": float(a.wd),
                "warmup_steps": int(a.warmup_steps),
                "seed": int(a.seed),
                "elapsed_seconds": round(elapsed, 3),
            },
        },
    }
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    torch.save(ckpt_payload, tmp_path)
    os.replace(tmp_path, out_path)

    report = {
        "checkpoint": str(out_path),
        "dataset_dir": str(dataset_dir),
        "dataset_id": dataset_id,
        "init_from": str(Path(a.init_from).resolve()) if a.init_from else "",
        "base_weight_hash": base_weight_hash,
        "pretrained_weight_hash": pretrained_weight_hash,
        "weights_changed": (base_weight_hash != pretrained_weight_hash),
        "arch": {"d_model": d_model, "blocks": blocks, "heads": heads},
        "hyperparams": {
            "seed": int(a.seed),
            "steps": int(a.steps),
            "batch": int(a.batch),
            "lr": float(a.lr),
            "min_lr": float(min_lr),
            "warmup_steps": int(a.warmup_steps),
            "wd": float(a.wd),
            "optimizer": a.optimizer,
            "policy_weight": float(a.policy_weight),
            "value_weight": float(a.value_weight),
            "amp": a.amp,
            "device": device,
        },
        "train_stats": {
            "train_positions": len(buf),
            "unmasked_policy_positions": n_unmasked_total,
            "all_masked_batches": all_masked_batches,
            "final_loss": round(last_loss, 6),
            "final_policy_loss": round(last_lp, 6),
            "final_value_loss": round(last_lv, 6),
            "elapsed_seconds": round(elapsed, 3),
            "updates": int(a.steps),
            "positions_seen": int(a.steps * a.batch),
        },
        "heldout_before": eval_before,
        "heldout_after": eval_after,
        **({"final_eval_after": eval_final} if eval_final is not None else {}),
        "history": history,
    }
    report_path = Path(a.report_out).resolve() if a.report_out else out_path.with_suffix(".report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[pretrain] saved checkpoint {out_path} (weights_sha256={pretrained_weight_hash[:16]}) "
          f"and report {report_path}", flush=True)
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True, help="verified puzzle dataset dir (az/make_puzzles.py)")
    ap.add_argument("--out", required=True, help="output pretrained checkpoint path (.pt)")
    ap.add_argument("--init-from", default="", help="optional starting base checkpoint (.pt)")
    ap.add_argument("--report-out", default="", help="JSON report output path (default: <out>.report.json)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--steps", type=int, default=500, help="gradient update budget")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min-lr", type=float, default=1e-4)
    ap.add_argument("--warmup-steps", type=int, default=50)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--optimizer", choices=["adamw", "muon_adamw"], default="adamw")
    ap.add_argument("--muon-lr-scale", type=float, default=1.0)
    ap.add_argument("--muon-warmup-steps", type=int, default=50)
    ap.add_argument("--policy-weight", type=float, default=1.0,
                    help="policy cross-entropy weight (default 1.0)")
    ap.add_argument("--value-weight", type=float, default=0.25,
                    help="WDL cross-entropy weight (default 0.25; weighted below policy)")
    ap.add_argument("--max-positions", type=int, default=1_000_000)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--blocks", type=int, default=6)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--amp", choices=["bf16", "off"], default="bf16")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--eval-split", choices=["val", "eval"], default="val")
    ap.add_argument("--also-eval-final", action="store_true",
                    help="also evaluate final checkpoint on the held-out `eval` split")
    ap.add_argument("--eval-every", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--gen", default=DAISHOGI)
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    ap = build_arg_parser()
    a = ap.parse_args(argv)
    pretrain_on_puzzles(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
