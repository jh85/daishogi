#!/usr/bin/env python3
"""Raw-network (no search) evaluation on Dai Shogi puzzles and near-miss sets.

Supports two modes:
1. Legacy TSV mode (backward compatible):
     puzzle_eval.py CHECKPOINT PUZZLES.tsv
   Prints per-mate-length top-1 hit, policy mass, uniform baseline, median rank,
   P(win) and P(loss).

2. Verified dataset mode (Stage 1 / Stage 3 / Stage 5):
     puzzle_eval.py CHECKPOINT --dataset DIR [--split val|eval] [--cpu] [--json-out FILE]
   Evaluates raw network (no search, no forced moves) on:
   - held-out supervised puzzles (<DIR>/<split>/puzzles.jsonl):
     WDL cross-entropy (overall, win/loss, by source, by depth), policy top-1
     accuracy and total policy mass on the complete accepted solution set,
     policy cross-entropy, and masked share.
   - held-out near-miss positions (<DIR>/near_miss/<split>.jsonl):
     mean P(win) (measuring overconfidence on puzzle-like positions with no
     proven win), mean P(draw), mean P(loss).
"""

import argparse
import collections
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import encode as E  # noqa: E402
import model as M  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DAISHOGI = str(ROOT / "daishogi")


def canon_usi(usi: str, gote: bool) -> str:
    return E.flip_usi_move(usi) if gote else usi


def _legal_moves_batch(
    rows: Sequence[dict],
    gen_bin: str = DAISHOGI,
    promotion: str = "",
    counter_strike: str = "",
) -> List[List[str]]:
    """Fetch legal moves for each row in one `./daishogi batch` process."""
    if not rows:
        return []
    cmd = [str(gen_bin)]
    if counter_strike and counter_strike != "default":
        cmd += ["--counter-strike", counter_strike]
    if promotion and promotion != "default":
        cmd += ["--promotion", promotion]
    cmd.append("batch")
    out: List[List[str]] = []
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        try:
            for r in rows:
                prefix = r.get("prefix_moves") or []
                root_sf = r.get("root_sfen") or r["sfen"]
                pos_cmd = f"position sfen {root_sf}" + (" moves " + " ".join(prefix) if prefix else "")
                proc.stdin.write(f"{pos_cmd}\nlegal\n")
                proc.stdin.flush()
                line = proc.stdout.readline().strip()
                if not line.startswith("legal"):
                    raise RuntimeError(f"daishogi batch legal failed for {pos_cmd!r}: {line!r}")
                parts = line.split()
                out.append(parts[1:])
            proc.stdin.write("quit\n")
            proc.stdin.flush()
            proc.wait(timeout=30)
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=10)
    return out


def _load_jsonl(path: Path) -> List[dict]:
    if not path.exists():
        return []
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _encode_rows(rows: Sequence[dict], ply_cap: int) -> np.ndarray:
    arr = np.empty((len(rows), E.NUM_PLANES, E.RANKS, E.FILES), dtype=np.float32)
    for i, r in enumerate(rows):
        pos = E.Position(r["sfen"])
        ply = int(r.get("ply", pos.move_number - 1))
        rep = int(r.get("rep_count", 0))
        planes = E.encode_position(pos, rep_count=rep, ply=ply)
        planes[E.NUM_PLANES - 1, :, :] = min(float(ply) / float(ply_cap), 1.0)
        arr[i] = planes
    return arr


def evaluate_puzzle_dataset(
    ckpt_or_net,
    dataset_dir,
    split: str = "val",
    device: str = "cpu",
    batch_size: int = 128,
    gen_bin: str = DAISHOGI,
    ply_cap: Optional[int] = None,
) -> dict:
    """Evaluate a checkpoint path or DaiNet (no search) on a verified puzzle
    dataset split + its matching near-miss split."""
    d = Path(dataset_dir)
    manifest = json.loads((d / "manifest.json").read_text())
    cap = int(ply_cap) if ply_cap is not None else int(manifest.get("ply_cap", E.PLY_CAP))
    promotion = manifest.get("promotion", "")
    counter_strike = manifest.get("counter_strike", "")

    if isinstance(ckpt_or_net, (str, Path)):
        state = torch.load(ckpt_or_net, map_location="cpu", weights_only=True)
        net = M.DaiNet(**M.net_config(state)).to(device).eval()
        M.load_weights(net, state["model"] if "model" in state else state)
        wh = M.weights_hash(state)
    else:
        net = ckpt_or_net.to(device).eval()
        wh = M.weights_hash(net)

    sup_rows = _load_jsonl(d / split / "puzzles.jsonl")
    nm_rows = _load_jsonl(d / "near_miss" / f"{split}.jsonl")

    # Fetch legal moves only for unmasked winning rows (policy accuracy & mass).
    unmasked_indices = [
        i for i, r in enumerate(sup_rows)
        if r.get("outcome") == "win" and float(r.get("policy_mask", 0.0)) > 0.0 and r.get("solutions")
    ]
    legal_by_idx: Dict[int, List[str]] = {}
    if unmasked_indices:
        legals = _legal_moves_batch(
            [sup_rows[i] for i in unmasked_indices],
            gen_bin=gen_bin,
            promotion=promotion,
            counter_strike=counter_strike,
        )
        for idx, leg in zip(unmasked_indices, legals):
            legal_by_idx[idx] = leg

    wdl_losses: List[float] = []
    win_wdl_losses: List[float] = []
    loss_wdl_losses: List[float] = []
    win_p_win: List[float] = []
    loss_p_loss: List[float] = []
    pol_top1: List[float] = []
    pol_mass: List[float] = []
    pol_losses: List[float] = []
    by_source = collections.defaultdict(lambda: collections.defaultdict(list))
    by_depth = collections.defaultdict(lambda: collections.defaultdict(list))

    if sup_rows:
        x_all = _encode_rows(sup_rows, ply_cap=cap)
        with torch.no_grad():
            for s in range(0, len(sup_rows), batch_size):
                e = min(s + batch_size, len(sup_rows))
                x = torch.from_numpy(x_all[s:e]).to(device)
                if device == "cuda":
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        pol_lg, wdl_lg = net(x)
                else:
                    pol_lg, wdl_lg = net(x)
                pol_f = pol_lg.float().cpu()
                wdl_logp = F.log_softmax(wdl_lg.float(), dim=1).cpu()
                wdl_p = torch.exp(wdl_logp)
                pol_logp_full = F.log_softmax(pol_f, dim=1)

                for j in range(e - s):
                    idx = s + j
                    r = sup_rows[idx]
                    src = r.get("source", "unknown")
                    depth = str(r.get("plies", 0))
                    tgt = torch.tensor(r["wdl"], dtype=torch.float32)
                    v_loss = float(-(tgt * wdl_logp[j]).sum().item())
                    wdl_losses.append(v_loss)
                    by_source[src]["wdl_loss"].append(v_loss)
                    by_depth[depth]["wdl_loss"].append(v_loss)

                    if r["outcome"] == "win":
                        win_wdl_losses.append(v_loss)
                        win_p_win.append(float(wdl_p[j, 0].item()))
                    else:
                        loss_wdl_losses.append(v_loss)
                        loss_p_loss.append(float(wdl_p[j, 2].item()))

                    if idx in legal_by_idx:
                        legal = legal_by_idx[idx]
                        sol_set = set(r["solutions"])
                        gote = int(r["stm"]) == 1
                        if legal:
                            leg_idx = [E.move_to_index(canon_usi(m, gote)) for m in legal]
                            leg_logits = pol_f[j, leg_idx]
                            leg_prob = torch.softmax(leg_logits, dim=0)
                            best_move = legal[int(leg_prob.argmax().item())]
                            hit = 1.0 if best_move in sol_set else 0.0
                            mass = float(sum(
                                leg_prob[k].item() for k, m in enumerate(legal) if m in sol_set
                            ))
                        else:
                            hit = 0.0
                            mass = 0.0
                        sol_idx = [E.move_to_index(canon_usi(m, gote)) for m in r["solutions"]]
                        p_loss = float(-pol_logp_full[j, sol_idx].mean().item())
                        pol_top1.append(hit)
                        pol_mass.append(mass)
                        pol_losses.append(p_loss)
                        by_source[src]["top1"].append(hit)
                        by_source[src]["mass"].append(mass)
                        by_depth[depth]["top1"].append(hit)
                        by_depth[depth]["mass"].append(mass)

    # Evaluate raw network on held-out near-miss positions (overconfidence).
    nm_p_win: List[float] = []
    nm_p_draw: List[float] = []
    nm_p_loss: List[float] = []
    if nm_rows:
        x_nm = _encode_rows(nm_rows, ply_cap=cap)
        with torch.no_grad():
            for s in range(0, len(nm_rows), batch_size):
                e = min(s + batch_size, len(nm_rows))
                x = torch.from_numpy(x_nm[s:e]).to(device)
                if device == "cuda":
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        _, wdl_lg = net(x)
                else:
                    _, wdl_lg = net(x)
                probs = F.softmax(wdl_lg.float(), dim=1).cpu().numpy()
                nm_p_win.extend(probs[:, 0].tolist())
                nm_p_draw.extend(probs[:, 1].tolist())
                nm_p_loss.extend(probs[:, 2].tolist())

    def _mean(xs: Sequence[float]) -> Optional[float]:
        return round(float(np.mean(xs)), 6) if xs else None

    def _fmt_group(gdict) -> dict:
        out_g = {}
        for k in sorted(gdict.keys()):
            v = gdict[k]
            out_g[k] = {
                "n": len(v["wdl_loss"]),
                "n_policy": len(v["top1"]),
                "wdl_loss": _mean(v["wdl_loss"]),
                "policy_top1": _mean(v["top1"]),
                "policy_mass": _mean(v["mass"]),
            }
        return out_g

    n_sup = len(sup_rows)
    n_pol = len(pol_top1)
    return {
        "dataset_id": manifest.get("dataset_id", ""),
        "split": split,
        "weights_sha256": wh,
        "n_supervised": n_sup,
        "n_win": len(win_wdl_losses),
        "n_loss": len(loss_wdl_losses),
        "n_policy_unmasked": n_pol,
        "policy_masked_share": round(1.0 - (n_pol / max(n_sup, 1)), 6) if n_sup else None,
        "wdl_loss": _mean(wdl_losses),
        "win_wdl_loss": _mean(win_wdl_losses),
        "loss_wdl_loss": _mean(loss_wdl_losses),
        "mean_p_win_on_wins": _mean(win_p_win),
        "mean_p_loss_on_losses": _mean(loss_p_loss),
        "policy_loss": _mean(pol_losses),
        "policy_top1": _mean(pol_top1),
        "policy_mass": _mean(pol_mass),
        "near_miss_n": len(nm_rows),
        "near_miss_mean_p_win": _mean(nm_p_win),
        "near_miss_mean_p_draw": _mean(nm_p_draw),
        "near_miss_mean_p_loss": _mean(nm_p_loss),
        "by_source": _fmt_group(by_source),
        "by_depth": _fmt_group(by_depth),
    }


def _eval_legacy_tsv(ckpt: str, path: str, cpu: bool = False) -> None:
    device = "cpu" if cpu or not torch.cuda.is_available() else "cuda"
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    net = M.DaiNet(**M.net_config(state))
    M.load_weights(net, state["model"] if "model" in state else state)
    net = net.to(device).eval()

    stats = collections.defaultdict(lambda: collections.defaultdict(list))
    rows = [l.rstrip("\n").split("\t") for l in open(path) if l.strip()]
    for i in range(0, len(rows), 64):
        chunk = rows[i:i + 64]
        pos = [E.Position(r[0]) for r in chunk]
        x = torch.from_numpy(np.stack([E.encode_position(p) for p in pos])).to(device)
        with torch.no_grad():
            pol, wdl = net(x)
        pol, wdl = pol.float().cpu(), torch.softmax(wdl.float(), 1).cpu()
        for r, p, lg, v in zip(chunk, pos, pol, wdl):
            L, sol = int(r[1]), set(r[4].split())
            out = subprocess.run([DAISHOGI, "moves", r[0]], capture_output=True, text=True).stdout.split("\n")[1:]
            legal = [m for m in out if m]
            gote = p.side_to_move == 1
            logits = torch.tensor([lg[E.move_to_index(canon_usi(m, gote))].item() for m in legal])
            prob = torch.softmax(logits, 0)
            best = legal[int(prob.argmax())]
            s = stats[L]
            s["top1"].append(best in sol)
            s["mass"].append(sum(prob[j].item() for j, m in enumerate(legal) if m in sol))
            s["uniform"].append(len(sol) / len(legal))
            s["win"].append(v[0].item())
            s["loss"].append(v[2].item())
            ranks = sorted(range(len(legal)), key=lambda j: -prob[j].item())
            s["rank"].append(min(ranks.index(j) for j, m in enumerate(legal) if m in sol) + 1)
    print(f"{'len':>3} {'n':>5} {'top1':>6} {'mass':>6} {'uniform':>8} {'med.rank':>8} {'P(win)':>7} {'P(loss)':>7}")
    for L in sorted(stats):
        s = stats[L]
        print(f"{L:>3} {len(s['top1']):>5} {np.mean(s['top1']):6.1%} {np.mean(s['mass']):6.1%} "
              f"{np.mean(s['uniform']):8.2%} {np.median(s['rank']):8.0f} {np.mean(s['win']):7.2f} {np.mean(s['loss']):7.2f}")


def main(argv: Optional[List[str]] = None) -> int:
    # Support legacy positional call: puzzle_eval.py CHECKPOINT PUZZLES.tsv
    raw_argv = sys.argv[1:] if argv is None else argv
    if len(raw_argv) == 2 and not raw_argv[0].startswith("-") and not raw_argv[1].startswith("-"):
        _eval_legacy_tsv(raw_argv[0], raw_argv[1])
        return 0

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", help="path to model checkpoint (.pt)")
    ap.add_argument("tsv", nargs="?", default="", help="legacy PUZZLES.tsv path")
    ap.add_argument("--dataset", default="", help="verified puzzle dataset directory")
    ap.add_argument("--split", choices=["train", "val", "eval"], default="val")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--gen", default=DAISHOGI)
    ap.add_argument("--json-out", default="")
    a = ap.parse_args(raw_argv)

    if a.dataset:
        device = "cpu" if a.cpu or not torch.cuda.is_available() else "cuda"
        res = evaluate_puzzle_dataset(
            a.checkpoint, a.dataset, split=a.split, device=device,
            batch_size=a.batch_size, gen_bin=a.gen,
        )
        if a.json_out:
            Path(a.json_out).write_text(json.dumps(res, indent=2) + "\n")
        print(json.dumps(res, indent=2))
        return 0
    if a.tsv:
        _eval_legacy_tsv(a.checkpoint, a.tsv, cpu=a.cpu)
        return 0
    ap.error("provide either PUZZLES.tsv or --dataset DIR")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
