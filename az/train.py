#!/usr/bin/env python3
"""AZ trainer: trains the network on self-play records from the buffer.

Ported from ../chushogi (az/train.py, commit d578c81).

Loss = soft cross-entropy on the visit-count policy target
     + value_weight * cross-entropy on the WDL value target.
With --material-weight w > 0, it adds w * the squared error of the
material head against the short-horizon material change (--material-horizon
plies, az/material.py change_target), on rows whose record has a material
trajectory.
With --short-term-weight w > 0, it adds w * the mean squared error of the
short-term value head (KataGo's short-term value targets: the search's root
value averaged over the next ~16 / 64 / 256 plies, az/buffer.py) on every
self-play row: unlike the game result, these targets differ from position to
position, so --value-fraction does not apply to them.
With --soft-policy-weight w > 0, it adds w * the cross-entropy of the soft
policy head against the visit distribution raised to 1/--soft-policy-temp
(KataGo's auxiliary soft policy target; KataGo uses T = 4, weight 8).
With --fate-weight w > 0, it adds w * the piece-fate loss: per position, the
summed binary cross-entropy over the occupied squares of "this piece is
captured within --fate-horizon plies" (our counterpart of KataGo's ownership
target, az/buffer.py piece_fate).
With --opponent-weight w > 0, it adds w * the cross-entropy of the
opponent-reply head against the opponent's actual next move (KataGo's
auxiliary opponent policy target; KataGo uses 0.15).
With --surprise-weight s > 0, batches sample positions with probability
(1 - s) / N + s * KL_i / sum KL, KL_i the search policy's divergence from the
network's prior (az/surprise.py sidecars; KataGo's policy surprise
weighting uses s = 0.5).
With --value-fraction f < 1, the value term covers only a random share f of
each batch's self-play rows (puzzle rows keep it), still divided by the full
batch: a game's positions share one result, and training the value head on
all of them lets it memorize games (az/README.md, run4).

Publishes checkpoints atomically (write tmp + rename) so the eval server's
--watch reload picks them up mid-run.
"""

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import buffer as B
import model as M
from optimizers import Optimizers


def value_rows(rng, n_game, batch, fraction):
    """Per-row value-loss mask: a random share `fraction` of the first n_game
    (self-play) rows, and every puzzle row after them."""
    m = np.ones(batch, dtype=np.float32)
    if fraction < 1:
        m[:n_game] = rng.random(n_game) < fraction
    return m


def masked_policy_ce(logp, pol_idx, pol_p, pol_mask, row_weights=None, normalize_by_unmasked=False):
    """Sparse soft policy cross-entropy that safely handles masked rows and
    all-masked minibatches (returning differentiable 0.0 with zero gradient and
    no NaN/empty-concat crash).

    Returns (loss_p_tensor, n_unmasked_int).
    """
    device = logp.device
    batch = logp.shape[0]
    active_bi = []
    active_mi = []
    active_mp = []
    n_unmasked = 0
    for i, (idx_arr, p_arr) in enumerate(zip(pol_idx, pol_p)):
        if float(pol_mask[i]) > 0.0 and len(idx_arr) > 0:
            active_bi.append(np.full(len(idx_arr), i, dtype=np.int64))
            active_mi.append(idx_arr)
            active_mp.append(p_arr)
            n_unmasked += 1
    if n_unmasked == 0:
        return logp.sum() * 0.0, 0
    bi = torch.from_numpy(np.concatenate(active_bi)).to(device)
    mi = torch.from_numpy(np.concatenate(active_mi)).to(device)
    mp = torch.from_numpy(np.concatenate(active_mp)).to(device)
    denom = float(n_unmasked) if normalize_by_unmasked else float(batch)
    if row_weights is not None:
        loss_p = -(mp * logp[bi, mi] * row_weights[bi]).sum() / denom
    else:
        loss_p = -(mp * logp[bi, mi]).sum() / denom
    return loss_p, n_unmasked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games-dirs", nargs="+", required=True)
    ap.add_argument("--out", required=True, help="checkpoint path to publish")
    ap.add_argument("--init-from", default="")
    ap.add_argument("--seed", type=int, default=1, help="PyTorch initialization/randomness seed")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--optimizer", choices=["adamw", "muon_adamw"], default="adamw")
    ap.add_argument("--muon-lr-scale", type=float, default=1.)
    ap.add_argument("--muon-warmup-steps", type=int, default=50)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup-steps", type=int, default=1000)
    ap.add_argument("--lr-decay-steps", type=int, default=0,
                    help="total-step horizon for the cosine decay to the "
                         "1e-4 floor; 0 = decay over this run's --steps "
                         "(degenerates to constant 1e-4 once step0 > warmup)")
    ap.add_argument("--value-target",
                    choices=["z", "softz", "a0gb", "blend", "td", "outcome", "td-lambda"],
                    default="blend")
    ap.add_argument("--td-lambda", type=float, default=0.9,
                    help="--value-target td-lambda: lambda in [0, 1]")
    ap.add_argument("--td-source", choices=["search", "network"], default="search",
                    help="--value-target td-lambda: bootstrap source (search rootq or raw network WDL)")
    ap.add_argument("--mask-truncated", action="store_true",
                    help="mask value loss on truncated games (always on for --value-target outcome)")
    ap.add_argument("--skip-plies", type=int, default=4,
                    help="skip samples with ply < skip-plies when loading the buffer")
    ap.add_argument("--td-horizon", type=int, default=256,
                    help="--value-target td: the short-term horizon (az/buffer.py) mixed in")
    ap.add_argument("--lam", type=float, default=0.5,
                    help="search-Q share of the blended target")
    ap.add_argument("--value-weight", type=float, default=1.0)
    ap.add_argument("--material-weight", type=float, default=0.0,
                    help="weight of the auxiliary short-horizon material loss (0 = off)")
    ap.add_argument("--material-horizon", type=int, default=64,
                    help="plies ahead for the material change target")
    ap.add_argument("--material-scale", type=float, default=0.05,
                    help="change (share of one army) at which the target reaches tanh(1)")
    ap.add_argument("--short-term-weight", type=float, default=0.0,
                    help="weight of the auxiliary short-term value loss (0 = off)")
    ap.add_argument("--soft-policy-weight", type=float, default=0.0,
                    help="weight of the auxiliary soft policy loss (0 = off)")
    ap.add_argument("--soft-policy-temp", type=float, default=4.0,
                    help="the soft policy target is the visit distribution ^ (1/T)")
    ap.add_argument("--fate-weight", type=float, default=0.0,
                    help="weight of the auxiliary piece-fate loss (0 = off)")
    ap.add_argument("--fate-horizon", type=int, default=16,
                    help="plies ahead for the piece-fate target")
    ap.add_argument("--opponent-weight", type=float, default=0.0,
                    help="weight of the auxiliary opponent-reply policy loss (0 = off)")
    ap.add_argument("--surprise-weight", type=float, default=0.0,
                    help="share of the sampling weight proportional to policy surprise (0 = uniform)")
    ap.add_argument("--value-fraction", type=float, default=1.0,
                    help="value loss on this random share of each batch's self-play rows")
    ap.add_argument("--value-game-cap", type=int, default=0,
                    help="cap each self-play game's total value-loss weight at N rows via "
                         "min(1, N / n) per positive-mask row (0 = off; puzzle rows keep 1)")
    ap.add_argument("--puzzle-dirs", nargs="*", default=[],
                    help="puzzle records (az/make_puzzles.py) mixed into every batch")
    ap.add_argument("--puzzle-fraction", type=float, default=0.0,
                    help="share of each batch drawn from --puzzle-dirs")
    ap.add_argument("--puzzle-policy-weight", type=float, default=1.0,
                    help="policy-loss weight of puzzle rows (0 = value-only puzzle training)")
    ap.add_argument("--puzzle-value-weight", type=float, default=None,
                    help="value-loss weight of puzzle rows (default: same as --value-weight)")
    ap.add_argument("--cap-score-max", type=float, default=0.0,
                    help="score ply-capped games by material, worth at most this "
                         "share of a win (0 = draws; az/material.py)")
    ap.add_argument("--cap-score-scale", type=float, default=0.1,
                    help="material lead (share of one army) at which the score "
                         "reaches tanh(1) of the maximum")
    ap.add_argument("--max-positions", type=int, default=1_000_000)
    ap.add_argument("--sample-fraction", type=float, default=1.0,
                    help="train on this share of each game's positions (stable hash)")
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--blocks", type=int, default=6)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--amp", choices=["bf16", "off"], default="bf16",
                    help="bf16 autocast on CUDA (about 2x faster on the GB10; "
                         "weights and optimizer state stay fp32)")
    ap.add_argument("--step0", type=int, default=-1,
                    help="starting step count; -1 = continue from the "
                         "--init-from checkpoint's saved step")
    ap.add_argument("--val-games-dir", default="",
                    help="held-out games for a fixed val-loss print "
                         "(default: sibling 'val' dir of --games-dirs[0])")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=500)
    a = ap.parse_args()
    if not 0 <= a.value_fraction <= 1:
        ap.error("--value-fraction must be in [0, 1]")
    if a.value_game_cap < 0:
        ap.error("--value-game-cap must be nonnegative")
    if a.material_weight < 0 or a.material_horizon <= 0 or a.material_scale <= 0:
        ap.error("--material-weight must be >= 0, horizon and scale positive")
    if a.fate_weight < 0 or a.fate_horizon <= 0 or a.opponent_weight < 0 or not 0 <= a.surprise_weight <= 1:
        ap.error("--fate-weight and --opponent-weight must be >= 0, --fate-horizon positive, "
                 "--surprise-weight in [0, 1]")
    if a.short_term_weight < 0 or a.soft_policy_weight < 0 or a.soft_policy_temp <= 0:
        ap.error("--short-term-weight and --soft-policy-weight must be >= 0, "
                 "--soft-policy-temp positive")
    if not np.isfinite(a.td_lambda) or not (0.0 <= a.td_lambda <= 1.0):
        ap.error("--td-lambda must be finite and in [0, 1]")
    if a.skip_plies < 0:
        ap.error("--skip-plies must be nonnegative")
    if not (0.0 <= a.puzzle_fraction < 1.0):
        ap.error("--puzzle-fraction must be in [0, 1)")
    if a.puzzle_fraction > 0.0 and not a.puzzle_dirs:
        ap.error("--puzzle-fraction > 0 requires --puzzle-dirs")
    if a.puzzle_policy_weight < 0.0:
        ap.error("--puzzle-policy-weight must be nonnegative")
    if a.puzzle_value_weight is not None and a.puzzle_value_weight < 0.0:
        ap.error("--puzzle-value-weight must be nonnegative")

    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    loaded_step = 0
    state = {}
    if a.init_from and os.path.exists(a.init_from):
        state = torch.load(a.init_from, map_location="cpu",
                           weights_only=True)
        # A resumed run keeps its network size (saved in the checkpoint).
        if "config" in state:
            cfg = M.net_config(state)
            a.d_model, a.blocks, a.heads = cfg["d_model"], cfg["blocks"], cfg["heads"]
    net = M.DaiNet(a.d_model, a.blocks, a.heads).to(device)
    if state:
        M.load_weights(net, state["model"] if "model" in state else state)
        loaded_step = int(state.get("step", 0)) if "model" in state else 0
        print(f"[train] init from {a.init_from}", flush=True)
    if a.step0 < 0:
        a.step0 = loaded_step
    print(f"[train] start at step {a.step0}", flush=True)

    opt = Optimizers(net, a.optimizer, a.lr, a.wd, a.muon_lr_scale, a.muon_warmup_steps)
    opt.load_checkpoint(state)
    print(f"[train] optimizer {a.optimizer}: {opt.migration}; "
          f"Muon tensors {len(opt.muon_names)}, AdamW tensors {len(opt.adamw_names)}", flush=True)

    decay = a.lr_decay_steps or a.steps

    def lr_at(step):
        if step < a.warmup_steps:
            return a.lr * step / max(a.warmup_steps, 1)
        t = (step - a.warmup_steps) / max(decay - a.warmup_steps, 1)
        return 1e-4 + 0.5 * (a.lr - 1e-4) * (1 + np.cos(np.pi * min(t, 1)))

    use_mat = a.material_weight > 0
    use_st = a.short_term_weight > 0
    if a.value_target == "td" and a.td_horizon not in B.SHORT_TERM_HORIZONS:
        ap.error(f"--td-horizon must be one of {B.SHORT_TERM_HORIZONS}")
    use_soft = a.soft_policy_weight > 0
    use_fate = a.fate_weight > 0
    use_opp = a.opponent_weight > 0
    use_aux = use_st or use_soft or use_fate or use_opp
    buf = B.Buffer(a.games_dirs, a.max_positions, skip_plies=a.skip_plies,
                   sample_fraction=a.sample_fraction,
                   cap_score_max=a.cap_score_max, cap_score_scale=a.cap_score_scale,
                   material_horizon=a.material_horizon if use_mat else 0,
                   material_scale=a.material_scale, short_term=use_st or a.value_target == "td",
                   fate_horizon=a.fate_horizon if use_fate else 0, opponent=use_opp,
                   surprise=a.surprise_weight > 0,
                   td_lambda=a.td_lambda if a.value_target == "td-lambda" else None,
                   td_source=a.td_source)
    print(f"[train] buffer: {len(buf)} positions", flush=True)
    if use_mat:
        have = np.isfinite(buf.mat_t)
        print(f"[train] material targets: {int(have.sum())} positions "
              f"(horizon {a.material_horizon}, mean |t| {np.abs(buf.mat_t[have]).mean() if have.any() else 0:.3f})",
              flush=True)
    if use_st:
        have = np.isfinite(buf.st_t[:, 0])
        print(f"[train] short-term value targets: {int(have.sum())} positions "
              f"(horizons {B.SHORT_TERM_HORIZONS}, mean |t| "
              f"{np.round(np.abs(buf.st_t[have]).mean(0), 3) if have.any() else 0})", flush=True)
    if use_fate:
        occ, cap = buf.fate(np.arange(min(len(buf), 20000)))
        print(f"[train] piece-fate targets: horizon {a.fate_horizon}, "
              f"{cap.sum() / max(occ.sum(), 1):.4f} of pieces captured", flush=True)
    if use_opp:
        print(f"[train] opponent-reply targets: {int((buf.opp >= 0).sum())} positions", flush=True)
    sample_cdf = None
    if a.surprise_weight > 0:
        kl = buf.surprise.astype(np.float64)
        known = np.isfinite(kl)
        if not known.any():
            print("[train] no surprise sidecars: uniform sampling", flush=True)
        else:
            kl[~known] = kl[known].mean()
            kl = np.maximum(kl, 0)
            w = (1 - a.surprise_weight) / len(kl) + a.surprise_weight * kl / kl.sum()
            sample_cdf = np.cumsum(w)
            sample_cdf /= sample_cdf[-1]
            print(f"[train] surprise weighting {a.surprise_weight}: {int(known.sum())} positions "
                  f"with KL (mean {kl[known].mean():.3f}); max weight {w.max() * len(w):.1f}x uniform",
                  flush=True)
    if a.puzzle_dirs and a.puzzle_fraction > 0.0:
        n_puzzle = max(1, min(a.batch - 1, int(round(a.batch * a.puzzle_fraction)))) if a.batch > 1 else 1
    else:
        n_puzzle = 0
    n_game_needed = a.batch - n_puzzle
    if len(buf) < max(n_game_needed, 1):
        print("[train] not enough data", flush=True)
        return 1
    wdl_targets = buf.value_targets(a.value_target, a.lam, a.td_horizon)
    wdl_mask = buf.value_mask(a.value_target, mask_truncated=a.mask_truncated)
    wdl_weight, vcap_stats = buf.value_game_weights(wdl_mask, cap=a.value_game_cap)
    n_unmasked = int((wdl_mask > 0).sum())
    print(f"[train] value-game-cap {vcap_stats['cap']}: "
          f"{vcap_stats['capped_games']}/{vcap_stats['total_games']} games capped, "
          f"kept {100.0 * vcap_stats['kept_share']:.1f}% of value weight", flush=True)
    if a.value_target == "td-lambda":
        valid = wdl_mask > 0
        mean_wdl = np.round(wdl_targets[valid].mean(0), 3) if valid.any() else np.zeros(3)
        print(f"[train] value target td-lambda (td_lambda {a.td_lambda}, source {a.td_source}): "
              f"unmasked {n_unmasked}/{len(buf)}, mean WDL {mean_wdl}", flush=True)
    elif a.value_target == "outcome" or a.mask_truncated:
        valid = wdl_mask > 0
        mean_wdl = np.round(wdl_targets[valid].mean(0), 3) if valid.any() else np.zeros(3)
        print(f"[train] value target {a.value_target} (mask_truncated=True): "
              f"unmasked {n_unmasked}/{len(buf)}, mean WDL {mean_wdl}", flush=True)
    elif a.value_target != "z":
        print(f"[train] value target {a.value_target} (lam {a.lam}"
              + (f", horizon {a.td_horizon}" if a.value_target == "td" else "")
              + f"): mean WDL {np.round(wdl_targets.mean(0), 3)}", flush=True)
    if n_puzzle:
        pbuf = B.Buffer(a.puzzle_dirs, skip_plies=0)
        if len(pbuf) == 0:
            raise RuntimeError(f"no puzzle positions loaded from {a.puzzle_dirs}")
        p_targets = pbuf.value_targets("z", 0.0)
        pvw_eff = a.value_weight if a.puzzle_value_weight is None else a.puzzle_value_weight
        print(f"[train] puzzles: {len(pbuf)} positions, {n_puzzle}/{a.batch} per batch "
              f"(pw={a.puzzle_policy_weight}, vw={pvw_eff})", flush=True)

    def amp():
        return torch.autocast("cuda", dtype=torch.bfloat16,
                              enabled=a.amp == "bf16" and device == "cuda")

    rng = np.random.default_rng(a.step0)
    t0 = time.time()
    for step in range(a.step0, a.step0 + a.steps):
        opt.set_lr(float(lr_at(step)))
        n_game = a.batch - n_puzzle
        if sample_cdf is not None:
            idx = np.minimum(np.searchsorted(sample_cdf, rng.random(n_game)), len(buf) - 1)
        else:
            idx = rng.choice(len(buf), size=n_game, replace=len(buf) < n_game)
        packed, prog, (pol_idx, pol_p) = buf.batch(idx)
        tv = wdl_targets[idx]
        pmask = buf.pol_mask[idx].copy()
        if n_puzzle:
            pidx = rng.choice(len(pbuf), size=n_puzzle, replace=len(pbuf) < n_puzzle)
            pp, pprog, (ppi, ppp) = pbuf.batch(pidx)
            packed, prog = np.concatenate([packed, pp]), np.concatenate([prog, pprog])
            pol_idx, pol_p = pol_idx + ppi, pol_p + ppp
            pmask = np.concatenate([pmask, pbuf.pol_mask[pidx]])
            tv = np.concatenate([tv, p_targets[pidx]])
        if use_mat:  # puzzle rows have no material target
            tm = np.full(a.batch, np.nan, dtype=np.float32)
            tm[:n_game] = buf.mat_t[idx]
            mrows = torch.from_numpy(np.isfinite(tm)).to(device)
            target_m = torch.from_numpy(np.nan_to_num(tm)).to(device)
        if use_st:  # puzzle rows have no short-term target
            ts = np.full((a.batch, M.SHORT_TERM_HEADS), np.nan, dtype=np.float32)
            ts[:n_game] = buf.st_t[idx]
            srows = torch.from_numpy(np.isfinite(ts[:, 0])).to(device)
            target_s = torch.from_numpy(np.nan_to_num(ts)).to(device)
        if use_fate:  # puzzle rows: no piece-fate target (all squares masked)
            fo = np.zeros((a.batch, M.BOARD), dtype=bool)
            fc = np.zeros((a.batch, M.BOARD), dtype=bool)
            fo[:n_game], fc[:n_game] = buf.fate(idx)
            fate_occ = torch.from_numpy(fo).to(device)
            fate_cap = torch.from_numpy(fc.astype(np.float32)).to(device)
        if use_opp:
            to = np.full(a.batch, -1, dtype=np.int64)
            to[:n_game] = buf.opp[idx]
            opp_rows = torch.from_numpy(to >= 0).to(device)
            opp_idx = torch.from_numpy(np.maximum(to, 0)).to(device)
        planes = M.unpack_batch_device(packed.tobytes(), prog, device)
        target_v = torch.from_numpy(tv).to(device)
        row_vmask = np.ones(a.batch, dtype=np.float32)
        row_vmask[:n_game] = wdl_weight[idx]
        vrows = torch.from_numpy(
            value_rows(rng, n_game, a.batch, a.value_fraction) * row_vmask
        ).to(device)

        with amp():
            if use_aux:
                out = net.forward_aux(planes, soft_policy=use_soft, opponent_policy=use_opp)
                policy, wdl, mat = out["policy"], out["wdl"], out["material"]
                st, soft = out["short_term"], out.get("soft")
            elif use_mat:
                policy, wdl, mat = net(planes, material=True)
            else:
                policy, wdl = net(planes)
        logp = F.log_softmax(policy.float(), dim=1)
        # sparse soft cross-entropy over unmasked rows (safe on all-masked minibatches)
        roww = None
        if n_puzzle and a.puzzle_policy_weight != 1.0:
            roww = torch.ones(a.batch, device=device)
            roww[n_game:] = a.puzzle_policy_weight
        loss_p, _ = masked_policy_ce(logp, pol_idx, pol_p, pmask, row_weights=roww)
        per_v = -(target_v * F.log_softmax(wdl.float(), dim=1)).sum(1) * vrows
        v_mean = per_v.sum() / vrows.sum().clamp(min=1)  # reported: per value row
        if n_puzzle and a.puzzle_value_weight is not None and a.puzzle_value_weight != a.value_weight:
            vroww = torch.full((a.batch,), a.value_weight, device=device)
            vroww[n_game:] = a.puzzle_value_weight
            loss = loss_p + (per_v * vroww).sum() / a.batch
        else:
            loss_v = per_v.sum() / a.batch
            loss = loss_p + a.value_weight * loss_v
        if use_mat:
            per_m = (mat.float() - target_m) ** 2 * mrows
            loss = loss + a.material_weight * per_m.sum() / a.batch
            m_mean = per_m.sum() / mrows.sum().clamp(min=1)  # reported: per row with a target
        if use_st:
            per_s = ((st.float() - target_s) ** 2).mean(1) * srows
            loss = loss + a.short_term_weight * per_s.sum() / a.batch
            s_mean = per_s.sum() / srows.sum().clamp(min=1)
        if use_soft:
            # the visit distribution ^ (1/T), renormalized per row
            bi = torch.from_numpy(np.concatenate(
                [np.full(len(p), i, dtype=np.int64) for i, p in enumerate(pol_idx)
                 if float(pmask[i]) > 0.0 and len(p) > 0] or [np.zeros(0, dtype=np.int64)])).to(device)
            mi = torch.from_numpy(np.concatenate(
                [idx_a for i, idx_a in enumerate(pol_idx)
                 if float(pmask[i]) > 0.0 and len(idx_a) > 0] or [np.zeros(0, dtype=np.int64)])).to(device)
            mp = torch.from_numpy(np.concatenate(
                [p_a for i, p_a in enumerate(pol_p)
                 if float(pmask[i]) > 0.0 and len(p_a) > 0] or [np.zeros(0, dtype=np.float32)])).to(device)
            if len(bi) > 0:
                sp = mp ** (1.0 / a.soft_policy_temp)
                norm = torch.zeros(a.batch, device=device).index_add_(0, bi, sp)
                sp = sp / norm.clamp(min=1e-12)[bi]
                slogp = F.log_softmax(soft.float(), dim=1)
                loss_soft = -(sp * slogp[bi, mi]).sum() / a.batch
            else:
                loss_soft = soft.sum() * 0.0
            loss = loss + a.soft_policy_weight * loss_soft
        if use_fate:
            bce = F.binary_cross_entropy_with_logits(out["fate"].float(), fate_cap, reduction="none")
            loss_fate = (bce * fate_occ).sum() / a.batch      # summed over each position's pieces
            loss = loss + a.fate_weight * loss_fate
        if use_opp:
            ologp = F.log_softmax(out["opponent"].float(), dim=1)
            per_o = -ologp.gather(1, opp_idx[:, None]).squeeze(1) * opp_rows
            loss_opp = per_o.sum() / a.batch
            o_mean = per_o.sum() / opp_rows.sum().clamp(min=1)
            loss = loss + a.opponent_weight * loss_opp

        if not torch.isfinite(loss):
            raise RuntimeError(f"nonfinite loss at step {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()

        if step % a.log_every == 0:
            print(f"[train] step {step} loss {loss.item():.4f} "
                  f"(p {loss_p.item():.4f} v {v_mean.item():.4f}) "
                  + (f"m {m_mean.item():.4f} " if use_mat else "")
                  + (f"st {s_mean.item():.4f} " if use_st else "")
                  + (f"sp {loss_soft.item():.4f} " if use_soft else "")
                  + (f"fate {loss_fate.item():.4f} " if use_fate else "")
                  + (f"opp {o_mean.item():.4f} " if use_opp else "") +
                  f"lr {lr_at(step):.2e} "
                  f"({(time.time() - t0) / (step - a.step0 + 1):.2f}s/step)",
                    flush=True)
        if (step + 1) % a.save_every == 0 or step + 1 == a.step0 + a.steps:
            tmp = a.out + ".tmp"
            torch.save({"model": net.state_dict(), "optimizer": opt.state_dict(),
                        "optimizer_param_names": opt.names,
                        "step": step + 1,
                        "config": vars(a)}, tmp)
            os.rename(tmp, a.out)  # atomic publish for the eval server

    # Held-out validation loss on a fixed position set (stationary metric,
    # unlike the noisy single-batch step prints). Auto-detects a "val" dir
    # next to the first games dir when --val-games-dir is not given.
    val_dir = a.val_games_dir
    if not val_dir:
        cand = Path(a.games_dirs[0]).parent / "val"
        if cand.is_dir():
            val_dir = str(cand)
    if val_dir and list(Path(val_dir).rglob("game_*.json")):
        vbuf = B.Buffer([val_dir], cap_score_max=a.cap_score_max,
                        cap_score_scale=a.cap_score_scale)
        vrng = np.random.default_rng(0)  # fixed subsample every run
        vidx = vrng.choice(len(vbuf), size=min(4096, len(vbuf)),
                           replace=False)
        vpacked, vprog, (vi, vp) = vbuf.batch(vidx)
        vt = torch.from_numpy(
            vbuf.value_targets("z", a.lam)[vidx]).to(device)
        vplanes = M.unpack_batch_device(vpacked.tobytes(), vprog, device)
        vbi = torch.from_numpy(np.concatenate(
            [np.full(len(p), i) for i, p in enumerate(vi)])).to(device)
        vmi = torch.from_numpy(np.concatenate(vi)).to(device)
        vmp = torch.from_numpy(np.concatenate(vp)).to(device)
        lp = lv = 0.0
        pred_w = tgt_w = 0.0
        with torch.no_grad():
            for s in range(0, len(vidx), 512):
                r = slice(s, min(s + 512, len(vidx)))
                with amp():
                    policy, wdl = net(vplanes[r])
                logp = F.log_softmax(policy.float(), dim=1)
                sel = (vbi >= s) & (vbi < s + 512)
                lp += -(vmp[sel] * logp[vbi[sel] - s, vmi[sel]]).sum().item()
                lv += -(vt[r] *
                        F.log_softmax(wdl.float(), dim=1)).sum().item()
                wp = F.softmax(wdl.float(), dim=1)
                pred_w += (wp[:, 0] + 0.5 * wp[:, 1]).sum().item()
                tgt_w += (vt[r][:, 0] + 0.5 * vt[r][:, 1]).sum().item()
        lp /= len(vidx)
        lv /= len(vidx)
        print(f"[train] val loss {lp + lv:.4f} (p {lp:.4f} v {lv:.4f}) "
              f"winp pred {pred_w / len(vidx):.3f} vs tgt "
              f"{tgt_w / len(vidx):.3f} "
              f"on {len(vidx)} held-out positions", flush=True)
    print("[train] done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
