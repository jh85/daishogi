#!/usr/bin/env python3
"""Policy / value loss of a checkpoint on games it has not trained on (for
example the iteration being played now), next to the trivial baselines:
value = always predict the data's mean WDL, policy = uniform over legal moves.
The policy loss uses the legal-move softmax, as the search does.

Usage: heldout_loss.py CHECKPOINT GAMES_DIR [--max-positions N]
                       [--cap-score-max M --cap-score-scale S]
With --cap-score-max > 0, capped games get the material-scored targets that
training uses (see material.py), and they get their own report line.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import buffer as B  # noqa: E402
import model as M  # noqa: E402


def auc(pos, neg):
    """Ranking quality: how often a positive scores above a negative (ties
    count half); nan without both."""
    if not len(pos) or not len(neg):
        return float("nan")
    scores = np.concatenate([pos, neg])
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    # average the ranks of ties
    s_sorted = scores[order]
    i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return (ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("games_dir")
    ap.add_argument("--max-positions", type=int, default=20000)
    ap.add_argument("--cap-score-max", type=float, default=0.0)
    ap.add_argument("--cap-score-scale", type=float, default=0.1)
    ap.add_argument("--material-horizon", type=int, default=64,
                    help="horizon of the material head's target (as in training)")
    a = ap.parse_args()
    state = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
    net = M.DaiNet(**M.net_config(state)).cuda().eval()
    has_mat = M.load_weights(net, state["model"])
    # Every checkpoint carries all heads; only a run with the loss on trained this one.
    cfg = state.get("config", {})
    has_st = cfg.get("short_term_weight", 0) > 0
    has_fate = cfg.get("fate_weight", 0) > 0
    has_opp = cfg.get("opponent_weight", 0) > 0
    fate_horizon = cfg.get("fate_horizon", 16)
    buf = B.Buffer([Path(a.games_dir)], a.max_positions, cap_score_max=a.cap_score_max,
                   cap_score_scale=a.cap_score_scale,
                   material_horizon=a.material_horizon if has_mat else 0,
                   short_term=has_st, fate_horizon=fate_horizon if has_fate else 0,
                   opponent=has_opp)
    pred_s, tgt_s = [], []
    fate_p, fate_t = [], []
    dec_wl, dec_z = [], []
    opp_ce = opp_n = 0.0
    pred_m, tgt_m = [], []
    capped = ~np.isnan(buf.cap_t)
    lv_cap, pred_cap = 0.0, []
    if len(buf) == 0:
        raise SystemExit(f"no finished games under {a.games_dir}")
    targets = buf.value_targets("z", 0.5)
    lp = lv = n = 0
    lv_draw = n_draw = bce_dec = draw_mass = 0.0
    uniform = 0.0
    for s in range(0, len(buf), 256):
        idx = np.arange(s, min(s + 256, len(buf)))
        packed, prog, (pi, pp) = buf.batch(idx)
        planes = M.unpack_batch_device(packed.tobytes(), prog, "cuda")
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            if has_st or has_fate or has_opp:
                out = net.forward_aux(planes, soft_policy=False, opponent_policy=has_opp)
                policy, wdl, mat, st = out["policy"], out["wdl"], out["material"], out["short_term"]
            else:
                policy, wdl, mat = net(planes, material=True)
        logits = policy.float().cpu().numpy()
        for r, (i, p) in enumerate(zip(pi, pp)):
            # The search's prior: softmax over the legal moves only (the
            # recorded policy lists every legal move).
            row = logits[r, i]
            row = row - row.max()
            lp += -(p * (row - np.log(np.exp(row).sum()))).sum()
            uniform += np.log(len(i))
        per = -(torch.from_numpy(targets[idx]) * F.log_softmax(wdl.float().cpu(), 1)).sum(1).numpy()
        lv += per.sum()
        drawn = buf.z[idx] == 0.5
        lv_draw += per[drawn].sum()
        cap = capped[idx]
        lv_cap += per[cap].sum()
        n_draw += drawn.sum()
        wp = F.softmax(wdl.float().cpu(), 1).numpy()
        # decisive positions: the predicted win share among win+loss vs z
        dec = ~drawn
        pw = np.clip(wp[dec, 0] / np.maximum(wp[dec, 0] + wp[dec, 2], 1e-9), 1e-6, 1 - 1e-6)
        zz = buf.z[idx][dec]
        dec_wl.append(wp[dec, 0] - wp[dec, 2])
        dec_z.append(zz)
        bce_dec += -(zz * np.log(pw) + (1 - zz) * np.log(1 - pw)).sum()
        draw_mass += wp[:, 1].sum()
        pred_cap.append(wp[cap, 0] - wp[cap, 2])
        if has_mat:
            ok = np.isfinite(buf.mat_t[idx])
            pred_m.append(mat.float().cpu().numpy()[ok])
            tgt_m.append(buf.mat_t[idx][ok])
        if has_fate:
            fo, fc = buf.fate(idx)
            fate_p.append(torch.sigmoid(out["fate"].float()).cpu().numpy()[fo])
            fate_t.append(fc[fo])
        if has_opp:
            oi = buf.opp[idx]
            ok = oi >= 0
            if ok.any():
                ol = out["opponent"].float().cpu().numpy()[ok]
                ol = ol - ol.max(1, keepdims=True)
                lse = np.log(np.exp(ol).sum(1))
                opp_ce += float((lse - ol[np.arange(len(ol)), oi[ok]]).sum())
                opp_n += int(ok.sum())
        if has_st:
            ok = np.isfinite(buf.st_t[idx, 0])
            pred_s.append(st.float().cpu().numpy()[ok])
            tgt_s.append(buf.st_t[idx][ok])
        n += len(idx)
    mean = targets.mean(0)
    base_v = -(targets * np.log(np.clip(mean, 1e-9, 1))).sum(1).mean()
    print(f"{n} positions from {a.games_dir}")
    print(f"policy CE {lp / n:.3f}   (uniform over legal moves {uniform / n:.3f})")
    print(f"value  CE {lv / n:.3f}   (constant mean-WDL baseline {base_v:.3f}; WDL mean {np.round(mean, 3)})")
    n_dec = n - n_draw
    if n_dec:
        dw, dz = np.concatenate(dec_wl), np.concatenate(dec_z)
        print(f"  decisive positions ({int(n_dec)}): win-vs-loss CE {bce_dec / n_dec:.3f} "
              f"(coin flip 0.693); AUC {auc(dw[dz == 1], dw[dz != 1]):.3f} (chance 0.5)")
    n_cap = int(capped[:n].sum())
    if n_cap:
        pred = np.concatenate(pred_cap)
        tgt = targets[:n][capped[:n]]
        t = tgt[:, 0] - tgt[:, 2]
        base = -(tgt * np.log(np.clip(tgt.mean(0), 1e-9, 1))).sum(1).mean()
        corr = np.corrcoef(pred, t)[0, 1] if t.std() > 0 and pred.std() > 0 else float('nan')
        print(f"  material-scored capped positions ({n_cap}): value CE {lv_cap / n_cap:.3f} "
              f"(their constant mean baseline {base:.3f}); target W-L mean |t| {np.abs(t).mean():.3f}, "
              f"predicted W-L vs target correlation {corr:.3f}; "
              f"side ahead right {np.mean(np.sign(pred) == np.sign(t)):.3f}")
    if pred_m and sum(len(x) for x in tgt_m):
        pm, tm = np.concatenate(pred_m), np.concatenate(tgt_m)
        corr = np.corrcoef(pm, tm)[0, 1] if pm.std() > 0 and tm.std() > 0 else float("nan")
        print(f"material head ({len(tm)} positions, horizon {a.material_horizon}): "
              f"MSE {np.mean((pm - tm) ** 2):.4f} (constant mean guess {tm.var():.4f}); "
              f"correlation {corr:.3f}; mean |target| {np.abs(tm).mean():.3f}")
    if pred_s and sum(len(x) for x in tgt_s):
        ps, ts = np.concatenate(pred_s), np.concatenate(tgt_s)
        for h, H in enumerate(B.SHORT_TERM_HORIZONS):
            p_, t_ = ps[:, h], ts[:, h]
            corr = np.corrcoef(p_, t_)[0, 1] if p_.std() > 0 and t_.std() > 0 else float("nan")
            print(f"short-term value head, horizon {H} ({len(t_)} positions): "
                  f"MSE {np.mean((p_ - t_) ** 2):.4f} (constant mean guess {t_.var():.4f}); "
                  f"correlation {corr:.3f}")
    if fate_p:
        fp, ft = np.concatenate(fate_p).astype(np.float64), np.concatenate(fate_t)
        rate = ft.mean()
        eps = 1e-7
        bce = -(ft * np.log(fp + eps) + (1 - ft) * np.log(1 - fp + eps)).mean()
        base = -(rate * np.log(rate + eps) + (1 - rate) * np.log(1 - rate + eps))
        print(f"piece-fate head, horizon {fate_horizon} ({len(ft)} pieces, {rate:.4f} captured): "
              f"BCE {bce:.4f} (base-rate guess {base:.4f}); AUC {auc(fp[ft], fp[~ft]):.3f}")
    if opp_n:
        print(f"opponent-reply head ({int(opp_n)} positions): CE {opp_ce / opp_n:.3f}")
    if n_draw:
        print(f"  drawn-game positions ({int(n_draw)}): value CE {lv_draw / n_draw:.3f}; "
              f"mean predicted draw probability {draw_mass / n:.3f}")


if __name__ == "__main__":
    sys.exit(main())
