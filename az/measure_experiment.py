#!/usr/bin/env python3
"""Measure, evaluate, and summarize a backward-starts / TD(lambda) experiment.

Implements section 5 of the experiment protocol:
  1. Held-out random-game distance probe at d in
     (1, 2, 3, 5, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256):
     raw network (no search) AUC and cross-entropy per distance at every saved
     checkpoint, including iteration 0 (anchor.pt).
  2. Self-play statistics per iteration and aggregate: decisive rate,
     truncation rate, rules-draw rate, plies played after start, and frontier D,
     broken down by start mode, source, and start distance.
  3. Strength evaluation from the initial position vs the uniformly random
     legal player with paired colors, equal search settings, and both mate
     solver OFF (primary) and ON; capped games score as draws and are reported
     separately.
  4. Second distance probe built at summary time from decisive evaluation games
     pooled across all runs and checkpoints (strictly excluded from training),
     reported separately.
  5. Accounting (games, plies, updates, elapsed time, decisive games/hour,
     archive generation reported separately), paired differences (start modes
     under each target; targets under each start mode), multi-seed uncertainty,
     and CSV + JSON export.

Example:
  python az/measure_experiment.py --exp-dir az/data/smoke_exp --eval-games 4 --eval-sims 16
"""

import argparse
from collections import Counter, defaultdict
import concurrent.futures
import csv
import json
import math
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

import buffer as B  # noqa: E402
import encode as E  # noqa: E402
import eval_match as EM  # noqa: E402
import heldout_loss as HL  # noqa: E402
import model as M  # noqa: E402
import puzzle_eval as PE  # noqa: E402
import start_archive as SA  # noqa: E402

PROBE_PAIRS: Tuple[Tuple[int, int], ...] = (
    (1, 2), (3, 4), (5, 6), (7, 8), (11, 12), (15, 16), (23, 24),
    (31, 32), (47, 48), (63, 64), (95, 96), (127, 128), (191, 192), (255, 256),
)
PROBE_DISTANCES: Tuple[int, ...] = tuple(d for pair in PROBE_PAIRS for d in pair)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _sfen_state_key(sfen: str) -> str:
    """Real-frame state key (board, side, lion-capture), ignoring move number."""
    parts = sfen.split()
    return " ".join(parts[:3])


def _pack_binary_planes(planes: np.ndarray) -> np.ndarray:
    """(114, 15, 15) float32 -> (M.PACKED_BYTES,) uint8 matching C++ packPlanes."""
    bits = (planes[:E.NUM_PLANES - 1].reshape(-1) != 0.0).astype(np.uint8)
    return np.packbits(bits)


def _encode_probe_from_games(
    games: Sequence[dict],
    ply_cap: int,
    distances: Sequence[int],
    gen_bin: str,
    promotion: str = "",
    counter_strike: str = "",
) -> dict:
    """Replay decisive games once through `./daishogi batch` and encode exact
    canonical 114-plane features at every ply = length - d for d in `distances`."""
    dist_set = set(int(d) for d in distances)
    cmd = [str(gen_bin)]
    if counter_strike and counter_strike != "default":
        cmd += ["--counter-strike", counter_strike]
    if promotion and promotion != "default":
        cmd += ["--promotion", promotion]
    cmd.append("batch")

    packed_list: List[np.ndarray] = []
    progress_list: List[float] = []
    dist_list: List[int] = []
    label_list: List[int] = []
    stm_list: List[int] = []
    ply_list: List[int] = []
    game_idx_list: List[int] = []
    game_id_list: List[str] = []

    if not games:
        return {
            "packed": np.zeros((0, M.PACKED_BYTES), dtype=np.uint8),
            "progress": np.zeros((0,), dtype=np.float32),
            "distances": np.zeros((0,), dtype=np.int32),
            "labels": np.zeros((0,), dtype=np.int32),
            "stm": np.zeros((0,), dtype=np.int32),
            "plies": np.zeros((0,), dtype=np.int32),
            "game_idx": np.zeros((0,), dtype=np.int32),
            "game_ids": [],
        }

    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        try:
            for g_idx, g in enumerate(games):
                moves = g["moves"]
                n = len(moves)
                winner = int(g["result"])  # 1 = sente, -1 = gote
                if n == 0 or winner not in (1, -1):
                    continue
                target_plies = {n - d: d for d in dist_set if 1 <= d <= n}
                if not target_plies:
                    continue
                init_sfen = g.get("initial_sfen", EM.INITIAL)
                proc.stdin.write(f"position sfen {init_sfen}\nsfen\n")
                proc.stdin.flush()
                sfen0 = proc.stdout.readline().strip()
                if not sfen0.startswith("sfen "):
                    raise RuntimeError(f"probe replay failed for {g.get('game_id')}: {sfen0!r}")
                cur_sfen = sfen0[5:]
                seen: Counter = Counter()

                for ply in range(n):
                    st_key = _sfen_state_key(cur_sfen)
                    reps = seen[st_key]
                    seen[st_key] = reps + 1
                    if ply in target_plies:
                        d = target_plies[ply]
                        pos = E.Position(cur_sfen)
                        planes = E.encode_position(pos, rep_count=reps, ply=ply)
                        prog = min(float(ply) / float(ply_cap), 1.0)
                        packed_list.append(_pack_binary_planes(planes))
                        progress_list.append(prog)
                        dist_list.append(d)
                        stm = pos.side_to_move
                        stm_won = 1 if ((stm == 0 and winner == 1) or (stm == 1 and winner == -1)) else 0
                        label_list.append(stm_won)
                        stm_list.append(stm)
                        ply_list.append(ply)
                        game_idx_list.append(g_idx)
                        game_id_list.append(str(g.get("game_id", "")))
                    if ply >= max(target_plies):
                        break
                    proc.stdin.write(f"move {moves[ply]}\nsfen\n")
                    proc.stdin.flush()
                    ok = proc.stdout.readline().strip()
                    sf_line = proc.stdout.readline().strip()
                    if ok != "ok" or not sf_line.startswith("sfen "):
                        raise RuntimeError(
                            f"probe move failed at ply {ply} ({moves[ply]}): {ok!r} / {sf_line!r}"
                        )
                    cur_sfen = sf_line[5:]
            proc.stdin.write("quit\n")
            proc.stdin.flush()
            proc.wait(timeout=30)
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=10)

    return {
        "packed": np.stack(packed_list, axis=0) if packed_list else np.zeros((0, M.PACKED_BYTES), dtype=np.uint8),
        "progress": np.asarray(progress_list, dtype=np.float32),
        "distances": np.asarray(dist_list, dtype=np.int32),
        "labels": np.asarray(label_list, dtype=np.int32),
        "stm": np.asarray(stm_list, dtype=np.int32),
        "plies": np.asarray(ply_list, dtype=np.int32),
        "game_idx": np.asarray(game_idx_list, dtype=np.int32),
        "game_ids": game_id_list,
    }


def save_probe(probe_dir: Path, name: str, probe: dict, meta: dict) -> Path:
    probe_dir.mkdir(parents=True, exist_ok=True)
    npz_path = probe_dir / f"{name}.npz"
    game_idx = probe.get("game_idx")
    if game_idx is None:
        game_idx = np.full((len(probe["labels"]),), -1, dtype=np.int32)
    np.savez_compressed(
        npz_path,
        packed=probe["packed"],
        progress=probe["progress"],
        distances=probe["distances"],
        labels=probe["labels"],
        stm=probe["stm"],
        plies=probe["plies"],
        game_idx=np.asarray(game_idx, dtype=np.int32),
    )
    meta_out = {
        **meta,
        "has_game_idx": True,
        "positions": int(len(probe["labels"])),
        "distances_present": sorted(int(x) for x in set(probe["distances"].tolist())),
        "counts_by_distance": {
            str(d): int((probe["distances"] == d).sum())
            for d in sorted(int(x) for x in set(probe["distances"].tolist()))
        },
        "game_ids": sorted(set(probe["game_ids"])),
    }
    (probe_dir / f"{name}_meta.json").write_text(json.dumps(meta_out, indent=2) + "\n")
    return npz_path


def load_probe(npz_path: Path) -> dict:
    with np.load(npz_path) as z:
        out = {
            "packed": z["packed"],
            "progress": z["progress"],
            "distances": z["distances"],
            "labels": z["labels"],
            "stm": z["stm"],
            "plies": z["plies"],
        }
        if "game_idx" in z.files:
            out["game_idx"] = z["game_idx"]
        else:
            out["game_idx"] = np.full((len(out["labels"]),), -1, dtype=np.int32)
        return out


def build_or_load_archive_probe(
    exp_dir: Path,
    archive_dir: Path,
    ply_cap: int,
    gen_bin: str,
    probe_name: str,
    sources: Sequence[str],
    require_true_mate: bool = False,
    distances: Sequence[int] = PROBE_DISTANCES,
    max_games: int = 0,
    probe_dir: Optional[Path] = None,
) -> Tuple[dict, dict]:
    """Build (or load cached) fixed distance probe from held-out (val) games of
    the requested archive `sources`. Primary probe uses held-out `safe` mate
    games (exact labels at d <= 3); legacy uniform probe is opt-in.
    Cache is keyed on archive_id, ply_cap, sources, distances, and game_idx."""
    manifest = SA.read_archive_manifest(archive_dir)
    pdir = Path(probe_dir) if probe_dir is not None else (exp_dir / "probes")
    npz_path = pdir / f"{probe_name}.npz"
    meta_path = pdir / f"{probe_name}_meta.json"
    src_list = list(sources)
    dist_list_req = [int(d) for d in distances]
    if npz_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if (meta.get("archive_id") == manifest["archive_id"]
                and meta.get("ply_cap") == int(ply_cap)
                and meta.get("max_games", 0) == int(max_games)
                and meta.get("sources") == src_list
                and meta.get("require_true_mate", False) == bool(require_true_mate)
                and meta.get("distances") == dist_list_req
                and meta.get("has_game_idx", False)):
            with np.load(npz_path) as z_chk:
                if "game_idx" in z_chk.files:
                    return load_probe(npz_path), meta

    all_val = SA.load_archive_games(archive_dir, split="val")
    val_games = [
        g for g in all_val
        if g.get("source") in src_list
        and g.get("reason") == "royals"
        and (not require_true_mate or g.get("true_mate", False))
    ]
    if max_games > 0:
        val_games = val_games[:max_games]
    probe = _encode_probe_from_games(
        val_games,
        ply_cap=ply_cap,
        distances=dist_list_req,
        gen_bin=gen_bin,
        promotion=manifest.get("promotion", ""),
        counter_strike=manifest.get("counter_strike", ""),
    )
    meta = {
        "probe_type": probe_name,
        "archive_dir": str(archive_dir),
        "archive_id": manifest["archive_id"],
        "sources": src_list,
        "require_true_mate": bool(require_true_mate),
        "exact_labels_up_to_d": 3 if require_true_mate else None,
        "ply_cap": int(ply_cap),
        "max_games": int(max_games),
        "distances": dist_list_req,
        "source_games": len(val_games),
    }
    save_probe(pdir, probe_name, probe, meta)
    return probe, json.loads(meta_path.read_text())


def build_or_load_safe_probe(
    exp_dir: Path,
    archive_dir: Path,
    ply_cap: int,
    gen_bin: str,
    distances: Sequence[int] = PROBE_DISTANCES,
    max_games: int = 0,
    probe_dir: Optional[Path] = None,
) -> Tuple[dict, dict]:
    """Primary fixed distance probe from held-out `safe` true-mate games."""
    return build_or_load_archive_probe(
        exp_dir, archive_dir, ply_cap=ply_cap, gen_bin=gen_bin,
        probe_name="safe_probe", sources=("safe",), require_true_mate=True,
        distances=distances, max_games=max_games, probe_dir=probe_dir,
    )


def build_or_load_random_probe(
    exp_dir: Path,
    archive_dir: Path,
    ply_cap: int,
    gen_bin: str,
    distances: Sequence[int] = PROBE_DISTANCES,
    max_games: int = 0,
    probe_dir: Optional[Path] = None,
) -> Tuple[dict, dict]:
    """Legacy held-out uniform random-game probe (opt-in via --include-uniform-probe)."""
    return build_or_load_archive_probe(
        exp_dir, archive_dir, ply_cap=ply_cap, gen_bin=gen_bin,
        probe_name="uniform_probe", sources=("uniform", "random"), require_true_mate=False,
        distances=distances, max_games=max_games, probe_dir=probe_dir,
    )


def summarize_probe_scores(
    probs: np.ndarray,
    probe: dict,
    pairs: Sequence[Tuple[int, int]] = PROBE_PAIRS,
) -> Tuple[List[dict], List[dict]]:
    """Summarize raw-network WDL probabilities `(N, 3)` on a distance probe.

    Returns `(per_distance_rows, pair_rows)`:
      - `per_distance_rows`: one row per distance present + `"all"`, including `mean_p_win`.
      - `pair_rows`: one row per adjacent odd/even pair present + `"all_pairs"`
        (unweighted mean across pairs), including within-game `paired_acc`.
    """
    n = int(len(probe["labels"]))
    if n == 0:
        return [], []
    probs = np.asarray(probs, dtype=np.float64)
    y = np.asarray(probe["labels"], dtype=np.int32)
    dists = np.asarray(probe["distances"], dtype=np.int32)
    game_idx = np.asarray(
        probe.get("game_idx", np.full((n,), -1, dtype=np.int32)), dtype=np.int32
    )

    wl_score = probs[:, 0] - probs[:, 2]
    p_win_cond = np.clip(probs[:, 0] / np.maximum(probs[:, 0] + probs[:, 2], 1e-9), 1e-6, 1.0 - 1e-6)
    bce_all = -(y * np.log(p_win_cond) + (1 - y) * np.log(1.0 - p_win_cond))
    p_true = np.where(y == 1, probs[:, 0], probs[:, 2])
    wdl_ce_all = -np.log(np.clip(p_true, 1e-6, 1.0))

    def summarize_slice(mask: np.ndarray, dist_label) -> dict:
        yy = y[mask]
        sc = wl_score[mask]
        pos = sc[yy == 1]
        neg = sc[yy == 0]
        auc_val = float(HL.auc(pos, neg))
        return {
            "distance": dist_label,
            "n": int(mask.sum()),
            "n_pos": int((yy == 1).sum()),
            "n_neg": int((yy == 0).sum()),
            "auc": None if math.isnan(auc_val) else round(auc_val, 6),
            "ce": round(float(bce_all[mask].mean()), 6),
            "wdl_ce": round(float(wdl_ce_all[mask].mean()), 6),
            "mean_draw_prob": round(float(probs[mask, 1].mean()), 6),
            "mean_p_win": round(float(p_win_cond[mask].mean()), 6),
        }

    dist_rows = []
    for d in sorted(int(x) for x in set(dists.tolist())):
        dist_rows.append(summarize_slice(dists == d, d))
    dist_rows.append(summarize_slice(np.ones(n, dtype=bool), "all"))

    pair_rows = []
    for d_odd, d_even in pairs:
        odd_mask = dists == int(d_odd)
        even_mask = dists == int(d_even)
        pair_mask = odd_mask | even_mask
        if not pair_mask.any():
            continue
        pos_mask = odd_mask
        neg_mask = even_mask
        n_pos = int(pos_mask.sum())
        n_neg = int(neg_mask.sum())
        # AUC uses winner-to-move (odd) as positive and loser-to-move (even) as negative
        # when labels follow parity, or label==1 vs label==0 within the pair.
        sc_pair = wl_score[pair_mask]
        y_pair = y[pair_mask]
        auc_val = float(HL.auc(sc_pair[y_pair == 1], sc_pair[y_pair == 0]))

        # Within-game paired accuracy: share of games having both odd & even
        # positions where wl_score(odd) > wl_score(even).
        odd_by_g: Dict[int, float] = {}
        for idx in np.where(odd_mask)[0]:
            g = int(game_idx[idx])
            if g >= 0:
                odd_by_g[g] = float(wl_score[idx])
        even_by_g: Dict[int, float] = {}
        for idx in np.where(even_mask)[0]:
            g = int(game_idx[idx])
            if g >= 0:
                even_by_g[g] = float(wl_score[idx])
        common_g = [g for g in odd_by_g if g in even_by_g]
        n_paired = len(common_g)
        paired_acc = (
            round(float(sum(1 for g in common_g if odd_by_g[g] > even_by_g[g]) / n_paired), 6)
            if n_paired > 0 else None
        )

        pair_rows.append({
            "pair": f"{d_odd}-{d_even}",
            "n_pos": n_pos,
            "n_neg": n_neg,
            "auc": None if math.isnan(auc_val) else round(auc_val, 6),
            "ce": round(float(bce_all[pair_mask].mean()), 6),
            "ce_pos": round(float(bce_all[pos_mask].mean()), 6) if n_pos > 0 else None,
            "ce_neg": round(float(bce_all[neg_mask].mean()), 6) if n_neg > 0 else None,
            "mean_p_win_pos": round(float(p_win_cond[pos_mask].mean()), 6) if n_pos > 0 else None,
            "mean_p_win_neg": round(float(p_win_cond[neg_mask].mean()), 6) if n_neg > 0 else None,
            "n_games_paired": n_paired,
            "paired_acc": paired_acc,
        })

    if pair_rows:
        def _u_mean(key: str) -> Optional[float]:
            vals = [float(r[key]) for r in pair_rows if r[key] is not None]
            return round(float(np.mean(vals)), 6) if vals else None

        pair_rows.append({
            "pair": "all_pairs",
            "n_pos": int(sum(r["n_pos"] for r in pair_rows)),
            "n_neg": int(sum(r["n_neg"] for r in pair_rows)),
            "auc": _u_mean("auc"),
            "ce": _u_mean("ce"),
            "ce_pos": _u_mean("ce_pos"),
            "ce_neg": _u_mean("ce_neg"),
            "mean_p_win_pos": _u_mean("mean_p_win_pos"),
            "mean_p_win_neg": _u_mean("mean_p_win_neg"),
            "n_games_paired": int(sum(r["n_games_paired"] for r in pair_rows)),
            "paired_acc": _u_mean("paired_acc"),
        })

    return dist_rows, pair_rows


def score_checkpoint_on_probe(
    ckpt_path: Path,
    probe: dict,
    device: str = "cpu",
    batch_size: int = 256,
    return_pairs: bool = False,
):
    """Score raw network (no search) on a distance probe.
    Returns `per_distance_rows` by default, or `(per_distance_rows, pair_rows)`
    when `return_pairs=True`."""
    n = int(len(probe["labels"]))
    if n == 0:
        return ([], []) if return_pairs else []
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    net = M.DaiNet(**M.net_config(state)).to(device).eval()
    M.load_weights(net, state["model"] if "model" in state else state)

    probs = np.empty((n, 3), dtype=np.float64)
    packed = probe["packed"]
    prog = probe["progress"]
    with torch.no_grad():
        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            planes = M.unpack_batch_device(packed[s:e].tobytes(), prog[s:e], device)
            if device == "cuda":
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, wdl = net(planes)
            else:
                _, wdl = net(planes)
            probs[s:e] = F.softmax(wdl.float(), dim=1).cpu().numpy()

    dist_rows, pair_rows = summarize_probe_scores(probs, probe)
    return (dist_rows, pair_rows) if return_pairs else dist_rows


# --- Self-play statistics ----------------------------------------------------

def _distance_bucket(d: Optional[int]) -> str:
    if d is None:
        return "none"
    for lo, hi in ((1, 4), (5, 8), (9, 16), (17, 32), (33, 64), (65, 128), (129, 256)):
        if lo <= d <= hi:
            return f"{lo}-{hi}"
    return f">{256}"


def _start_stm_of_record(rec: dict) -> int:
    """Side to move (0=sente, 1=gote) at the start position of a game record."""
    samples = rec.get("samples")
    if samples and "stm" in samples[0]:
        return int(samples[0]["stm"])
    init = rec.get("initial")
    if isinstance(init, str):
        parts = init.split()
        if len(parts) >= 2 and parts[1] in ("b", "w"):
            return 0 if parts[1] == "b" else 1
    return int(rec.get("start_ply", 0)) % 2


def analyze_run_selfplay(run_dir: Path) -> dict:
    """Compute per-iteration and aggregate self-play statistics broken down by
    start mode, source, and start distance, including first-ply decisive share,
    within-3-plies decisive share, median & mean plies after start, and wins
    split by whether the side to move at the start won."""
    games_root = run_dir / "games"
    frontier_by_iter: Dict[int, Optional[int]] = {}
    hist_path = run_dir / "start_history.jsonl"
    if hist_path.exists():
        for line in hist_path.read_text().splitlines():
            if not line.strip():
                continue
            h = json.loads(line)
            frontier_by_iter[int(h["iter"])] = h.get("frontier_d")

    by_iter: List[dict] = []
    # (start_mode, source, distance_or_none) -> counters
    by_src_dist: Dict[Tuple[str, str, Optional[int]], dict] = {}
    by_src_bucket: Dict[Tuple[str, str, str], dict] = {}

    def empty_bucket() -> dict:
        return {
            "games": 0, "decisive": 0, "sente_wins": 0, "gote_wins": 0,
            "start_stm_wins": 0, "start_opp_wins": 0,
            "decided_ply1": 0, "decided_le3": 0,
            "rules_draws": 0, "truncated": 0, "trunc_plycap": 0, "trunc_game_plies": 0,
            "plies": [],
        }

    tot = empty_bucket()
    tot["reasons"] = Counter()

    def bump(bucket: dict, rec: dict, trunc: bool, plies_played: int) -> None:
        bucket["games"] += 1
        bucket["plies"].append(plies_played)
        if trunc:
            bucket["truncated"] += 1
            if rec.get("reason") == "plycap":
                bucket["trunc_plycap"] += 1
            else:
                bucket["trunc_game_plies"] += 1
        else:
            res = rec.get("result", 0)
            if res in (1, -1):
                bucket["decisive"] += 1
                if res == 1:
                    bucket["sente_wins"] += 1
                else:
                    bucket["gote_wins"] += 1
                if plies_played == 1:
                    bucket["decided_ply1"] += 1
                if plies_played <= 3:
                    bucket["decided_le3"] += 1
                start_stm = _start_stm_of_record(rec)
                stm_won = (start_stm == 0 and res == 1) or (start_stm == 1 and res == -1)
                if stm_won:
                    bucket["start_stm_wins"] += 1
                else:
                    bucket["start_opp_wins"] += 1
            else:
                bucket["rules_draws"] += 1

    iter_dirs = sorted(games_root.glob("iter_*")) if games_root.exists() else []
    for idir in iter_dirs:
        it = int(idir.name.split("_")[1])
        it_bucket = empty_bucket()
        for gf in sorted(idir.rglob("game_*.json")):
            try:
                rec = json.loads(gf.read_text())
            except (json.JSONDecodeError, OSError):
                continue
            if B.is_record_corrupt_or_interrupted(rec):
                continue
            trunc = B.is_record_truncated(rec)
            plies_played = len(rec.get("moves", []))
            st = rec.get("start") or {}
            smode = str(st.get("mode", "initial"))
            ssrc = str(st.get("source", "initial"))
            sdist = st.get("distance", None)
            if sdist is not None:
                sdist = int(sdist)

            bump(it_bucket, rec, trunc, plies_played)
            bump(tot, rec, trunc, plies_played)
            tot["reasons"][rec.get("reason", "unknown")] += 1

            k1 = (smode, ssrc, sdist)
            if k1 not in by_src_dist:
                by_src_dist[k1] = empty_bucket()
            bump(by_src_dist[k1], rec, trunc, plies_played)

            k2 = (smode, ssrc, _distance_bucket(sdist))
            if k2 not in by_src_bucket:
                by_src_bucket[k2] = empty_bucket()
            bump(by_src_bucket[k2], rec, trunc, plies_played)

        if it_bucket["games"] > 0:
            n_g = it_bucket["games"]
            it_plies = it_bucket["plies"]
            n_dec = it_bucket["decisive"]
            by_iter.append({
                "iter": it,
                "frontier_d": frontier_by_iter.get(it),
                "games": n_g,
                "decisive": n_dec,
                "sente_wins": it_bucket["sente_wins"],
                "gote_wins": it_bucket["gote_wins"],
                "start_stm_wins": it_bucket["start_stm_wins"],
                "start_opp_wins": it_bucket["start_opp_wins"],
                "start_stm_win_share": round(it_bucket["start_stm_wins"] / n_dec, 6) if n_dec else None,
                "decided_ply1": it_bucket["decided_ply1"],
                "decided_ply1_rate": round(it_bucket["decided_ply1"] / n_g, 6),
                "decided_le3": it_bucket["decided_le3"],
                "decided_le3_rate": round(it_bucket["decided_le3"] / n_g, 6),
                "rules_draws": it_bucket["rules_draws"],
                "truncated": it_bucket["truncated"],
                "trunc_plycap": it_bucket["trunc_plycap"],
                "trunc_game_plies": it_bucket["trunc_game_plies"],
                "decisive_rate": round(n_dec / n_g, 6),
                "truncation_rate": round(it_bucket["truncated"] / n_g, 6),
                "rules_draw_rate": round(it_bucket["rules_draws"] / n_g, 6),
                "mean_plies_after_start": round(float(np.mean(it_plies)), 2),
                "median_plies_after_start": round(float(np.median(it_plies)), 2),
                "total_plies_after_start": int(sum(it_plies)),
            })

    def format_breakdown(mapping, is_bucket: bool) -> List[dict]:
        rows = []
        for (smode, ssrc, dval), b in sorted(
            mapping.items(),
            key=lambda kv: (kv[0][0], kv[0][1], -1 if kv[0][2] is None else kv[0][2])
            if not is_bucket else kv[0],
        ):
            n_g = b["games"]
            n_dec = b["decisive"]
            plies = b["plies"]
            rows.append({
                "start_mode": smode,
                "source": ssrc,
                ("distance_bucket" if is_bucket else "distance"): dval,
                "games": n_g,
                "decisive": n_dec,
                "decisive_rate": round(n_dec / max(n_g, 1), 6),
                "decided_ply1": b["decided_ply1"],
                "decided_ply1_rate": round(b["decided_ply1"] / max(n_g, 1), 6),
                "decided_le3": b["decided_le3"],
                "decided_le3_rate": round(b["decided_le3"] / max(n_g, 1), 6),
                "start_stm_wins": b["start_stm_wins"],
                "start_opp_wins": b["start_opp_wins"],
                "start_stm_win_share": round(b["start_stm_wins"] / n_dec, 6) if n_dec else None,
                "rules_draws": b["rules_draws"],
                "truncated": b["truncated"],
                "truncation_rate": round(b["truncated"] / max(n_g, 1), 6),
                "mean_plies_after_start": round(float(np.mean(plies)), 2) if plies else 0.0,
                "median_plies_after_start": round(float(np.median(plies)), 2) if plies else 0.0,
            })
        return rows

    n_tot = tot["games"]
    n_dec_tot = tot["decisive"]
    plies_arr = tot["plies"]
    return {
        "totals": {
            "games": n_tot,
            "decisive": n_dec_tot,
            "sente_wins": tot["sente_wins"],
            "gote_wins": tot["gote_wins"],
            "start_stm_wins": tot["start_stm_wins"],
            "start_opp_wins": tot["start_opp_wins"],
            "start_stm_win_share": round(tot["start_stm_wins"] / n_dec_tot, 6) if n_dec_tot else None,
            "decided_ply1": tot["decided_ply1"],
            "decided_ply1_rate": round(tot["decided_ply1"] / max(n_tot, 1), 6) if n_tot else 0.0,
            "decided_le3": tot["decided_le3"],
            "decided_le3_rate": round(tot["decided_le3"] / max(n_tot, 1), 6) if n_tot else 0.0,
            "rules_draws": tot["rules_draws"],
            "truncated": tot["truncated"],
            "trunc_plycap": tot["trunc_plycap"],
            "trunc_game_plies": tot["trunc_game_plies"],
            "decisive_rate": round(n_dec_tot / max(n_tot, 1), 6) if n_tot else 0.0,
            "truncation_rate": round(tot["truncated"] / max(n_tot, 1), 6) if n_tot else 0.0,
            "rules_draw_rate": round(tot["rules_draws"] / max(n_tot, 1), 6) if n_tot else 0.0,
            "total_plies": int(sum(plies_arr)),
            "mean_plies_after_start": round(float(np.mean(plies_arr)), 2) if plies_arr else 0.0,
            "median_plies_after_start": round(float(np.median(plies_arr)), 2) if plies_arr else 0.0,
            "reasons": dict(tot["reasons"]),
        },
        "by_iter": by_iter,
        "by_source_distance": format_breakdown(by_src_dist, is_bucket=False),
        "by_source_bucket": format_breakdown(by_src_bucket, is_bucket=True),
        "_raw_by_source_distance": by_src_dist,
    }


# --- Strength evaluation vs random legal player ------------------------------

def eval_checkpoint_vs_random(
    ckpt_path: Path,
    out_json: Path,
    games: int,
    sims: int,
    batch: int,
    ply_cap: int,
    eval_seed: int,
    mate_nodes: int,
    probe_depth: int,
    probe_nodes: int,
    az_bin: str,
    gen_bin: str,
    python_bin: str,
    promotion: str = "",
    workers: int = 2,
    cpu: bool = False,
) -> dict:
    """Evaluate `ckpt_path` from the initial position vs the uniformly random
    legal player with paired colors (game 2k = AZ Sente, 2k+1 = AZ Gote,
    sharing random-player seed eval_seed + k). Capped games score as draws and
    are reported separately."""
    if games <= 0 or games % 2 != 0:
        raise ValueError(f"--eval-games must be positive and even for paired colors, got {games}")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    port = free_port()
    srv_log = out_json.with_suffix(".server.log")
    srv_cmd = [
        python_bin, str(ROOT / "az/eval_server.py"),
        "--port", str(port), "--checkpoint", str(ckpt_path),
        "--max-batch", "64", "--batch-wait-ms", "1.0", "--tcp-nodelay",
    ]
    if cpu:
        srv_cmd.append("--cpu")
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    if cpu:
        env["CUDA_VISIBLE_DEVICES"] = ""

    t0 = time.time()
    logf = open(srv_log, "w")
    srv = subprocess.Popen(srv_cmd, stdout=logf, stderr=subprocess.STDOUT, env=env)
    try:
        deadline = time.monotonic() + 120
        while True:
            txt = srv_log.read_text() if srv_log.exists() else ""
            if "serving" in txt:
                break
            if srv.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError(f"eval_server failed to start: {txt[-1000:]}")
            time.sleep(0.1)

        rules = EM.rule_args(promotion)
        go_cmd = (
            f"go az --sims {sims} --batch {batch} "
            f"--mate-nodes {mate_nodes} --probe-depth {probe_depth} --probe-nodes {probe_nodes}"
        )

        def run_pair(pair_idx: int) -> List[dict]:
            az_p = EM.Player([az_bin, *rules, *EM.az_args(ply_cap)], go_cmd, port=port)
            opp_p = EM.random_player(gen_bin, seed=eval_seed + pair_idx, rules=rules)
            ref_p = EM.random_player(gen_bin, rules=rules)
            pair_recs = []
            try:
                for color in (0, 1):
                    # Paired random-player seed for Sente/Gote pair
                    opp_p.cmd(f"seed {eval_seed + pair_idx}", "ok")
                    moves: List[str] = []
                    pts, reason = EM.play_game(
                        az_p, opp_p, ref_p, color,
                        seed_base=eval_seed + pair_idx * 2 + color,
                        opening_plies=0, div=None, moves=moves, ply_cap=ply_cap,
                    )
                    if pts == 1.0:
                        winner = 1 if color == 0 else -1
                    elif pts == 0.0:
                        winner = -1 if color == 0 else 1
                    else:
                        winner = 0
                    pair_recs.append({
                        "game": pair_idx * 2 + color,
                        "pair": pair_idx,
                        "az_color": color,
                        "score": pts,
                        "result": winner,
                        "reason": reason,
                        "capped": reason == "moveLimit",
                        "plies": len(moves),
                        "moves": moves,
                    })
                return pair_recs
            finally:
                for p in (az_p, opp_p, ref_p):
                    p.close()

        n_pairs = games // 2
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, n_pairs)) as pool:
            nested = list(pool.map(run_pair, range(n_pairs)))
        records = [r for sub in nested for r in sub]
        records.sort(key=lambda r: r["game"])
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=15)
        except subprocess.TimeoutExpired:
            srv.kill()
        logf.close()

    elapsed = time.time() - t0
    wins = sum(1 for r in records if r["score"] == 1.0)
    losses = sum(1 for r in records if r["score"] == 0.0)
    draws = sum(1 for r in records if r["score"] == 0.5)
    capped_draws = sum(1 for r in records if r["capped"])
    rules_draws = draws - capped_draws
    score = (wins + 0.5 * draws) / games
    payload = {
        "checkpoint": str(ckpt_path),
        "weights_sha256": M.weights_hash(ckpt_path),
        "config": {
            "games": games, "sims": sims, "batch": batch, "ply_cap": ply_cap,
            "eval_seed": eval_seed, "mate_nodes": mate_nodes,
            "probe_depth": probe_depth, "probe_nodes": probe_nodes,
            "promotion": promotion,
        },
        "summary": {
            "games": games,
            "wins": wins,
            "draws": draws,
            "rules_draws": rules_draws,
            "capped_draws": capped_draws,
            "losses": losses,
            "win_rate": round(wins / games, 6),
            "score": round(score, 6),
            "cap_rate": round(capped_draws / games, 6),
            "mean_plies": round(float(np.mean([r["plies"] for r in records])), 2),
            "reasons": dict(Counter(r["reason"] for r in records)),
            "elapsed_seconds": round(elapsed, 3),
        },
        "games": records,
    }
    out_json.write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def select_heldout_starts(
    archive_dir: Path,
    pairs_per_phase: int = 2,
    endgame_d: int = 12,
    middlegame_d: int = 96,
) -> List[dict]:
    """Deterministically select fixed middlegame and endgame start positions
    from the held-out (`val`) split of the start archive."""
    val_games = [
        g for g in SA.load_archive_games(archive_dir, split="val")
        if g.get("source") == "safe" and g.get("reason") == "royals" and len(g.get("moves", [])) >= 6
    ]
    if not val_games:
        val_games = [
            g for g in SA.load_archive_games(archive_dir, split="val")
            if g.get("reason") == "royals" and len(g.get("moves", [])) >= 6
        ]
    if not val_games or pairs_per_phase <= 0:
        return []

    starts: List[dict] = []
    # Endgame starts: near the end of held-out games (d ~ endgame_d)
    for idx in range(min(pairs_per_phase, len(val_games))):
        g = val_games[idx]
        n = len(g["moves"])
        d = min(endgame_d, max(2, n - 2))
        ply = n - d
        starts.append({
            "start_id": f"eg_{g['game_id']}_d{d}",
            "phase": "endgame",
            "game_id": g["game_id"],
            "distance": d,
            "ply": ply,
            "initial_sfen": g.get("initial_sfen", EM.INITIAL),
            "prefix_moves": list(g["moves"][:ply]),
        })
    # Middlegame starts: earlier in held-out games (d ~ middlegame_d or n//2)
    for idx in range(min(pairs_per_phase, len(val_games))):
        g = val_games[(idx + len(val_games) // 2) % len(val_games)]
        n = len(g["moves"])
        d = min(middlegame_d, max(4, n // 2))
        if d >= n - 1:
            d = max(2, n - 2)
        ply = n - d
        starts.append({
            "start_id": f"mg_{g['game_id']}_d{d}",
            "phase": "middlegame",
            "game_id": g["game_id"],
            "distance": d,
            "ply": ply,
            "initial_sfen": g.get("initial_sfen", EM.INITIAL),
            "prefix_moves": list(g["moves"][:ply]),
        })
    return starts


def resolve_frozen_opponent(exp_man: dict, explicit_path: str = "") -> Optional[dict]:
    """Resolve the single frozen opponent checkpoint + its weight hash.
    Default: seed-0 pretrained base model if available, else lowest-seed
    pretrained model, else lowest-seed random base model."""
    if explicit_path:
        p = Path(explicit_path).resolve()
        if not p.exists():
            raise FileNotFoundError(f"--frozen-opponent not found: {p}")
        return {
            "label": p.stem,
            "path": str(p),
            "weights_sha256": M.weights_hash(p),
            "origin": "explicit",
        }
    pre = exp_man.get("pretrained_models") or {}
    if "0" in pre and Path(pre["0"]["path"]).exists():
        p = Path(pre["0"]["path"])
        return {
            "label": "seed_0_pretrained",
            "path": str(p),
            "weights_sha256": M.weights_hash(p),
            "origin": "pretrained_seed_0",
        }
    for s in sorted(pre.keys(), key=lambda x: int(x)):
        p = Path(pre[s]["path"])
        if p.exists():
            return {
                "label": f"seed_{s}_pretrained",
                "path": str(p),
                "weights_sha256": M.weights_hash(p),
                "origin": f"pretrained_seed_{s}",
            }
    base = exp_man.get("base_models") or {}
    for s in sorted(base.keys(), key=lambda x: int(x)):
        p = Path(base[s]["path"])
        if p.exists():
            return {
                "label": f"seed_{s}_base",
                "path": str(p),
                "weights_sha256": M.weights_hash(p),
                "origin": f"base_seed_{s}",
            }
    return None


def eval_checkpoint_from_heldout_starts(
    ckpt_path: Path,
    opponent: dict,
    starts: Sequence[dict],
    out_json: Path,
    sims: int,
    batch: int,
    ply_cap: int,
    game_plies: int,
    eval_seed: int,
    mate_nodes: int,
    probe_depth: int,
    probe_nodes: int,
    az_bin: str,
    gen_bin: str,
    python_bin: str,
    promotion: str = "",
    workers: int = 2,
    cpu: bool = False,
) -> dict:
    """Evaluate `ckpt_path` from fixed held-out middlegame/endgame starts
    against ONE frozen opponent (`opponent['path']`) with paired colors and
    equal search settings."""
    if not starts:
        raise ValueError("starts must be non-empty")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    port1, port2 = free_port(), free_port()
    srv1_log = out_json.with_suffix(".srv1.log")
    srv2_log = out_json.with_suffix(".srv2.log")

    def launch_srv(ckpt_p: str, port: int, log_p: Path):
        cmd = [
            python_bin, str(ROOT / "az/eval_server.py"),
            "--port", str(port), "--checkpoint", str(ckpt_p),
            "--max-batch", "64", "--batch-wait-ms", "1.0", "--tcp-nodelay",
        ]
        if cpu:
            cmd.append("--cpu")
        env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        if cpu:
            env["CUDA_VISIBLE_DEVICES"] = ""
        lf = open(log_p, "w")
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
        return proc, lf

    t0 = time.time()
    srv1, lf1 = launch_srv(str(ckpt_path), port1, srv1_log)
    srv2, lf2 = launch_srv(opponent["path"], port2, srv2_log)
    try:
        deadline = time.monotonic() + 120
        for proc, lp in ((srv1, srv1_log), (srv2, srv2_log)):
            while True:
                txt = lp.read_text() if lp.exists() else ""
                if "serving" in txt:
                    break
                if proc.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f"eval_server failed to start ({lp}): {txt[-1000:]}")
                time.sleep(0.1)

        rules = EM.rule_args(promotion)
        max_start_ply = max(int(s["ply"]) for s in starts)
        eff_ply_cap = max(int(ply_cap), max_start_ply + int(game_plies) + 4)
        go_cmd = (
            f"go az --sims {sims} --batch {batch} "
            f"--mate-nodes {mate_nodes} --probe-depth {probe_depth} --probe-nodes {probe_nodes}"
        )

        def run_start_pair(idx: int) -> List[dict]:
            st = starts[idx]
            az1 = EM.Player([az_bin, *rules, *EM.az_args(eff_ply_cap)], go_cmd, port=port1)
            az2 = EM.Player([az_bin, *rules, *EM.az_args(eff_ply_cap)], go_cmd, port=port2)
            ref = EM.random_player(gen_bin, rules=rules)
            recs = []
            try:
                for color in (0, 1):
                    moves: List[str] = []
                    pts, reason = EM.play_game(
                        az1, az2, ref, color,
                        seed_base=eval_seed + idx * 2 + color,
                        opening_plies=0, div=None, moves=moves,
                        ply_cap=eff_ply_cap,
                        initial_sfen=st["initial_sfen"],
                        prefix_moves=st["prefix_moves"],
                        max_plies_from_start=game_plies,
                    )
                    recs.append({
                        "game": idx * 2 + color,
                        "start_id": st["start_id"],
                        "phase": st["phase"],
                        "start_distance": st["distance"],
                        "az_color": color,
                        "score": pts,
                        "reason": reason,
                        "capped": reason == "moveLimit",
                        "plies": len(moves),
                    })
                return recs
            finally:
                for p in (az1, az2, ref):
                    p.close()

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, len(starts))) as pool:
            nested = list(pool.map(run_start_pair, range(len(starts))))
        records = [r for sub in nested for r in sub]
        records.sort(key=lambda r: r["game"])
    finally:
        for proc, lf in ((srv1, lf1), (srv2, lf2)):
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
            lf.close()

    elapsed = time.time() - t0
    n_g = len(records)
    wins = sum(1 for r in records if r["score"] == 1.0)
    losses = sum(1 for r in records if r["score"] == 0.0)
    draws = sum(1 for r in records if r["score"] == 0.5)
    capped_draws = sum(1 for r in records if r["capped"])

    def phase_summary(ph: str) -> dict:
        sub = [r for r in records if r["phase"] == ph]
        if not sub:
            return {"games": 0, "score": None, "win_rate": None}
        w = sum(1 for r in sub if r["score"] == 1.0)
        d = sum(1 for r in sub if r["score"] == 0.5)
        return {
            "games": len(sub),
            "wins": w,
            "draws": d,
            "losses": len(sub) - w - d,
            "win_rate": round(w / len(sub), 6),
            "score": round((w + 0.5 * d) / len(sub), 6),
        }

    payload = {
        "checkpoint": str(ckpt_path),
        "weights_sha256": M.weights_hash(ckpt_path),
        "frozen_opponent": opponent,
        "config": {
            "starts": len(starts), "games": n_g, "sims": sims, "batch": batch,
            "game_plies": game_plies, "mate_nodes": mate_nodes,
            "probe_depth": probe_depth, "probe_nodes": probe_nodes,
            "promotion": promotion,
        },
        "summary": {
            "games": n_g,
            "wins": wins,
            "draws": draws,
            "rules_draws": draws - capped_draws,
            "capped_draws": capped_draws,
            "losses": losses,
            "win_rate": round(wins / max(n_g, 1), 6),
            "score": round((wins + 0.5 * draws) / max(n_g, 1), 6),
            "cap_rate": round(capped_draws / max(n_g, 1), 6),
            "mean_plies": round(float(np.mean([r["plies"] for r in records])), 2),
            "middlegame": phase_summary("middlegame"),
            "endgame": phase_summary("endgame"),
            "elapsed_seconds": round(elapsed, 3),
        },
        "games": records,
    }
    out_json.write_text(json.dumps(payload, indent=2) + "\n")
    return payload


# --- Checkpoint discovery & summary aggregation ------------------------------

def discover_checkpoints(run_dir: Path) -> List[dict]:
    """Return ordered list of saved checkpoints for a run, including iteration 0 (anchor.pt)."""
    ckpt_dir = run_dir / "ckpt"
    out = []
    anchor = ckpt_dir / "anchor.pt"
    if anchor.exists():
        st = torch.load(anchor, map_location="cpu", weights_only=True)
        out.append({
            "label": "iter_0000_init",
            "completed_iters": 0,
            "updates": int(st.get("step", 0)),
            "path": anchor,
            "weights_sha256": M.weights_hash(st),
        })
    for p in sorted(ckpt_dir.glob("iter_*.pt")):
        idx = int(p.stem.split("_")[1])
        st = torch.load(p, map_location="cpu", weights_only=True)
        out.append({
            "label": p.stem,
            "completed_iters": idx + 1,
            "updates": int(st.get("step", 0)),
            "path": p,
            "weights_sha256": M.weights_hash(st),
        })
    return out


def mean_std_sem(values: Sequence[float]) -> dict:
    clean = [float(v) for v in values if v is not None and not math.isnan(float(v))]
    n = len(clean)
    if n == 0:
        return {"n": 0, "mean": None, "std": None, "sem": None}
    arr = np.asarray(clean, dtype=np.float64)
    mean = float(arr.mean())
    if n < 2:
        return {"n": n, "mean": round(mean, 6), "std": None, "sem": None}
    std = float(arr.std(ddof=1))
    sem = std / math.sqrt(n)
    return {"n": n, "mean": round(mean, 6), "std": round(std, 6), "sem": round(sem, 6)}


def write_csv(path: Path, rows: List[dict], fieldnames: Optional[List[str]] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        if fieldnames:
            with open(path, "w", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=fieldnames).writeheader()
        return
    cols = fieldnames or list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def measure_and_summarize(a: argparse.Namespace) -> dict:
    exp_dir = Path(a.exp_dir).resolve()
    exp_man_path = exp_dir / "experiment_manifest.json"
    if not exp_man_path.exists():
        raise FileNotFoundError(f"experiment_manifest.json not found in {exp_dir}")
    exp_man = json.loads(exp_man_path.read_text())

    device = "cpu" if a.cpu or not torch.cuda.is_available() else "cuda"
    runs_root = exp_dir / "runs"
    discovered_runs: List[Tuple[str, int, Path, dict]] = []
    for rdir in sorted(runs_root.glob("*/seed_*")):
        mp = rdir / "run_manifest.json"
        if not mp.exists():
            continue
        rm = json.loads(mp.read_text())
        if rm.get("status") != "completed":
            continue
        rname = rm["resolved"]["run_name"]
        seed = int(rm["resolved"]["seed"])
        if a.runs and rname not in a.runs:
            continue
        discovered_runs.append((rname, seed, rdir, rm))

    if not discovered_runs:
        raise RuntimeError(f"no completed runs found under {runs_root}")

    # Guard (Section 3): refuse to compare runs trained on different start
    # archives unless explicitly overridden via --allow-mixed-archive-ids.
    archive_ids_by_run: Dict[str, List[str]] = defaultdict(list)
    for rname, seed, _, rm in discovered_runs:
        aid = str(rm.get("resolved", {}).get("archive_id", "") or "")
        if aid:
            archive_ids_by_run[aid].append(f"{rname}(seed={seed})")
    if len(archive_ids_by_run) > 1 and not getattr(a, "allow_mixed_archive_ids", False):
        detail = "; ".join(f"{aid[:16]}: {', '.join(rlist)}" for aid, rlist in sorted(archive_ids_by_run.items()))
        raise RuntimeError(
            f"Refusing to compare runs built on different start archives ({detail}). "
            f"Rerun A and C on the extended archive or pass --allow-mixed-archive-ids to override."
        )

    # Determine shared ply_cap, promotion, archive, and puzzle dataset from manifests.
    first_res = discovered_runs[0][3]["resolved"]
    ply_cap = int(first_res["ply_cap"])
    promotion = str(first_res.get("promotion", ""))
    raw_arch = exp_man.get("archive_dir") or first_res.get("archive_dir", "")
    archive_dir = Path(raw_arch) if raw_arch else None
    if archive_dir is not None and not archive_dir.exists() and (exp_dir / "archive").exists():
        archive_dir = exp_dir / "archive"
    puzzle_dataset_dir_str = getattr(a, "puzzle_dataset", "") or exp_man.get("puzzle_dataset_dir", "")
    puzzle_dataset_dir = Path(puzzle_dataset_dir_str) if puzzle_dataset_dir_str else None
    if puzzle_dataset_dir is not None and not (puzzle_dataset_dir / "manifest.json").exists():
        puzzle_dataset_dir = None
    puzzle_eval_split = getattr(a, "puzzle_eval_split", "val")

    # Output roots: default to `<exp-dir>` (`<exp-dir>/summary`, `<exp-dir>/probes`).
    # When `--out-dir DIR` is set, write all summary files, probe caches, and
    # eval outputs under `DIR` and write NOTHING inside `--exp-dir`.
    out_dir_arg = getattr(a, "out_dir", "") or ""
    out_root = Path(out_dir_arg).resolve() if out_dir_arg else exp_dir
    summary_dir = out_root / "summary"
    probe_dir = out_root / "probes"
    eval_root = out_root / "eval"
    eval_heldout_root = out_root / "eval_heldout"

    # Resolve frozen opponent + fixed held-out middlegame/endgame starts.
    frozen_opponent = None
    heldout_starts: List[dict] = []
    skip_heldout = getattr(a, "skip_heldout_strength", False) or a.skip_strength
    if not skip_heldout and archive_dir and archive_dir.exists():
        frozen_opponent = resolve_frozen_opponent(exp_man, getattr(a, "frozen_opponent", ""))
        heldout_starts = select_heldout_starts(
            archive_dir,
            pairs_per_phase=int(getattr(a, "heldout_start_pairs", 2)),
            endgame_d=int(getattr(a, "heldout_endgame_d", 12)),
            middlegame_d=int(getattr(a, "heldout_middlegame_d", 96)),
        )
        if frozen_opponent and heldout_starts:
            print(f"[measure] held-out starts: {len(heldout_starts)} fixed positions "
                  f"(endgame+middlegame) vs frozen opponent {frozen_opponent['label']} "
                  f"(sha256={frozen_opponent['weights_sha256'][:12]})", flush=True)

    # 1. Build / load fixed primary distance probe from held-out `safe` mate games.
    #    The legacy uniform random-game probe is only built if --include-uniform-probe.
    safe_probe = None
    safe_probe_meta = {"probe_type": "safe_probe", "source_games": 0, "positions": 0}
    uniform_probe = None
    uniform_probe_meta = None
    if archive_dir and archive_dir.exists():
        safe_probe, safe_probe_meta = build_or_load_safe_probe(
            exp_dir, archive_dir, ply_cap=ply_cap, gen_bin=a.gen,
            max_games=a.probe_max_games, probe_dir=probe_dir,
        )
        print(f"[measure] safe probe (primary): {safe_probe_meta['positions']} positions "
              f"from {safe_probe_meta['source_games']} held-out safe mate games", flush=True)
        if a.include_uniform_probe:
            uniform_probe, uniform_probe_meta = build_or_load_random_probe(
                exp_dir, archive_dir, ply_cap=ply_cap, gen_bin=a.gen,
                max_games=a.probe_max_games, probe_dir=probe_dir,
            )
            print(f"[measure] uniform probe (opt-in legacy): {uniform_probe_meta['positions']} positions "
                  f"from {uniform_probe_meta['source_games']} held-out uniform games", flush=True)

    # 2. Collect self-play stats, score probes & puzzle metrics at every checkpoint
    #    (incl. iter 0), and run strength evaluations (vs random + held-out starts).
    per_seed_runs: List[dict] = []
    selfplay_iter_rows: List[dict] = []
    selfplay_sd_rows: List[dict] = []
    pooled_sd_raw: Dict[Tuple[str, str, Optional[int]], dict] = {}
    safe_probe_rows: List[dict] = []
    safe_probe_pair_rows: List[dict] = []
    uniform_probe_rows: List[dict] = []
    uniform_probe_pair_rows: List[dict] = []
    puzzle_metric_rows: List[dict] = []
    strength_rows: List[dict] = []
    heldout_strength_rows: List[dict] = []

    # Cache probe, puzzle, & strength results by checkpoint weights_sha256 so
    # shared iteration-0 anchor.pt is evaluated once per seed without redundant compute.
    safe_probe_cache: Dict[str, Tuple[List[dict], List[dict]]] = {}
    uniform_probe_cache: Dict[str, Tuple[List[dict], List[dict]]] = {}
    puzzle_metric_cache: Dict[str, dict] = {}
    strength_cache: Dict[Tuple, dict] = {}
    heldout_strength_cache: Dict[Tuple, dict] = {}
    pooled_eval_games: List[dict] = []
    seen_eval_traces = set()
    pretrained_models_map = exp_man.get("pretrained_models") or {}

    for rname, seed, rdir, rm in discovered_runs:
        spec = rm["resolved"]
        sp = analyze_run_selfplay(rdir)
        ckpts = discover_checkpoints(rdir)
        final_updates = ckpts[-1]["updates"] if ckpts else 0
        selfplay_elapsed = float(rm.get("total_elapsed_seconds", 0.0))
        # Accounting: charge pretraining cost to EVERY pretrained run even when
        # the checkpoint is reused across B, D, D-visited, D-initial.
        is_tsume = (spec.get("init_factor") == "tsume" or bool(spec.get("pretrained_weight_hash")))
        pre_info = pretrained_models_map.get(str(seed), {}) if is_tsume else {}
        pretrain_updates = int(pre_info.get("steps", 0)) if is_tsume else 0
        pretrain_elapsed = float(pre_info.get("elapsed_seconds", 0.0)) if is_tsume else 0.0
        total_updates = final_updates + pretrain_updates
        total_elapsed = selfplay_elapsed + pretrain_elapsed
        t = sp["totals"]
        dec_per_hr = (t["decisive"] / (total_elapsed / 3600.0)) if total_elapsed > 0 else 0.0

        per_seed_runs.append({
            "run_name": rname,
            "seed": seed,
            "value_factor": spec["value_factor"],
            "start_factor": spec["start_factor"],
            "init_factor": spec.get("init_factor", "random"),
            "value_target": spec["value_target"],
            "start_mode": spec["start_mode"],
            "puzzle_fraction": float(spec.get("puzzle_fraction", 0.0)),
            "mate_nodes": spec["mate_nodes"],
            "games": t["games"],
            "plies": t["total_plies"],
            "updates": final_updates,
            "pretrain_updates": pretrain_updates,
            "total_updates": total_updates,
            "selfplay_elapsed_seconds": round(selfplay_elapsed, 3),
            "pretrain_elapsed_seconds": round(pretrain_elapsed, 3),
            "elapsed_seconds": round(total_elapsed, 3),
            "decisive_games": t["decisive"],
            "sente_wins": t["sente_wins"],
            "gote_wins": t["gote_wins"],
            "rules_draws": t["rules_draws"],
            "truncated_games": t["truncated"],
            "trunc_plycap": t["trunc_plycap"],
            "trunc_game_plies": t["trunc_game_plies"],
            "decisive_rate": t["decisive_rate"],
            "truncation_rate": t["truncation_rate"],
            "rules_draw_rate": t["rules_draw_rate"],
            "mean_game_length": t["mean_plies_after_start"],
            "median_game_length": t["median_plies_after_start"],
            "decisive_games_per_hour": round(dec_per_hr, 2),
            "archive_id": spec.get("archive_id", ""),
            "puzzle_dataset_id": spec.get("puzzle_dataset_id", ""),
            "base_weight_hash": spec.get("base_weight_hash", ""),
            "pretrained_weight_hash": spec.get("pretrained_weight_hash", ""),
        })

        for row in sp["by_iter"]:
            selfplay_iter_rows.append({"run_name": rname, "seed": seed, **row})
        for row in sp["by_source_distance"]:
            selfplay_sd_rows.append({"run_name": rname, "seed": seed, **row})
        for k, b in sp["_raw_by_source_distance"].items():
            if k not in pooled_sd_raw:
                pooled_sd_raw[k] = {
                    "games": 0, "decisive": 0, "decided_ply1": 0, "decided_le3": 0,
                    "start_stm_wins": 0, "start_opp_wins": 0, "rules_draws": 0,
                    "truncated": 0, "plies": [],
                }
            dst = pooled_sd_raw[k]
            for fld in ("games", "decisive", "decided_ply1", "decided_le3",
                        "start_stm_wins", "start_opp_wins", "rules_draws", "truncated"):
                dst[fld] += b[fld]
            dst["plies"].extend(b["plies"])

        # Score primary `safe` probe at EVERY saved checkpoint (including iteration 0!).
        if safe_probe is not None and len(safe_probe["labels"]) > 0:
            for c in ckpts:
                wh = c["weights_sha256"]
                if wh not in safe_probe_cache:
                    safe_probe_cache[wh] = score_checkpoint_on_probe(
                        c["path"], safe_probe, device=device, return_pairs=True
                    )
                dist_rows, pair_rows = safe_probe_cache[wh]
                ckpt_meta = {
                    "run_name": rname,
                    "seed": seed,
                    "checkpoint": c["label"],
                    "completed_iters": c["completed_iters"],
                    "updates": c["updates"],
                    "weights_sha256": wh[:16],
                }
                for prow in dist_rows:
                    safe_probe_rows.append({**ckpt_meta, **prow})
                for pr in pair_rows:
                    safe_probe_pair_rows.append({**ckpt_meta, **pr})

        # Score legacy uniform probe ONLY if explicitly requested via --include-uniform-probe.
        if uniform_probe is not None and len(uniform_probe["labels"]) > 0:
            for c in ckpts:
                wh = c["weights_sha256"]
                if wh not in uniform_probe_cache:
                    uniform_probe_cache[wh] = score_checkpoint_on_probe(
                        c["path"], uniform_probe, device=device, return_pairs=True
                    )
                dist_rows, pair_rows = uniform_probe_cache[wh]
                ckpt_meta = {
                    "run_name": rname,
                    "seed": seed,
                    "checkpoint": c["label"],
                    "completed_iters": c["completed_iters"],
                    "updates": c["updates"],
                    "weights_sha256": wh[:16],
                }
                for prow in dist_rows:
                    uniform_probe_rows.append({**ckpt_meta, **prow})
                for pr in pair_rows:
                    uniform_probe_pair_rows.append({**ckpt_meta, **pr})

        # Score raw-network puzzle metrics (forgetting + near-miss overconfidence)
        # at EVERY saved checkpoint, including iteration 0, without search.
        if puzzle_dataset_dir is not None:
            for c in ckpts:
                wh = c["weights_sha256"]
                if wh not in puzzle_metric_cache:
                    puzzle_metric_cache[wh] = PE.evaluate_puzzle_dataset(
                        c["path"], puzzle_dataset_dir, split=puzzle_eval_split,
                        device=device, gen_bin=a.gen, ply_cap=ply_cap,
                    )
                pm = puzzle_metric_cache[wh]
                puzzle_metric_rows.append({
                    "run_name": rname,
                    "seed": seed,
                    "checkpoint": c["label"],
                    "completed_iters": c["completed_iters"],
                    "updates": c["updates"],
                    "weights_sha256": wh[:16],
                    "split": pm["split"],
                    "n_supervised": pm["n_supervised"],
                    "wdl_loss": pm["wdl_loss"],
                    "win_wdl_loss": pm["win_wdl_loss"],
                    "loss_wdl_loss": pm["loss_wdl_loss"],
                    "policy_loss": pm["policy_loss"],
                    "policy_top1": pm["policy_top1"],
                    "policy_mass": pm["policy_mass"],
                    "policy_masked_share": pm["policy_masked_share"],
                    "near_miss_n": pm["near_miss_n"],
                    "near_miss_mean_p_win": pm["near_miss_mean_p_win"],
                })

        # Strength evaluations vs random (paired colors, solver off & on).
        if not a.skip_strength and ckpts:
            if a.eval_ckpts == "last":
                eval_list = [ckpts[0], ckpts[-1]] if len(ckpts) > 1 else [ckpts[0]]
            else:
                eval_list = ckpts
            solver_modes = [("off", 0, 0, a.eval_probe_nodes)]
            if not a.skip_solver_on:
                solver_modes.append(("on", a.eval_mate_nodes, a.eval_probe_depth, a.eval_probe_nodes))

            for c in eval_list:
                for sm_name, mn, pd, pn in solver_modes:
                    out_json = (
                        eval_root / rname / f"seed_{seed}"
                        / f"{c['label']}_solver_{sm_name}.json"
                    )
                    cache_key = (
                        c["weights_sha256"], sm_name, a.eval_games,
                        a.eval_sims, a.eval_batch, ply_cap, a.eval_seed + seed * 1000,
                        mn, pd, pn,
                    )
                    if out_json.exists() and not a.force_eval:
                        payload = json.loads(out_json.read_text())
                    elif cache_key in strength_cache:
                        payload = strength_cache[cache_key]
                        out_json.parent.mkdir(parents=True, exist_ok=True)
                        out_json.write_text(json.dumps(payload, indent=2) + "\n")
                    else:
                        print(f"[eval] {rname} seed={seed} {c['label']} solver={sm_name} "
                              f"({a.eval_games} games, {a.eval_sims} sims)", flush=True)
                        payload = eval_checkpoint_vs_random(
                            c["path"], out_json,
                            games=a.eval_games, sims=a.eval_sims, batch=a.eval_batch,
                            ply_cap=ply_cap, eval_seed=a.eval_seed + seed * 1000,
                            mate_nodes=mn, probe_depth=pd, probe_nodes=pn,
                            az_bin=a.az, gen_bin=a.gen, python_bin=a.python,
                            promotion=promotion, workers=a.eval_workers, cpu=a.cpu,
                        )
                    strength_cache[cache_key] = payload
                    s = payload["summary"]
                    strength_rows.append({
                        "run_name": rname,
                        "seed": seed,
                        "checkpoint": c["label"],
                        "completed_iters": c["completed_iters"],
                        "updates": c["updates"],
                        "solver": sm_name,
                        "eval_games": s["games"],
                        "eval_sims": a.eval_sims,
                        "wins": s["wins"],
                        "draws": s["draws"],
                        "rules_draws": s["rules_draws"],
                        "capped_draws": s["capped_draws"],
                        "losses": s["losses"],
                        "win_rate": s["win_rate"],
                        "score": s["score"],
                        "cap_rate": s["cap_rate"],
                        "mean_plies": s["mean_plies"],
                    })
                    # Pool decisive evaluation games for the second probe (strictly excluded from training).
                    for g in payload.get("games", []):
                        if not g.get("capped") and g.get("result") in (1, -1) and g.get("moves"):
                            tkey = tuple(g["moves"])
                            if tkey not in seen_eval_traces:
                                seen_eval_traces.add(tkey)
                                pooled_eval_games.append({
                                    "game_id": f"eval_{len(pooled_eval_games)}",
                                    "initial_sfen": EM.INITIAL,
                                    "moves": g["moves"],
                                    "result": int(g["result"]),
                                })

        # Strength from fixed held-out middlegame/endgame starts vs ONE frozen opponent.
        if not skip_heldout and frozen_opponent and heldout_starts and ckpts:
            if a.eval_ckpts == "last":
                hs_list = [ckpts[0], ckpts[-1]] if len(ckpts) > 1 else [ckpts[0]]
            else:
                hs_list = ckpts
            solver_modes = [("off", 0, 0, a.eval_probe_nodes)]
            if not a.skip_solver_on:
                solver_modes.append(("on", a.eval_mate_nodes, a.eval_probe_depth, a.eval_probe_nodes))
            hs_game_plies = int(getattr(a, "heldout_game_plies", 0) or first_res.get("game_plies", 64))
            for c in hs_list:
                for sm_name, mn, pd, pn in solver_modes:
                    out_json = (
                        eval_heldout_root / rname / f"seed_{seed}"
                        / f"{c['label']}_solver_{sm_name}.json"
                    )
                    cache_key = (
                        c["weights_sha256"], frozen_opponent["weights_sha256"],
                        sm_name, len(heldout_starts), a.eval_sims, a.eval_batch,
                        hs_game_plies, a.eval_seed + seed * 1000, mn, pd, pn,
                    )
                    if out_json.exists() and not a.force_eval:
                        payload = json.loads(out_json.read_text())
                    elif cache_key in heldout_strength_cache:
                        payload = heldout_strength_cache[cache_key]
                        out_json.parent.mkdir(parents=True, exist_ok=True)
                        out_json.write_text(json.dumps(payload, indent=2) + "\n")
                    else:
                        print(f"[eval-heldout] {rname} seed={seed} {c['label']} solver={sm_name} "
                              f"({2 * len(heldout_starts)} games vs {frozen_opponent['label']}, {a.eval_sims} sims)",
                              flush=True)
                        payload = eval_checkpoint_from_heldout_starts(
                            c["path"], frozen_opponent, heldout_starts, out_json,
                            sims=a.eval_sims, batch=a.eval_batch, ply_cap=ply_cap,
                            game_plies=hs_game_plies, eval_seed=a.eval_seed + seed * 1000,
                            mate_nodes=mn, probe_depth=pd, probe_nodes=pn,
                            az_bin=a.az, gen_bin=a.gen, python_bin=a.python,
                            promotion=promotion, workers=a.eval_workers, cpu=a.cpu,
                        )
                    heldout_strength_cache[cache_key] = payload
                    s = payload["summary"]
                    heldout_strength_rows.append({
                        "run_name": rname,
                        "seed": seed,
                        "checkpoint": c["label"],
                        "completed_iters": c["completed_iters"],
                        "updates": c["updates"],
                        "solver": sm_name,
                        "frozen_opponent": frozen_opponent["label"],
                        "frozen_opponent_sha256": frozen_opponent["weights_sha256"][:16],
                        "eval_games": s["games"],
                        "eval_sims": a.eval_sims,
                        "wins": s["wins"],
                        "draws": s["draws"],
                        "rules_draws": s["rules_draws"],
                        "capped_draws": s["capped_draws"],
                        "losses": s["losses"],
                        "win_rate": s["win_rate"],
                        "score": s["score"],
                        "middlegame_score": s["middlegame"]["score"],
                        "endgame_score": s["endgame"]["score"],
                        "cap_rate": s["cap_rate"],
                        "mean_plies": s["mean_plies"],
                    })

    # 3. Second probe from pooled decisive evaluation games, reported separately.
    eval_probe_rows: List[dict] = []
    eval_probe_pair_rows: List[dict] = []
    eval_probe_meta = {"probe_type": "pooled_decisive_eval", "source_games": len(pooled_eval_games), "positions": 0}
    if pooled_eval_games:
        eval_probe = _encode_probe_from_games(
            pooled_eval_games, ply_cap=ply_cap, distances=PROBE_DISTANCES,
            gen_bin=a.gen, promotion=promotion,
        )
        save_probe(probe_dir, "eval_probe", eval_probe, {
            "probe_type": "pooled_decisive_eval",
            "ply_cap": ply_cap,
            "distances": [int(d) for d in PROBE_DISTANCES],
            "source_games": len(pooled_eval_games),
        })
        eval_probe_meta = json.loads((probe_dir / "eval_probe_meta.json").read_text())
        print(f"[measure] eval probe: {eval_probe_meta['positions']} positions "
              f"from {len(pooled_eval_games)} pooled decisive eval games", flush=True)
        eval_probe_cache: Dict[str, Tuple[List[dict], List[dict]]] = {}
        for rname, seed, rdir, _ in discovered_runs:
            for c in discover_checkpoints(rdir):
                wh = c["weights_sha256"]
                if wh not in eval_probe_cache:
                    eval_probe_cache[wh] = score_checkpoint_on_probe(
                        c["path"], eval_probe, device=device, return_pairs=True
                    )
                dist_rows, pair_rows = eval_probe_cache[wh]
                ckpt_meta = {
                    "run_name": rname,
                    "seed": seed,
                    "checkpoint": c["label"],
                    "completed_iters": c["completed_iters"],
                    "updates": c["updates"],
                    "weights_sha256": wh[:16],
                }
                for prow in dist_rows:
                    eval_probe_rows.append({**ckpt_meta, **prow})
                for pr in pair_rows:
                    eval_probe_pair_rows.append({**ckpt_meta, **pr})

    # 4. Per-run scalar metric table at final checkpoint for aggregation & paired diffs.
    final_metrics: Dict[Tuple[str, int], dict] = {}
    for r in per_seed_runs:
        key = (r["run_name"], r["seed"])
        final_metrics[key] = {
            "decisive_rate": r["decisive_rate"],
            "truncation_rate": r["truncation_rate"],
            "decisive_games_per_hour": r["decisive_games_per_hour"],
            "mean_game_length": r["mean_game_length"],
            "games": r["games"],
            "plies": r["plies"],
            "updates": r["updates"],
            "elapsed_seconds": r["elapsed_seconds"],
        }
    # Attach final checkpoint primary safe-probe AUC/CE (all, all_pairs, short d<=8)
    sp_by_key = defaultdict(list)
    for row in safe_probe_rows:
        sp_by_key[(row["run_name"], row["seed"])].append(row)
    for key, rows in sp_by_key.items():
        max_it = max(x["completed_iters"] for x in rows)
        last_rows = [x for x in rows if x["completed_iters"] == max_it]
        all_row = next((x for x in last_rows if x["distance"] == "all"), None)
        short_aucs = [x["auc"] for x in last_rows if isinstance(x["distance"], int) and x["distance"] <= 8 and x["auc"] is not None]
        if all_row:
            final_metrics[key]["safe_probe_auc_all"] = all_row["auc"]
            final_metrics[key]["safe_probe_ce_all"] = all_row["ce"]
        final_metrics[key]["safe_probe_auc_short_le8"] = (
            round(float(np.mean(short_aucs)), 6) if short_aucs else None
        )

    spp_by_key = defaultdict(list)
    for row in safe_probe_pair_rows:
        spp_by_key[(row["run_name"], row["seed"])].append(row)
    for key, rows in spp_by_key.items():
        max_it = max(x["completed_iters"] for x in rows)
        last_rows = [x for x in rows if x["completed_iters"] == max_it]
        all_pairs_row = next((x for x in last_rows if x["pair"] == "all_pairs"), None)
        if all_pairs_row:
            final_metrics[key]["safe_probe_auc_all_pairs"] = all_pairs_row["auc"]
            final_metrics[key]["safe_probe_paired_acc_all_pairs"] = all_pairs_row["paired_acc"]

    st_by_key = defaultdict(list)
    for row in strength_rows:
        st_by_key[(row["run_name"], row["seed"], row["solver"])].append(row)
    for (rname, seed, solver), rows in st_by_key.items():
        max_it = max(x["completed_iters"] for x in rows)
        last = next(x for x in rows if x["completed_iters"] == max_it)
        final_metrics[(rname, seed)][f"strength_score_solver_{solver}"] = last["score"]
        final_metrics[(rname, seed)][f"strength_win_rate_solver_{solver}"] = last["win_rate"]
        final_metrics[(rname, seed)][f"strength_cap_rate_solver_{solver}"] = last["cap_rate"]

    pm_by_key = defaultdict(list)
    for row in puzzle_metric_rows:
        pm_by_key[(row["run_name"], row["seed"])].append(row)
    for key, rows in pm_by_key.items():
        max_it = max(x["completed_iters"] for x in rows)
        last = next(x for x in rows if x["completed_iters"] == max_it)
        final_metrics[key]["puzzle_wdl_loss"] = last["wdl_loss"]
        final_metrics[key]["puzzle_policy_top1"] = last["policy_top1"]
        final_metrics[key]["puzzle_policy_mass"] = last["policy_mass"]
        final_metrics[key]["near_miss_mean_p_win"] = last["near_miss_mean_p_win"]

    hs_by_key = defaultdict(list)
    for row in heldout_strength_rows:
        hs_by_key[(row["run_name"], row["seed"], row["solver"])].append(row)
    for (rname, seed, solver), rows in hs_by_key.items():
        max_it = max(x["completed_iters"] for x in rows)
        last = next(x for x in rows if x["completed_iters"] == max_it)
        final_metrics[(rname, seed)][f"heldout_strength_score_solver_{solver}"] = last["score"]
        final_metrics[(rname, seed)][f"heldout_strength_win_rate_solver_{solver}"] = last["win_rate"]

    # Aggregate across seeds per run
    runs_present = sorted(set(r["run_name"] for r in per_seed_runs))
    metric_keys = [
        "decisive_rate", "truncation_rate", "decisive_games_per_hour", "mean_game_length",
        "safe_probe_auc_all", "safe_probe_auc_all_pairs", "safe_probe_paired_acc_all_pairs",
        "safe_probe_auc_short_le8", "safe_probe_ce_all",
        "puzzle_wdl_loss", "puzzle_policy_top1", "puzzle_policy_mass", "near_miss_mean_p_win",
        "strength_score_solver_off", "strength_win_rate_solver_off", "strength_cap_rate_solver_off",
        "strength_score_solver_on", "strength_win_rate_solver_on",
        "heldout_strength_score_solver_off", "heldout_strength_win_rate_solver_off",
        "heldout_strength_score_solver_on", "heldout_strength_win_rate_solver_on",
    ]
    aggregate_by_run: Dict[str, dict] = {}
    for rname in runs_present:
        seed_vals = [v for (rn, _), v in final_metrics.items() if rn == rname]
        aggregate_by_run[rname] = {
            "n_seeds": len(seed_vals),
            "metrics": {mk: mean_std_sem([sv.get(mk) for sv in seed_vals]) for mk in metric_keys},
        }

    # Paired differences: anchor (B-A, D-C), TD(lambda) (C-A, D-B), 2x2 interaction
    # (D-C)-(B-A), backward starts (D-D-visited, D-D-initial), plus session-1 comparisons.
    comparison_pairs = [
        ("anchor_under_outcome", "B", "A"),
        ("anchor_under_td_lambda", "D", "C"),
        ("target_under_backward", "C", "A"),
        ("target_under_backward_tsume", "D", "B"),
        ("start_mode_under_tsume_td_lambda", "D", "D-visited"),
        ("start_mode_under_tsume_td_lambda", "D", "D-initial"),
        ("start_mode_under_tsume_td_lambda", "D-visited", "D-initial"),
        ("start_mode_under_outcome", "A", "A-initial"),
        ("start_mode_under_outcome", "A", "A-visited"),
        ("start_mode_under_outcome", "A-visited", "A-initial"),
        ("start_mode_under_td_lambda", "C", "C-initial"),
        ("start_mode_under_td_lambda", "C", "C-visited"),
        ("start_mode_under_td_lambda", "C-visited", "C-initial"),
        ("target_under_visited", "C-visited", "A-visited"),
        ("target_under_initial", "C-initial", "A-initial"),
        ("reference_solver", "R-solver", "A"),
        ("reference_legacy", "A", "R-legacy"),
        ("reference_legacy", "C", "R-legacy"),
    ]
    paired_diff_rows: List[dict] = []
    seeds_all = sorted(set(s for _, s in final_metrics.keys()))
    for group, lhs, rhs in comparison_pairs:
        shared_seeds = [s for s in seeds_all if (lhs, s) in final_metrics and (rhs, s) in final_metrics]
        if not shared_seeds:
            continue
        for mk in metric_keys:
            deltas = []
            for s in shared_seeds:
                lv = final_metrics[(lhs, s)].get(mk)
                rv = final_metrics[(rhs, s)].get(mk)
                if lv is not None and rv is not None:
                    deltas.append(float(lv) - float(rv))
            if not deltas:
                continue
            stats = mean_std_sem(deltas)
            paired_diff_rows.append({
                "group": group,
                "lhs": lhs,
                "rhs": rhs,
                "comparison": f"{lhs} - {rhs}",
                "metric": mk,
                "n_seeds": stats["n"],
                "mean_diff": stats["mean"],
                "std_diff": stats["std"],
                "sem_diff": stats["sem"],
            })

    # 2x2 interaction: (D - C) - (B - A) across paired seeds having all four arms.
    four_arm_seeds = [
        s for s in seeds_all
        if all((arm, s) in final_metrics for arm in ("A", "B", "C", "D"))
    ]
    if four_arm_seeds:
        for mk in metric_keys:
            inter_deltas = []
            for s in four_arm_seeds:
                vals = [final_metrics[(arm, s)].get(mk) for arm in ("A", "B", "C", "D")]
                if all(v is not None for v in vals):
                    va, vb, vc, vd = (float(x) for x in vals)
                    inter_deltas.append((vd - vc) - (vb - va))
            if not inter_deltas:
                continue
            stats = mean_std_sem(inter_deltas)
            paired_diff_rows.append({
                "group": "interaction_2x2",
                "lhs": "D-C",
                "rhs": "B-A",
                "comparison": "(D - C) - (B - A)",
                "metric": mk,
                "n_seeds": stats["n"],
                "mean_diff": stats["mean"],
                "std_diff": stats["std"],
                "sem_diff": stats["sem"],
            })

    probes_block = {
        "primary_probe": "safe_probe",
        "safe_probe": safe_probe_meta,
        "eval_probe": eval_probe_meta,
    }
    if a.include_uniform_probe and uniform_probe_meta is not None:
        probes_block["uniform_probe"] = uniform_probe_meta

    pooled_sd_rows: List[dict] = []
    for (smode, ssrc, dval), b in sorted(
        pooled_sd_raw.items(),
        key=lambda kv: (kv[0][0], kv[0][1], -1 if kv[0][2] is None else kv[0][2]),
    ):
        n_g = b["games"]
        n_dec = b["decisive"]
        plies = b["plies"]
        pooled_sd_rows.append({
            "start_mode": smode,
            "source": ssrc,
            "distance": dval,
            "games": n_g,
            "decisive": n_dec,
            "decisive_rate": round(n_dec / max(n_g, 1), 6),
            "decided_ply1": b["decided_ply1"],
            "decided_ply1_rate": round(b["decided_ply1"] / max(n_g, 1), 6),
            "decided_le3": b["decided_le3"],
            "decided_le3_rate": round(b["decided_le3"] / max(n_g, 1), 6),
            "start_stm_wins": b["start_stm_wins"],
            "start_opp_wins": b["start_opp_wins"],
            "start_stm_win_share": round(b["start_stm_wins"] / n_dec, 6) if n_dec else None,
            "rules_draws": b["rules_draws"],
            "truncated": b["truncated"],
            "truncation_rate": round(b["truncated"] / max(n_g, 1), 6),
            "mean_plies_after_start": round(float(np.mean(plies)), 2) if plies else 0.0,
            "median_plies_after_start": round(float(np.median(plies)), 2) if plies else 0.0,
        })

    summary = {
        "experiment": {
            "exp_dir": str(exp_dir),
            "git": exp_man.get("git", {}),
            "device": exp_man.get("device", {}),
            "smoke": bool(exp_man.get("smoke", False)),
            "note": "Smoke results are pipeline checks only, not scientific comparisons."
            if exp_man.get("smoke") else "",
            "archive_id": exp_man.get("archive_id", ""),
            "archive_generation_seconds": exp_man.get("archive_generation_seconds", 0.0),
            "puzzle_dataset_id": exp_man.get("puzzle_dataset_id", ""),
            "puzzle_generation_seconds": exp_man.get("puzzle_generation_seconds", 0.0),
            "base_models": exp_man.get("base_models", {}),
            "pretrained_models": exp_man.get("pretrained_models", {}),
            "frozen_opponent": frozen_opponent,
            "heldout_starts": [
                {"start_id": s["start_id"], "phase": s["phase"], "distance": s["distance"], "ply": s["ply"]}
                for s in heldout_starts
            ],
        },
        "probes": probes_block,
        "per_seed_runs": per_seed_runs,
        "aggregate_by_run": aggregate_by_run,
        "paired_differences": paired_diff_rows,
        "selfplay_by_iter": selfplay_iter_rows,
        "selfplay_by_source_distance": selfplay_sd_rows,
        "selfplay_pooled_by_source_distance": pooled_sd_rows,
        "safe_probe_results": safe_probe_rows,
        "safe_probe_pair_results": safe_probe_pair_rows,
        "eval_probe_results": eval_probe_rows,
        "eval_probe_pair_results": eval_probe_pair_rows,
        "puzzle_metrics": puzzle_metric_rows,
        "strength_results": strength_rows,
        "heldout_strength_results": heldout_strength_rows,
    }
    if a.include_uniform_probe:
        summary["uniform_probe_results"] = uniform_probe_rows
        summary["uniform_probe_pair_results"] = uniform_probe_pair_rows

    summary_dir.mkdir(parents=True, exist_ok=True)
    (summary_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    probe_cols = [
        "run_name", "seed", "checkpoint", "completed_iters", "updates",
        "weights_sha256", "distance", "n", "n_pos", "n_neg", "auc", "ce",
        "wdl_ce", "mean_draw_prob", "mean_p_win",
    ]
    probe_pair_cols = [
        "run_name", "seed", "checkpoint", "completed_iters", "updates",
        "weights_sha256", "pair", "n_pos", "n_neg", "auc", "ce",
        "ce_pos", "ce_neg", "mean_p_win_pos", "mean_p_win_neg",
        "n_games_paired", "paired_acc",
    ]
    puzzle_cols = [
        "run_name", "seed", "checkpoint", "completed_iters", "updates",
        "weights_sha256", "split", "n_supervised", "wdl_loss", "win_wdl_loss",
        "loss_wdl_loss", "policy_loss", "policy_top1", "policy_mass",
        "policy_masked_share", "near_miss_n", "near_miss_mean_p_win",
    ]
    strength_cols = [
        "run_name", "seed", "checkpoint", "completed_iters", "updates", "solver",
        "eval_games", "eval_sims", "wins", "draws", "rules_draws", "capped_draws",
        "losses", "win_rate", "score", "cap_rate", "mean_plies",
    ]
    heldout_strength_cols = [
        "run_name", "seed", "checkpoint", "completed_iters", "updates", "solver",
        "frozen_opponent", "frozen_opponent_sha256", "eval_games", "eval_sims",
        "wins", "draws", "rules_draws", "capped_draws", "losses", "win_rate",
        "score", "middlegame_score", "endgame_score", "cap_rate", "mean_plies",
    ]
    diff_cols = [
        "group", "lhs", "rhs", "comparison", "metric", "n_seeds",
        "mean_diff", "std_diff", "sem_diff",
    ]
    write_csv(summary_dir / "runs_per_seed.csv", per_seed_runs)
    write_csv(summary_dir / "selfplay_by_iter.csv", selfplay_iter_rows)
    write_csv(summary_dir / "selfplay_by_source_distance.csv", selfplay_sd_rows)
    write_csv(summary_dir / "selfplay_pooled_by_source_distance.csv", pooled_sd_rows)
    write_csv(summary_dir / "safe_probe.csv", safe_probe_rows, fieldnames=probe_cols)
    write_csv(summary_dir / "safe_probe_pairs.csv", safe_probe_pair_rows, fieldnames=probe_pair_cols)
    write_csv(summary_dir / "eval_probe.csv", eval_probe_rows, fieldnames=probe_cols)
    write_csv(summary_dir / "eval_probe_pairs.csv", eval_probe_pair_rows, fieldnames=probe_pair_cols)
    if puzzle_metric_rows or puzzle_dataset_dir is not None:
        write_csv(summary_dir / "puzzle_metrics.csv", puzzle_metric_rows, fieldnames=puzzle_cols)
    if a.include_uniform_probe:
        write_csv(summary_dir / "uniform_probe.csv", uniform_probe_rows, fieldnames=probe_cols)
        write_csv(summary_dir / "uniform_probe_pairs.csv", uniform_probe_pair_rows, fieldnames=probe_pair_cols)
    write_csv(summary_dir / "strength.csv", strength_rows, fieldnames=strength_cols)
    if heldout_strength_rows or (frozen_opponent and heldout_starts and not skip_heldout):
        write_csv(summary_dir / "heldout_strength.csv", heldout_strength_rows, fieldnames=heldout_strength_cols)
    write_csv(summary_dir / "paired_differences.csv", paired_diff_rows, fieldnames=diff_cols)
    print(f"[measure] wrote summary JSON and CSVs to {summary_dir} (probes in {probe_dir})", flush=True)
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exp-dir", required=True, help="experiment directory created by az/experiment.py")
    ap.add_argument("--out-dir", default="",
                    help="write summary files and probe cache under DIR instead of --exp-dir "
                         "(leaves --exp-dir completely untouched)")
    ap.add_argument("--runs", nargs="*", default=[], help="optional subset of run names")
    ap.add_argument("--eval-games", type=int, default=4,
                    help="even number of paired-color games vs random per checkpoint (default 4)")
    ap.add_argument("--eval-sims", type=int, default=16, help="MCTS simulations per move in eval")
    ap.add_argument("--eval-batch", type=int, default=4, help="MCTS batch size in eval")
    ap.add_argument("--eval-seed", type=int, default=10000)
    ap.add_argument("--eval-workers", type=int, default=2)
    ap.add_argument("--eval-ckpts", choices=["all", "last"], default="all",
                    help="evaluate every saved checkpoint (incl. iter 0) or iter 0 + last only")
    ap.add_argument("--eval-mate-nodes", type=int, default=500,
                    help="mate-nodes for solver-ON evaluation")
    ap.add_argument("--eval-probe-depth", type=int, default=3,
                    help="probe-depth for solver-ON evaluation")
    ap.add_argument("--eval-probe-nodes", type=int, default=500,
                    help="probe-nodes for solver-ON evaluation")
    ap.add_argument("--skip-strength", action="store_true", help="skip vs-random and held-out-start matches")
    ap.add_argument("--skip-heldout-strength", action="store_true", help="skip held-out-start matches vs frozen opponent")
    ap.add_argument("--skip-solver-on", action="store_true", help="only run primary solver-OFF matches")
    ap.add_argument("--force-eval", action="store_true", help="re-run cached strength evaluations")
    ap.add_argument("--puzzle-dataset", default="", help="override puzzle dataset dir for raw-net puzzle metrics")
    ap.add_argument("--puzzle-eval-split", choices=["val", "eval"], default="val")
    ap.add_argument("--frozen-opponent", default="",
                    help="checkpoint path of frozen opponent for held-out-start matches (default: seed-0 pretrained base)")
    ap.add_argument("--heldout-start-pairs", type=int, default=2,
                    help="number of fixed held-out starts per phase (middlegame & endgame; each played with paired colors)")
    ap.add_argument("--heldout-endgame-d", type=int, default=12)
    ap.add_argument("--heldout-middlegame-d", type=int, default=96)
    ap.add_argument("--heldout-game-plies", type=int, default=0,
                    help="max plies per held-out-start match (0 = use run's game_plies)")
    ap.add_argument("--probe-max-games", type=int, default=0,
                    help="cap held-out games in probe (0 = all val games)")
    ap.add_argument("--include-uniform-probe", action="store_true",
                    help="also build and report the legacy uniform random-game probe")
    ap.add_argument("--allow-mixed-archive-ids", action="store_true",
                    help="allow comparing runs trained with different start archive_ids")
    ap.add_argument("--cpu", action="store_true", help="force CPU for probes and eval server")
    ap.add_argument("--az", default=str(ROOT / "daishogi-az"))
    ap.add_argument("--gen", default=str(ROOT / "daishogi"))
    ap.add_argument("--python", default=sys.executable)
    a = ap.parse_args(argv)
    measure_and_summarize(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
