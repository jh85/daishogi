#!/usr/bin/env python3
"""Build a deterministic backward-start archive from engine random-play policies.

Supports selectable policies from `./daishogi play --policy uniform|attack|safe`:
  - `safe` (default): keeps games ending by royal capture and verifies each is
    a true mate (loser has no safe move at d = 2). Default ply limit equals the
    global ply cap (1500) so progress planes are unclamped. Records metadata-only
    ending proofs at d = 1, 2, 3 for session 2 (never used as training labels
    in session 1/1b).
  - `attack` (default): keeps royal-capture games up to `--attack-d-max`
    (default 2: immediate capture at d = 1, hanging-move decision at d = 2).
  - `uniform` (session 1 source, optional; default weight 0): keeps royal-capture
    games up to `--d-max`.

Source games are split into `train` and `val` (held-out) per source BEFORE
deriving positions. Only `train`-split entries may be used as self-play starts;
held-out `safe` mate games form the primary distance probe.

Parallel workers run deterministic seed chunks so output is byte-identical
regardless of `--workers`.

Examples:
  python az/make_start_archive.py --out az/data/archive_s1 --seed 1 \\
    --safe-games 1000 --attack-games 200 --d-max 256 --verify-after
  python az/make_start_archive.py --verify az/data/archive_s1
"""

import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from start_archive import (  # noqa: E402
    DEFAULT_SOURCE_WEIGHTS_STR,
    compute_archive_id,
    load_archive_games,
    parse_source_weights,
    read_archive_manifest,
)

ROOT = Path(__file__).resolve().parent.parent
GEN = ROOT / "daishogi"
DEFAULT_PLY_CAP = 1500

ROYAL_RE = re.compile(
    r"^game\s+(\d+)\s+seed\s+(\d+):\s+(sente|gote)\s+wins\s+\(all enemy royals captured\)\s+after\s+(\d+)\s+plies"
)
REP_RE = re.compile(r"^game\s+(\d+)\s+seed\s+(\d+):\s+draw\s+\(fourfold repetition\)")
CUTOFF_RE = re.compile(r"^game\s+(\d+)\s+seed\s+(\d+):\s+cutoff\b")
ROYAL_STATUS_RE = re.compile(
    r"^royal-status capture=(\d+) safe_moves=(\d+) legal_moves=(\d+)$"
)

VALID_POLICIES = ("safe", "attack", "uniform")
POLICY_SEED_OFFSETS = {"safe": 0, "attack": 10_000_000, "uniform": 20_000_000}


def parse_play_output(stdout: str, policy: str = "uniform") -> Tuple[List[dict], dict]:
    """Parse `./daishogi play` stdout into (royal-capture game list, yield stats)."""
    lines = stdout.splitlines()
    games = []
    stats = {
        "games_parsed": 0,
        "royal_captures": 0,
        "true_mates": 0,
        "repetitions": 0,
        "cutoffs": 0,
        "other_endings": 0,
    }
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("game "):
            stats["games_parsed"] += 1
            m = ROYAL_RE.match(line)
            is_rep = bool(REP_RE.match(line))
            is_cut = bool(CUTOFF_RE.match(line))
            sfen = moves_line = final_sfen = ending_line = None
            j = i + 1
            while j < len(lines) and not lines[j].startswith("game ") and not lines[j].startswith("summary:"):
                cur = lines[j].strip()
                if cur.startswith("sfen "):
                    sfen = cur[5:].strip()
                elif cur.startswith("moves "):
                    moves_line = cur[6:].strip()
                elif cur == "moves":
                    moves_line = ""
                elif cur.startswith("final "):
                    final_sfen = cur[6:].strip()
                elif cur.startswith("ending "):
                    ending_line = cur[7:].strip()
                j += 1

            if m and sfen is not None and moves_line is not None and final_sfen is not None:
                stats["royal_captures"] += 1
                seed = int(m.group(2))
                winner = 1 if m.group(3) == "sente" else -1
                plies = int(m.group(4))
                moves = moves_line.split() if moves_line else []
                if len(moves) != plies:
                    raise RuntimeError(
                        f"seed {seed}: header plies {plies} != parsed moves {len(moves)}"
                    )
                ending_kv = {}
                if ending_line:
                    for tok in ending_line.split():
                        if "=" in tok:
                            k, v = tok.split("=", 1)
                            ending_kv[k] = v
                true_mate = ending_kv.get("true_mate") == "1"
                loser_no_safe_d2 = ending_kv.get("loser_no_safe_d2") == "1"
                if true_mate:
                    stats["true_mates"] += 1
                if policy == "safe":
                    if not (true_mate and loser_no_safe_d2):
                        raise RuntimeError(
                            f"safe policy royal-capture game seed={seed} was not a true mate: "
                            f"{line!r} / {ending_line!r}"
                        )
                if plies > 0:
                    game_obj = {
                        "game_id": f"{policy}_s{seed}",
                        "source": policy,
                        "policy": policy,
                        "seed": seed,
                        "initial_sfen": sfen,
                        "moves": moves,
                        "length": plies,
                        "result": winner,
                        "reason": "royals",
                        "final_sfen": final_sfen,
                    }
                    if policy == "safe":
                        init_stm = 0 if sfen.split()[1] == "b" else 1
                        proofs = {}
                        if plies >= 1:
                            proofs["d1"] = {
                                "ply": plies - 1,
                                "stm": (init_stm + plies - 1) % 2,
                                "kind": "win_by_capture",
                                "outcome": "win",
                                "move": moves[plies - 1],
                            }
                        if plies >= 2:
                            proofs["d2"] = {
                                "ply": plies - 2,
                                "stm": (init_stm + plies - 2) % 2,
                                "kind": "no_safe_move_loss",
                                "outcome": "loss",
                            }
                        if plies >= 3:
                            proofs["d3"] = {
                                "ply": plies - 3,
                                "stm": (init_stm + plies - 3) % 2,
                                "kind": "proven_winning_move",
                                "outcome": "win",
                                "winning_move": moves[plies - 3],
                            }
                        game_obj["true_mate"] = True
                        game_obj["loser_no_safe_d2"] = True
                        game_obj["proofs"] = proofs
                    games.append(game_obj)
            elif is_rep:
                stats["repetitions"] += 1
            elif is_cut:
                stats["cutoffs"] += 1
            else:
                stats["other_endings"] += 1
            i = j
        else:
            i += 1
    return games, stats


def _run_policy_games(
    policy: str,
    seed: int,
    games: int,
    max_plies: int,
    gen_bin,
    promotion: str,
    counter_strike: str,
    workers: int,
) -> Tuple[List[dict], dict, float]:
    """Run `./daishogi play --policy <policy>` across deterministic seed chunks.
    Output order and contents are independent of `workers`."""
    t0 = time.time()
    n_workers = max(1, min(int(workers), int(games)))
    chunks: List[Tuple[int, int]] = []
    base = games // n_workers
    rem = games % n_workers
    cur_seed = seed
    for w in range(n_workers):
        cnt = base + (1 if w < rem else 0)
        if cnt > 0:
            chunks.append((cur_seed, cnt))
            cur_seed += cnt

    def run_chunk(chunk: Tuple[int, int]) -> Tuple[List[dict], dict]:
        c_seed, c_games = chunk
        cmd = [str(gen_bin)]
        if counter_strike:
            cmd += ["--counter-strike", counter_strike]
        if promotion:
            cmd += ["--promotion", promotion]
        cmd += ["play", "--policy", policy, "--seed", str(c_seed), "--games", str(c_games)]
        if max_plies > 0:
            cmd += ["--max-plies", str(max_plies)]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return parse_play_output(proc.stdout, policy=policy)

    if len(chunks) == 1:
        chunk_results = [run_chunk(chunks[0])]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(chunks)) as pool:
            chunk_results = list(pool.map(run_chunk, chunks))

    all_games: List[dict] = []
    merged_stats = {
        "games_attempted": int(games),
        "royal_captures": 0,
        "true_mates": 0,
        "repetitions": 0,
        "cutoffs": 0,
        "other_endings": 0,
    }
    for cg, cs in chunk_results:
        all_games.extend(cg)
        for k in ("royal_captures", "true_mates", "repetitions", "cutoffs", "other_endings"):
            merged_stats[k] += cs[k]
    elapsed = time.time() - t0
    merged_stats["yield_rate"] = round(len(all_games) / max(games, 1), 6)
    return all_games, merged_stats, elapsed


def parse_sources_arg(sources_arg) -> List[str]:
    if isinstance(sources_arg, (list, tuple)):
        raw = [str(x).strip() for x in sources_arg if str(x).strip()]
    else:
        raw = [x.strip() for x in str(sources_arg).split(",") if x.strip()]
    out = []
    for s in raw:
        if s not in VALID_POLICIES:
            raise ValueError(f"unknown archive policy {s!r}; choose from {VALID_POLICIES}")
        if s not in out:
            out.append(s)
    if not out:
        raise ValueError("at least one archive policy must be selected")
    return out


def build_archive(
    out_dir,
    seed: int = 1,
    games: Optional[int] = None,
    d_max: int = 256,
    val_fraction: float = 0.2,
    gen_bin=GEN,
    promotion: str = "",
    counter_strike: str = "",
    max_plies: Optional[int] = None,
    sources: Sequence[str] = ("safe", "attack"),
    safe_games: Optional[int] = None,
    attack_games: Optional[int] = None,
    uniform_games: Optional[int] = None,
    safe_max_plies: Optional[int] = None,
    attack_max_plies: Optional[int] = None,
    uniform_max_plies: Optional[int] = None,
    attack_d_max: int = 2,
    source_weights: str = DEFAULT_SOURCE_WEIGHTS_STR,
    workers: int = 0,
) -> dict:
    selected = parse_sources_arg(sources)
    if d_max <= 0 or attack_d_max <= 0:
        raise ValueError("--d-max and --attack-d-max must be positive")
    if not (0.0 <= val_fraction < 1.0):
        raise ValueError("--val-fraction must be in [0, 1)")
    parsed_weights = parse_source_weights(source_weights)
    n_workers = int(workers) if workers and workers > 0 else min(8, os.cpu_count() or 1)

    # Resolve per-policy game counts and ply limits.
    games_by_source: Dict[str, int] = {}
    max_plies_by_source: Dict[str, int] = {}
    d_max_by_source: Dict[str, int] = {}
    policy_seeds: Dict[str, int] = {}

    for pol in selected:
        if pol == "safe":
            g_n = safe_games if safe_games is not None else (games if games is not None else 500)
            mp = (
                safe_max_plies if safe_max_plies is not None
                else (max_plies if max_plies is not None else DEFAULT_PLY_CAP)
            )
            dm = d_max
            pseed = int(seed) + POLICY_SEED_OFFSETS["safe"]
        elif pol == "attack":
            g_n = attack_games if attack_games is not None else (games if games is not None else 200)
            mp = (
                attack_max_plies if attack_max_plies is not None
                else (max_plies if max_plies is not None else DEFAULT_PLY_CAP)
            )
            dm = attack_d_max
            pseed = int(seed) + POLICY_SEED_OFFSETS["attack"]
        else:  # uniform
            g_n = uniform_games if uniform_games is not None else (games if games is not None else 200)
            mp = (
                uniform_max_plies if uniform_max_plies is not None
                else (max_plies if max_plies is not None else 0)
            )
            dm = d_max
            pseed = int(seed) if selected == ["uniform"] else int(seed) + POLICY_SEED_OFFSETS["uniform"]
        if g_n <= 0:
            raise ValueError(f"game count for {pol!r} must be positive, got {g_n}")
        if mp < 0:
            raise ValueError(f"max_plies for {pol!r} must be >= 0, got {mp}")
        games_by_source[pol] = int(g_n)
        max_plies_by_source[pol] = int(mp)
        d_max_by_source[pol] = int(dm)
        policy_seeds[pol] = int(pseed)

    games_lines: List[str] = []
    entries_lines: List[str] = []
    per_source_report: Dict[str, dict] = {}
    all_lengths: List[int] = []
    tot_train_games = tot_val_games = 0
    tot_train_entries = tot_val_entries = 0

    for pol in selected:
        decisive, ystats, elapsed = _run_policy_games(
            pol,
            seed=policy_seeds[pol],
            games=games_by_source[pol],
            max_plies=max_plies_by_source[pol],
            gen_bin=gen_bin,
            promotion=promotion,
            counter_strike=counter_strike,
            workers=n_workers,
        )
        if not decisive:
            raise RuntimeError(
                f"policy {pol!r} produced 0 decisive royal-capture games in "
                f"{games_by_source[pol]} attempts (max_plies={max_plies_by_source[pol]}); "
                f"increase --{pol}-games or --{pol}-max-plies"
            )

        # Split deterministically by source game BEFORE deriving any entries.
        n = len(decisive)
        if val_fraction > 0.0 and n >= 2:
            n_val = max(1, min(n - 1, int(round(n * val_fraction))))
        else:
            n_val = 0
        split_seed = ((policy_seeds[pol] + 1) * 0x9E3779B97F4A7C15) & ((1 << 64) - 1)
        rng = np.random.default_rng(split_seed)
        val_indices = set(int(x) for x in rng.permutation(n)[:n_val])

        s_train_g = s_val_g = s_train_e = s_val_e = 0
        src_d_max = d_max_by_source[pol]
        for idx, g in enumerate(decisive):
            split = "val" if idx in val_indices else "train"
            g["split"] = split
            if split == "train":
                s_train_g += 1
                tot_train_games += 1
            else:
                s_val_g += 1
                tot_val_games += 1
            all_lengths.append(g["length"])
            games_lines.append(json.dumps(g, separators=(",", ":"), sort_keys=True))

            init_stm = 0 if g["initial_sfen"].split()[1] == "b" else 1
            proofs = g.get("proofs", {})
            max_d = min(src_d_max, g["length"])
            for d in range(1, max_d + 1):
                ply = g["length"] - d
                stm = (init_stm + ply) % 2
                entry = {
                    "entry_id": f"{g['game_id']}_d{d}",
                    "game_id": g["game_id"],
                    "source": pol,
                    "distance": d,
                    "ply": ply,
                    "stm": stm,
                    "winner": g["result"],
                    "split": split,
                    "seed": g["seed"],
                }
                if f"d{d}" in proofs:
                    # Metadata only for session 2; never used as training labels here.
                    entry["proof"] = proofs[f"d{d}"]
                entries_lines.append(json.dumps(entry, separators=(",", ":"), sort_keys=True))
                if split == "train":
                    s_train_e += 1
                    tot_train_entries += 1
                else:
                    s_val_e += 1
                    tot_val_entries += 1

        lens = [g["length"] for g in decisive]
        per_source_report[pol] = {
            **ystats,
            "seed": policy_seeds[pol],
            "max_plies": max_plies_by_source[pol],
            "d_max": src_d_max,
            "decisive_games": len(decisive),
            "train_games": s_train_g,
            "val_games": s_val_g,
            "train_entries": s_train_e,
            "val_entries": s_val_e,
            "elapsed_seconds": round(elapsed, 3),
            "lengths": {
                "min": min(lens),
                "median": float(np.median(lens)),
                "mean": round(float(np.mean(lens)), 2),
                "max": max(lens),
            },
        }

    games_bytes = ("\n".join(games_lines) + "\n").encode("utf-8")
    entries_bytes = ("\n".join(entries_lines) + "\n").encode("utf-8")

    # Deterministic settings hashed into archive_id (excludes wall-clock timing).
    settings = {
        "schema_version": 2,
        "seed": int(seed),
        "sources": selected,
        "policy_seeds": policy_seeds,
        "games_requested_by_source": games_by_source,
        "max_plies_by_source": max_plies_by_source,
        "d_max": int(d_max),
        "attack_d_max": int(attack_d_max),
        "default_source_weights": parsed_weights,
        "val_fraction": float(val_fraction),
        "promotion": promotion or "default",
        "counter_strike": counter_strike or "default",
    }
    archive_id = compute_archive_id(settings, games_bytes, entries_bytes)

    manifest = {
        "archive_id": archive_id,
        **settings,
        "counts": {
            "decisive_games": tot_train_games + tot_val_games,
            "train_games": tot_train_games,
            "val_games": tot_val_games,
            "train_entries": tot_train_entries,
            "val_entries": tot_val_entries,
        },
        "by_source": per_source_report,
        "lengths": {
            "min": min(all_lengths),
            "median": float(np.median(all_lengths)),
            "mean": round(float(np.mean(all_lengths)), 2),
            "max": max(all_lengths),
        },
    }

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "games.jsonl").write_bytes(games_bytes)
    (out / "entries.jsonl").write_bytes(entries_bytes)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def _parse_royal_status(line: str) -> Tuple[int, int, int]:
    m = ROYAL_STATUS_RE.match(line.strip())
    if not m:
        raise RuntimeError(f"unexpected royal-status output: {line!r}")
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def verify_archive(archive_dir, gen_bin=GEN, max_replay_games: int = 0) -> dict:
    """Verify archive integrity, archive_id, train/val disjointness, exact move
    replay through `./daishogi batch`, and engine verification of recorded
    d = 1, 2, 3 proofs on every `safe` mate game. Supports both schema v1
    (session 1) and schema v2 (session 1b) archives."""
    d = Path(archive_dir)
    manifest = read_archive_manifest(d)
    games_bytes = (d / "games.jsonl").read_bytes()
    entries_bytes = (d / "entries.jsonl").read_bytes()
    schema_v = int(manifest.get("schema_version", 1))
    if schema_v == 1:
        keys = (
            "schema_version", "seed", "games_requested", "d_max",
            "val_fraction", "promotion", "counter_strike", "max_plies", "sources",
        )
    else:
        keys = (
            "schema_version", "seed", "sources", "policy_seeds",
            "games_requested_by_source", "max_plies_by_source",
            "d_max", "attack_d_max", "default_source_weights",
            "val_fraction", "promotion", "counter_strike",
        )
    settings = {k: manifest[k] for k in keys}
    expected_id = compute_archive_id(settings, games_bytes, entries_bytes)
    if expected_id != manifest["archive_id"]:
        raise RuntimeError(
            f"archive_id mismatch: manifest {manifest['archive_id']} != computed {expected_id}"
        )

    games = load_archive_games(d)
    by_id = {g["game_id"]: g for g in games}
    train_ids = {g["game_id"] for g in games if g["split"] == "train"}
    val_ids = {g["game_id"] for g in games if g["split"] == "val"}
    if train_ids & val_ids:
        raise RuntimeError(f"train/val game overlap: {train_ids & val_ids}")

    entry_count = 0
    with open(d / "entries.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            e = json.loads(line)
            g = by_id.get(e["game_id"])
            if g is None:
                raise RuntimeError(f"entry {e['entry_id']} references unknown game {e['game_id']}")
            if e["split"] != g["split"]:
                raise RuntimeError(f"entry {e['entry_id']} split mismatch with game {g['game_id']}")
            if e["ply"] + e["distance"] != g["length"]:
                raise RuntimeError(f"entry {e['entry_id']} ply+distance != game length")
            if e["source"] == "attack" and schema_v >= 2:
                if e["distance"] > int(manifest["attack_d_max"]):
                    raise RuntimeError(
                        f"attack entry {e['entry_id']} exceeds attack_d_max {manifest['attack_d_max']}"
                    )
            entry_count += 1

    cmd = [str(gen_bin)]
    if manifest.get("counter_strike") not in (None, "", "default"):
        cmd += ["--counter-strike", manifest["counter_strike"]]
    if manifest.get("promotion") not in (None, "", "default"):
        cmd += ["--promotion", manifest["promotion"]]
    cmd.append("batch")

    to_check = games[:max_replay_games] if max_replay_games > 0 else games
    proofs_verified = 0
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        try:
            for g in to_check:
                moves = g["moves"]
                n = len(moves)
                if g.get("source") == "safe":
                    proofs = g.get("proofs") or {}
                    if n < 3 or not {"d1", "d2", "d3"} <= set(proofs.keys()):
                        raise RuntimeError(f"safe game {g['game_id']} missing d1/d2/d3 proofs")
                    # Replay up to d=3 (ply n-3), then step through d=3 -> d=2 -> d=1 -> final
                    # verifying every proof directly with the engine.
                    prefix_d3 = moves[:n - 3]
                    pos_cmd = f"position sfen {g['initial_sfen']}"
                    if prefix_d3:
                        pos_cmd += " moves " + " ".join(prefix_d3)
                    proc.stdin.write(
                        f"{pos_cmd}\nroyal-status\n"
                        f"move {proofs['d3']['winning_move']}\nroyal-status\n"
                        f"move {moves[n - 2]}\nroyal-status\n"
                        f"move {proofs['d1']['move']}\nstatus\nsfen\n"
                    )
                    proc.stdin.flush()
                    cap3, _, leg3 = _parse_royal_status(proc.stdout.readline())
                    ok3 = proc.stdout.readline().strip()
                    cap2, safe2, leg2 = _parse_royal_status(proc.stdout.readline())
                    ok2 = proc.stdout.readline().strip()
                    cap1, _, leg1 = _parse_royal_status(proc.stdout.readline())
                    ok1 = proc.stdout.readline().strip()
                    st = proc.stdout.readline().strip()
                    sf = proc.stdout.readline().strip()
                    if proofs["d3"]["winning_move"] != moves[n - 3]:
                        raise RuntimeError(f"{g['game_id']}: d3 winning_move != moves[n-3]")
                    if proofs["d1"]["move"] != moves[n - 1]:
                        raise RuntimeError(f"{g['game_id']}: d1 move != moves[n-1]")
                    if ok3 != "ok" or ok2 != "ok" or ok1 != "ok":
                        raise RuntimeError(f"{g['game_id']}: proof move rejected ({ok3}, {ok2}, {ok1})")
                    if cap3 != 0 or leg3 <= 0:
                        raise RuntimeError(f"{g['game_id']}: d=3 already had royal capture")
                    if cap2 != 0 or safe2 != 0 or leg2 <= 0:
                        raise RuntimeError(
                            f"{g['game_id']}: d=2 not a true mate (cap={cap2}, safe={safe2}, leg={leg2})"
                        )
                    if cap1 != 1 or leg1 <= 0:
                        raise RuntimeError(f"{g['game_id']}: d=1 does not have royal capture")
                    proofs_verified += 1
                else:
                    proc.stdin.write(
                        f"position sfen {g['initial_sfen']} moves {' '.join(moves)}\n"
                        "status\nsfen\n"
                    )
                    proc.stdin.flush()
                    st = proc.stdout.readline().strip()
                    sf = proc.stdout.readline().strip()

                want_side = "sente" if g["result"] == 1 else "gote"
                if st != f"status win {want_side} royals":
                    raise RuntimeError(f"game {g['game_id']}: expected win {want_side} royals, got {st!r}")
                if sf != f"sfen {g['final_sfen']}":
                    raise RuntimeError(f"game {g['game_id']}: final sfen mismatch")
            proc.stdin.write("quit\n")
            proc.stdin.flush()
            proc.wait(timeout=30)
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=10)
    return {
        "archive_id": manifest["archive_id"],
        "schema_version": schema_v,
        "games_verified": len(to_check),
        "safe_proofs_verified": proofs_verified,
        "entries_checked": entry_count,
        "train_games": len(train_ids),
        "val_games": len(val_ids),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="", help="output archive directory")
    ap.add_argument("--verify", default="", help="verify an existing archive directory")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--sources", default="safe,attack",
                    help="comma-separated random-play policies to include (safe,attack,uniform)")
    ap.add_argument("--games", type=int, default=None,
                    help="fallback game count for policies whose --<policy>-games is omitted")
    ap.add_argument("--safe-games", type=int, default=None,
                    help="number of safe-policy games to attempt (default 500)")
    ap.add_argument("--attack-games", type=int, default=None,
                    help="number of attack-policy games to play (default 200)")
    ap.add_argument("--uniform-games", type=int, default=None,
                    help="number of uniform-policy games to play if enabled (default 200)")
    ap.add_argument("--d-max", type=int, default=256,
                    help="max backward distance for safe/uniform sources")
    ap.add_argument("--attack-d-max", type=int, default=2,
                    help="max backward distance for attack source (default 2)")
    ap.add_argument("--val-fraction", type=float, default=0.2)
    ap.add_argument("--max-plies", type=int, default=None,
                    help="ply limit for safe/attack policies (default 1500 = global ply cap)")
    ap.add_argument("--safe-max-plies", type=int, default=None)
    ap.add_argument("--attack-max-plies", type=int, default=None)
    ap.add_argument("--uniform-max-plies", type=int, default=None)
    ap.add_argument("--source-weights", default=DEFAULT_SOURCE_WEIGHTS_STR,
                    help="default source weights recorded in manifest and archive_id")
    ap.add_argument("--workers", type=int, default=0,
                    help="parallel workers for deterministic seed chunks (0 = auto up to 8)")
    ap.add_argument("--gen", default=str(GEN))
    ap.add_argument("--promotion", choices=["chu", "honshogi"], default="")
    ap.add_argument("--counter-strike", choices=["all", "lishogi", "jcsa"], default="")
    ap.add_argument("--verify-after", action="store_true",
                    help="replay and verify the newly generated archive and d=1..3 proofs")
    a = ap.parse_args()

    if a.verify:
        res = verify_archive(a.verify, gen_bin=a.gen)
        print(json.dumps(res, indent=2))
        return 0
    if not a.out:
        ap.error("--out is required unless --verify is given")
    manifest = build_archive(
        a.out,
        seed=a.seed,
        games=a.games,
        d_max=a.d_max,
        val_fraction=a.val_fraction,
        gen_bin=a.gen,
        promotion=a.promotion,
        counter_strike=a.counter_strike,
        max_plies=a.max_plies,
        sources=a.sources,
        safe_games=a.safe_games,
        attack_games=a.attack_games,
        uniform_games=a.uniform_games,
        safe_max_plies=a.safe_max_plies,
        attack_max_plies=a.attack_max_plies,
        uniform_max_plies=a.uniform_max_plies,
        attack_d_max=a.attack_d_max,
        source_weights=a.source_weights,
        workers=a.workers,
    )
    print(f"[archive] wrote {a.out}: archive_id={manifest['archive_id'][:16]} "
          f"decisive={manifest['counts']['decisive_games']} "
          f"(train={manifest['counts']['train_games']}, val={manifest['counts']['val_games']}) "
          f"entries={manifest['counts']['train_entries']}+{manifest['counts']['val_entries']}")
    for pol, rep in manifest["by_source"].items():
        print(f"  [{pol}] attempted={rep['games_attempted']} decisive={rep['decisive_games']} "
              f"(yield={100 * rep['yield_rate']:.1f}%, true_mates={rep['true_mates']}, "
              f"rep={rep['repetitions']}, cutoffs={rep['cutoffs']}, "
              f"max_plies={rep['max_plies']}, d_max={rep['d_max']}, "
              f"median_len={rep['lengths']['median']:.0f}, {rep['elapsed_seconds']:.2f}s)")
    if a.verify_after:
        res = verify_archive(a.out, gen_bin=a.gen)
        print(f"[archive] verified {res['games_verified']} games "
              f"({res['safe_proofs_verified']} safe d=1..3 proofs), "
              f"{res['entries_checked']} entries OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
