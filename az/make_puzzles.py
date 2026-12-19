#!/usr/bin/env python3
"""Offline verified Dai Shogi puzzle dataset generator, verifier, and legacy tool.

Two modes:
1. Verified dataset mode (default when --iters is omitted, or with --offline /
   --start-archive / --verify):
   Deterministically builds `train`, `val`, and `eval` supervised puzzle splits
   plus `near_miss/{train,val,eval}.jsonl` from a clean checkout with NO trained
   network or self-play run required. Uses two primary sources reported
   separately (plus optional --games-dirs):
     - natural_safe: natural mates from safe-random games (either from an
       existing --start-archive preserving its train/val split, or generated
       offline via `./daishogi play --policy safe`). Re-verifies d=1,2,3 and
       searches further back for longer proven wins/losses with full history.
     - constructed: seeded, varied, engine-validated tactical setups near the
       royals (marked synthetic=true), covering both colors, varied material,
       Lions, promotions/Prince, and multi-royal fallbacks.

   Every supervised label is verified by bounded full-legal-move proof search
   in `tools/puzzlegen --verify-tsv` (src/proof.*) using exact `dai::Game`
   adjudication. Records actual plies to termination (including the final
   capture; a conventional 1-move mating threat is 3 plies; one multi-leg Lion
   move is 1 ply), distinguishes exact shortest wins from proven upper bounds,
   masks policy loss when the shortest solution set is incomplete or on proven
   losing defender positions, splits by game/family BEFORE generating variations
   or descendants, and deduplicates across splits by canonical position key
   (including 180-degree flipped twins).

2. Legacy mode (when --iters is given):
   Preserves the original `make_puzzles.py --games ... --iters ... --out ...`
   and `--contrast CHECKPOINT` workflow unchanged. Note: search-labelled
   contrast positions are NOT proven and never enter verified supervised sets.
"""

import argparse
import base64
from collections import Counter
import concurrent.futures
import hashlib
import json
import multiprocessing as mp
import os
import random
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import encode as E  # noqa: E402
import make_start_archive as MSA  # noqa: E402
import model as M  # noqa: E402
import start_archive as SA  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / "daishogi"
PUZZLEGEN = ROOT / "tools/puzzlegen"
KI, PRINCE = E.KIND_INDEX['KI'], E.KIND_INDEX['+DE']
DE_KIND = E.KIND_INDEX['DE']
PA_KIND = E.KIND_INDEX['PA']
GB_KIND = E.KIND_INDEX['GB']

SYNTHETIC_HISTORY_ASSUMPTION = (
    "Single-position initial history: rep_count=0 (no prior repetitions), "
    "lion_capture='-' (no prior non-lion lion capture active), and progress "
    "plane derived from the synthetic move_number (ply = move_number - 1)."
)

# Varied attacking and defending piece pools for seeded synthetic tactical boards.
_ATTACK_PIECES = [
    E.KIND_INDEX[c] for c in (
        'LI', 'FK', 'DK', 'DH', 'RO', 'BI', 'GO', 'SI', '+DH', '+DK',
        'SM', 'VM', 'FL', 'RC', 'BT', 'KR', 'PH',
    )
]
_DEFEND_PIECES = [
    E.KIND_INDEX[c] for c in (
        'GO', 'SI', 'BI', 'RO', 'BT', 'FL', 'CO', 'IR', 'ST', 'KN', 'LA',
        'DE', 'SM', 'VM', 'CS', 'VO', 'FD',
    )
]


def sfen_of(pos, ply):
    ranks = []
    for y in range(E.RANKS):
        row, empty = "", 0
        for x in range(E.FILES - 1, -1, -1):
            pc = pos.board[y * E.FILES + x]
            if pc is None:
                empty += 1
                continue
            if empty:
                row, empty = row + str(empty), 0
            code = E.KIND_CODES[pc[0]]
            row += code if pc[1] == 0 else code.lower()
        ranks.append(row + (str(empty) if empty else ""))
    lion = "-" if getattr(pos, "lion_capture", None) is None else E.square_name(pos.lion_capture)
    return "/".join(ranks) + f" {pos.side} {lion} {ply + 1}"  # move number = ply + 1


def _state_key_single(pos: E.Position, counter_strike: str, rep_count: int) -> str:
    """Rule-relevant state key for one orientation (ignores move_number)."""
    ranks = []
    for y in range(E.RANKS):
        row, empty = "", 0
        for x in range(E.FILES - 1, -1, -1):
            pc = pos.board[y * E.FILES + x]
            if pc is None:
                empty += 1
                continue
            if empty:
                row, empty = row + str(empty), 0
            code = E.KIND_CODES[pc[0]]
            row += code if pc[1] == 0 else code.lower()
        ranks.append(row + (str(empty) if empty else ""))
    if counter_strike == "lishogi":
        lion = "-" if pos.lion_capture is None else E.square_name(pos.lion_capture)
    else:
        lion = "-" if pos.lion_capture is None else "1"
    return f"{'/'.join(ranks)} {pos.side} {lion} r{int(rep_count)}"


def canonical_position_key(sfen: str, counter_strike: str = "all", rep_count: int = 0) -> str:
    """Canonical deduplication key including rule-relevant state and invariant
    under 180-degree color-flip symmetry so flipped twins cannot leak across splits."""
    pos = E.Position(sfen)
    k1 = _state_key_single(pos, counter_strike, rep_count)
    k2 = _state_key_single(pos.flipped(), counter_strike, rep_count)
    return k1 if k1 <= k2 else k2


def damage(sfen, rng):
    """One candidate from a real position, or None (defender has two royals)."""
    pos = E.Position(sfen)
    ply = pos.move_number - 1
    dfn = pos.side_to_move ^ 1
    royals = [s for s, pc in enumerate(pos.board) if pc and pc[1] == dfn and pc[0] in (KI, PRINCE)]
    if len(royals) != 1:
        return None
    k = royals[0]
    kx, ky = k % E.FILES, k // E.FILES

    def near(s, r):
        return max(abs(s % E.FILES - kx), abs(s // E.FILES - ky)) <= r

    guards = [s for s, pc in enumerate(pos.board) if pc and pc[1] == dfn and s != k and near(s, 3)]
    for s in rng.sample(guards, min(len(guards), rng.randint(2, 8))):
        pos.board[s] = None
    attackers = [s for s, pc in enumerate(pos.board)
                 if pc and pc[1] != dfn and pc[0] not in (KI, PRINCE)]
    empty = [s for s in range(E.BOARD) if pos.board[s] is None and s != k and near(s, 4)]
    rng.shuffle(empty)
    for s in rng.sample(attackers, min(len(attackers), rng.randint(2, 5))):
        if not empty:
            break
        t = empty.pop()
        pos.board[t], pos.board[s] = pos.board[s], None
    return sfen_of(pos, ply)


def _damage_varied(sfen: str, rng: random.Random) -> Optional[str]:
    """Extended damage helper: occasionally strips material further or flips
    colors so constructed setups cover both colors and varied material."""
    cand = damage(sfen, rng)
    if cand is None:
        return None
    pos = E.Position(cand)
    ply = pos.move_number - 1
    # Randomly thin distant pieces in 35% of cases to get endgame-density boards too.
    if rng.random() < 0.35:
        dfn = pos.side_to_move ^ 1
        royals = [s for s, pc in enumerate(pos.board) if pc and pc[0] in (KI, PRINCE)]
        non_royals = [s for s, pc in enumerate(pos.board) if pc and s not in royals]
        drop_n = int(len(non_royals) * rng.uniform(0.3, 0.7))
        for s in rng.sample(non_royals, drop_n):
            pos.board[s] = None
    if rng.random() < 0.5:
        pos = pos.flipped()
    pos.lion_capture = None
    return sfen_of(pos, ply)


def _generate_synthetic_board(rng: random.Random) -> str:
    """Build a seeded, varied, rule-valid synthetic tactical setup around the
    defender's royal(s), with both colors, varied material (sparse endgame to
    middlegame), Lions, promotions/DE, and occasional two-royal setups."""
    pos = E.Position.__new__(E.Position)
    pos.board = [None] * E.BOARD
    att = rng.randint(0, 1)
    dfn = att ^ 1
    pos.side_to_move = att
    pos.side = "b" if att == 0 else "w"
    pos.lion_capture = None
    ply = rng.randint(40, 1000)
    pos.move_number = ply + 1

    # Place defender's primary royal (biased toward corner/edge like real mates,
    # plus central royals for variety).
    placement = rng.random()
    if placement < 0.45:
        # Corner/near-corner
        kx = rng.choice([0, 1, 2, 12, 13, 14])
        ky = rng.choice([0, 1, 2, 12, 13, 14])
    elif placement < 0.80:
        # Edge band
        if rng.random() < 0.5:
            kx = rng.randint(0, 14)
            ky = rng.choice([0, 1, 13, 14])
        else:
            kx = rng.choice([0, 1, 13, 14])
            ky = rng.randint(0, 14)
    else:
        # Interior
        kx = rng.randint(3, 11)
        ky = rng.randint(3, 11)
    k_sq = ky * E.FILES + kx
    # Occasionally use Prince as the lone royal.
    pos.board[k_sq] = (PRINCE if rng.random() < 0.12 else KI, dfn)

    # Place attacker's royal far away so trivial counter-captures are rare,
    # though sometimes closer to test defensive counter-wins.
    far_squares = [
        s for s in range(E.BOARD)
        if s != k_sq and max(abs(s % E.FILES - kx), abs(s // E.FILES - ky)) >= 6
    ]
    att_k_sq = rng.choice(far_squares)
    pos.board[att_k_sq] = (KI, att)

    # Optional 2nd defender royal (~10% of synthetic setups) to exercise
    # multi-royal fallback and Lion double-captures.
    if rng.random() < 0.10:
        adj_or_near = [
            s for s in range(E.BOARD)
            if pos.board[s] is None
            and max(abs(s % E.FILES - kx), abs(s // E.FILES - ky)) <= 2
        ]
        if adj_or_near:
            r2 = rng.choice(adj_or_near)
            pos.board[r2] = (PRINCE, dfn)

    # Place 2-5 attacking pieces within distance 1..5 of defender royal.
    near_att = [
        s for s in range(E.BOARD)
        if pos.board[s] is None
        and 1 <= max(abs(s % E.FILES - kx), abs(s // E.FILES - ky)) <= 5
    ]
    n_att = rng.randint(2, 5)
    for sq in rng.sample(near_att, min(n_att, len(near_att))):
        kind = rng.choice(_ATTACK_PIECES)
        pos.board[sq] = (kind, att)

    # Place 0-5 defending pieces near the royal (sometimes including a Drunk Elephant).
    near_def = [
        s for s in range(E.BOARD)
        if pos.board[s] is None
        and 1 <= max(abs(s % E.FILES - kx), abs(s // E.FILES - ky)) <= 4
    ]
    n_def = rng.randint(0, 5)
    for sq in rng.sample(near_def, min(n_def, len(near_def))):
        kind = rng.choice(_DEFEND_PIECES)
        pos.board[sq] = (kind, dfn)

    # Optional extra background material (middlegame variety) respecting file limits.
    if rng.random() < 0.50:
        n_bg = rng.randint(4, 24)
        empty_all = [s for s in range(E.BOARD) if pos.board[s] is None]
        for sq in rng.sample(empty_all, min(n_bg, len(empty_all))):
            side = rng.randint(0, 1)
            kind = rng.choice(_DEFEND_PIECES)
            pos.board[sq] = (kind, side)

    return sfen_of(pos, ply)


# --- Legacy functions (preserved for backward compatibility) -----------------

def solve_chunk(job):
    sources, seed, reps, max_len, contrast = job
    rng = random.Random(seed)
    cands = [c for s in sources for _ in range(reps) if (c := damage(s, rng))]
    out = subprocess.run([str(PUZZLEGEN), "--max", str(max_len), "--nodes", "100000"]
                         + (["--contrast"] if contrast else []),
                         input="\n".join(cands) + "\n", capture_output=True, text=True,
                         check=True).stdout
    return len(cands), [line.split("\t") for line in out.splitlines() if line]


def sample_sources(games, iters, n, seed):
    """n random positions (ply 4..cap-10) from the given iterations, as SFENs."""
    lo, hi = iters
    files = [f for i in range(lo, hi + 1) for f in (games / f"iter_{i:06d}").rglob("game_*.json")]
    rng = random.Random(seed)
    eng = subprocess.Popen([str(ROOT / "daishogi"), "batch"], stdin=subprocess.PIPE,
                           stdout=subprocess.PIPE, text=True)
    per_game = max(1, n // max(len(files), 1) + 1)
    out = []
    for f in rng.sample(files, len(files)):
        rec = json.loads(f.read_text())
        mv = rec["moves"]
        if len(mv) < 12:
            continue
        for k in rng.sample(range(4, min(len(mv), E.PLY_CAP - 10)), min(per_game, len(mv) - 12)):
            eng.stdin.write(f"position sfen {rec['initial']} moves {' '.join(mv[:k])}\nsfen\n")
            eng.stdin.flush()
            out.append(eng.stdout.readline().split(" ", 1)[1].strip())
        if len(out) >= n:
            break
    eng.stdin.write("quit\n")
    eng.stdin.flush()
    return out[:n]


def sample_record(sfen, solutions, outcome="win", rep_count=0, ply=None,
                  policy_mask=1.0, ply_cap=E.PLY_CAP):
    """Encode a supervised puzzle sample for az/buffer.py.

    outcome: 'win' -> wdl [1, 0, 0], z=1.0; 'loss' -> wdl [0, 0, 1], z=0.0.
    policy_mask: 1.0 when `solutions` is the complete shortest solution set,
                 0.0 when policy loss must be masked (incomplete or loss).
    """
    pos = E.Position(sfen)
    gote = pos.side_to_move == 1
    actual_ply = (pos.move_number - 1) if ply is None else int(ply)
    planes = E.encode_position(pos, rep_count=rep_count, ply=actual_ply).reshape(E.NUM_PLANES, E.BOARD)
    packed = np.packbits(planes[:M.BINARY_PLANES].reshape(-1).astype(np.uint8))
    progress = min(float(actual_ply) / float(ply_cap), 1.0)
    use_pol = (outcome == "win") and (policy_mask > 0.0) and bool(solutions)
    if use_pol:
        idx = [E.move_to_index(E.flip_usi_move(m) if gote else m) for m in solutions]
        pol = [[i, 1.0 / len(idx)] for i in idx]
        pmask = 1.0
    else:
        pol = []
        pmask = 0.0
    if outcome == "win":
        wdl = [1.0, 0.0, 0.0]
        z = 1.0
    elif outcome == "loss":
        wdl = [0.0, 0.0, 1.0]
        z = 0.0
    else:
        raise ValueError(f"unsupported proven puzzle outcome: {outcome!r}")
    return dict(
        ply=actual_ply,
        stm=pos.side_to_move,
        policy=pol,
        policy_mask=pmask,
        rootq=z,
        a0gb=z,
        z=z,
        wdl=wdl,
        progress=progress,
        planes=base64.b64encode(packed.tobytes()).decode(),
    )


def label_chunk(job):
    """Search each position with the eval server on `port` -> (q, best move)."""
    sfens, port, sims = job
    az = subprocess.Popen([str(ROOT / "daishogi-az")], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True, bufsize=1)

    def cmd(line):
        az.stdin.write(line + "\n")
        az.stdin.flush()
        return az.stdout.readline().strip()

    assert cmd(f"eval-server --port {port}") == "ok"
    out = []
    for s in sfens:
        assert cmd(f"position sfen {s}") == "ok"
        res = json.loads(cmd(f"analyze az --sims {sims} --mate-nodes 5000 --probe-depth 3 "
                             f"--probe-nodes 2000").split(" ", 1)[1])
        out.append((s, res["root_score"], res["best_move"]))
    cmd("quit")
    return out


def start_server(checkpoint):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    proc = subprocess.Popen([sys.executable, str(ROOT / "az/eval_server.py"), "--port", str(port),
                             "--checkpoint", checkpoint, "--max-batch", "64", "--tcp-nodelay"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(120):
        try:
            socket.create_connection(("127.0.0.1", port), timeout=1).close()
            return proc, port
        except OSError:
            time.sleep(1)
    proc.kill()
    raise RuntimeError("eval server did not start")


def contrast_record(sfen, q, best):
    smp = sample_record(sfen, [best])
    t = 2.0 * q - 1.0
    smp.update(z=0.5, rootq=q, a0gb=q, wdl=[max(t, 0.0), 1.0 - abs(t), max(-t, 0.0)])
    return smp


# --- Verified dataset builder (Stage 1) -------------------------------------

def _run_verify_batch(
    requests: Sequence[Tuple[str, str, int, int, int, str, str]],
    puzzlegen_bin: Path,
    promotion: str,
    counter_strike: str,
    workers: int = 4,
) -> Dict[str, dict]:
    """Run `tools/puzzlegen --verify-tsv` deterministically across chunks.
    Each request is (id, mode, max_len, nodes, complete_nodes, root_sfen, prefix_moves)."""
    if not requests:
        return {}
    cmd = [str(puzzlegen_bin), "--verify-tsv"]
    if promotion and promotion != "default":
        cmd += ["--promotion", promotion]
    if counter_strike and counter_strike != "default":
        cmd += ["--counter-strike", counter_strike]

    n_workers = max(1, min(int(workers), len(requests)))
    chunk_size = (len(requests) + n_workers - 1) // n_workers
    chunks = [requests[i:i + chunk_size] for i in range(0, len(requests), chunk_size)]

    def run_chunk(chunk):
        lines = [
            f"{rid}\t{mode}\t{ml}\t{nd}\t{cnd}\t{rsfen}\t{pmoves}"
            for rid, mode, ml, nd, cnd, rsfen, pmoves in chunk
        ]
        proc = subprocess.run(
            cmd,
            input="\n".join(lines) + "\n",
            capture_output=True,
            text=True,
            check=True,
        )
        parsed = []
        for line in proc.stdout.splitlines():
            line = line.strip()
            if line:
                parsed.append(json.loads(line))
        return parsed

    results: Dict[str, dict] = {}
    if len(chunks) == 1:
        nested = [run_chunk(chunks[0])]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(chunks)) as pool:
            nested = list(pool.map(run_chunk, chunks))
    for part in nested:
        for row in part:
            results[row["id"]] = row
    return results


def _assign_splits(n: int, seed: int, val_frac: float, eval_frac: float) -> List[str]:
    """Deterministically assign n items (games or families) into train/val/eval."""
    if n <= 0:
        return []
    if n == 1:
        return ["train"]
    if n == 2:
        return ["train", "val"]
    n_val = max(1, int(round(n * val_frac))) if val_frac > 0 else 0
    n_eval = max(1, int(round(n * eval_frac))) if eval_frac > 0 else 0
    while n_val + n_eval >= n and (n_val > 0 or n_eval > 0):
        if n_eval >= n_val and n_eval > 0:
            n_eval -= 1
        elif n_val > 0:
            n_val -= 1
    rng = np.random.default_rng(seed & ((1 << 64) - 1))
    perm = list(int(x) for x in rng.permutation(n))
    out = ["train"] * n
    for idx in perm[:n_eval]:
        out[idx] = "eval"
    for idx in perm[n_eval:n_eval + n_val]:
        out[idx] = "val"
    return out


def _collect_natural_safe_games(
    start_archive_dir: Optional[Path],
    natural_games: int,
    seed: int,
    max_plies: int,
    val_frac: float,
    eval_frac: float,
    gen_bin: Path,
    promotion: str,
    counter_strike: str,
    workers: int,
) -> Tuple[List[Tuple[dict, str]], dict]:
    """Return list of (game_dict, split) for natural safe-random games.
    When `start_archive_dir` is given, strictly preserves its train/val split
    (archive val games are split between val and eval, never entering train)."""
    info = {"origin": "archive" if start_archive_dir else "offline_safe_play"}
    if start_archive_dir is not None:
        all_safe = SA.load_archive_games(start_archive_dir, source="safe")
        manifest = SA.read_archive_manifest(start_archive_dir)
        info["archive_id"] = manifest.get("archive_id", "")
        train_games = [g for g in all_safe if g.get("split") == "train"]
        val_pool = [g for g in all_safe if g.get("split") != "train"]
        out: List[Tuple[dict, str]] = [(g, "train") for g in train_games]
        # Subdivide archive held-out games into val and eval deterministically.
        if len(val_pool) == 1:
            out.append((val_pool[0], "val"))
        elif len(val_pool) >= 2:
            sub_seed = ((seed + 11) * 0x9E3779B97F4A7C15) & ((1 << 64) - 1)
            rng = np.random.default_rng(sub_seed)
            perm = list(int(x) for x in rng.permutation(len(val_pool)))
            n_eval = max(1, len(val_pool) // 2)
            eval_set = set(perm[:n_eval])
            for idx, g in enumerate(val_pool):
                out.append((g, "eval" if idx in eval_set else "val"))
        info["safe_games_loaded"] = len(out)
        return out, info

    if natural_games <= 0:
        return [], info

    decisive, ystats, elapsed = MSA._run_policy_games(
        "safe",
        seed=seed,
        games=natural_games,
        max_plies=max_plies,
        gen_bin=gen_bin,
        promotion=promotion,
        counter_strike=counter_strike,
        workers=workers,
    )
    splits = _assign_splits(
        len(decisive),
        seed=(seed + 3) * 0x9E3779B97F4A7C15,
        val_frac=val_frac,
        eval_frac=eval_frac,
    )
    info.update({**ystats, "elapsed_seconds": round(elapsed, 3)})
    return list(zip(decisive, splits)), info


def _replay_game_sfens(
    games: Sequence[dict],
    plies_by_gid: Dict[str, List[int]],
    gen_bin: Path,
    promotion: str,
    counter_strike: str,
) -> Dict[Tuple[str, int], str]:
    """Replay games once through `./daishogi batch` to get SFEN at requested plies."""
    cmd = [str(gen_bin)]
    if counter_strike and counter_strike != "default":
        cmd += ["--counter-strike", counter_strike]
    if promotion and promotion != "default":
        cmd += ["--promotion", promotion]
    cmd.append("batch")
    out: Dict[Tuple[str, int], str] = {}
    if not games:
        return out
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        try:
            for g in games:
                gid = g["game_id"]
                want = sorted(set(plies_by_gid.get(gid, [])))
                if not want:
                    continue
                moves = g["moves"]
                init_sfen = g.get("initial_sfen", "startpos")
                proc.stdin.write(f"position sfen {init_sfen}\nsfen\n")
                proc.stdin.flush()
                line0 = proc.stdout.readline().strip()
                if not line0.startswith("sfen "):
                    continue
                cur_sfen = line0[5:]
                want_set = set(want)
                max_p = want[-1]
                for ply in range(max_p + 1):
                    if ply in want_set:
                        out[(gid, ply)] = cur_sfen
                    if ply == max_p or ply >= len(moves):
                        break
                    proc.stdin.write(f"move {moves[ply]}\nsfen\n")
                    proc.stdin.flush()
                    ok = proc.stdout.readline().strip()
                    sf = proc.stdout.readline().strip()
                    if ok != "ok" or not sf.startswith("sfen "):
                        break
                    cur_sfen = sf[5:]
            proc.stdin.write("quit\n")
            proc.stdin.flush()
            proc.wait(timeout=30)
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=10)
    return out


def _compute_dataset_id(settings: dict, split_bytes: Dict[str, bytes], nm_bytes: Dict[str, bytes]) -> str:
    h = hashlib.sha256()
    h.update(json.dumps(settings, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    for sp in ("train", "val", "eval"):
        h.update(f"\n--puzzles:{sp}--\n".encode("utf-8"))
        h.update(split_bytes.get(sp, b""))
    for sp in ("train", "val", "eval"):
        h.update(f"\n--near_miss:{sp}--\n".encode("utf-8"))
        h.update(nm_bytes.get(sp, b""))
    return h.hexdigest()


def _summarize_split(rows: Sequence[dict]) -> dict:
    by_outcome = Counter()
    by_depth = Counter()
    by_source = Counter()
    by_royals = Counter()
    by_color = Counter()
    by_bound = Counter()
    masked_by_depth: Dict[str, dict] = {}
    depth_tot = Counter()
    depth_masked = Counter()

    for r in rows:
        by_outcome[r["outcome"]] += 1
        dkey = str(r["plies"])
        by_depth[dkey] += 1
        by_source[r["source"]] += 1
        by_royals[f"{r['att_royals']}v{r['def_royals']}"] += 1
        by_color["sente" if r["stm"] == 0 else "gote"] += 1
        by_bound[str(r.get("bound_type"))] += 1
        depth_tot[dkey] += 1
        if float(r.get("policy_mask", 0.0)) <= 0.0:
            depth_masked[dkey] += 1

    for dkey in sorted(depth_tot.keys(), key=lambda x: int(x)):
        tot = depth_tot[dkey]
        mk = depth_masked[dkey]
        masked_by_depth[dkey] = {
            "total": tot,
            "masked": mk,
            "unmasked": tot - mk,
            "masked_share": round(mk / max(tot, 1), 6),
        }

    return {
        "total": len(rows),
        "by_outcome": dict(sorted(by_outcome.items())),
        "by_depth": dict(sorted(by_depth.items(), key=lambda kv: int(kv[0]))),
        "by_source": dict(sorted(by_source.items())),
        "by_royal_count": dict(sorted(by_royals.items())),
        "by_color": dict(sorted(by_color.items())),
        "by_bound_type": dict(sorted(by_bound.items())),
        "policy_masked_by_depth": masked_by_depth,
    }


def _balance_split_rows(
    rows: List[dict],
    hanging_share: float,
    loss_share: float,
    seed: int,
    rejection_stats: Counter,
) -> List[dict]:
    """Deterministically enforce hanging-win share and win/loss class balance."""
    rng = random.Random(seed)
    wins_deep = [r for r in rows if r["outcome"] == "win" and int(r["plies"]) > 1]
    wins_1 = [r for r in rows if r["outcome"] == "win" and int(r["plies"]) == 1]
    losses = [r for r in rows if r["outcome"] == "loss"]

    rng.shuffle(wins_deep)
    rng.shuffle(wins_1)
    rng.shuffle(losses)

    # Cap 1-ply hanging wins relative to deeper wins when deeper wins exist.
    if wins_deep and 0.0 <= hanging_share < 1.0:
        max_w1 = int(round(len(wins_deep) * hanging_share / max(1.0 - hanging_share, 1e-9)))
        if len(wins_1) > max_w1:
            rejection_stats["class_balance_hanging_cap"] += len(wins_1) - max_w1
            wins_1 = wins_1[:max_w1]

    wins = wins_deep + wins_1

    # Cap losing defender examples so total losses stay at most `loss_share` of total
    # (when winning examples exist), keeping both outcomes well-represented.
    if wins and 0.0 <= loss_share < 1.0:
        max_loss = int(round(len(wins) * loss_share / max(1.0 - loss_share, 1e-9)))
        if len(losses) > max_loss:
            rejection_stats["class_balance_loss_cap"] += len(losses) - max_loss
            losses = losses[:max_loss]

    combined = wins + losses
    rng.shuffle(combined)
    return combined


def build_verified_dataset(
    out_dir,
    seed: int = 1,
    start_archive: Optional[str] = None,
    natural_games: int = 80,
    natural_max_back: int = 9,
    constructed_families: int = 60,
    constructed_reps: int = 8,
    games_dirs: Sequence[str] = (),
    game_derived_positions: int = 0,
    max_len: int = 7,
    nodes: int = 100000,
    complete_nodes: int = 50000,
    val_fraction: float = 0.2,
    eval_fraction: float = 0.2,
    hanging_share: float = 0.25,
    loss_share: float = 0.35,
    max_near_miss_per_split: int = 2000,
    ply_cap: int = E.PLY_CAP,
    promotion: str = "",
    counter_strike: str = "",
    workers: int = 0,
    gen_bin: Path = GEN,
    puzzlegen_bin: Path = PUZZLEGEN,
) -> dict:
    """Deterministically generate and verify a Dai Shogi puzzle + near-miss dataset."""
    if not Path(puzzlegen_bin).exists():
        raise FileNotFoundError(f"{puzzlegen_bin} missing: run `make tools/puzzlegen`")
    if max_len < 1 or nodes <= 0 or complete_nodes < 0:
        raise ValueError("invalid proof bounds")
    if not (0.0 <= val_fraction < 1.0 and 0.0 <= eval_fraction < 1.0 and val_fraction + eval_fraction < 1.0):
        raise ValueError("val_fraction and eval_fraction must sum to < 1")

    t0 = time.time()
    n_workers = int(workers) if workers and workers > 0 else min(8, os.cpu_count() or 1)
    cs_eff = counter_strike or "all"
    pr_eff = promotion or "chu"
    rejection_stats: Counter = Counter()

    # Raw un-deduplicated candidates per split:
    # (split, dict_entry)
    raw_supervised: Dict[str, List[dict]] = {"train": [], "val": [], "eval": []}
    raw_near_miss: Dict[str, List[dict]] = {"train": [], "val": [], "eval": []}

    # --- Source 1: Natural mates from safe-random games ----------------------
    nat_games, nat_info = _collect_natural_safe_games(
        Path(start_archive) if start_archive else None,
        natural_games=natural_games,
        seed=seed,
        max_plies=ply_cap,
        val_frac=val_fraction,
        eval_frac=eval_fraction,
        gen_bin=Path(gen_bin),
        promotion=promotion,
        counter_strike=counter_strike,
        workers=n_workers,
    )

    nat_requests: List[Tuple[str, str, int, int, int, str, str]] = []
    nat_meta: Dict[str, dict] = {}
    for g, split in nat_games:
        gid = g["game_id"]
        moves = g["moves"]
        n_mv = len(moves)
        winner = int(g["result"])  # 1=sente, -1=gote
        init_sfen = g["initial_sfen"]
        init_stm = 0 if init_sfen.split()[1] == "b" else 1
        max_d = min(natural_max_back, n_mv)
        for d in range(1, max_d + 1):
            ply = n_mv - d
            stm = (init_stm + ply) % 2
            stm_is_winner = (stm == 0 and winner == 1) or (stm == 1 and winner == -1)
            mode = "attacker" if stm_is_winner else "defender"
            req_max = max_len if mode == "attacker" else max(1, max_len - 1)
            rid = f"nat|{gid}|d{d}"
            prefix = " ".join(moves[:ply])
            nat_requests.append((rid, mode, req_max, nodes, complete_nodes, init_sfen, prefix))
            nat_meta[rid] = {
                "split": split,
                "game_id": gid,
                "family_id": f"nat_{gid}",
                "source": "natural_safe",
                "synthetic": False,
                "distance_in_game": d,
                "root_sfen": init_sfen,
                "prefix_moves": moves[:ply],
            }

    nat_results = _run_verify_batch(
        nat_requests, Path(puzzlegen_bin), promotion, counter_strike, workers=n_workers
    )

    for rid, meta in nat_meta.items():
        r = nat_results.get(rid)
        if not r:
            rejection_stats["missing_verifier_output"] += 1
            continue
        split = meta["split"]
        st = r["status"]
        if st == "proven_win":
            pmask = 1.0 if r["solution_set_complete"] else 0.0
            entry = {
                "puzzle_id": f"pz_{rid.replace('|', '_')}",
                "split": split,
                "source": "natural_safe",
                "synthetic": False,
                "family_id": meta["family_id"],
                "game_id": meta["game_id"],
                "sfen": r["sfen"],
                "root_sfen": meta["root_sfen"],
                "prefix_moves": meta["prefix_moves"],
                "ply": int(r["ply"]),
                "stm": int(r["stm"]),
                "rep_count": int(r["rep_count"]),
                "outcome": "win",
                "wdl": [1.0, 0.0, 0.0],
                "plies": int(r["plies"]),
                "bound_type": r["bound_type"],
                "exact_shortest": bool(r["exact_shortest"]),
                "solution_set_complete": bool(r["solution_set_complete"]),
                "policy_mask": pmask,
                "solutions": list(r["solutions"]),
                "sample_pv": list(r["sample_pv"]),
                "att_royals": int(r["att_royals"]),
                "def_royals": int(r["def_royals"]),
                "legal_count": int(r["legal_count"]),
                "nodes_used": int(r["nodes_used"]),
                "used_solver_hint": bool(r.get("used_solver_hint", False)),
                "used_fallback": bool(r.get("used_fallback", False)),
            }
            raw_supervised[split].append(entry)
        elif st == "proven_loss":
            entry = {
                "puzzle_id": f"pz_{rid.replace('|', '_')}",
                "split": split,
                "source": "natural_safe",
                "synthetic": False,
                "family_id": meta["family_id"],
                "game_id": meta["game_id"],
                "sfen": r["sfen"],
                "root_sfen": meta["root_sfen"],
                "prefix_moves": meta["prefix_moves"],
                "ply": int(r["ply"]),
                "stm": int(r["stm"]),
                "rep_count": int(r["rep_count"]),
                "outcome": "loss",
                "wdl": [0.0, 0.0, 1.0],
                "plies": int(r["plies"]),
                "bound_type": r["bound_type"],
                "exact_shortest": bool(r["exact_shortest"]),
                "solution_set_complete": False,
                "policy_mask": 0.0,
                "solutions": [],
                "sample_pv": list(r["sample_pv"]),
                "att_royals": int(r["att_royals"]),
                "def_royals": int(r["def_royals"]),
                "legal_count": int(r["legal_count"]),
                "nodes_used": int(r["nodes_used"]),
                "used_solver_hint": False,
                "used_fallback": False,
            }
            raw_supervised[split].append(entry)
        elif st == "near_miss" or (
            st == "unknown_budget"
            and r.get("checking_moves")
            and int(r.get("disproved_up_to", 0)) >= min(3, max_len)
            and bool(r.get("solver_no_mate", False))
        ):
            raw_near_miss[split].append({
                "entry_id": f"nm_{rid.replace('|', '_')}",
                "split": split,
                "source": "natural_safe",
                "synthetic": False,
                "family_id": meta["family_id"],
                "game_id": meta["game_id"],
                "sfen": r["sfen"],
                "root_sfen": meta["root_sfen"],
                "prefix_moves": meta["prefix_moves"],
                "ply": int(r["ply"]),
                "stm": int(r["stm"]),
                "rep_count": int(r["rep_count"]),
                "checking_moves": list(r["checking_moves"]),
                "proof_max_plies": max_len,
                "disproved_up_to": int(r.get("disproved_up_to", 0)),
                "full_width_disproved": (st == "near_miss"),
                "att_royals": int(r["att_royals"]),
                "def_royals": int(r["def_royals"]),
                "legal_count": int(r["legal_count"]),
            })
        else:
            rejection_stats[f"natural_{r.get('reject_reason') or st}"] += 1

    # --- Source 2: Constructed setups (marked synthetic=True) ----------------
    # Split families BEFORE generating variations or extracting losing children!
    n_dmg_fam = constructed_families // 2
    n_syn_fam = constructed_families - n_dmg_fam
    const_requests: List[Tuple[str, str, int, int, int, str, str]] = []
    const_meta: Dict[str, dict] = {}

    if n_dmg_fam > 0:
        # Generate independent attack games (disjoint seed offset) as damage base families.
        dmg_games, _, _ = MSA._run_policy_games(
            "attack",
            seed=seed + 50_000_000,
            games=n_dmg_fam,
            max_plies=min(ply_cap, 600),
            gen_bin=Path(gen_bin),
            promotion=promotion,
            counter_strike=counter_strike,
            workers=n_workers,
        )
        dmg_splits = _assign_splits(
            len(dmg_games),
            seed=(seed + 29) * 0x9E3779B97F4A7C15,
            val_frac=val_fraction,
            eval_frac=eval_fraction,
        )
        plies_by_gid: Dict[str, List[int]] = {}
        for idx, g in enumerate(dmg_games):
            n_mv = len(g["moves"])
            if n_mv < 16:
                continue
            frng = random.Random(seed * 100003 + idx * 97 + 1)
            lo = min(10, n_mv - 6)
            hi = max(lo + 1, n_mv - 5)
            picks = [frng.randint(lo, hi - 1) for _ in range(min(3, constructed_reps))]
            plies_by_gid[g["game_id"]] = sorted(set(picks))
        replayed = _replay_game_sfens(
            dmg_games, plies_by_gid, Path(gen_bin), promotion, counter_strike
        )
        for idx, (g, split) in enumerate(zip(dmg_games, dmg_splits)):
            gid = g["game_id"]
            fam_id = f"const_dmg_{idx:05d}"
            frng = random.Random(seed * 100003 + idx * 97 + 17)
            base_sfens = [replayed[(gid, p)] for p in plies_by_gid.get(gid, []) if (gid, p) in replayed]
            if not base_sfens:
                continue
            for rep in range(constructed_reps):
                base_sf = base_sfens[rep % len(base_sfens)]
                cand_sf = _damage_varied(base_sf, frng)
                if not cand_sf:
                    rejection_stats["constructed_damage_skipped"] += 1
                    continue
                rid = f"cdmg|{idx:05d}|r{rep:03d}"
                const_requests.append((rid, "attacker", max_len, nodes, complete_nodes, cand_sf, ""))
                const_meta[rid] = {
                    "split": split,
                    "family_id": fam_id,
                    "game_id": None,
                    "source": "constructed",
                    "subtype": "damaged_game",
                    "synthetic": True,
                }

    if n_syn_fam > 0:
        syn_splits = _assign_splits(
            n_syn_fam,
            seed=(seed + 41) * 0x9E3779B97F4A7C15,
            val_frac=val_fraction,
            eval_frac=eval_fraction,
        )
        for idx, split in enumerate(syn_splits):
            fam_id = f"const_syn_{idx:05d}"
            frng = random.Random(seed * 200003 + idx * 131 + 7)
            for rep in range(constructed_reps):
                cand_sf = _generate_synthetic_board(frng)
                rid = f"csyn|{idx:05d}|r{rep:03d}"
                const_requests.append((rid, "attacker", max_len, nodes, complete_nodes, cand_sf, ""))
                const_meta[rid] = {
                    "split": split,
                    "family_id": fam_id,
                    "game_id": None,
                    "source": "constructed",
                    "subtype": "synthetic_tactical",
                    "synthetic": True,
                }

    const_results = _run_verify_batch(
        const_requests, Path(puzzlegen_bin), promotion, counter_strike, workers=n_workers
    )

    for rid, meta in const_meta.items():
        r = const_results.get(rid)
        if not r:
            rejection_stats["missing_verifier_output"] += 1
            continue
        split = meta["split"]
        st = r["status"]
        if st == "proven_win":
            pmask = 1.0 if r["solution_set_complete"] else 0.0
            entry = {
                "puzzle_id": f"pz_{rid.replace('|', '_')}",
                "split": split,
                "source": "constructed",
                "subtype": meta["subtype"],
                "synthetic": True,
                "family_id": meta["family_id"],
                "game_id": None,
                "sfen": r["sfen"],
                "root_sfen": r["sfen"],
                "prefix_moves": [],
                "ply": int(r["ply"]),
                "stm": int(r["stm"]),
                "rep_count": 0,
                "outcome": "win",
                "wdl": [1.0, 0.0, 0.0],
                "plies": int(r["plies"]),
                "bound_type": r["bound_type"],
                "exact_shortest": bool(r["exact_shortest"]),
                "solution_set_complete": bool(r["solution_set_complete"]),
                "policy_mask": pmask,
                "solutions": list(r["solutions"]),
                "sample_pv": list(r["sample_pv"]),
                "att_royals": int(r["att_royals"]),
                "def_royals": int(r["def_royals"]),
                "legal_count": int(r["legal_count"]),
                "nodes_used": int(r["nodes_used"]),
                "used_solver_hint": bool(r.get("used_solver_hint", False)),
                "used_fallback": bool(r.get("used_fallback", False)),
            }
            raw_supervised[split].append(entry)

            # Extract verified losing defender child into the SAME family & split!
            lc = r.get("losing_child")
            if lc is not None:
                child_pv = list(r["sample_pv"][1:]) if len(r["sample_pv"]) >= 2 else []
                loss_entry = {
                    "puzzle_id": f"pz_{rid.replace('|', '_')}_def",
                    "split": split,
                    "source": "constructed",
                    "subtype": meta["subtype"],
                    "synthetic": True,
                    "family_id": meta["family_id"],
                    "game_id": None,
                    "sfen": lc["sfen"],
                    "root_sfen": r["sfen"],
                    "prefix_moves": [lc["move"]],
                    "ply": int(r["ply"]) + 1,
                    "stm": int(lc["stm"]),
                    "rep_count": int(lc["rep_count"]),
                    "outcome": "loss",
                    "wdl": [0.0, 0.0, 1.0],
                    "plies": int(lc["plies"]),
                    "bound_type": lc["bound_type"],
                    "exact_shortest": (lc["bound_type"] == "exact"),
                    "solution_set_complete": False,
                    "policy_mask": 0.0,
                    "solutions": [],
                    "sample_pv": child_pv,
                    "att_royals": int(lc["att_royals"]),
                    "def_royals": int(lc["def_royals"]),
                    "legal_count": int(lc["legal_count"]),
                    "nodes_used": int(r["nodes_used"]),
                    "used_solver_hint": False,
                    "used_fallback": bool(r.get("used_fallback", False)),
                }
                raw_supervised[split].append(loss_entry)
        elif st == "near_miss" or (
            st == "unknown_budget"
            and r.get("checking_moves")
            and int(r.get("disproved_up_to", 0)) >= min(3, max_len)
            and bool(r.get("solver_no_mate", False))
        ):
            raw_near_miss[split].append({
                "entry_id": f"nm_{rid.replace('|', '_')}",
                "split": split,
                "source": "constructed",
                "subtype": meta["subtype"],
                "synthetic": True,
                "family_id": meta["family_id"],
                "game_id": None,
                "sfen": r["sfen"],
                "root_sfen": r["sfen"],
                "prefix_moves": [],
                "ply": int(r["ply"]),
                "stm": int(r["stm"]),
                "rep_count": 0,
                "checking_moves": list(r["checking_moves"]),
                "proof_max_plies": max_len,
                "disproved_up_to": int(r.get("disproved_up_to", 0)),
                "full_width_disproved": (st == "near_miss"),
                "att_royals": int(r["att_royals"]),
                "def_royals": int(r["def_royals"]),
                "legal_count": int(r["legal_count"]),
            })
        else:
            rejection_stats[f"constructed_{r.get('reject_reason') or st}"] += 1

    # --- Source 3 (optional): Existing game-derived positions ----------------
    gd_files: List[Path] = []
    for gd in games_dirs:
        gd_files.extend(sorted(Path(gd).rglob("game_*.json")))
    if gd_files and game_derived_positions > 0:
        gd_splits = _assign_splits(
            len(gd_files),
            seed=(seed + 73) * 0x9E3779B97F4A7C15,
            val_frac=val_fraction,
            eval_frac=eval_fraction,
        )
        gd_requests: List[Tuple[str, str, int, int, int, str, str]] = []
        gd_meta: Dict[str, dict] = {}
        gdrng = random.Random(seed * 300007 + 9)
        per_file = max(1, (game_derived_positions + len(gd_files) - 1) // len(gd_files))
        for fidx, (gf, split) in enumerate(zip(gd_files, gd_splits)):
            try:
                rec = json.loads(gf.read_text())
            except (json.JSONDecodeError, OSError):
                continue
            mv = rec.get("moves") or []
            if len(mv) < 6:
                continue
            init_sf = rec.get("initial") or "startpos"
            k_picks = sorted(gdrng.sample(range(1, len(mv)), min(per_file, len(mv) - 1)))
            for k in k_picks:
                rid = f"gd|{fidx:05d}|p{k}"
                gd_requests.append((rid, "attacker", max_len, nodes, complete_nodes, init_sf, " ".join(mv[:k])))
                gd_meta[rid] = {
                    "split": split,
                    "family_id": f"gd_{fidx:05d}",
                    "game_id": rec.get("game_id") or gf.stem,
                    "root_sfen": init_sf,
                    "prefix_moves": mv[:k],
                }
        gd_results = _run_verify_batch(
            gd_requests, Path(puzzlegen_bin), promotion, counter_strike, workers=n_workers
        )
        for rid, meta in gd_meta.items():
            r = gd_results.get(rid)
            if not r:
                continue
            split = meta["split"]
            st = r["status"]
            if st == "proven_win":
                pmask = 1.0 if r["solution_set_complete"] else 0.0
                raw_supervised[split].append({
                    "puzzle_id": f"pz_{rid.replace('|', '_')}",
                    "split": split,
                    "source": "game_derived",
                    "synthetic": False,
                    "family_id": meta["family_id"],
                    "game_id": meta["game_id"],
                    "sfen": r["sfen"],
                    "root_sfen": meta["root_sfen"],
                    "prefix_moves": meta["prefix_moves"],
                    "ply": int(r["ply"]),
                    "stm": int(r["stm"]),
                    "rep_count": int(r["rep_count"]),
                    "outcome": "win",
                    "wdl": [1.0, 0.0, 0.0],
                    "plies": int(r["plies"]),
                    "bound_type": r["bound_type"],
                    "exact_shortest": bool(r["exact_shortest"]),
                    "solution_set_complete": bool(r["solution_set_complete"]),
                    "policy_mask": pmask,
                    "solutions": list(r["solutions"]),
                    "sample_pv": list(r["sample_pv"]),
                    "att_royals": int(r["att_royals"]),
                    "def_royals": int(r["def_royals"]),
                    "legal_count": int(r["legal_count"]),
                    "nodes_used": int(r["nodes_used"]),
                    "used_solver_hint": bool(r.get("used_solver_hint", False)),
                    "used_fallback": bool(r.get("used_fallback", False)),
                })
            elif st == "near_miss":
                raw_near_miss[split].append({
                    "entry_id": f"nm_{rid.replace('|', '_')}",
                    "split": split,
                    "source": "game_derived",
                    "synthetic": False,
                    "family_id": meta["family_id"],
                    "game_id": meta["game_id"],
                    "sfen": r["sfen"],
                    "root_sfen": meta["root_sfen"],
                    "prefix_moves": meta["prefix_moves"],
                    "ply": int(r["ply"]),
                    "stm": int(r["stm"]),
                    "rep_count": int(r["rep_count"]),
                    "checking_moves": list(r["checking_moves"]),
                    "proof_max_plies": max_len,
                    "disproved_up_to": int(r.get("disproved_up_to", 0)),
                    "full_width_disproved": True,
                    "att_royals": int(r["att_royals"]),
                    "def_royals": int(r["def_royals"]),
                    "legal_count": int(r["legal_count"]),
                })
            else:
                rejection_stats[f"game_derived_{r.get('reject_reason') or st}"] += 1

    # --- Canonical deduplication across splits (eval > val > train) ----------
    # Held-out splits get priority so a colliding position is ALWAYS dropped
    # from train rather than leaking into eval/val.
    seen_sup_keys: Dict[str, str] = {}
    dedup_sup: Dict[str, List[dict]] = {"train": [], "val": [], "eval": []}
    for sp in ("eval", "val", "train"):
        for row in raw_supervised[sp]:
            ckey = canonical_position_key(row["sfen"], counter_strike=cs_eff, rep_count=row["rep_count"])
            prev_sp = seen_sup_keys.get(ckey)
            if prev_sp is not None:
                if prev_sp == sp:
                    rejection_stats["within_split_dedup"] += 1
                else:
                    rejection_stats["cross_split_dedup"] += 1
                continue
            seen_sup_keys[ckey] = sp
            row["canonical_key"] = ckey
            dedup_sup[sp].append(row)

    # Deduplicate near-miss positions against all supervised keys AND across near-miss splits.
    seen_nm_keys: Dict[str, str] = {}
    dedup_nm: Dict[str, List[dict]] = {"train": [], "val": [], "eval": []}
    for sp in ("eval", "val", "train"):
        for row in raw_near_miss[sp]:
            ckey = canonical_position_key(row["sfen"], counter_strike=cs_eff, rep_count=row["rep_count"])
            if ckey in seen_sup_keys:
                rejection_stats["near_miss_collides_supervised"] += 1
                continue
            prev_sp = seen_nm_keys.get(ckey)
            if prev_sp is not None:
                if prev_sp == sp:
                    rejection_stats["near_miss_within_split_dedup"] += 1
                else:
                    rejection_stats["near_miss_cross_split_dedup"] += 1
                continue
            seen_nm_keys[ckey] = sp
            row["canonical_key"] = ckey
            dedup_nm[sp].append(row)
        if max_near_miss_per_split > 0 and len(dedup_nm[sp]) > max_near_miss_per_split:
            nrng = random.Random(seed * 1009 + {"train": 1, "val": 2, "eval": 3}[sp])
            nrng.shuffle(dedup_nm[sp])
            rejection_stats["near_miss_cap"] += len(dedup_nm[sp]) - max_near_miss_per_split
            dedup_nm[sp] = dedup_nm[sp][:max_near_miss_per_split]

    # --- Class balance control per split -------------------------------------
    final_sup: Dict[str, List[dict]] = {}
    for sp_idx, sp in enumerate(("train", "val", "eval")):
        final_sup[sp] = _balance_split_rows(
            dedup_sup[sp],
            hanging_share=hanging_share,
            loss_share=loss_share,
            seed=seed * 400009 + sp_idx,
            rejection_stats=rejection_stats,
        )

    # --- Write outputs cleanly -----------------------------------------------
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    split_bytes: Dict[str, bytes] = {}
    nm_bytes: Dict[str, bytes] = {}

    for sp in ("train", "val", "eval"):
        sp_dir = out / sp
        sp_dir.mkdir(parents=True, exist_ok=True)
        # Remove stale game_puzzles_*.json if re-writing into same dir
        for old in sp_dir.glob("game_puzzles_*.json"):
            old.unlink()
        rows = final_sup[sp]
        jlines = [json.dumps(r, separators=(",", ":"), sort_keys=True) for r in rows]
        raw_b = ("\n".join(jlines) + ("\n" if jlines else "")).encode("utf-8")
        (sp_dir / "puzzles.jsonl").write_bytes(raw_b)
        split_bytes[sp] = raw_b

        # Write Buffer-compatible game_puzzles_XXXX.json shards (proven supervised rows ONLY).
        for shard_idx, i in enumerate(range(0, len(rows), 1000)):
            part = rows[i:i + 1000]
            samples = [
                sample_record(
                    r["sfen"],
                    r["solutions"] if r["solution_set_complete"] else [],
                    outcome=r["outcome"],
                    rep_count=r["rep_count"],
                    ply=r["ply"],
                    policy_mask=r["policy_mask"],
                    ply_cap=ply_cap,
                )
                for r in part
            ]
            rec = {
                "reason": "tsume",
                "split": sp,
                "result": 0,
                "initial": "",
                "moves": [],
                "samples": samples,
            }
            (sp_dir / f"game_puzzles_{shard_idx:04d}.json").write_text(json.dumps(rec))

    nm_dir = out / "near_miss"
    nm_dir.mkdir(parents=True, exist_ok=True)
    for sp in ("train", "val", "eval"):
        nlines = [json.dumps(r, separators=(",", ":"), sort_keys=True) for r in dedup_nm[sp]]
        raw_b = ("\n".join(nlines) + ("\n" if nlines else "")).encode("utf-8")
        (nm_dir / f"{sp}.jsonl").write_bytes(raw_b)
        nm_bytes[sp] = raw_b

    settings = {
        "schema_version": 2,
        "seed": int(seed),
        "promotion": pr_eff,
        "counter_strike": cs_eff,
        "ply_cap": int(ply_cap),
        "max_len": int(max_len),
        "nodes": int(nodes),
        "complete_nodes": int(complete_nodes),
        "natural_games": int(natural_games),
        "natural_max_back": int(natural_max_back),
        "constructed_families": int(constructed_families),
        "constructed_reps": int(constructed_reps),
        "val_fraction": float(val_fraction),
        "eval_fraction": float(eval_fraction),
        "hanging_share": float(hanging_share),
        "loss_share": float(loss_share),
        "start_archive_id": nat_info.get("archive_id", ""),
    }
    dataset_id = _compute_dataset_id(settings, split_bytes, nm_bytes)

    manifest = {
        "dataset_id": dataset_id,
        **settings,
        "synthetic_history_assumption": SYNTHETIC_HISTORY_ASSUMPTION,
        "plies_convention": (
            "Actual plies to termination including the final royal capture. "
            "One complete multi-leg Lion move counts as 1 ply. A conventional "
            "1-move mating threat (1-te tsume) takes 3 plies (threat + reply + capture)."
        ),
        "natural_source_info": nat_info,
        "splits": {sp: _summarize_split(final_sup[sp]) for sp in ("train", "val", "eval")},
        "near_miss": {
            sp: {
                "total": len(dedup_nm[sp]),
                "by_source": dict(sorted(Counter(r["source"] for r in dedup_nm[sp]).items())),
                "by_color": dict(sorted(Counter("sente" if r["stm"] == 0 else "gote" for r in dedup_nm[sp]).items())),
            }
            for sp in ("train", "val", "eval")
        },
        "rejection_stats": dict(sorted(rejection_stats.items())),
        "elapsed_seconds": round(time.time() - t0, 3),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def verify_puzzle_dataset(dataset_dir, gen_bin: Path = GEN) -> dict:
    """Verify dataset_id, split disjointness (families, games, canonical keys),
    near-miss separation, and replay every saved solution and PV through `./daishogi batch`."""
    d = Path(dataset_dir)
    manifest = json.loads((d / "manifest.json").read_text())
    settings_keys = (
        "schema_version", "seed", "promotion", "counter_strike", "ply_cap",
        "max_len", "nodes", "complete_nodes", "natural_games", "natural_max_back",
        "constructed_families", "constructed_reps", "val_fraction", "eval_fraction",
        "hanging_share", "loss_share", "start_archive_id",
    )
    settings = {k: manifest[k] for k in settings_keys}
    split_bytes = {sp: (d / sp / "puzzles.jsonl").read_bytes() for sp in ("train", "val", "eval")}
    nm_bytes = {sp: (d / "near_miss" / f"{sp}.jsonl").read_bytes() for sp in ("train", "val", "eval")}
    expected_id = _compute_dataset_id(settings, split_bytes, nm_bytes)
    if expected_id != manifest["dataset_id"]:
        raise RuntimeError(f"dataset_id mismatch: {manifest['dataset_id']} != {expected_id}")

    cs_eff = manifest.get("counter_strike", "all")
    pr_eff = manifest.get("promotion", "chu")
    fam_by_split: Dict[str, set] = {"train": set(), "val": set(), "eval": set()}
    game_by_split: Dict[str, set] = {"train": set(), "val": set(), "eval": set()}
    key_by_split: Dict[str, set] = {"train": set(), "val": set(), "eval": set()}
    all_sup_rows: List[dict] = []

    for sp in ("train", "val", "eval"):
        for line in split_bytes[sp].decode("utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r["split"] != sp:
                raise RuntimeError(f"row {r['puzzle_id']} split mismatch: {r['split']} != {sp}")
            if r["outcome"] not in ("win", "loss"):
                raise RuntimeError(f"row {r['puzzle_id']} has non-proven outcome {r['outcome']!r}")
            if r["outcome"] == "loss" and float(r["policy_mask"]) != 0.0:
                raise RuntimeError(f"losing row {r['puzzle_id']} must have policy_mask == 0")
            if not r["solution_set_complete"] and float(r["policy_mask"]) != 0.0:
                raise RuntimeError(f"incomplete row {r['puzzle_id']} must have policy_mask == 0")
            fam_by_split[sp].add(r["family_id"])
            if r.get("game_id"):
                game_by_split[sp].add(r["game_id"])
            ckey = canonical_position_key(r["sfen"], counter_strike=cs_eff, rep_count=r["rep_count"])
            key_by_split[sp].add(ckey)
            all_sup_rows.append(r)

    all_sup_keys = key_by_split["train"] | key_by_split["val"] | key_by_split["eval"]
    nm_key_by_split: Dict[str, set] = {"train": set(), "val": set(), "eval": set()}
    nm_count = 0
    for sp in ("train", "val", "eval"):
        for line in nm_bytes[sp].decode("utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            ckey = canonical_position_key(r["sfen"], counter_strike=cs_eff, rep_count=r["rep_count"])
            if ckey in all_sup_keys:
                raise RuntimeError(f"near-miss {r['entry_id']} collides with supervised puzzle")
            nm_key_by_split[sp].add(ckey)
            nm_count += 1

    for a_sp, b_sp in (("train", "val"), ("train", "eval"), ("val", "eval")):
        if fam_by_split[a_sp] & fam_by_split[b_sp]:
            raise RuntimeError(f"family leakage between {a_sp} and {b_sp}")
        if game_by_split[a_sp] & game_by_split[b_sp]:
            raise RuntimeError(f"game leakage between {a_sp} and {b_sp}")
        if key_by_split[a_sp] & key_by_split[b_sp]:
            raise RuntimeError(f"canonical position key leakage between {a_sp} and {b_sp}")
        if nm_key_by_split[a_sp] & nm_key_by_split[b_sp]:
            raise RuntimeError(f"near-miss key leakage between {a_sp} and {b_sp}")

    # Replay every saved PV and solution move through `./daishogi batch`.
    cmd = [str(gen_bin)]
    if cs_eff and cs_eff != "default":
        cmd += ["--counter-strike", cs_eff]
    if pr_eff and pr_eff != "default":
        cmd += ["--promotion", pr_eff]
    cmd.append("batch")

    pvs_replayed = 0
    sols_checked = 0
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        try:
            for r in all_sup_rows:
                prefix = r.get("prefix_moves") or []
                base_cmd = f"position sfen {r['root_sfen']}" + (
                    " moves " + " ".join(prefix) if prefix else ""
                )
                # Verify all recorded solution first moves are legal.
                for sm in r.get("solutions") or []:
                    proc.stdin.write(f"{base_cmd}\nmove {sm}\n")
                    proc.stdin.flush()
                    ok = proc.stdout.readline().strip()
                    if ok != "ok":
                        raise RuntimeError(f"{r['puzzle_id']}: solution move {sm} illegal ({ok})")
                    sols_checked += 1
                # Replay full sample_pv and check exact terminal winner!
                pv = r.get("sample_pv") or []
                if pv:
                    all_mv = list(prefix) + list(pv)
                    proc.stdin.write(
                        f"position sfen {r['root_sfen']} moves {' '.join(all_mv)}\nstatus\n"
                    )
                    proc.stdin.flush()
                    st = proc.stdout.readline().strip()
                    stm = int(r["stm"])
                    want_sente = (stm == 0 and r["outcome"] == "win") or (stm == 1 and r["outcome"] == "loss")
                    want_prefix = "status win sente " if want_sente else "status win gote "
                    if not st.startswith(want_prefix):
                        raise RuntimeError(
                            f"{r['puzzle_id']}: PV ended with {st!r}, expected {want_prefix}..."
                        )
                    pvs_replayed += 1
            proc.stdin.write("quit\n")
            proc.stdin.flush()
            proc.wait(timeout=30)
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=10)

    return {
        "dataset_id": manifest["dataset_id"],
        "supervised_checked": len(all_sup_rows),
        "near_miss_checked": nm_count,
        "pvs_replayed": pvs_replayed,
        "solution_moves_checked": sols_checked,
        "disjoint_splits": True,
    }


def _run_legacy_main(a, ap):
    """Original make_puzzles.py behavior when --iters is provided."""
    if not PUZZLEGEN.exists():
        ap.error(f"{PUZZLEGEN} missing: run make tools/puzzlegen")
    iters = tuple(int(x) for x in a.iters.split("-"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    want_mates = a.count if a.contrast else int(a.count * (1 - a.hanging_share))
    want_hang = 0 if a.contrast else a.count - want_mates
    mates, hanging, seen, cands = [], [], set(), 0
    rnd = 0
    with mp.Pool(a.procs) as pool:
        while len(mates) < want_mates:
            sources = sample_sources(Path(a.games), iters, 4000, a.seed * 1000 + rnd)
            chunks = [(sources[i::a.procs], a.seed * 100003 + rnd * 97 + i, a.reps, a.max_len,
                       bool(a.contrast)) for i in range(a.procs)]
            for n, rows in pool.imap_unordered(solve_chunk, chunks):
                cands += n
                for sfen, length, _nodes, _legal, sol in rows:
                    board = sfen.rsplit(" ", 1)[0]
                    if board in seen:
                        continue
                    seen.add(board)
                    (hanging if length == "1" else mates).append((sfen, int(length), sol.split()))
            rnd += 1
            print(f"[puzzles] round {rnd}: {cands} candidates, {len(mates)} mates, "
                  f"{len(hanging)} hanging royals", flush=True)
    rng = random.Random(a.seed)
    if a.contrast:
        rng.shuffle(mates)
        mates = mates[:a.count]
        server, port = start_server(a.contrast)
        try:
            with mp.Pool(a.procs) as pool:
                jobs = [([m[0] for m in mates[i::a.procs]], port, a.label_sims) for i in range(a.procs)]
                labelled = [x for part in pool.map(label_chunk, jobs) for x in part]
        finally:
            server.kill()
        for i in range(0, len(labelled), 1000):
            part = labelled[i:i + 1000]
            rec = dict(reason="contrast", result=0, initial="", moves=[],
                       samples=[contrast_record(s, q, b) for s, q, b in part])
            (out / f"game_contrast_{i // 1000:04d}.json").write_text(json.dumps(rec))
        checks = {m[0]: m[2] for m in mates}
        with open(out / "contrast.tsv", "w") as f:
            for s, q, b in labelled:
                f.write(f"{s}\t0\t0\t0\t{' '.join(checks[s])}\t{q:.4f}\n")
        qs = sorted(q for _, q, _ in labelled)
        print(f"[puzzles] wrote {len(labelled)} contrast positions to {out} "
              f"(search root score median {qs[len(qs) // 2]:.3f}, "
              f"10%/90% {qs[len(qs) // 10]:.3f}/{qs[9 * len(qs) // 10]:.3f})")
        return
    rng.shuffle(hanging)
    chosen = mates[:want_mates] + hanging[:want_hang]
    rng.shuffle(chosen)
    lengths = {}
    for i in range(0, len(chosen), 1000):
        part = chosen[i:i + 1000]
        rec = dict(reason="puzzle", result=0, initial="", moves=[],
                   samples=[sample_record(s, sol) for s, _, sol in part])
        (out / f"game_puzzles_{i // 1000:04d}.json").write_text(json.dumps(rec))
        for _, length, _ in part:
            lengths[length] = lengths.get(length, 0) + 1
    with open(out / "puzzles.tsv", "w") as f:
        for s, length, sol in chosen:
            f.write(f"{s}\t{length}\t0\t0\t{' '.join(sol)}\n")
    print(f"[puzzles] wrote {len(chosen)} puzzles to {out} "
          f"(by length: {dict(sorted(lengths.items()))}; {cands} candidates)")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    # Verified offline dataset options (Stage 1)
    ap.add_argument("--out", default="", help="output puzzle dataset directory")
    ap.add_argument("--verify", default="", help="verify an existing puzzle dataset directory")
    ap.add_argument("--verify-after", action="store_true",
                    help="verify the generated dataset by replaying PVs and checking splits")
    ap.add_argument("--offline", action="store_true",
                    help="explicitly run offline verified puzzle dataset generation")
    ap.add_argument("--start-archive", default="",
                    help="existing start archive dir (natural safe mates reuse its train/val split)")
    ap.add_argument("--natural-games", type=int, default=80,
                    help="offline safe-policy games to attempt if --start-archive is not given")
    ap.add_argument("--natural-max-back", type=int, default=9,
                    help="max plies before end to search in natural safe-random games")
    ap.add_argument("--constructed-families", type=int, default=60,
                    help="number of independent constructed puzzle families (split before variations)")
    ap.add_argument("--constructed-reps", type=int, default=8,
                    help="candidate variations per constructed family")
    ap.add_argument("--games-dirs", nargs="*", default=[],
                    help="optional existing game directories as an additional game-derived source")
    ap.add_argument("--game-derived-positions", type=int, default=0,
                    help="number of game-derived positions to verify when --games-dirs is given")
    ap.add_argument("--max-len", type=int, default=7,
                    help="max actual plies to termination including final capture (default 7)")
    ap.add_argument("--nodes", type=int, default=100000,
                    help="proof search node budget per position")
    ap.add_argument("--complete-nodes", type=int, default=50000,
                    help="extra node budget to prove shortest solution set complete")
    ap.add_argument("--val-fraction", type=float, default=0.2)
    ap.add_argument("--eval-fraction", type=float, default=0.2)
    ap.add_argument("--hanging-share", type=float, default=0.25,
                    help="max share of 1-ply hanging wins among winning puzzles")
    ap.add_argument("--loss-share", type=float, default=0.35,
                    help="max share of proven losing defender examples among supervised puzzles")
    ap.add_argument("--max-near-miss-per-split", type=int, default=2000)
    ap.add_argument("--ply-cap", type=int, default=E.PLY_CAP)
    ap.add_argument("--promotion", choices=["chu", "honshogi"], default="")
    ap.add_argument("--counter-strike", choices=["all", "lishogi", "jcsa"], default="")
    ap.add_argument("--workers", type=int, default=0,
                    help="parallel workers for deterministic verification (0 = auto up to 8)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--gen", default=str(GEN))
    ap.add_argument("--puzzlegen", default=str(PUZZLEGEN))
    # Legacy options (preserved for backward compatibility)
    ap.add_argument("--games", default=str(ROOT / "az/data/run3/games"))
    ap.add_argument("--iters", default="", help="legacy mode: source iterations, e.g. 50-76")
    ap.add_argument("--count", type=int, default=20000)
    ap.add_argument("--reps", type=int, default=20, help="legacy mode: candidates per source position")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--contrast", default="", metavar="CHECKPOINT",
                    help="legacy mode: write search-labelled contrast positions (NOT proven)")
    ap.add_argument("--label-sims", type=int, default=256)
    a = ap.parse_args()

    if a.verify:
        res = verify_puzzle_dataset(a.verify, gen_bin=Path(a.gen))
        print(json.dumps(res, indent=2))
        return 0
    if not a.out:
        ap.error("--out is required unless --verify is given")
    if a.iters:
        _run_legacy_main(a, ap)
        return 0

    manifest = build_verified_dataset(
        a.out,
        seed=a.seed,
        start_archive=a.start_archive or None,
        natural_games=a.natural_games,
        natural_max_back=a.natural_max_back,
        constructed_families=a.constructed_families,
        constructed_reps=a.constructed_reps,
        games_dirs=a.games_dirs,
        game_derived_positions=a.game_derived_positions,
        max_len=a.max_len,
        nodes=a.nodes,
        complete_nodes=a.complete_nodes,
        val_fraction=a.val_fraction,
        eval_fraction=a.eval_fraction,
        hanging_share=a.hanging_share,
        loss_share=a.loss_share,
        max_near_miss_per_split=a.max_near_miss_per_split,
        ply_cap=a.ply_cap,
        promotion=a.promotion,
        counter_strike=a.counter_strike,
        workers=a.workers,
        gen_bin=Path(a.gen),
        puzzlegen_bin=Path(a.puzzlegen),
    )
    print(f"[puzzles] wrote verified dataset {a.out} (dataset_id={manifest['dataset_id'][:16]}, "
          f"{manifest['elapsed_seconds']:.2f}s)")
    for sp in ("train", "val", "eval"):
        s = manifest["splits"][sp]
        nm = manifest["near_miss"][sp]
        print(f"  [{sp}] supervised={s['total']} outcomes={s['by_outcome']} "
              f"depths={s['by_depth']} sources={s['by_source']} "
              f"near_miss={nm['total']}")
    if a.verify_after:
        vres = verify_puzzle_dataset(a.out, gen_bin=Path(a.gen))
        print(f"[puzzles] verified: {vres['supervised_checked']} supervised, "
              f"{vres['near_miss_checked']} near-miss, "
              f"{vres['pvs_replayed']} PVs replayed, "
              f"{vres['solution_moves_checked']} solution moves OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
