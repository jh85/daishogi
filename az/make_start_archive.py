#!/usr/bin/env python3
"""Build a deterministic backward-start archive from decisive random games.

Runs `./daishogi play --seed S --games G`, keeps games ending in a royal
capture, splits by source game into `train` and `val` (held-out) BEFORE
deriving positions, and writes:
  - manifest.json  (settings, counts, and deterministic archive_id)
  - games.jsonl    (full start SFEN + move list per source game)
  - entries.jsonl  (positions d = 1..D_max plies before the final capture)

No trained network is required. Only `train`-split entries may be sampled
as self-play starts; `val`-split games feed the distance probe.

Example:
  python az/make_start_archive.py --out az/data/archive_s1 --seed 1 --games 200 --d-max 256
  python az/make_start_archive.py --verify az/data/archive_s1
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from start_archive import compute_archive_id, load_archive_games, read_archive_manifest  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
GEN = ROOT / "daishogi"

GAME_RE = re.compile(
    r"^game\s+(\d+)\s+seed\s+(\d+):\s+(sente|gote)\s+wins\s+\(all enemy royals captured\)\s+after\s+(\d+)\s+plies$"
)


def parse_play_output(stdout: str):
    """Parse `./daishogi play` stdout into a list of decisive royal-capture games."""
    lines = stdout.splitlines()
    games = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("game "):
            m = GAME_RE.match(line)
            sfen = moves_line = final_sfen = None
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
                j += 1
            if m and sfen is not None and moves_line is not None and final_sfen is not None:
                seed = int(m.group(2))
                winner = 1 if m.group(3) == "sente" else -1
                plies = int(m.group(4))
                moves = moves_line.split() if moves_line else []
                if len(moves) != plies:
                    raise RuntimeError(
                        f"seed {seed}: header plies {plies} != parsed moves {len(moves)}"
                    )
                if plies > 0:
                    games.append({
                        "game_id": f"random_s{seed}",
                        "source": "random",
                        "seed": seed,
                        "initial_sfen": sfen,
                        "moves": moves,
                        "length": plies,
                        "result": winner,
                        "reason": "royals",
                        "final_sfen": final_sfen,
                    })
            i = j
        else:
            i += 1
    return games


def build_archive(
    out_dir,
    seed: int = 1,
    games: int = 200,
    d_max: int = 256,
    val_fraction: float = 0.2,
    gen_bin=GEN,
    promotion: str = "",
    counter_strike: str = "",
    max_plies: int = 0,
):
    if games <= 0:
        raise ValueError("--games must be positive")
    if d_max <= 0:
        raise ValueError("--d-max must be positive")
    if not (0.0 <= val_fraction < 1.0):
        raise ValueError("--val-fraction must be in [0, 1)")

    cmd = [str(gen_bin)]
    if counter_strike:
        cmd += ["--counter-strike", counter_strike]
    if promotion:
        cmd += ["--promotion", promotion]
    cmd += ["play", "--seed", str(seed), "--games", str(games)]
    if max_plies > 0:
        cmd += ["--max-plies", str(max_plies)]

    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    decisive = parse_play_output(proc.stdout)
    if not decisive:
        raise RuntimeError(f"no decisive royal-capture games produced by {' '.join(cmd)}")

    # Split deterministically by source game BEFORE deriving any position entries.
    n = len(decisive)
    if val_fraction > 0.0 and n >= 2:
        n_val = max(1, min(n - 1, int(round(n * val_fraction))))
    else:
        n_val = 0
    rng = np.random.default_rng((int(seed) * 0x9E3779B97F4A7C15) & ((1 << 64) - 1))
    order = rng.permutation(n)
    val_indices = set(int(x) for x in order[:n_val])

    games_lines = []
    entries_lines = []
    n_train_games = n_val_games = 0
    n_train_entries = n_val_entries = 0

    for idx, g in enumerate(decisive):
        split = "val" if idx in val_indices else "train"
        g["split"] = split
        if split == "train":
            n_train_games += 1
        else:
            n_val_games += 1
        games_lines.append(json.dumps(g, separators=(",", ":"), sort_keys=True))

        init_stm = 0 if g["initial_sfen"].split()[1] == "b" else 1
        max_d = min(d_max, g["length"])
        for d in range(1, max_d + 1):
            ply = g["length"] - d
            stm = (init_stm + ply) % 2
            entry = {
                "entry_id": f"{g['game_id']}_d{d}",
                "game_id": g["game_id"],
                "source": "random",
                "distance": d,
                "ply": ply,
                "stm": stm,
                "winner": g["result"],
                "split": split,
                "seed": g["seed"],
            }
            entries_lines.append(json.dumps(entry, separators=(",", ":"), sort_keys=True))
            if split == "train":
                n_train_entries += 1
            else:
                n_val_entries += 1

    games_bytes = ("\n".join(games_lines) + "\n").encode("utf-8")
    entries_bytes = ("\n".join(entries_lines) + "\n").encode("utf-8")

    settings = {
        "schema_version": 1,
        "seed": int(seed),
        "games_requested": int(games),
        "d_max": int(d_max),
        "val_fraction": float(val_fraction),
        "promotion": promotion or "default",
        "counter_strike": counter_strike or "default",
        "max_plies": int(max_plies),
        "sources": ["random"],
    }
    archive_id = compute_archive_id(settings, games_bytes, entries_bytes)

    manifest = {
        "archive_id": archive_id,
        **settings,
        "counts": {
            "decisive_games": len(decisive),
            "train_games": n_train_games,
            "val_games": n_val_games,
            "train_entries": n_train_entries,
            "val_entries": n_val_entries,
        },
        "lengths": {
            "min": min(g["length"] for g in decisive),
            "median": float(np.median([g["length"] for g in decisive])),
            "mean": float(np.mean([g["length"] for g in decisive])),
            "max": max(g["length"] for g in decisive),
        },
    }

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "games.jsonl").write_bytes(games_bytes)
    (out / "entries.jsonl").write_bytes(entries_bytes)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def verify_archive(archive_dir, gen_bin=GEN, max_replay_games: int = 0) -> dict:
    """Verify archive integrity, archive_id, train/val game disjointness, and
    exact move replay through `./daishogi batch`."""
    d = Path(archive_dir)
    manifest = read_archive_manifest(d)
    games_bytes = (d / "games.jsonl").read_bytes()
    entries_bytes = (d / "entries.jsonl").read_bytes()
    settings = {
        k: manifest[k]
        for k in (
            "schema_version", "seed", "games_requested", "d_max",
            "val_fraction", "promotion", "counter_strike", "max_plies", "sources",
        )
    }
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

    # Verify entries match their games and never cross splits.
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
            entry_count += 1

    # Replay games through `./daishogi batch`.
    cmd = [str(gen_bin)]
    if manifest.get("counter_strike") not in (None, "", "default"):
        cmd += ["--counter-strike", manifest["counter_strike"]]
    if manifest.get("promotion") not in (None, "", "default"):
        cmd += ["--promotion", manifest["promotion"]]
    cmd.append("batch")

    to_check = games[:max_replay_games] if max_replay_games > 0 else games
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        try:
            for g in to_check:
                proc.stdin.write(
                    f"position sfen {g['initial_sfen']} moves {' '.join(g['moves'])}\n"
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
        "games_verified": len(to_check),
        "entries_checked": entry_count,
        "train_games": len(train_ids),
        "val_games": len(val_ids),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="", help="output archive directory")
    ap.add_argument("--verify", default="", help="verify an existing archive directory")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--d-max", type=int, default=256)
    ap.add_argument("--val-fraction", type=float, default=0.2)
    ap.add_argument("--max-plies", type=int, default=0,
                    help="optional cutoff passed to daishogi play (0 = no cutoff)")
    ap.add_argument("--gen", default=str(GEN))
    ap.add_argument("--promotion", choices=["chu", "honshogi"], default="")
    ap.add_argument("--counter-strike", choices=["all", "lishogi", "jcsa"], default="")
    ap.add_argument("--verify-after", action="store_true",
                    help="replay and verify the newly generated archive")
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
    )
    print(f"[archive] wrote {a.out}: archive_id={manifest['archive_id'][:16]} "
          f"games={manifest['counts']['decisive_games']} "
          f"(train={manifest['counts']['train_games']}, val={manifest['counts']['val_games']}) "
          f"entries={manifest['counts']['train_entries']}+{manifest['counts']['val_entries']}")
    if a.verify_after:
        res = verify_archive(a.out, gen_bin=a.gen)
        print(f"[archive] verified {res['games_verified']} games, {res['entries_checked']} entries OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
