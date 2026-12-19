"""Tests for Session 1b Stage 1: --policy uniform|attack|safe in ./daishogi play
and royal-status in ./daishogi batch."""
import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GEN = ROOT / "daishogi"


def parse_games(stdout: str):
    lines = stdout.splitlines()
    games = []
    i = 0
    while i < len(lines):
        if lines[i].startswith("game "):
            hdr = lines[i]
            sfen = moves = final = ending = None
            j = i + 1
            while j < len(lines) and not lines[j].startswith("game ") and not lines[j].startswith("summary:"):
                cur = lines[j].strip()
                if cur.startswith("sfen "):
                    sfen = cur[5:].strip()
                elif cur.startswith("moves "):
                    moves = cur[6:].strip().split()
                elif cur == "moves":
                    moves = []
                elif cur.startswith("final "):
                    final = cur[6:].strip()
                elif cur.startswith("ending "):
                    ending = cur[7:].strip()
                j += 1
            games.append(dict(header=hdr, sfen=sfen, moves=moves or [], final=final, ending=ending))
            i = j
        else:
            i += 1
    return games


def parse_royal_status(line: str):
    m = re.match(r"^royal-status capture=(\d+) safe_moves=(\d+) legal_moves=(\d+)$", line.strip())
    if not m:
        raise RuntimeError(f"unexpected royal-status output: {line!r}")
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


class PlayPolicyTest(unittest.TestCase):
    def test_uniform_default_and_explicit_identical(self):
        r1 = subprocess.run(
            [str(GEN), "play", "--seed", "1", "--games", "5"],
            capture_output=True, text=True, check=True,
        )
        r2 = subprocess.run(
            [str(GEN), "play", "--policy", "uniform", "--seed", "1", "--games", "5"],
            capture_output=True, text=True, check=True,
        )
        self.assertEqual(r1.stdout, r2.stdout)
        self.assertNotIn("ending policy=", r1.stdout)
        self.assertNotIn("loser_no_safe_d2", r1.stdout)
        bad = subprocess.run(
            [str(GEN), "play", "--policy", "bogus", "--games", "1"],
            capture_output=True, text=True,
        )
        self.assertNotEqual(bad.returncode, 0)

    def test_attack_ends_at_first_capturable_royal(self):
        r1 = subprocess.run(
            [str(GEN), "play", "--policy", "attack", "--seed", "1", "--games", "20"],
            capture_output=True, text=True, check=True,
        )
        r2 = subprocess.run(
            [str(GEN), "play", "--policy", "attack", "--seed", "1", "--games", "20"],
            capture_output=True, text=True, check=True,
        )
        self.assertEqual(r1.stdout, r2.stdout)
        games = parse_games(r1.stdout)
        self.assertEqual(len(games), 20)

        # Replay every ply of every game: capture must be 0 for all plies < T-1 and 1 at T-1.
        with subprocess.Popen(
            [str(GEN), "batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
        ) as proc:
            try:
                for g in games:
                    self.assertIn("all enemy royals captured", g["header"])
                    self.assertIn("policy=attack", g["ending"])
                    moves = g["moves"]
                    self.assertGreater(len(moves), 0)
                    proc.stdin.write(f"position sfen {g['sfen']}\n")
                    for ply, mv in enumerate(moves):
                        proc.stdin.write("royal-status\n")
                        proc.stdin.flush()
                        cap, _, legal = parse_royal_status(proc.stdout.readline())
                        self.assertGreater(legal, 0)
                        if ply < len(moves) - 1:
                            self.assertEqual(
                                cap, 0,
                                f"attack missed immediate capture at ply {ply}/{len(moves)}: {g['header']}",
                            )
                        else:
                            self.assertEqual(cap, 1, f"final ply must have royal capture: {g['header']}")
                        proc.stdin.write(f"move {mv}\n")
                        proc.stdin.flush()
                        self.assertEqual(proc.stdout.readline().strip(), "ok")
                    proc.stdin.write("status\n")
                    proc.stdin.flush()
                    st = proc.stdout.readline().strip()
                    self.assertTrue(st.endswith(" royals"), st)
                proc.stdin.write("quit\n")
                proc.stdin.flush()
                proc.wait(timeout=30)
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=10)

    def test_safe_never_hangs_and_only_ends_in_true_mates(self):
        # 60 seeded games with max-plies 1500 yields multiple mate games plus long cutoff games.
        r1 = subprocess.run(
            [str(GEN), "play", "--policy", "safe", "--seed", "1", "--games", "60", "--max-plies", "1500"],
            capture_output=True, text=True, check=True,
        )
        # Determinism check on first 5 games
        r_det1 = subprocess.run(
            [str(GEN), "play", "--policy", "safe", "--seed", "1", "--games", "5", "--max-plies", "400"],
            capture_output=True, text=True, check=True,
        )
        r_det2 = subprocess.run(
            [str(GEN), "play", "--policy", "safe", "--seed", "1", "--games", "5", "--max-plies", "400"],
            capture_output=True, text=True, check=True,
        )
        self.assertEqual(r_det1.stdout, r_det2.stdout)

        games = parse_games(r1.stdout)
        self.assertEqual(len(games), 60)
        mate_games = [g for g in games if "all enemy royals captured" in g["header"]]
        self.assertGreaterEqual(len(mate_games), 3, "expected at least 3 mate games in 60 safe games")

        # Verify ALL mate games AND 5 cutoff games move-by-move in the engine.
        cutoff_games = [g for g in games if "cutoff" in g["header"]][:5]
        with subprocess.Popen(
            [str(GEN), "batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
        ) as proc:
            try:
                for g in mate_games:
                    self.assertIn("[loser_no_safe_d2=true]", g["header"])
                    self.assertEqual(g["ending"], "policy=safe true_mate=1 loser_no_safe_d2=1")
                    moves = g["moves"]
                    n = len(moves)
                    self.assertGreaterEqual(n, 3)
                    proc.stdin.write(f"position sfen {g['sfen']}\n")
                    for ply, mv in enumerate(moves):
                        # Only need full royal-status at every ply to prove:
                        # - capture == 0 before ply n-1 (meaning mover at ply-1 NEVER hung royal!)
                        # - at d=2 (ply n-2), capture == 0 and safe_moves == 0 (true mate!)
                        # - at d=1 (ply n-1), capture == 1
                        proc.stdin.write("royal-status\n")
                        proc.stdin.flush()
                        cap, safe, legal = parse_royal_status(proc.stdout.readline())
                        self.assertGreater(legal, 0)
                        if ply < n - 1:
                            self.assertEqual(cap, 0, f"hanging royal or missed capture at ply {ply}/{n}")
                        if ply == n - 2:
                            self.assertEqual(safe, 0, f"loser had a safe move at d=2: {g['header']}")
                        if ply == n - 1:
                            self.assertEqual(cap, 1, f"final ply must capture last royal: {g['header']}")
                        proc.stdin.write(f"move {mv}\n")
                        proc.stdin.flush()
                        self.assertEqual(proc.stdout.readline().strip(), "ok")

                # Cutoff games: capture must be 0 at every ply (neither side ever hung a royal).
                for g in cutoff_games:
                    moves = g["moves"]
                    proc.stdin.write(f"position sfen {g['sfen']}\n")
                    for ply, mv in enumerate(moves[:200]):  # first 200 plies + last 50 plies
                        proc.stdin.write("royal-status\n")
                        proc.stdin.flush()
                        cap, _, _ = parse_royal_status(proc.stdout.readline())
                        self.assertEqual(cap, 0, f"cutoff game had royal capture at ply {ply}")
                        proc.stdin.write(f"move {mv}\n")
                        proc.stdin.flush()
                        self.assertEqual(proc.stdout.readline().strip(), "ok")
                proc.stdin.write("quit\n")
                proc.stdin.flush()
                proc.wait(timeout=30)
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=10)


if __name__ == "__main__":
    unittest.main()
