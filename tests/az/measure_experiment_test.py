"""Tests for Stage 4: distance probe, strength evaluation, self-play breakdown,
pooled evaluation probe, accounting, paired differences, and CSV/JSON export."""
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "az"))
import measure_experiment as ME  # noqa: E402


class SelfplayDiagnosticsUnitTest(unittest.TestCase):
    def test_first_ply_le3_median_and_start_stm_win_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            rdir = Path(tmp) / "run"
            gdir = rdir / "games" / "iter_000000"
            gdir.mkdir(parents=True)
            # 4 games from backward / safe / d=2:
            #   g0: 1 ply, stm=0 wins (res=1)   -> ply1, le3, stm_win
            #   g1: 2 plies, stm=0 loses (res=-1) -> le3, opp_win
            #   g2: 3 plies, stm=1 wins (res=-1)  -> le3, stm_win
            #   g3: 20 plies, truncated           -> not decisive
            games = [
                ("game_0.json", 1, 0, 1, False, "royals"),
                ("game_1.json", 2, 0, -1, False, "royals"),
                ("game_2.json", 3, 1, -1, False, "royals"),
                ("game_3.json", 20, 1, 0, True, "game_plies"),
            ]
            for name, n_m, stm0, res, trunc, reason in games:
                rec = {
                    "initial": "15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 " + ("b" if stm0 == 0 else "w") + " - 1",
                    "moves": ["1k1j"] * n_m,
                    "result": res,
                    "truncated": trunc,
                    "reason": reason,
                    "start_ply": 100,
                    "start": {"mode": "backward", "source": "safe", "distance": 2},
                    "samples": [{"ply": 100, "stm": stm0}],
                }
                (gdir / name).write_text(json.dumps(rec))
            sp = ME.analyze_run_selfplay(rdir)
            self.assertEqual(len(sp["by_source_distance"]), 1)
            row = sp["by_source_distance"][0]
            self.assertEqual(row["games"], 4)
            self.assertEqual(row["decisive"], 3)
            self.assertAlmostEqual(row["decided_ply1_rate"], 0.25)
            self.assertAlmostEqual(row["decided_le3_rate"], 0.75)
            self.assertAlmostEqual(row["mean_plies_after_start"], 6.5)
            self.assertAlmostEqual(row["median_plies_after_start"], 2.5)
            self.assertEqual(row["start_stm_wins"], 2)
            self.assertEqual(row["start_opp_wins"], 1)
            self.assertAlmostEqual(row["start_stm_win_share"], 2 / 3, places=5)


class MeasureExperimentTest(unittest.TestCase):
    def test_end_to_end_measure_and_summarize(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Run A, C, A-initial for 1 tiny iteration on CPU, then measure & summarize.
            cmd = [
                sys.executable, str(ROOT / "az/experiment.py"),
                "--exp-dir", tmp, "--runs", "A", "C", "A-initial", "--seeds", "1",
                "--smoke", "--cpu",
                "--d-model", "16", "--blocks", "1", "--heads", "4",
                "--workers", "2", "--games", "2", "--sims", "4", "--batch", "4",
                "--train-steps", "2", "--train-batch", "4", "--iterations", "1",
                "--ply-cap", "24", "--game-plies", "10", "--skip-plies", "0",
                "--archive-sources", "safe,attack,uniform",
                "--archive-safe-games", "60", "--archive-attack-games", "8",
                "--archive-uniform-games", "6", "--archive-d-max", "16",
                "--start-d0", "4", "--start-d-max", "8", "--start-ramp-iters", "2",
            ]
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
            self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-2000:])

            mcmd = [
                sys.executable, str(ROOT / "az/measure_experiment.py"),
                "--exp-dir", tmp, "--eval-games", "2", "--eval-sims", "4",
                "--eval-batch", "4", "--eval-mate-nodes", "100",
                "--eval-probe-depth", "2", "--eval-probe-nodes", "100",
                "--cpu",
            ]
            rm = subprocess.run(mcmd, capture_output=True, text=True, timeout=240)
            self.assertEqual(rm.returncode, 0, rm.stdout[-2000:] + rm.stderr[-2000:])

            sdir = Path(tmp) / "summary"
            summary = json.loads((sdir / "summary.json").read_text())
            # Archive generation time reported separately
            self.assertIn("archive_generation_seconds", summary["experiment"])
            # Primary probe is held-out safe mate games (exact at d <= 3); uniform probe NOT built by default
            self.assertEqual(summary["probes"]["primary_probe"], "safe_probe")
            self.assertEqual(summary["probes"]["safe_probe"]["exact_labels_up_to_d"], 3)
            self.assertGreater(summary["probes"]["safe_probe"]["positions"], 0)
            self.assertNotIn("uniform_probe", summary["probes"])
            self.assertFalse((sdir / "uniform_probe.csv").exists())
            # Check iteration 0 (completed_iters=0) AND iteration 1 (completed_iters=1) included
            iters_seen = sorted(set(x["completed_iters"] for x in summary["safe_probe_results"]))
            self.assertEqual(iters_seen, [0, 1])
            # Both solver OFF and ON strength results recorded
            solvers_seen = sorted(set(x["solver"] for x in summary["strength_results"]))
            self.assertEqual(solvers_seen, ["off", "on"])
            # Paired differences between start modes (A - A-initial) and targets (C - A)
            comps = set(x["comparison"] for x in summary["paired_differences"])
            self.assertIn("A - A-initial", comps)
            self.assertIn("C - A", comps)
            # All 7 primary CSVs exist and are valid CSV
            for fname in (
                "runs_per_seed.csv", "selfplay_by_iter.csv",
                "selfplay_by_source_distance.csv", "safe_probe.csv",
                "eval_probe.csv", "strength.csv", "paired_differences.csv",
            ):
                p = sdir / fname
                self.assertTrue(p.exists(), fname)
                with open(p, "r", encoding="utf-8") as f:
                    list(csv.reader(f))

            # Opt-in --include-uniform-probe builds and reports uniform_probe.csv
            rm2 = subprocess.run(
                mcmd + ["--include-uniform-probe"],
                capture_output=True, text=True, timeout=240,
            )
            self.assertEqual(rm2.returncode, 0, rm2.stdout[-2000:] + rm2.stderr[-2000:])
            summary2 = json.loads((sdir / "summary.json").read_text())
            self.assertIn("uniform_probe", summary2["probes"])
            self.assertGreater(summary2["probes"]["uniform_probe"]["positions"], 0)
            self.assertTrue((sdir / "uniform_probe.csv").exists())


if __name__ == "__main__":
    unittest.main()
