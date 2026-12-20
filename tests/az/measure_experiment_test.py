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


class TsumeMeasurementsTest(unittest.TestCase):
    def test_tsume_puzzle_metrics_heldout_starts_accounting_and_interaction(self):
        with tempfile.TemporaryDirectory() as tmp:
            cmd = [
                sys.executable, str(ROOT / "az/experiment.py"),
                "--exp-dir", tmp, "--runs", "A", "B", "C", "D", "--seeds", "1",
                "--smoke", "--cpu",
                "--d-model", "16", "--blocks", "1", "--heads", "4",
                "--workers", "2", "--games", "2", "--sims", "4", "--batch", "4",
                "--train-steps", "2", "--train-batch", "4", "--iterations", "1",
                "--ply-cap", "24", "--game-plies", "10", "--skip-plies", "0",
                "--archive-safe-games", "60", "--archive-attack-games", "8", "--archive-d-max", "16",
                "--puzzle-constructed-families", "10", "--puzzle-constructed-reps", "4",
                "--puzzle-max-len", "3", "--puzzle-nodes", "15000", "--puzzle-complete-nodes", "10000",
                "--pretrain-steps", "4", "--pretrain-batch", "8", "--pretrain-warmup-steps", "1",
                "--start-d0", "4", "--start-d-max", "8", "--start-ramp-iters", "2",
            ]
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-2000:])

            mcmd = [
                sys.executable, str(ROOT / "az/measure_experiment.py"),
                "--exp-dir", tmp, "--eval-games", "2", "--eval-sims", "4",
                "--eval-batch", "4", "--eval-mate-nodes", "100",
                "--eval-probe-depth", "2", "--eval-probe-nodes", "100",
                "--heldout-start-pairs", "1", "--heldout-game-plies", "8",
                "--cpu",
            ]
            rm = subprocess.run(mcmd, capture_output=True, text=True, timeout=300)
            self.assertEqual(rm.returncode, 0, rm.stdout[-2000:] + rm.stderr[-2000:])

            sdir = Path(tmp) / "summary"
            summary = json.loads((sdir / "summary.json").read_text())

            # Separate puzzle generation timing & frozen opponent hash recorded
            self.assertIn("puzzle_generation_seconds", summary["experiment"])
            self.assertGreater(summary["experiment"]["puzzle_generation_seconds"], 0.0)
            fo = summary["experiment"]["frozen_opponent"]
            self.assertIsNotNone(fo)
            self.assertEqual(len(fo["weights_sha256"]), 64)
            self.assertEqual(fo["weights_sha256"], summary["experiment"]["pretrained_models"]["1"]["weights_sha256"])

            # Pretraining cost charged to BOTH B and D even though checkpoint was reused; 0 for A and C
            by_run = {x["run_name"]: x for x in summary["per_seed_runs"]}
            self.assertEqual(by_run["A"]["pretrain_updates"], 0)
            self.assertEqual(by_run["C"]["pretrain_updates"], 0)
            self.assertEqual(by_run["B"]["pretrain_updates"], 4)
            self.assertEqual(by_run["D"]["pretrain_updates"], 4)
            self.assertGreater(by_run["B"]["pretrain_elapsed_seconds"], 0.0)
            self.assertEqual(by_run["B"]["pretrain_elapsed_seconds"], by_run["D"]["pretrain_elapsed_seconds"])

            # Raw-net puzzle metrics present at iter 0 and iter 1 for all 4 runs
            self.assertTrue((sdir / "puzzle_metrics.csv").exists())
            pm_iters = sorted(set(x["completed_iters"] for x in summary["puzzle_metrics"]))
            self.assertEqual(pm_iters, [0, 1])

            # Held-out starts strength present with both solver OFF and ON
            self.assertTrue((sdir / "heldout_strength.csv").exists())
            hs_solvers = sorted(set(x["solver"] for x in summary["heldout_strength_results"]))
            self.assertEqual(hs_solvers, ["off", "on"])

            # Paired differences include B-A, D-C, C-A, D-B, and 2x2 interaction (D-C)-(B-A)
            comps = set(x["comparison"] for x in summary["paired_differences"])
            for want in ("B - A", "D - C", "C - A", "D - B", "(D - C) - (B - A)"):
                self.assertIn(want, comps)
            metrics_in_diff = set(x["metric"] for x in summary["paired_differences"])
            self.assertIn("safe_probe_auc_all", metrics_in_diff)
            self.assertIn("safe_probe_auc_all_pairs", metrics_in_diff)
            self.assertTrue((sdir / "safe_probe_pairs.csv").exists())
            self.assertTrue((sdir / "eval_probe_pairs.csv").exists())


class PairedProbeAndOutDirTest(unittest.TestCase):
    def test_synthetic_parity_probe_auc_and_hand_computed_paired_acc(self):
        import numpy as np

        # Construct a synthetic probe over 3 pairs: (1,2), (3,4), (5,6) across 3 games.
        # Parity fixes the label: odd d -> y=1 (winner to move), even d -> y=0 (loser to move).
        # Game 2 is missing d=6 so pair 5-6 has only 2 paired games (games 0 and 1).
        rows = [
            # (game_idx, dist, label, p_win, p_draw, p_loss)
            # Pair 1-2: all 3 games have odd > even -> paired_acc = 3/3 = 1.0, auc = 1.0
            (0, 1, 1, 0.90, 0.05, 0.05), (0, 2, 0, 0.10, 0.05, 0.85),
            (1, 1, 1, 0.80, 0.10, 0.10), (1, 2, 0, 0.20, 0.10, 0.70),
            (2, 1, 1, 0.70, 0.10, 0.20), (2, 2, 0, 0.30, 0.10, 0.60),
            # Pair 3-4: game 0 odd > even (1), game 1 odd == even (0, tie!), game 2 odd < even (0)
            # -> n_games_paired = 3, paired_acc = 1/3
            (0, 3, 1, 0.80, 0.00, 0.20), (0, 4, 0, 0.20, 0.00, 0.80),
            (1, 3, 1, 0.50, 0.00, 0.50), (1, 4, 0, 0.50, 0.00, 0.50),
            (2, 3, 1, 0.30, 0.00, 0.70), (2, 4, 0, 0.60, 0.00, 0.40),
            # Pair 5-6: game 0 odd > even (1), game 1 odd < even (0), game 2 has d=5 only
            # -> n_games_paired = 2, paired_acc = 1/2 = 0.5
            (0, 5, 1, 0.75, 0.00, 0.25), (0, 6, 0, 0.25, 0.00, 0.75),
            (1, 5, 1, 0.40, 0.00, 0.60), (1, 6, 0, 0.70, 0.00, 0.30),
            (2, 5, 1, 0.60, 0.00, 0.40),
        ]
        probe = {
            "game_idx": np.array([r[0] for r in rows], dtype=np.int32),
            "distances": np.array([r[1] for r in rows], dtype=np.int32),
            "labels": np.array([r[2] for r in rows], dtype=np.int32),
        }
        probs = np.array([[r[3], r[4], r[5]] for r in rows], dtype=np.float64)
        dist_rows, pair_rows = ME.summarize_probe_scores(
            probs, probe, pairs=((1, 2), (3, 4), (5, 6))
        )

        # Every single-distance row has blank AUC (single label) and defined mean_p_win
        by_d = {r["distance"]: r for r in dist_rows}
        for d in (1, 2, 3, 4, 5, 6):
            self.assertIsNone(by_d[d]["auc"])
            self.assertIsNotNone(by_d[d]["mean_p_win"])
        self.assertAlmostEqual(by_d[3]["mean_p_win"], (0.8 + 0.5 + 0.3) / 3.0, places=5)

        # Every pair row has defined AUC and matches hand-computed paired_acc!
        by_p = {r["pair"]: r for r in pair_rows}
        for pname in ("1-2", "3-4", "5-6", "all_pairs"):
            self.assertIn(pname, by_p)
            self.assertIsNotNone(by_p[pname]["auc"])
        self.assertAlmostEqual(by_p["1-2"]["auc"], 1.0, places=6)
        self.assertEqual(by_p["1-2"]["n_games_paired"], 3)
        self.assertAlmostEqual(by_p["1-2"]["paired_acc"], 1.0, places=6)
        self.assertEqual(by_p["3-4"]["n_games_paired"], 3)
        self.assertAlmostEqual(by_p["3-4"]["paired_acc"], 1.0 / 3.0, places=5)
        self.assertEqual(by_p["5-6"]["n_games_paired"], 2)
        self.assertAlmostEqual(by_p["5-6"]["paired_acc"], 0.5, places=6)
        # all_pairs is unweighted mean across the 3 pairs
        expected_all_auc = (by_p["1-2"]["auc"] + by_p["3-4"]["auc"] + by_p["5-6"]["auc"]) / 3.0
        self.assertAlmostEqual(by_p["all_pairs"]["auc"], expected_all_auc, places=5)
        self.assertAlmostEqual(by_p["all_pairs"]["paired_acc"], (1.0 + 1.0 / 3.0 + 0.5) / 3.0, places=5)
        self.assertEqual(by_p["all_pairs"]["n_games_paired"], 8)

    def test_old_distance_cache_rebuilt_and_c0a76cc_exp_with_out_dir_untouched(self):
        import numpy as np
        import torch
        import make_start_archive as MSA
        import model as M

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exp = root / "legacy_c0a76cc_exp"
            arch_dir = exp / "archive"
            arch_man = MSA.build_archive(
                arch_dir, seed=7, sources=("safe", "attack"),
                safe_games=60, attack_games=8, safe_max_plies=1500,
                attack_d_max=2, d_max=32, val_fraction=0.25, workers=2,
            )

            # 1. Test old-distance cache rebuild directly in a dedicated probe dir
            pdir = root / "cache_test_probes"
            old_dists = (1, 2, 3, 5, 8, 12)
            p_old, m_old = ME.build_or_load_safe_probe(
                exp, arch_dir, ply_cap=1500, gen_bin=str(ROOT / "daishogi"),
                distances=old_dists, probe_dir=pdir,
            )
            self.assertEqual(m_old["distances"], list(old_dists))
            # Now request default paired PROBE_DISTANCES -> cache MUST rebuild!
            p_new, m_new = ME.build_or_load_safe_probe(
                exp, arch_dir, ply_cap=1500, gen_bin=str(ROOT / "daishogi"),
                distances=ME.PROBE_DISTANCES, probe_dir=pdir,
            )
            self.assertEqual(m_new["distances"], list(ME.PROBE_DISTANCES))
            self.assertTrue(m_new["has_game_idx"])
            self.assertIn("game_idx", p_new)
            self.assertEqual(len(p_new["game_idx"]), len(p_new["labels"]))
            self.assertIn(4, set(p_new["distances"].tolist()))

            # 2. Build a c0a76cc-style experiment dir (schema-v2 archive, run manifests
            #    WITHOUT any Session 2 fields: no init_factor, puzzle_dataset_id, etc.)
            torch.manual_seed(1)
            net = M.DaiNet(d_model=16, blocks=1, heads=4)
            base_sd = net.state_dict()
            base_cfg = {"d_model": 16, "blocks": 1, "heads": 4}
            base_hash = M.weights_hash(base_sd)
            base_pt = exp / "base_models" / "seed_1" / "base.pt"
            base_pt.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model": base_sd, "step": 0, "config": base_cfg}, base_pt)

            (exp / "experiment_manifest.json").write_text(json.dumps({
                "exp_dir": str(exp),
                "smoke": True,
                "seeds": [1],
                "archive_dir": str(arch_dir),
                "archive_id": arch_man["archive_id"],
                "archive_generation_seconds": 1.0,
                "base_models": {"1": {"path": str(base_pt), "weights_sha256": base_hash}},
            }, indent=2) + "\n")

            for rname, vt in (("A", "outcome"), ("C", "td-lambda")):
                rdir = exp / "runs" / rname / "seed_1"
                (rdir / "ckpt").mkdir(parents=True, exist_ok=True)
                torch.save({"model": base_sd, "step": 0, "config": base_cfg}, rdir / "ckpt" / "anchor.pt")
                torch.save({"model": base_sd, "step": 2, "config": base_cfg}, rdir / "ckpt" / "iter_0000.pt")
                # Exact c0a76cc run_manifest.json schema (NO Session 2 fields!)
                (rdir / "run_manifest.json").write_text(json.dumps({
                    "status": "completed",
                    "total_elapsed_seconds": 5.0,
                    "resolved": {
                        "run_name": rname,
                        "seed": 1,
                        "value_factor": vt,
                        "start_factor": "backward",
                        "value_target": vt,
                        "start_mode": "backward",
                        "mate_nodes": 0,
                        "ply_cap": 1500,
                        "promotion": "",
                        "archive_id": arch_man["archive_id"],
                        "base_weight_hash": base_hash,
                    },
                }, indent=2) + "\n")

            def snapshot(dirpath: Path):
                return sorted(
                    (str(p.relative_to(dirpath)), p.stat().st_mtime_ns, p.stat().st_size if p.is_file() else -1)
                    for p in dirpath.rglob("*")
                )

            before = snapshot(exp)
            out_dir = root / "external_out"
            rm = subprocess.run(
                [
                    sys.executable, str(ROOT / "az/measure_experiment.py"),
                    "--exp-dir", str(exp),
                    "--runs", "A", "C",
                    "--skip-strength",
                    "--out-dir", str(out_dir),
                    "--cpu",
                ],
                capture_output=True, text=True, timeout=180,
            )
            self.assertEqual(rm.returncode, 0, rm.stdout[-2000:] + rm.stderr[-2000:])
            after = snapshot(exp)
            # Nothing inside --exp-dir was created, removed, or modified!
            self.assertEqual(before, after)
            self.assertFalse((exp / "summary").exists())
            self.assertFalse((exp / "probes").exists())

            # Outputs exist under --out-dir
            self.assertTrue((out_dir / "probes" / "safe_probe.npz").exists())
            self.assertTrue((out_dir / "summary" / "safe_probe.csv").exists())
            self.assertTrue((out_dir / "summary" / "safe_probe_pairs.csv").exists())
            self.assertTrue((out_dir / "summary" / "summary.json").exists())
            self.assertTrue((out_dir / "summary" / "paired_differences.csv").exists())
            summary = json.loads((out_dir / "summary" / "summary.json").read_text())
            self.assertIn("safe_probe_auc_all_pairs", summary["aggregate_by_run"]["A"]["metrics"])
            self.assertIn("safe_probe_auc_all", summary["aggregate_by_run"]["A"]["metrics"])
            # Check CSV headers
            with open(out_dir / "summary" / "safe_probe.csv", encoding="utf-8") as f:
                hdr = next(csv.reader(f))
            self.assertIn("mean_p_win", hdr)
            with open(out_dir / "summary" / "safe_probe_pairs.csv", encoding="utf-8") as f:
                rows_p = list(csv.DictReader(f))
            self.assertTrue(any(r["pair"] == "all_pairs" for r in rows_p))
            self.assertTrue(any(r["pair"] == "1-2" and r["auc"] != "" for r in rows_p))


if __name__ == "__main__":
    unittest.main()
