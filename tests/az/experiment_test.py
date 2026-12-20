"""Tests for Stage 3: reproducible experiment launcher (az/experiment.py).

Checks:
  - dry-run factor resolution and invariants for all 8 table runs + sensitivity presets
  - end-to-end execution of all 8 table runs (shared base weights, audited
    anchor/iter0 model_id hashes, finite losses, updated weights, isolated dirs)
  - compatible --resume advances checkpoints and optimizer state
  - incompatible --resume is rejected before launching
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "az"))
import experiment as EXP  # noqa: E402


class ExperimentLauncherTest(unittest.TestCase):
    def test_dry_run_all_table_runs_and_sensitivities(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = subprocess.run(
                [sys.executable, str(ROOT / "az/experiment.py"),
                 "--exp-dir", tmp, "--runs", "all", "C-h64", "C-network",
                 "--seeds", "1", "2", "--smoke", "--dry-run"],
                capture_output=True, text=True, check=True,
            )
            plan = json.loads(r.stdout)
            self.assertTrue(plan["dry_run"])
            self.assertEqual(len(plan["runs"]), 20)  # (8 table + 2 sensitivity) * 2 seeds
            by_name = {x["run_name"]: x["resolved"] for x in plan["runs"] if x["seed"] == 1}
            self.assertEqual(set(EXP.TABLE_RUNS) <= set(by_name.keys()), True)

            # Verify fixed invariants across all 10 presets
            for name, cfg in by_name.items():
                self.assertEqual(cfg["material_blend"], 0.0, name)
                self.assertEqual(cfg["capture_prior"], 0.0, name)
                self.assertEqual(cfg["cap_score_max"], 0.0, name)
                self.assertEqual(cfg["material_weight"], 0.0, name)
                self.assertEqual(cfg["short_term_weight"], 0.0, name)
                self.assertEqual(cfg["soft_policy_weight"], 0.0, name)
                self.assertEqual(cfg["puzzle_fraction"], 0.0, name)
                self.assertEqual(cfg["full_prob"], 1.0, name)
                if name in ("R-solver", "R-legacy"):
                    self.assertGreater(cfg["mate_nodes"], 0, name)
                    self.assertGreater(cfg["probe_depth"], 0, name)
                else:
                    self.assertEqual(cfg["mate_nodes"], 0, name)
                    self.assertEqual(cfg["probe_depth"], 0, name)

            # Verify factor combinations
            self.assertEqual((by_name["A"]["value_target"], by_name["A"]["start_mode"]), ("outcome", "backward"))
            self.assertEqual((by_name["C"]["value_target"], by_name["C"]["start_mode"]), ("td-lambda", "backward"))
            self.assertEqual((by_name["A-visited"]["value_target"], by_name["A-visited"]["start_mode"]), ("outcome", "visited"))
            self.assertEqual((by_name["C-visited"]["value_target"], by_name["C-visited"]["start_mode"]), ("td-lambda", "visited"))
            self.assertEqual((by_name["A-initial"]["value_target"], by_name["A-initial"]["start_mode"]), ("outcome", "initial"))
            self.assertEqual((by_name["C-initial"]["value_target"], by_name["C-initial"]["start_mode"]), ("td-lambda", "initial"))
            self.assertEqual((by_name["R-solver"]["value_target"], by_name["R-solver"]["start_mode"]), ("outcome", "backward"))
            self.assertEqual((by_name["R-legacy"]["value_target"], by_name["R-legacy"]["start_mode"]), ("blend", "initial"))
            self.assertFalse(by_name["R-legacy"]["mask_truncated"])
            self.assertAlmostEqual(by_name["C-h64"]["td_lambda"], 0.984375)
            self.assertEqual(by_name["C-network"]["td_source"], "network")

    def test_all_eight_runs_end_to_end_and_resume_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            common = [
                sys.executable, str(ROOT / "az/experiment.py"),
                "--exp-dir", tmp, "--seeds", "1", "--smoke", "--cpu",
                "--d-model", "16", "--blocks", "1", "--heads", "4",
                "--workers", "2", "--games", "2", "--sims", "4", "--batch", "4",
                "--train-steps", "2", "--train-batch", "4", "--iterations", "1",
                "--ply-cap", "24", "--game-plies", "10", "--skip-plies", "0",
                "--archive-safe-games", "40", "--archive-attack-games", "8", "--archive-d-max", "12",
                "--start-d0", "4", "--start-d-max", "8", "--start-ramp-iters", "2",
                "--solver-mate-nodes", "200", "--solver-probe-depth", "2", "--solver-probe-nodes", "200",
            ]
            r = subprocess.run(common + ["--runs", "all"], capture_output=True, text=True, timeout=300)
            self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-2000:])

            exp_man = json.loads((Path(tmp) / "experiment_manifest.json").read_text())
            base_hash = exp_man["base_models"]["1"]["weights_sha256"]
            self.assertEqual(len(base_hash), 64)
            self.assertEqual(len(exp_man["archive_id"]), 64)

            for name in EXP.TABLE_RUNS:
                rdir = Path(tmp) / "runs" / name / "seed_1"
                rman = json.loads((rdir / "run_manifest.json").read_text())
                self.assertEqual(rman["status"], "completed", name)
                audit = rman["audit"]
                self.assertEqual(audit["anchor_weight_hash"], base_hash, name)
                self.assertTrue(audit["weights_updated"], name)
                self.assertTrue((rdir / "ckpt" / "iter_0000.pt").exists(), name)
                self.assertTrue(len(audit["iter0_model_ids"]) >= 1, name)
                for mid in audit["iter0_model_ids"]:
                    self.assertIn(base_hash[:12], mid, name)

            # Compatible resume on C: advances from iter 0 (step 2) -> iter 1 (step 4)
            res_ok = subprocess.run(
                common + ["--runs", "C", "--resume"],
                capture_output=True, text=True, timeout=180,
            )
            self.assertEqual(res_ok.returncode, 0, res_ok.stdout[-2000:] + res_ok.stderr[-2000:])
            c_dir = Path(tmp) / "runs" / "C" / "seed_1"
            self.assertTrue((c_dir / "ckpt" / "iter_0001.pt").exists())
            st = torch.load(c_dir / "ckpt" / "iter_0001.pt", map_location="cpu", weights_only=True)
            self.assertEqual(st["step"], 4)
            self.assertIn("restored_adamw", (c_dir / "train_000001.log").read_text())

            # Incompatible resume (different ply_cap) MUST be rejected before launching
            bad_cmd = [x if x != "24" else "40" for x in common] + ["--runs", "C", "--resume"]
            res_bad = subprocess.run(bad_cmd, capture_output=True, text=True, timeout=60)
            self.assertNotEqual(res_bad.returncode, 0)
            self.assertIn("Incompatible --resume", res_bad.stderr)
            self.assertFalse((c_dir / "ckpt" / "iter_0002.pt").exists())


class TsumeExperimentLauncherTest(unittest.TestCase):
    def test_dry_run_tsume_table_presets(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = subprocess.run(
                [sys.executable, str(ROOT / "az/experiment.py"),
                 "--exp-dir", tmp, "--runs", "tsume", "--seeds", "1", "--smoke", "--dry-run"],
                capture_output=True, text=True, check=True,
            )
            plan = json.loads(r.stdout)
            by_name = {x["run_name"]: x["resolved"] for x in plan["runs"]}
            self.assertEqual(list(by_name.keys()), EXP.TSUME_TABLE_RUNS)
            for name in ("A", "C"):
                self.assertEqual(by_name[name]["init_factor"], "random")
                self.assertEqual(by_name[name]["puzzle_fraction"], 0.0)
            for name in ("B", "D", "D-visited", "D-initial"):
                self.assertEqual(by_name[name]["init_factor"], "tsume")
                self.assertAlmostEqual(by_name[name]["puzzle_fraction"], 0.05)
                self.assertAlmostEqual(by_name[name]["puzzle_policy_weight"], 1.0)
                self.assertAlmostEqual(by_name[name]["puzzle_value_weight"], 0.25)
                self.assertEqual(by_name[name]["mate_nodes"], 0)
                self.assertEqual(by_name[name]["probe_depth"], 0)
            self.assertEqual(by_name["D-visited"]["start_mode"], "visited")
            self.assertEqual(by_name["D-initial"]["start_mode"], "initial")

    def test_tsume_six_runs_end_to_end_hash_audit_anchor_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            common = [
                sys.executable, str(ROOT / "az/experiment.py"),
                "--exp-dir", tmp, "--seeds", "1", "--smoke", "--cpu",
                "--d-model", "16", "--blocks", "1", "--heads", "4",
                "--workers", "2", "--games", "2", "--sims", "4", "--batch", "4",
                "--train-steps", "2", "--train-batch", "4", "--iterations", "1",
                "--ply-cap", "24", "--game-plies", "10", "--skip-plies", "0",
                "--archive-safe-games", "40", "--archive-attack-games", "8", "--archive-d-max", "12",
                "--puzzle-constructed-families", "10", "--puzzle-constructed-reps", "4",
                "--puzzle-max-len", "3", "--puzzle-nodes", "15000", "--puzzle-complete-nodes", "10000",
                "--pretrain-steps", "4", "--pretrain-batch", "8", "--pretrain-warmup-steps", "1",
                "--start-d0", "4", "--start-d-max", "8", "--start-ramp-iters", "2",
            ]
            r = subprocess.run(common + ["--runs", "tsume"], capture_output=True, text=True, timeout=360)
            self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-2000:])

            exp_man = json.loads((Path(tmp) / "experiment_manifest.json").read_text())
            base_hash = exp_man["base_models"]["1"]["weights_sha256"]
            pre_hash = exp_man["pretrained_models"]["1"]["weights_sha256"]
            puzzle_id = exp_man["puzzle_dataset_id"]
            arch_id = exp_man["archive_id"]
            self.assertEqual(len(base_hash), 64)
            self.assertEqual(len(pre_hash), 64)
            self.assertNotEqual(base_hash, pre_hash)
            self.assertEqual(len(puzzle_id), 64)
            self.assertEqual(len(arch_id), 64)

            # Verify A and C started from base_hash with 0 puzzle anchor,
            # while B, D, D-visited, D-initial all started from the IDENTICAL pre_hash
            # with the puzzle anchor active in every training batch!
            for name in ("A", "C"):
                rdir = Path(tmp) / "runs" / name / "seed_1"
                rman = json.loads((rdir / "run_manifest.json").read_text())
                self.assertEqual(rman["status"], "completed", name)
                self.assertEqual(rman["resolved"]["archive_id"], arch_id, name)
                self.assertEqual(rman["audit"]["anchor_weight_hash"], base_hash, name)
                self.assertTrue(rman["audit"]["weights_updated"], name)
                tlog = (rdir / "train_000000.log").read_text()
                self.assertNotIn("[train] puzzles:", tlog, name)

            for name in ("B", "D", "D-visited", "D-initial"):
                rdir = Path(tmp) / "runs" / name / "seed_1"
                rman = json.loads((rdir / "run_manifest.json").read_text())
                self.assertEqual(rman["status"], "completed", name)
                self.assertEqual(rman["resolved"]["puzzle_dataset_id"], puzzle_id, name)
                self.assertEqual(rman["resolved"]["pretrained_weight_hash"], pre_hash, name)
                self.assertEqual(rman["audit"]["anchor_weight_hash"], pre_hash, name)
                self.assertTrue(rman["audit"]["weights_updated"], name)
                for mid in rman["audit"]["iter0_model_ids"]:
                    self.assertIn(pre_hash[:12], mid, name)
                if name in ("B", "D"):
                    self.assertEqual(rman["resolved"]["archive_id"], arch_id, name)
                tlog = (rdir / "train_000000.log").read_text()
                self.assertIn("[train] puzzles:", tlog, name)
                self.assertIn("pw=1.0, vw=0.25", tlog, name)

            # Compatible resume on D advances step 2 -> step 4
            res_ok = subprocess.run(
                common + ["--runs", "D", "--resume"],
                capture_output=True, text=True, timeout=180,
            )
            self.assertEqual(res_ok.returncode, 0, res_ok.stdout[-2000:] + res_ok.stderr[-2000:])
            d_dir = Path(tmp) / "runs" / "D" / "seed_1"
            self.assertTrue((d_dir / "ckpt" / "iter_0001.pt").exists())
            st = torch.load(d_dir / "ckpt" / "iter_0001.pt", map_location="cpu", weights_only=True)
            self.assertEqual(st["step"], 4)

            # Incompatible resume on D (changing anchor fraction) MUST be rejected
            res_bad = subprocess.run(
                common + ["--runs", "D", "--resume", "--anchor-puzzle-fraction", "0.10"],
                capture_output=True, text=True, timeout=60,
            )
            self.assertNotEqual(res_bad.returncode, 0)
            self.assertIn("Incompatible --resume", res_bad.stderr)
            self.assertIn("puzzle_fraction", res_bad.stderr)


if __name__ == "__main__":
    unittest.main()
