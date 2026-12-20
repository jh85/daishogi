"""Tests for Stage 3: puzzle-only supervised pretraining (az/pretrain.py),
all-masked policy minibatch safety, held-out report, and train-split isolation."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "az"))

import make_puzzles as MP  # noqa: E402
import model as M  # noqa: E402
import pretrain as PT  # noqa: E402
import train as TR  # noqa: E402


class PretrainTest(unittest.TestCase):
    def test_all_masked_policy_minibatch_is_safe(self):
        torch.manual_seed(0)
        net = M.DaiNet(d_model=16, blocks=1, heads=4)
        planes = torch.zeros(4, M.NUM_PLANES, M.RANKS, M.FILES)
        pol, wdl = net(planes)
        logp = F.log_softmax(pol.float(), dim=1)
        # All 4 rows have empty policy and mask 0.0
        pol_idx = [np.zeros(0, dtype=np.int64) for _ in range(4)]
        pol_p = [np.zeros(0, dtype=np.float32) for _ in range(4)]
        pmask = np.zeros(4, dtype=np.float32)
        loss_p, n_unmasked = TR.masked_policy_ce(
            logp, pol_idx, pol_p, pmask, normalize_by_unmasked=True
        )
        self.assertEqual(n_unmasked, 0)
        self.assertEqual(float(loss_p.item()), 0.0)
        self.assertTrue(torch.isfinite(loss_p))
        target_v = torch.tensor([[0.0, 0.0, 1.0]] * 4)
        loss_v = -(target_v * F.log_softmax(wdl.float(), dim=1)).sum(1).mean()
        loss = 1.0 * loss_p + 0.25 * loss_v
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        # Policy head gradients must be exactly zero while value head gets nonzero grads
        self.assertEqual(float(net.q1.weight.grad.abs().sum().item()), 0.0)
        self.assertGreater(float(net.vpool.weight.grad.abs().sum().item()), 0.0)

    def test_pretrain_end_to_end_heldout_report_and_all_masked_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdir = root / "puzzles"
            man = MP.build_verified_dataset(
                pdir, seed=11, natural_games=25, natural_max_back=5,
                constructed_families=12, constructed_reps=4,
                max_len=3, nodes=15000, complete_nodes=10000, workers=2,
            )

            # Create base model checkpoint (simulating Session 1 base.pt)
            torch.manual_seed(42)
            base_net = M.DaiNet(d_model=32, blocks=1, heads=4)
            base_ckpt = root / "base.pt"
            torch.save({
                "model": base_net.state_dict(),
                "step": 0,
                "config": {"d_model": 32, "blocks": 1, "heads": 4, "init_seed": 42},
            }, base_ckpt)
            base_hash = M.weights_hash(base_ckpt)

            # Check default loss weights are policy=1.0, value=0.25
            ap = PT.build_arg_parser()
            defaults = ap.parse_args(["--dataset", str(pdir), "--out", str(root / "pre.pt")])
            self.assertEqual(defaults.policy_weight, 1.0)
            self.assertEqual(defaults.value_weight, 0.25)

            # Run pretraining on CPU (no --games-dirs, no workers, no MCTS!)
            out_ckpt = root / "pretrained.pt"
            rep_path = root / "pretrained.report.json"
            args = ap.parse_args([
                "--dataset", str(pdir),
                "--init-from", str(base_ckpt),
                "--out", str(out_ckpt),
                "--report-out", str(rep_path),
                "--seed", "42",
                "--steps", "6",
                "--batch", "8",
                "--lr", "1e-3",
                "--warmup-steps", "2",
                "--also-eval-final",
                "--cpu",
            ])
            report = PT.pretrain_on_puzzles(args)

            self.assertTrue(out_ckpt.exists())
            self.assertTrue(rep_path.exists())
            self.assertEqual(report["dataset_id"], man["dataset_id"])
            self.assertEqual(report["base_weight_hash"], base_hash)
            self.assertNotEqual(report["pretrained_weight_hash"], base_hash)
            self.assertEqual(report["pretrained_weight_hash"], M.weights_hash(out_ckpt))
            # Verify training loaded ONLY the train split (never val/eval/near_miss)
            self.assertEqual(report["train_stats"]["train_positions"], man["splits"]["train"]["total"])
            # Saved checkpoint is clean step=0 without optimizer state
            saved = torch.load(out_ckpt, map_location="cpu", weights_only=True)
            self.assertEqual(saved["step"], 0)
            self.assertNotIn("optimizer", saved)
            self.assertEqual(saved["pretrain_steps"], 6)
            self.assertEqual(M.net_config(saved), {"d_model": 32, "blocks": 1, "heads": 4})

            # Held-out metrics present & finite (including near_miss_mean_p_win)
            for blk in (report["heldout_before"], report["heldout_after"], report["final_eval_after"]):
                self.assertIsNotNone(blk["wdl_loss"])
                self.assertTrue(np.isfinite(blk["wdl_loss"]))
                if blk["n_policy_unmasked"] > 0:
                    self.assertIsNotNone(blk["policy_top1"])
                    self.assertIsNotNone(blk["policy_mass"])
                    self.assertGreater(blk["policy_mass"], 0.0)
                if blk["near_miss_n"] > 0:
                    self.assertGreaterEqual(blk["near_miss_mean_p_win"], 0.0)
                    self.assertLessEqual(blk["near_miss_mean_p_win"], 1.0)

            # Verify pretraining works safely when 100% of training rows are policy-masked!
            masked_ds = root / "masked_puzzles"
            (masked_ds / "train").mkdir(parents=True)
            (masked_ds / "val").mkdir(parents=True)
            (masked_ds / "eval").mkdir(parents=True)
            (masked_ds / "near_miss").mkdir(parents=True)
            (masked_ds / "manifest.json").write_text(json.dumps({
                "dataset_id": "all_masked_test", "ply_cap": 1500, "promotion": "chu", "counter_strike": "all"
            }))
            s_loss = MP.sample_record(
                "14ki/15/15/15/15/15/15/15/15/15/15/15/15/15/KI14 b - 1",
                [], outcome="loss", policy_mask=0.0,
            )
            (masked_ds / "train" / "game_puzzles_0000.json").write_text(json.dumps({
                "reason": "tsume", "samples": [s_loss, s_loss, s_loss, s_loss],
            }))
            (masked_ds / "val" / "puzzles.jsonl").write_text("")
            (masked_ds / "near_miss" / "val.jsonl").write_text("")
            m_args = ap.parse_args([
                "--dataset", str(masked_ds), "--init-from", str(base_ckpt),
                "--out", str(root / "masked_out.pt"),
                "--steps", "3", "--batch", "4", "--cpu",
            ])
            m_rep = PT.pretrain_on_puzzles(m_args)
            self.assertEqual(m_rep["train_stats"]["all_masked_batches"], 3)
            self.assertTrue(np.isfinite(m_rep["train_stats"]["final_loss"]))


if __name__ == "__main__":
    unittest.main()
