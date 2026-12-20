"""--value-fraction and --value-game-cap: per-row and per-game value-loss weights."""
import base64
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "az"))
import buffer as B  # noqa: E402
import experiment as EXP  # noqa: E402
import model as M  # noqa: E402
from train import value_rows  # noqa: E402


def _make_sample(ply, stm, z=1.0, rootq=0.6, explicit_wdl=None):
    planes = base64.b64encode(bytes(M.PACKED_BYTES)).decode()
    smp = {
        "ply": int(ply),
        "stm": int(stm),
        "policy": [[0, 0.5], [1, 0.5]],
        "rootq": float(rootq),
        "a0gb": float(rootq),
        "z": float(z),
        "net_wdl": [0.5, 0.2, 0.3],
        "progress": min(float(ply) / 1500.0, 1.0),
        "planes": planes,
    }
    if explicit_wdl is not None:
        smp["wdl"] = list(explicit_wdl)
    return smp


def _make_game(n_rows, truncated=False, outcome=1, reason=None):
    samples = [_make_sample(ply=i, stm=i % 2, z=1.0 if (i % 2 == 0) == (outcome == 1) else 0.0)
               for i in range(n_rows)]
    return {
        "reason": reason or ("plycap" if truncated else "royals"),
        "truncated": bool(truncated),
        "outcome": None if truncated else outcome,
        "result": 0 if truncated else outcome,
        "start_ply": 0,
        "initial": "",
        "moves": ["1k1j"] * n_rows,
        "samples": samples,
    }


class ValueRowsTest(unittest.TestCase):
    def test_full_fraction_keeps_every_row(self):
        m = value_rows(np.random.default_rng(0), 200, 256, 1.0)
        self.assertTrue((m == 1).all())

    def test_share_of_game_rows_and_all_puzzle_rows(self):
        rng = np.random.default_rng(1)
        ms = np.stack([value_rows(rng, 230, 256, 0.1) for _ in range(400)])
        self.assertTrue((ms[:, 230:] == 1).all())               # puzzle rows always
        self.assertTrue(set(np.unique(ms[:, :230])) <= {0.0, 1.0})
        self.assertAlmostEqual(ms[:, :230].mean(), 0.1, delta=0.005)

    def test_zero_fraction(self):
        m = value_rows(np.random.default_rng(2), 256, 256, 0.0)
        self.assertEqual(m.sum(), 0)


class ValueGameCapTest(unittest.TestCase):
    def test_300_row_game_cap_100_truncated_and_puzzle_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            # Game A: 300 decisive rows -> weight 100/300 = 1/3 each
            (t / "game_001.json").write_text(json.dumps(_make_game(300, truncated=False, outcome=1)))
            # Game B: 50 decisive rows -> weight 1.0 each
            (t / "game_002.json").write_text(json.dumps(_make_game(50, truncated=False, outcome=-1)))
            # Game C: 200 truncated rows -> weight 0.0 under `outcome`; 100/199 under `td-lambda` network
            (t / "game_003.json").write_text(json.dumps(_make_game(200, truncated=True)))
            # Puzzle record with 150 explicit-WDL rows -> MUST stay at weight 1.0
            pz_samples = [_make_sample(ply=0, stm=0, z=1.0, explicit_wdl=[1.0, 0.0, 0.0]) for _ in range(150)]
            (t / "game_004.json").write_text(json.dumps({
                "reason": "tsume", "result": 0, "initial": "", "moves": [], "samples": pz_samples,
            }))

            buf = B.Buffer([tmp], skip_plies=0, td_lambda=0.9, td_source="network")
            self.assertEqual(len(buf), 700)
            explicit = ~np.isnan(buf.wdl[:, 0])
            self.assertEqual(int(explicit.sum()), 150)

            # 1. Under `outcome`: truncated rows stay 0, 300-row game gets 1/3, 50-row game gets 1, puzzles get 1
            mask_out = buf.value_mask("outcome")
            w_out, st_out = buf.value_game_weights(mask_out, cap=100)
            self.assertEqual(st_out["cap"], 100)
            self.assertEqual(st_out["total_games"], 2)   # only non-truncated self-play games have positive mask
            self.assertEqual(st_out["capped_games"], 1)
            # Check exact per-group weights
            self.assertTrue(np.allclose(w_out[buf.truncated], 0.0))
            self.assertTrue(np.allclose(w_out[explicit], 1.0))
            # Check the two self-play decisive games by their row counts
            sp_dec = (~explicit) & (~buf.truncated)
            for g in np.unique(buf.game_idx[sp_dec]):
                sel = sp_dec & (buf.game_idx == g)
                cnt = int(sel.sum())
                if cnt == 300:
                    np.testing.assert_allclose(w_out[sel], 1.0 / 3.0, rtol=1e-6)
                elif cnt == 50:
                    np.testing.assert_allclose(w_out[sel], 1.0, rtol=1e-6)
                else:
                    self.fail(f"unexpected self-play game size {cnt}")
            # Kept weight = 100 + 50 + 150 = 300 out of raw 300 + 50 + 150 = 500 -> 0.6
            self.assertAlmostEqual(st_out["kept_share"], 300.0 / 500.0, places=6)

            # 2. Under `td-lambda` (network): truncated game has 199 active rows (last row masked 0) -> capped at 100/199!
            mask_td = buf.value_mask("td-lambda")
            w_td, st_td = buf.value_game_weights(mask_td, cap=100)
            self.assertEqual(st_td["total_games"], 3)
            self.assertEqual(st_td["capped_games"], 2)   # 300-row game and 199-active-row truncated game
            self.assertTrue(np.allclose(w_td[explicit], 1.0))
            self.assertTrue(np.allclose(w_td[mask_td == 0.0], 0.0))
            trunc_active = buf.truncated & (mask_td > 0.0)
            self.assertEqual(int(trunc_active.sum()), 199)
            np.testing.assert_allclose(w_td[trunc_active], 100.0 / 199.0, rtol=1e-6)

            # 3. With cap=0: weights equal wdl_mask identically
            w_zero, st_zero = buf.value_game_weights(mask_out, cap=0)
            np.testing.assert_array_equal(w_zero, mask_out)
            self.assertEqual(st_zero["capped_games"], 0)
            self.assertAlmostEqual(st_zero["kept_share"], 1.0)

    def test_train_zero_cap_matches_default_and_positive_cap_scales_value_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gdir = root / "games"
            gdir.mkdir()
            # One 12-row decisive game
            (gdir / "game_001.json").write_text(json.dumps(_make_game(12, truncated=False, outcome=1)))

            torch.manual_seed(7)
            net = M.DaiNet(d_model=16, blocks=1, heads=4)
            init_pt = root / "init.pt"
            torch.save({"model": net.state_dict(), "step": 0,
                        "config": {"d_model": 16, "blocks": 1, "heads": 4}}, init_pt)

            env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1")

            def run_train(out_name, extra_args):
                out_pt = root / out_name
                cmd = [
                    sys.executable, str(ROOT / "az/train.py"),
                    "--games-dirs", str(gdir), "--init-from", str(init_pt),
                    "--out", str(out_pt), "--seed", "13", "--steps", "2", "--batch", "8",
                    "--lr", "1e-3", "--warmup-steps", "0", "--value-target", "outcome",
                    "--skip-plies", "0", "--amp", "off", "--log-every", "1",
                    *extra_args,
                ]
                proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
                return out_pt, proc.stdout

            p_default, out_default = run_train("default.pt", [])
            p_zero, out_zero = run_train("zero.pt", ["--value-game-cap", "0"])
            p_cap, out_cap = run_train("cap4.pt", ["--value-game-cap", "4"])

            # N=0 is bit-for-bit identical to default (no flag) for fixed seed
            self.assertEqual(M.weights_hash(p_default), M.weights_hash(p_zero))

            def parse_step0(stdout):
                m = re.search(r"step 0 loss ([0-9.]+) \(p ([0-9.]+) v ([0-9.]+)\)", stdout)
                self.assertIsNotNone(m, stdout)
                return float(m.group(1)), float(m.group(2)), float(m.group(3))

            loss0_def, p0_def, v0_def = parse_step0(out_default)
            loss0_zero, p0_zero, v0_zero = parse_step0(out_zero)
            loss0_cap, p0_cap, v0_cap = parse_step0(out_cap)

            self.assertEqual((loss0_def, p0_def, v0_def), (loss0_zero, p0_zero, v0_zero))
            # With cap=4 on 12-row game: policy loss at step 0 is IDENTICAL, total value
            # contribution is scaled by 4/12 = 1/3 (without batch renormalization)!
            self.assertAlmostEqual(p0_cap, p0_def, places=4)
            self.assertAlmostEqual(loss0_cap - p0_cap, (loss0_def - p0_def) / 3.0, places=3)
            # Check one-line summary print
            self.assertIn("value-game-cap 4: 1/1 games capped, kept 33.3% of value weight", out_cap)
            self.assertIn("value-game-cap 0: 0/1 games capped, kept 100.0% of value weight", out_zero)

    def test_resume_rejects_different_value_game_cap_and_missing_key_counts_as_zero(self):
        base_resolved = {k: 0 for k in EXP.COMPATIBILITY_KEYS}
        base_resolved["run_dir"] = "/tmp/run"
        # Legacy manifest without `value_game_cap` key
        legacy_resolved = dict(base_resolved)
        del legacy_resolved["value_game_cap"]
        legacy_man = {"resolved": legacy_resolved}

        # Resuming legacy manifest with cap=0 succeeds
        EXP.check_resume_compatibility(legacy_man, {**base_resolved, "value_game_cap": 0})
        # Resuming legacy manifest with cap=100 is rejected
        with self.assertRaisesRegex(RuntimeError, "value_game_cap"):
            EXP.check_resume_compatibility(legacy_man, {**base_resolved, "value_game_cap": 100})

        # Manifest saved with cap=100: compatible with 100, rejected with 0 or 50
        cap_man = {"resolved": {**base_resolved, "value_game_cap": 100}}
        EXP.check_resume_compatibility(cap_man, {**base_resolved, "value_game_cap": 100})
        with self.assertRaisesRegex(RuntimeError, "value_game_cap"):
            EXP.check_resume_compatibility(cap_man, {**base_resolved, "value_game_cap": 0})
        with self.assertRaisesRegex(RuntimeError, "value_game_cap"):
            EXP.check_resume_compatibility(cap_man, {**base_resolved, "value_game_cap": 50})


if __name__ == "__main__":
    unittest.main()
