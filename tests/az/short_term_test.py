"""KataGo-style auxiliary targets: the short-term value targets (buffer), the
short-term value and soft policy heads (model), loading checkpoints from
before them, and a few training steps with both losses on."""
import base64
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'az'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import buffer as B  # noqa: E402
import model as M  # noqa: E402
from material_test import INITIAL  # noqa: E402

torch.set_num_threads(1)
PLANES = base64.b64encode(bytes(M.PACKED_BYTES)).decode()


def sample(ply, stm, q, z):
    return dict(ply=ply, stm=stm, planes=PLANES, progress=0, policy=[[0, .75], [7, .25]],
                z=z, rootq=q, a0gb=q)


class ShortTermTargetTest(unittest.TestCase):
    def test_exponential_average_to_the_result(self):
        # H = 2 (l = 0.5). Sente's root values .8 (ply 0) and .6 (ply 2), each
        # standing for 2 plies; the game ends at ply 4 with Sente winning.
        t = B.short_term_targets([sample(0, 0, .8, 1), sample(2, 0, .6, 1)], 4, 1.0, (2,))
        # ply 2: .75 * .6 + .25 * 1 = .7; ply 0: .75 * .8 + .25 * .7 = .775
        np.testing.assert_allclose(t[:, 0], [2 * .775 - 1, 2 * .7 - 1], atol=1e-6)

    def test_side_to_move_view(self):
        # Gote's root value .3 at ply 1 is .7 for Sente; Sente loses at ply 2.
        t = B.short_term_targets([sample(0, 0, .8, 0), sample(1, 1, .3, 1)], 2, 0.0, (2,))
        # ply 1 (Sente): .5 * .7 + .5 * 0 = .35 -> Gote's view .65
        # ply 0: .5 * .8 + .5 * .35 = .575
        np.testing.assert_allclose(t[:, 0], [2 * .575 - 1, 2 * .65 - 1], atol=1e-6)

    def test_long_horizon_tends_to_the_result_short_to_the_search(self):
        s = [sample(p, p % 2, .5, 1 if p % 2 == 0 else 0) for p in range(0, 400, 4)]
        t = B.short_term_targets(s, 400, 1.0, (4, 1000))
        self.assertAlmostEqual(float(t[-1, 0]), 2 * (1 - .75 ** 4) * .5 + 2 * .75 ** 4 - 1, places=5)
        self.assertLess(abs(float(t[0, 0])), 1e-6)         # far from the end: the search's .5
        self.assertGreater(float(t[0, 1]), 0.2)             # 1000-ply horizon sees the win

    def test_buffer(self):
        dec = [sample(p, p % 2, .6, 1 if p % 2 == 0 else 0) for p in (4, 5, 8)]
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "game_1_0000.json").write_text(json.dumps(
                dict(initial=INITIAL, reason="royals", result=1, moves=["x"] * 10, samples=dec)))
            on = B.Buffer([d], short_term=True)
            off = B.Buffer([d])
        want = B.short_term_targets(dec, 10, 1.0)
        np.testing.assert_allclose(on.st_t, want, atol=1e-6)
        self.assertEqual(on.st_t.shape, (3, len(B.SHORT_TERM_HORIZONS)))
        self.assertTrue(np.isnan(off.st_t).all())

    def test_capped_game_ends_at_its_material_score(self):
        s = [sample(p, p % 2, .5, .5) for p in (4, 5)]
        rec = dict(initial=INITIAL, final=INITIAL, reason="plycap", result=0, moves=["x"] * 6,
                   samples=s)
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "game_1_0000.json").write_text(json.dumps(rec))
            buf = B.Buffer([d], short_term=True, cap_score_max=.5)
        # equal material: the capped game scores as a draw for both sides
        np.testing.assert_allclose(buf.st_t, 0.0, atol=1e-6)


class HeadsTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        self.net = M.DaiNet(16, 1, 4)

    def test_forward_aux(self):
        x = torch.randn(2, 114, 15, 15)
        p, v, m = self.net(x, material=True)
        out = self.net.forward_aux(x, opponent_policy=True)
        torch.testing.assert_close(p, out["policy"])
        torch.testing.assert_close(v, out["wdl"])
        torch.testing.assert_close(m, out["material"])
        st = out["short_term"]
        self.assertEqual(tuple(st.shape), (2, M.SHORT_TERM_HEADS))
        self.assertTrue(bool((st.abs() < 1).all()))
        self.assertEqual(tuple(out["soft"].shape), (2, M.POLICY_SIZE))
        self.assertEqual(tuple(out["opponent"].shape), (2, M.POLICY_SIZE))
        self.assertEqual(tuple(out["fate"].shape), (2, M.BOARD))
        lean = self.net.forward_aux(x, soft_policy=False)
        self.assertNotIn("soft", lean)
        self.assertNotIn("opponent", lean)

    def test_checkpoint_without_the_new_heads_loads(self):
        new = M.SHORT_TERM_PREFIXES + M.SOFT_POLICY_PREFIXES
        old = {k: v for k, v in self.net.state_dict().items() if not k.startswith(new)}
        self.assertTrue(M.load_weights(M.DaiNet(16, 1, 4), old))   # material head present


class TrainSmokeTest(unittest.TestCase):
    def test_a_few_steps_with_both_losses(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "games"
            d.mkdir()
            for g in range(3):
                s = [sample(p, p % 2, .4 + .05 * g, 1 if p % 2 == 0 else 0) for p in range(4, 40, 3)]
                (d / f"game_{g}_0000.json").write_text(json.dumps(dict(
                    initial=INITIAL, reason="royals", result=1, moves=["x"] * 40, samples=s,
                    material=[0] * 41)))
            out = Path(tmp) / "net.pt"
            r = subprocess.run(
                [sys.executable, str(ROOT / "az/train.py"), "--games-dirs", str(d), "--out", str(out),
                 "--steps", "3", "--batch", "8", "--d-model", "16", "--blocks", "1", "--heads", "4",
                 "--amp", "off", "--value-target", "z", "--material-weight", "1",
                 "--material-horizon", "8", "--short-term-weight", "1",
                 "--soft-policy-weight", "8", "--log-every", "1"],
                capture_output=True, text=True, env={"CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin"})
            self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-2000:])
            self.assertIn(" st ", r.stdout)
            self.assertIn(" sp ", r.stdout)
            state = torch.load(out, weights_only=True)
            self.assertEqual(state["config"]["short_term_weight"], 1.0)
            fresh = M.DaiNet(16, 1, 4)
            before = fresh.sdbl[0].weight.clone()
            M.load_weights(fresh, state["model"])
            self.assertFalse(torch.equal(before, fresh.sdbl[0].weight))   # soft head trained


if __name__ == '__main__':
    unittest.main()
