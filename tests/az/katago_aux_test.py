"""KataGo-style auxiliary targets beyond the short-term heads: the piece-fate
targets (our counterpart of KataGo's ownership), the opponent-reply target,
policy-surprise sidecars and surprise-weighted sampling, and a few training
steps with all of them on."""
import base64
import json
import os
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
import encode as E  # noqa: E402
import model as M  # noqa: E402
from material_test import INITIAL  # noqa: E402

torch.set_num_threads(1)
PLANES = base64.b64encode(bytes(M.PACKED_BYTES)).decode()
SQ = E.parse_square
# Sente's go-between 5j steps to 5i and 5h; Gote's 5f steps to 5g and takes
# it on 5h by igui (5g5h5g: capture on the first step, back to the start).
MOVES = ["5j5i", "5f5g", "5i5h", "5g5h5g", "1k1j", "1e1f"]


def sample(ply, stm):
    return dict(ply=ply, stm=stm, planes=PLANES, progress=0, policy=[[0, .75], [7, .25]],
                z=.5, rootq=.5, a0gb=.5)


class PieceFateTest(unittest.TestCase):
    def test_capture_within_the_horizon(self):
        occ, cap = B.piece_fate(INITIAL, MOVES, [0, 1, 4], [0, 1, 0], horizon=4)
        start = E.Position(INITIAL)
        self.assertEqual(occ[0].sum(), sum(1 for pc in start.board if pc))
        # ply 0: the go-between on 5j is taken at ply 3 (within 4 plies)
        self.assertEqual(np.flatnonzero(cap[0]).tolist(), [SQ("5j")])
        # ply 1, Gote to move: the same piece, now on 5i, in the flipped frame
        self.assertEqual(np.flatnonzero(cap[1]).tolist(), [E.flip_square(SQ("5i"))])
        # ply 4: one piece fewer; Gote's igui left its go-between on 5g
        self.assertEqual(occ[2].sum(), occ[0].sum() - 1)
        self.assertTrue(occ[2][SQ("5g")])
        self.assertFalse(occ[2][SQ("5h")])
        self.assertFalse(cap[2].any())

    def test_horizon_excludes_later_captures(self):
        _, cap = B.piece_fate(INITIAL, MOVES, [0], [0], horizon=3)   # taken at ply 3: not within 3
        self.assertFalse(cap.any())

    def test_bad_record_rejected(self):
        with self.assertRaises(ValueError):
            B.piece_fate(INITIAL, ["5i5h"], [0], [0], horizon=4)        # 5i is empty


class OpponentReplyTest(unittest.TestCase):
    def test_reply_index(self):
        self.assertEqual(B.opponent_reply(MOVES, 0, 0), E.move_to_index("5f5g"))
        self.assertEqual(B.opponent_reply(MOVES, 0, 1), E.move_to_index(E.flip_usi_move("5f5g")))
        self.assertEqual(B.opponent_reply(MOVES, 2, 0), E.move_to_index("5g5h5g"))
        self.assertEqual(B.opponent_reply(MOVES, 5, 1), -1)


def write_game(d, name, samples, moves=MOVES):
    rec = dict(initial=INITIAL, reason="plycap", result=0, moves=moves, samples=samples,
               material=[0] * (len(moves) + 1))
    (d / name).write_text(json.dumps(rec))


class BufferTest(unittest.TestCase):
    def test_targets_and_sidecars(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            s = [sample(4, 0), sample(5, 1)]
            write_game(d, "game_1_0000.json", s)
            np.save(d / "game_1_0000.surprise.npy", np.array([.2, 1.4], dtype=np.float32))
            buf = B.Buffer([d], fate_horizon=4, opponent=True, surprise=True)
            off = B.Buffer([d])
        np.testing.assert_allclose(buf.surprise, [.2, 1.4])
        self.assertEqual(buf.opp.tolist(), [E.move_to_index("1e1f"), -1])  # ply 5 is the last move
        occ, _ = buf.fate(np.arange(2))
        self.assertTrue(occ.any(1).all())
        self.assertTrue(np.isnan(off.surprise).all())
        self.assertEqual(off.opp.tolist(), [-1, -1])
        self.assertFalse(off.fate(np.arange(2))[0].any())


class SearchValueTargetTest(unittest.TestCase):
    def test_blend_and_td_with_material_scoring(self):
        s = [dict(sample(p, p % 2), rootq=q) for p, q in ((4, .8), (5, .3))]
        rec = dict(initial=INITIAL, final=INITIAL, reason="plycap", result=0, moves=MOVES,
                   samples=s, material=[0] * 7)
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "game_1_0000.json").write_text(json.dumps(rec))
            buf = B.Buffer([d], cap_score_max=.5, short_term=True)
            plain = B.Buffer([d])
        z = buf.value_targets("z", 0)
        np.testing.assert_allclose(z, [[0, 1, 0], [0, 1, 0]])     # equal material: a draw
        np.testing.assert_allclose(buf.value_targets("blend", .5),
                                   [[.4, .5, .1], [.15, .5, .35]], atol=1e-6)
        t = buf.st_t[:, -1]
        td = buf.value_targets("td", 1.0, 256)
        np.testing.assert_allclose(td[:, 0], (1 + t) / 2, atol=1e-6)
        np.testing.assert_allclose(td.sum(1), 1, atol=1e-6)
        np.testing.assert_allclose(buf.value_targets("td", 0.0, 256), z, atol=1e-6)
        with self.assertRaises(ValueError):
            plain.value_targets("td", .5)          # needs material scoring
        with self.assertRaises(ValueError):
            buf.value_targets("softz", .5)


class AucTest(unittest.TestCase):
    def test_ranking(self):
        import heldout_loss as H
        self.assertEqual(H.auc(np.array([.9, .8]), np.array([.1, .2])), 1.0)
        self.assertEqual(H.auc(np.array([.1]), np.array([.9])), 0.0)
        self.assertEqual(H.auc(np.array([.5, .5]), np.array([.5])), 0.5)        # ties count half
        self.assertAlmostEqual(H.auc(np.array([.9, .4]), np.array([.5, .1])), 0.75)
        self.assertTrue(np.isnan(H.auc(np.array([]), np.array([.3]))))


class SurpriseScriptAndTrainingTest(unittest.TestCase):
    def test_sidecars_then_weighted_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            games, ckpts = root / "games" / "iter_000002", root / "ckpt"
            games.mkdir(parents=True)
            ckpts.mkdir()
            torch.manual_seed(0)
            net = M.DaiNet(16, 1, 4)
            torch.save({"model": net.state_dict(),
                        "config": dict(d_model=16, blocks=1, heads=4)}, ckpts / "iter_0001.pt")
            for g in range(3):
                write_game(games, f"game_{g}_0000.json", [sample(p, p % 2) for p in range(0, 12)])
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
            r = subprocess.run([sys.executable, str(ROOT / "az/surprise.py"), str(root / "games"),
                                str(ckpts), "--iters", "1", "2"],
                               capture_output=True, text=True, env=env)
            self.assertEqual(r.returncode, 0, r.stderr[-2000:])
            side = sorted(games.glob("*.surprise.npy"))
            self.assertEqual(len(side), 3)
            kl = np.load(side[0])
            self.assertEqual(len(kl), 12)
            self.assertTrue((kl >= -1e-6).all())
            out = root / "net.pt"
            r = subprocess.run(
                [sys.executable, str(ROOT / "az/train.py"), "--games-dirs", str(root / "games"),
                 "--out", str(out), "--steps", "3", "--batch", "8", "--d-model", "16",
                 "--blocks", "1", "--heads", "4", "--amp", "off", "--value-target", "z",
                 "--short-term-weight", "1", "--soft-policy-weight", "2", "--fate-weight", ".1",
                 "--fate-horizon", "4", "--opponent-weight", ".15", "--surprise-weight", ".5",
                 "--log-every", "1"],
                capture_output=True, text=True, env=env)
            self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-2000:])
            for tag in (" fate ", " opp ", "surprise weighting 0.5"):
                self.assertIn(tag, r.stdout)
            state = torch.load(out, weights_only=True)
            fresh = M.DaiNet(16, 1, 4)
            before = (fresh.fate[0].weight.clone(), fresh.oq1.weight.clone())
            M.load_weights(fresh, state["model"])
            self.assertFalse(torch.equal(before[0], fresh.fate[0].weight))   # trained
            self.assertFalse(torch.equal(before[1], fresh.oq1.weight))


if __name__ == '__main__':
    unittest.main()
