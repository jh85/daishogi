"""Tests for Stage 1: TD(lambda) targets, truncation handling, raw pre-search
WDL recording, and masked value loss on truncated games."""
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
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "az"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import buffer as B  # noqa: E402
import model as M  # noqa: E402
from material_test import INITIAL  # noqa: E402

torch.set_num_threads(1)
PLANES = base64.b64encode(bytes(M.PACKED_BYTES)).decode()


def make_sample(ply, stm, q=0.5, z=0.5, net_wdl=(0.4, 0.2, 0.4), policy=None, wdl=None):
    s = dict(
        ply=ply,
        stm=stm,
        planes=PLANES,
        progress=ply / 1500.0,
        policy=policy if policy is not None else [[0, 0.75], [7, 0.25]],
        net_wdl=list(net_wdl),
        rootq=q,
        a0gb=q,
        z=z,
    )
    if wdl is not None:
        s["wdl"] = list(wdl)
    return s


def make_game(samples, result, reason, truncated=None, start_ply=0, moves=None):
    n = len(samples)
    rec = dict(
        initial=INITIAL,
        final=INITIAL,
        result=result,
        reason=reason,
        moves=moves if moves is not None else ["1k1j"] * n,
        samples=samples,
    )
    if start_ply:
        rec["start_ply"] = start_ply
    if truncated is not None:
        rec["truncated"] = truncated
        rec["outcome"] = None if truncated else result
    return rec


class NumericalFixturesTest(unittest.TestCase):
    def test_prompt_numerical_fixtures(self):
        stm = [0, 1, 0]
        x = [(0.5, 0.2, 0.3), (0.2, 0.3, 0.5), (0.6, 0.1, 0.3)]
        q = [0.7, 0.2, 0.6]

        # 1. Network source, Sente wins
        y = B.lambda_targets(x, stm, [1.0, 0.0, 0.0], lam=0.9)
        np.testing.assert_allclose(
            y, [(0.914, 0.039, 0.047), (0.03, 0.01, 0.96), (1.0, 0.0, 0.0)], atol=1e-12
        )

        # 2. Network source, truncated (plus last row masked via td_lambda_targets)
        y_trunc = B.lambda_targets(x, stm, None, lam=0.9)
        np.testing.assert_allclose(
            y_trunc, [(0.59, 0.12, 0.29), (0.3, 0.1, 0.6), (0.6, 0.1, 0.3)], atol=1e-12
        )
        samples = [make_sample(t, stm[t], q=q[t], net_wdl=x[t]) for t in range(3)]
        rec_trunc = make_game(samples, result=0, reason="plycap", truncated=True)
        ty, tmask = B.td_lambda_targets(rec_trunc, lam=0.9, source="network")
        np.testing.assert_allclose(ty, y_trunc, atol=1e-6)
        np.testing.assert_allclose(tmask, [1.0, 1.0, 0.0])

        # 3. Search source, Sente wins
        ys = B.search_targets(q, stm, [1.0, 0.0, 0.0], lam=0.9)
        np.testing.assert_allclose(
            ys, [(0.9196, 0.0, 0.0804), (0.056, 0.0, 0.944), (0.96, 0.0, 0.04)], atol=1e-12
        )

        # 4. Search source, truncated (no masking)
        ys_trunc = B.search_targets(q, stm, None, lam=0.9)
        np.testing.assert_allclose(
            ys_trunc, [(0.628, 0.0, 0.372), (0.38, 0.0, 0.62), (0.6, 0.0, 0.4)], atol=1e-12
        )
        sy, smask = B.td_lambda_targets(rec_trunc, lam=0.9, source="search")
        np.testing.assert_allclose(sy, ys_trunc, atol=1e-6)
        np.testing.assert_allclose(smask, [1.0, 1.0, 1.0])

        # 5. Search source, drawn under the rules
        ys_draw = B.search_targets(q, stm, [0.0, 1.0, 0.0], lam=0.9)
        np.testing.assert_allclose(
            ys_draw,
            [(0.1906, 0.729, 0.0804), (0.056, 0.81, 0.134), (0.06, 0.9, 0.04)],
            atol=1e-12,
        )
        rec_draw = make_game(samples, result=0, reason="repetition", truncated=False)
        dy, dmask = B.td_lambda_targets(rec_draw, lam=0.9, source="search")
        np.testing.assert_allclose(dy, ys_draw, atol=1e-6)
        np.testing.assert_allclose(dmask, [1.0, 1.0, 1.0])


class TdLambdaPropertiesTest(unittest.TestCase):
    def test_lambda_zero_one_step_bootstrapping(self):
        stm = [0, 1, 0, 1]
        x = [(0.5, 0.2, 0.3), (0.2, 0.3, 0.5), (0.6, 0.1, 0.3), (0.1, 0.4, 0.5)]
        # Network source lam=0: one-step bootstrap with perspective swap; last = outcome
        y_dec = B.lambda_targets(x, stm, [0.0, 0.0, 1.0], lam=0.0)
        np.testing.assert_allclose(
            y_dec,
            [
                (0.5, 0.3, 0.2),  # swap(x[1])
                (0.3, 0.1, 0.6),  # swap(x[2])
                (0.5, 0.4, 0.1),  # swap(x[3])
                (0.0, 0.0, 1.0),  # last_wdl
            ],
            atol=1e-12,
        )
        y_tr = B.lambda_targets(x, stm, None, lam=0.0)
        np.testing.assert_allclose(y_tr[-1], x[-1], atol=1e-12)
        np.testing.assert_allclose(y_tr[:-1], y_dec[:-1], atol=1e-12)

        # Search source lam=0: equals [q[t], 0, 1 - q[t]] (softz / own rootq)
        q = [0.8, 0.3, 0.65, 0.15]
        ys = B.search_targets(q, stm, [1.0, 0.0, 0.0], lam=0.0)
        want = np.stack([q, np.zeros(4), 1.0 - np.array(q)], axis=1)
        np.testing.assert_allclose(ys, want, atol=1e-12)

    def test_lambda_one_matches_z_labels(self):
        rng = np.random.default_rng(7)
        for winner in (1, -1, 0):
            for T in (5, 6):
                stm = [t % 2 for t in range(T)]
                q = rng.uniform(0.05, 0.95, size=T)
                raw = rng.dirichlet([1.0, 1.0, 1.0], size=T)
                samples = []
                for t in range(T):
                    if winner == 0:
                        z = 0.5
                    else:
                        z = 1.0 if (stm[t] == 0 and winner == 1) or (stm[t] == 1 and winner == -1) else 0.0
                    samples.append(make_sample(t, stm[t], q=float(q[t]), z=z, net_wdl=raw[t].tolist()))
                reason = "repetition" if winner == 0 else "royals"
                rec = make_game(samples, result=winner, reason=reason, truncated=False)
                with tempfile.TemporaryDirectory() as tmp:
                    d = Path(tmp)
                    (d / "game_1_0000.json").write_text(json.dumps(rec))
                    z_buf = B.Buffer([d], skip_plies=0)
                    z_tgt = z_buf.value_targets("z", 0.5)
                    for src in ("search", "network"):
                        td_buf = B.Buffer([d], skip_plies=0, td_lambda=1.0, td_source=src)
                        td_tgt = td_buf.value_targets("td-lambda", 0.5)
                        np.testing.assert_allclose(td_tgt, z_tgt, atol=1e-6)

    def test_short_term_targets_regression(self):
        rng = np.random.default_rng(42)
        lam = 1.0 - 1.0 / 16.0
        for winner, final_sente in ((1, 1.0), (-1, 0.0)):
            T = 37
            stm = [t % 2 for t in range(T)]
            q = rng.uniform(0.01, 0.99, size=T)
            samples = [
                make_sample(
                    t, stm[t], q=float(q[t]),
                    z=1.0 if ((stm[t] == 0) == (winner == 1)) else 0.0
                )
                for t in range(T)
            ]
            st = B.short_term_targets(samples, T, final_sente, horizons=(16,))[:, 0]
            rec = make_game(samples, result=winner, reason="royals", truncated=False)
            td, mask = B.td_lambda_targets(rec, lam=lam, source="search")
            np.testing.assert_allclose(td[:, 0], (1.0 + st) / 2.0, atol=1e-6)
            np.testing.assert_allclose(td[:, 1], 0.0, atol=1e-7)
            np.testing.assert_allclose(td[:, 2], (1.0 - st) / 2.0, atol=1e-6)
            np.testing.assert_allclose(mask, 1.0)

    def test_either_winner_and_perpetual_check_last_mover_loses(self):
        # Perpetual check: last mover (Sente, stm=0) gave perpetual check and LOST (result=-1)
        samples = [
            make_sample(0, 0, q=0.7, z=0.0, net_wdl=(0.6, 0.2, 0.2)),
            make_sample(1, 1, q=0.3, z=1.0, net_wdl=(0.2, 0.2, 0.6)),
            make_sample(2, 0, q=0.8, z=0.0, net_wdl=(0.7, 0.1, 0.2)),
        ]
        rec = make_game(samples, result=-1, reason="perpetual", truncated=False)
        yn, _ = B.td_lambda_targets(rec, lam=0.9, source="network")
        np.testing.assert_allclose(yn[-1], [0.0, 0.0, 1.0], atol=1e-6)
        ys, _ = B.td_lambda_targets(rec, lam=0.9, source="search")
        np.testing.assert_allclose(ys[-1], [0.08, 0.0, 0.92], atol=1e-6)

    def test_one_ply_game(self):
        s_dec = [make_sample(0, 0, q=0.7, z=1.0, net_wdl=(0.5, 0.2, 0.3))]
        # Decisive
        rec_w = make_game(s_dec, result=1, reason="royals", truncated=False)
        yn, mn = B.td_lambda_targets(rec_w, lam=0.9, source="network")
        ys, ms = B.td_lambda_targets(rec_w, lam=0.9, source="search")
        np.testing.assert_allclose(yn, [[1.0, 0.0, 0.0]], atol=1e-6)
        np.testing.assert_allclose(ys, [[0.97, 0.0, 0.03]], atol=1e-6)
        np.testing.assert_allclose(mn, [1.0])
        np.testing.assert_allclose(ms, [1.0])

        # Draw under rules
        rec_d = make_game(s_dec, result=0, reason="repetition", truncated=False)
        yn, _ = B.td_lambda_targets(rec_d, lam=0.9, source="network")
        ys, _ = B.td_lambda_targets(rec_d, lam=0.9, source="search")
        np.testing.assert_allclose(yn, [[0.0, 1.0, 0.0]], atol=1e-6)
        np.testing.assert_allclose(ys, [[0.07, 0.9, 0.03]], atol=1e-6)

        # Truncated 1-ply game: network last row MUST be masked!
        rec_t = make_game(s_dec, result=0, reason="game_plies", truncated=True)
        yn, mn = B.td_lambda_targets(rec_t, lam=0.9, source="network")
        ys, ms = B.td_lambda_targets(rec_t, lam=0.9, source="search")
        np.testing.assert_allclose(yn, [[0.5, 0.2, 0.3]], atol=1e-6)
        np.testing.assert_allclose(mn, [0.0])
        np.testing.assert_allclose(ys, [[0.7, 0.0, 0.3]], atol=1e-6)
        np.testing.assert_allclose(ms, [1.0])

    def test_long_game_over_600_plies(self):
        rng = np.random.default_rng(99)
        T = 750
        stm = [t % 2 for t in range(T)]
        q = rng.uniform(0.05, 0.95, size=T)
        raw = rng.dirichlet([2.0, 1.0, 2.0], size=T)
        samples = [
            make_sample(t, stm[t], q=float(q[t]), z=1.0 if stm[t] == 0 else 0.0,
                        net_wdl=raw[t].tolist())
            for t in range(T)
        ]
        for trunc in (False, True):
            rec = make_game(samples, result=0 if trunc else 1,
                            reason="plycap" if trunc else "royals", truncated=trunc)
            for src in ("search", "network"):
                y, mask = B.td_lambda_targets(rec, lam=0.9, source=src)
                self.assertEqual(y.shape, (T, 3))
                self.assertTrue(np.isfinite(y).all())
                self.assertTrue((y >= -1e-7).all() and (y <= 1.0 + 1e-7).all())
                np.testing.assert_allclose(y.sum(axis=1), 1.0, atol=1e-5)
                if trunc and src == "network":
                    self.assertEqual(mask[-1], 0.0)
                    self.assertTrue((mask[:-1] == 1.0).all())
                else:
                    self.assertTrue((mask == 1.0).all())

    def test_perspective_swaps_including_same_stm(self):
        x = [(0.5, 0.2, 0.3), (0.8, 0.1, 0.1), (0.2, 0.3, 0.5)]
        # stm[0]==stm[1]==0 (no swap), stm[1]!=stm[2] (swap)
        y = B.lambda_targets(x, [0, 0, 1], [1.0, 0.0, 0.0], lam=0.5)
        # y[2] = [1, 0, 0]
        # future at t=1: 0.5*x[2] + 0.5*y[2] = (0.6, 0.15, 0.25); swap -> (0.25, 0.15, 0.6)
        # future at t=0: 0.5*x[1] + 0.5*y[1] = (0.525, 0.125, 0.35); no swap!
        np.testing.assert_allclose(
            y, [(0.525, 0.125, 0.35), (0.25, 0.15, 0.6), (1.0, 0.0, 0.0)], atol=1e-12
        )

    def test_missing_or_misaligned_data_rejected(self):
        # Gap in plies (simulating full_prob < 1)
        s_gap = [make_sample(0, 0), make_sample(2, 0)]
        rec_gap = make_game(s_gap, result=1, reason="royals", truncated=False, moves=["a", "b", "c"])
        with self.assertRaisesRegex(ValueError, "incomplete|misaligned"):
            B.td_lambda_targets(rec_gap, lam=0.9, source="search")

        # Misaligned start_ply
        s_off = [make_sample(5, 0), make_sample(6, 1)]
        rec_off = make_game(s_off, result=1, reason="royals", truncated=False, start_ply=0)
        with self.assertRaisesRegex(ValueError, "misaligned"):
            B.td_lambda_targets(rec_off, lam=0.9, source="search")

        # Missing rootq
        s_noq = [make_sample(0, 0)]
        del s_noq[0]["rootq"]
        with self.assertRaisesRegex(ValueError, "rootq"):
            B.td_lambda_targets(make_game(s_noq, 1, "royals", False), lam=0.9, source="search")

        # Missing net_wdl for network source
        s_nowdl = [make_sample(0, 0)]
        del s_nowdl[0]["net_wdl"]
        with self.assertRaisesRegex(ValueError, "net_wdl"):
            B.td_lambda_targets(make_game(s_nowdl, 1, "royals", False), lam=0.9, source="network")

        # Invalid net_wdl sum
        s_badwdl = [make_sample(0, 0, net_wdl=(0.5, 0.5, 0.5))]
        with self.assertRaisesRegex(ValueError, "sum to 1"):
            B.td_lambda_targets(make_game(s_badwdl, 1, "royals", False), lam=0.9, source="network")

        # Invalid lam
        for bad_lam in (-0.1, 1.1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                B.lambda_targets([(0.5, 0.2, 0.3)], [0], [1, 0, 0], lam=bad_lam)

        # Invalid rootq
        s_badq = [make_sample(0, 0, q=1.5)]
        with self.assertRaises(ValueError):
            B.td_lambda_targets(make_game(s_badq, 1, "royals", False), lam=0.9, source="search")


class BufferIntegrationTest(unittest.TestCase):
    def test_targets_computed_before_skip_filter_trim_and_no_game_bleed(self):
        rng = np.random.default_rng(123)
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            # Two completely separate games: game 1 Sente wins, game 2 Gote wins
            g1_samples = [
                make_sample(p, p % 2, q=float(rng.uniform(0.1, 0.9)),
                            z=1.0 if p % 2 == 0 else 0.0,
                            net_wdl=rng.dirichlet([1, 1, 1]).tolist(),
                            policy=[[p, 0.6], [p + 10, 0.4]])
                for p in range(12)
            ]
            g2_samples = [
                make_sample(p, p % 2, q=float(rng.uniform(0.1, 0.9)),
                            z=0.0 if p % 2 == 0 else 1.0,
                            net_wdl=rng.dirichlet([1, 1, 1]).tolist(),
                            policy=[[p + 100, 0.8], [p + 200, 0.2]])
                for p in range(10)
            ]
            rec1 = make_game(g1_samples, result=1, reason="royals", truncated=False)
            rec2 = make_game(g2_samples, result=-1, reason="royals", truncated=False)
            p1, p2 = d / "game_1_0000.json", d / "game_2_0000.json"
            p1.write_text(json.dumps(rec1))
            p2.write_text(json.dumps(rec2))
            os.utime(p1, (100, 100))
            os.utime(p2, (200, 200))

            # Interrupted and corrupt games must be excluded without error
            (d / "game_3_0000.json").write_text("{corrupt json")
            (d / "game_4_0000.json").write_text(json.dumps(
                dict(reason="interrupted", interrupted=True, samples=[])))

            want1, _ = B.td_lambda_targets(rec1, lam=0.9, source="search")
            want2, _ = B.td_lambda_targets(rec2, lam=0.9, source="search")

            # Load with skip_plies=4 and max_positions=10 (keeps all 6 post-skip of game2 + last 4 of game1)
            buf = B.Buffer([d], max_positions=10, skip_plies=4, td_lambda=0.9, td_source="search")
            self.assertEqual(len(buf), 10)
            got = buf.value_targets("td-lambda", 0.5)
            # Chronological order: last 4 of game 1 (plies 8..11), then plies 4..9 of game 2
            expected = np.concatenate([want1[8:], want2[4:]], axis=0)
            np.testing.assert_allclose(got, expected, atol=1e-6)
            # Policy labels unchanged
            self.assertEqual(buf.pol_idx[0].tolist(), [8, 18])
            np.testing.assert_allclose(buf.pol_p[0], [0.6, 0.4], atol=1e-6)
            self.assertEqual(buf.pol_idx[-1].tolist(), [109, 209])
            np.testing.assert_allclose(buf.pol_p[-1], [0.8, 0.2], atol=1e-6)
            # True z remains available for metrics / legacy targets
            np.testing.assert_allclose(buf.z[:4], [1.0, 0.0, 1.0, 0.0])
            np.testing.assert_allclose(buf.z[4:], [0.0, 1.0, 0.0, 1.0, 0.0, 1.0])

    def test_explicit_wdl_rows_never_receive_td_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            # Puzzle record with explicit wdl labels (and intentionally non-consecutive plies)
            puz_samples = [
                make_sample(10, 0, q=0.2, z=1.0, wdl=[1.0, 0.0, 0.0]),
                make_sample(25, 1, q=0.9, z=0.5, wdl=[0.2, 0.6, 0.2]),
            ]
            (d / "game_puz_0000.json").write_text(json.dumps(dict(
                initial=INITIAL, reason="plycap", result=0, truncated=True, samples=puz_samples)))
            buf = B.Buffer([d], skip_plies=0, td_lambda=0.9, td_source="network")
            np.testing.assert_allclose(
                buf.value_targets("td-lambda", 0.5),
                [[1.0, 0.0, 0.0], [0.2, 0.6, 0.2]],
                atol=1e-6,
            )
            np.testing.assert_allclose(buf.value_mask("td-lambda"), [1.0, 1.0])
            np.testing.assert_allclose(buf.value_mask("outcome"), [1.0, 1.0])

    def test_outcome_masks_truncated_keeps_rules_draws_and_legacy_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            s_trunc = [make_sample(p, p % 2, q=0.5, z=0.5) for p in range(4, 8)]
            s_rep = [make_sample(p, p % 2, q=0.5, z=0.5) for p in range(4, 8)]
            s_win = [make_sample(p, p % 2, q=0.8, z=1.0 if p % 2 == 0 else 0.0) for p in range(4, 8)]
            p1, p2, p3 = d / "game_1_0000.json", d / "game_2_0000.json", d / "game_3_0000.json"
            p1.write_text(json.dumps(make_game(s_trunc, 0, "plycap", truncated=True, start_ply=4)))
            p2.write_text(json.dumps(make_game(s_rep, 0, "repetition", truncated=False, start_ply=4)))
            p3.write_text(json.dumps(make_game(s_win, 1, "royals", truncated=False, start_ply=4)))
            os.utime(p1, (10, 10))
            os.utime(p2, (20, 20))
            os.utime(p3, (30, 30))

            buf = B.Buffer([d], skip_plies=0)
            # Outcome mode: first 4 (truncated) masked, next 4 (repetition draw) and last 4 (win) unmasked
            omask = buf.value_mask("outcome")
            np.testing.assert_allclose(omask, [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1])
            # Legacy z / blend: all unmasked (plycap counted as draw)
            np.testing.assert_allclose(buf.value_mask("z"), np.ones(12))
            np.testing.assert_allclose(buf.value_mask("blend"), np.ones(12))
            np.testing.assert_allclose(buf.value_targets("z", 0.5)[:4], [[0, 1, 0]] * 4)
            np.testing.assert_allclose(buf.value_targets("outcome", 0.5)[4:8], [[0, 1, 0]] * 4)


class TrainingAndWorkerIntegrationTest(unittest.TestCase):
    def test_outcome_zero_value_gradient_on_truncated_games(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "games"
            d.mkdir()
            s = [make_sample(p, p % 2, q=0.6, z=0.5) for p in range(16)]
            (d / "game_1_0000.json").write_text(
                json.dumps(make_game(s, 0, "plycap", truncated=True))
            )
            init_ckpt = Path(tmp) / "init.pt"
            out_ckpt = Path(tmp) / "out.pt"
            torch.manual_seed(0)
            net = M.DaiNet(16, 1, 4)
            torch.save({"model": net.state_dict(), "step": 0,
                        "config": dict(d_model=16, blocks=1, heads=4)}, init_ckpt)
            before_v = {k: v.clone() for k, v in net.state_dict().items() if k.startswith(("vpool.", "vfc."))}
            before_p = net.q1.weight.clone()

            env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
            r = subprocess.run(
                [sys.executable, str(ROOT / "az/train.py"), "--games-dirs", str(d),
                 "--init-from", str(init_ckpt), "--out", str(out_ckpt),
                 "--steps", "4", "--batch", "8", "--skip-plies", "0", "--wd", "0",
                 "--d-model", "16", "--blocks", "1", "--heads", "4", "--amp", "off",
                 "--value-target", "outcome", "--log-every", "1"],
                capture_output=True, text=True, env=env,
            )
            self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-2000:])
            self.assertIn("v 0.0000", r.stdout)
            after = torch.load(out_ckpt, map_location="cpu", weights_only=True)["model"]
            # Value head weights must be completely unchanged (zero value loss / zero gradient)
            for k, v in before_v.items():
                torch.testing.assert_close(after[k], v)
            # Policy head weights must have updated
            self.assertFalse(torch.equal(after["q1.weight"], before_p))

    def test_worker_truncation_net_wdl_and_td_lambda_training(self):
        az = ROOT / "daishogi-az"
        if not az.exists():
            self.skipTest("daishogi-az not built")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            g_trunc = root / "trunc"
            g_win = root / "win"
            # 1. Truncated game via --ply-cap 16
            r = subprocess.run(
                [str(az), "--ply-cap", "16"],
                input=f"selfplay --games 1 --sims 4 --batch 4 --seed 5 --model-id testm --game-id g_tr --out {g_trunc}\nquit\n",
                capture_output=True, text=True, check=True,
            )
            self.assertIn("16 plies, plycap", r.stdout)
            rec_t = json.loads(next(g_trunc.glob("game_*.json")).read_text())
            self.assertTrue(rec_t["truncated"])
            self.assertIsNone(rec_t["outcome"])
            self.assertEqual(rec_t["result"], 0)
            self.assertEqual(rec_t["model_id"], "testm")
            self.assertEqual(rec_t["game_id"], "g_tr")
            self.assertEqual(len(rec_t["samples"]), 16)
            for s in rec_t["samples"]:
                self.assertIn("net_wdl", s)
                np.testing.assert_allclose(s["net_wdl"], [1 / 3, 1 / 3, 1 / 3], atol=1e-5)

            # 2. Immediate royal capture (1-ply decisive game): net_wdl must be
            # the raw pre-search evaluator WDL (1/3, 1/3, 1/3), NOT [1, 0, 0]!
            win_sfen = "15/6go8/7ki7/15/15/15/15/15/15/15/15/15/7RO7/15/KI14 b - 1"
            r2 = subprocess.run(
                [str(az)],
                input=(
                    f"position sfen {win_sfen}\n"
                    f"selfplay --games 1 --start position --sims 4 --batch 4 --seed 9 --out {g_win}\n"
                    "quit\n"
                ),
                capture_output=True, text=True, check=True,
            )
            self.assertIn("1 plies, royals, result 1", r2.stdout)
            rec_w = json.loads(next(g_win.glob("game_*.json")).read_text())
            self.assertFalse(rec_w["truncated"])
            self.assertEqual(rec_w["outcome"], 1)
            self.assertEqual(len(rec_w["samples"]), 1)
            self.assertEqual(rec_w["samples"][0]["rootq"], 1.0)
            np.testing.assert_allclose(rec_w["samples"][0]["net_wdl"], [1 / 3, 1 / 3, 1 / 3], atol=1e-5)

            # 3. Train with td-lambda (both search and network sources) on real records
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
            for src in ("search", "network"):
                out = root / f"net_{src}.pt"
                tr = subprocess.run(
                    [sys.executable, str(ROOT / "az/train.py"),
                     "--games-dirs", str(g_trunc), str(g_win), "--out", str(out),
                     "--steps", "2", "--batch", "8", "--skip-plies", "0",
                     "--d-model", "16", "--blocks", "1", "--heads", "4", "--amp", "off",
                     "--value-target", "td-lambda", "--td-lambda", "0.9", "--td-source", src,
                     "--log-every", "1"],
                    capture_output=True, text=True, env=env,
                )
                self.assertEqual(tr.returncode, 0, tr.stdout[-2000:] + tr.stderr[-2000:])
                self.assertIn(f"td-lambda (td_lambda 0.9, source {src})", tr.stdout)
                h = M.weights_hash(out)
                self.assertEqual(len(h), 64)


if __name__ == "__main__":
    unittest.main()
