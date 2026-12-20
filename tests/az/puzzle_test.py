"""Puzzle records, offline verified puzzle generator/verifier, canonical dedup,
split leakage, label preservation across value targets, and raw-net puzzle eval."""
import base64
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "az"))
import encode as E  # noqa: E402
import make_puzzles as P  # noqa: E402
import make_start_archive as MSA  # noqa: E402
import model as M  # noqa: E402
import puzzle_eval as PE  # noqa: E402
from buffer import Buffer  # noqa: E402

# Gote to move, so the canonical (flipped) frame is exercised; move number 301 = ply 300.
SFEN = ("laknstircosigokigosicoirstknla/rc1cs1fl1btdebt1fl1cs1rc/1vo1ab1ewphlikrew1ab1vo1/"
        "rofdsmvmbidhdkfkdkdhbivmsmfdro/papapapapapapapapapapapapapapa/4gb5gb4/15/15/15/"
        "4GB5GB4/PAPAPAPAPAPAPAPAPAPAPAPAPAPAPA/ROFDSMVMBIDHDKFKDKDHBIVMSMFDRO/"
        "1VO1AB1EWKRLIPHEW1AB1VO1/RC1CS1FL1BTDEBT1FL1CS1RC/LAKNSTIRCOSIGOKIGOSICOIRSTKNLA w - 301")


class PuzzleRecordTest(unittest.TestCase):
    def test_sample_matches_encoder(self):
        smp = P.sample_record(SFEN, ["5e5f"])
        packed = np.frombuffer(base64.b64decode(smp["planes"]), dtype=np.uint8)
        planes = M.unpack_batch(packed.tobytes(), [smp["progress"]]).numpy()[0]
        np.testing.assert_array_equal(planes, E.encode_position(E.Position(SFEN)))
        self.assertEqual(smp["ply"], 300)
        self.assertEqual(smp["stm"], 1)
        self.assertEqual(smp["policy"], [[E.move_to_index(E.flip_usi_move("5e5f")), 1.0]])
        self.assertEqual(smp["policy_mask"], 1.0)
        self.assertEqual(smp["wdl"], [1.0, 0.0, 0.0])

    def test_explicit_wdl_overrides_z(self):
        with tempfile.TemporaryDirectory() as tmp:
            puzzle = P.sample_record(SFEN, ["5e5f"])
            contrast = P.contrast_record(SFEN, 0.6, "5e5f")
            (Path(tmp) / "game_p.json").write_text(json.dumps(dict(samples=[puzzle, contrast])))
            got = [[round(float(v), 4) for v in r] for r in Buffer([tmp]).value_targets("z", .5)]
            self.assertEqual(sorted(got), sorted([[1.0, 0.0, 0.0], [0.2, 0.8, 0.0]]))

    def test_proven_labels_preserved_across_all_value_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            win_s = P.sample_record(SFEN, ["5e5f"], outcome="win", ply=0, policy_mask=1.0)
            loss_s = P.sample_record(SFEN, [], outcome="loss", ply=0, policy_mask=0.0)
            masked_win = P.sample_record(SFEN, ["5e5f"], outcome="win", ply=0, policy_mask=0.0)
            rec = {"reason": "tsume", "result": 0, "initial": "", "moves": [],
                   "samples": [win_s, loss_s, masked_win]}
            (Path(tmp) / "game_p.json").write_text(json.dumps(rec))
            # Also write a near_miss file that Buffer MUST ignore!
            nm_rec = {"reason": "near_miss", "result": 0, "initial": "", "moves": [],
                      "samples": [win_s]}
            (Path(tmp) / "game_nm.json").write_text(json.dumps(nm_rec))

            # Even with skip_plies=4, ply=0 puzzle rows must NOT be dropped.
            buf = Buffer([tmp], skip_plies=4, td_lambda=0.9, td_source="search")
            self.assertEqual(len(buf), 3)
            np.testing.assert_allclose(buf.pol_mask, [1.0, 0.0, 0.0])
            expected = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], dtype=np.float32)
            for mode in ("z", "softz", "a0gb", "blend", "outcome", "td-lambda"):
                got = buf.value_targets(mode, lam=0.5)
                np.testing.assert_allclose(got, expected, atol=1e-6)
                mask = buf.value_mask(mode, mask_truncated=True)
                np.testing.assert_allclose(mask, [1.0, 1.0, 1.0])

    def test_canonical_key_flip_invariance(self):
        pos = E.Position(SFEN)
        flipped_sfen = P.sfen_of(pos.flipped(), 12)
        k1 = P.canonical_position_key(SFEN, counter_strike="all", rep_count=0)
        k2 = P.canonical_position_key(flipped_sfen, counter_strike="all", rep_count=0)
        self.assertEqual(k1, k2)
        k3 = P.canonical_position_key(SFEN, counter_strike="all", rep_count=1)
        self.assertNotEqual(k1, k3)


class VerifiedPuzzleDatasetTest(unittest.TestCase):
    def test_offline_deterministic_generation_verify_and_eval(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            # Build a tiny start archive first so we also test archive split preservation.
            arch_dir = tmp_p / "archive"
            MSA.build_archive(
                arch_dir, seed=7, sources=("safe", "attack"),
                safe_games=40, attack_games=10, safe_max_plies=1500,
                attack_d_max=2, d_max=16, val_fraction=0.25, workers=2,
            )
            val_archive_ids = {
                g["game_id"] for g in MSA.load_archive_games(arch_dir, split="val", source="safe")
            }

            ds1 = tmp_p / "puzzles_1"
            ds2 = tmp_p / "puzzles_2"
            common = dict(
                seed=3,
                start_archive=str(arch_dir),
                natural_max_back=5,
                constructed_families=12,
                constructed_reps=4,
                max_len=5,
                nodes=12000,
                complete_nodes=8000,
                workers=4,
            )
            m1 = P.build_verified_dataset(ds1, **common)
            m2 = P.build_verified_dataset(ds2, **common)

            # Byte-identical deterministic dataset_id
            self.assertEqual(m1["dataset_id"], m2["dataset_id"])
            self.assertGreater(m1["splits"]["train"]["total"], 0)
            self.assertGreater(m1["splits"]["val"]["total"], 0)
            self.assertGreater(m1["splits"]["eval"]["total"], 0)
            # Near-miss set present
            tot_nm = sum(m1["near_miss"][sp]["total"] for sp in ("train", "val", "eval"))
            self.assertGreater(tot_nm, 0)
            # Both outcomes present across dataset
            tot_win = sum(m1["splits"][sp]["by_outcome"].get("win", 0) for sp in ("train", "val", "eval"))
            tot_loss = sum(m1["splits"][sp]["by_outcome"].get("loss", 0) for sp in ("train", "val", "eval"))
            self.assertGreater(tot_win, 0)
            self.assertGreater(tot_loss, 0)
            # Both sources present across dataset
            sources_seen = set()
            for sp in ("train", "val", "eval"):
                sources_seen.update(m1["splits"][sp]["by_source"].keys())
            self.assertIn("natural_safe", sources_seen)
            self.assertIn("constructed", sources_seen)

            # Archive held-out games must NEVER enter train!
            train_rows = [json.loads(l) for l in (ds1 / "train" / "puzzles.jsonl").read_text().splitlines() if l]
            train_gids = {r["game_id"] for r in train_rows if r.get("game_id")}
            self.assertFalse(train_gids & val_archive_ids)

            # Full verifier replays all solutions & PVs through ./daishogi batch
            vres = P.verify_puzzle_dataset(ds1)
            self.assertTrue(vres["disjoint_splits"])
            self.assertGreater(vres["pvs_replayed"], 0)
            self.assertGreater(vres["solution_moves_checked"], 0)

            # Evaluate a tiny random net on val split + near-miss set on CPU
            torch.manual_seed(0)
            net = M.DaiNet(d_model=32, blocks=1, heads=4)
            ckpt = tmp_p / "tiny.pt"
            torch.save({"model": net.state_dict(), "step": 0,
                        "config": {"d_model": 32, "blocks": 1, "heads": 4}}, ckpt)
            ev = PE.evaluate_puzzle_dataset(ckpt, ds1, split="val", device="cpu")
            self.assertIsNotNone(ev["wdl_loss"])
            self.assertTrue(np.isfinite(ev["wdl_loss"]))
            if ev["n_policy_unmasked"] > 0:
                self.assertGreater(ev["policy_mass"], 0.0)
            if ev["near_miss_n"] > 0:
                self.assertGreaterEqual(ev["near_miss_mean_p_win"], 0.0)
                self.assertLessEqual(ev["near_miss_mean_p_win"], 1.0)

    def test_split_leakage_detector_catches_injected_duplicate(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds = Path(tmp) / "ds"
            P.build_verified_dataset(
                ds, seed=5, natural_games=25, natural_max_back=5,
                constructed_families=12, constructed_reps=4,
                max_len=3, nodes=30000, complete_nodes=15000, workers=2,
            )
            # Inject a flipped duplicate of a val row into train and verify detection!
            val_lines = (ds / "val" / "puzzles.jsonl").read_text().splitlines()
            self.assertTrue(val_lines)
            leaked = json.loads(val_lines[0])
            leaked["split"] = "train"
            leaked["puzzle_id"] = "leaked_1"
            leaked["family_id"] = "leaked_fam"
            leaked["game_id"] = None
            leaked["sfen"] = P.sfen_of(E.Position(leaked["sfen"]).flipped(), leaked["ply"])
            train_p = ds / "train" / "puzzles.jsonl"
            train_p.write_text(train_p.read_text() + json.dumps(leaked) + "\n")
            # Recompute dataset_id so we specifically test the canonical-key leakage check
            man = json.loads((ds / "manifest.json").read_text())
            skeys = (
                "schema_version", "seed", "promotion", "counter_strike", "ply_cap",
                "max_len", "nodes", "complete_nodes", "natural_games", "natural_max_back",
                "constructed_families", "constructed_reps", "val_fraction", "eval_fraction",
                "hanging_share", "loss_share", "start_archive_id",
            )
            man["dataset_id"] = P._compute_dataset_id(
                {k: man[k] for k in skeys},
                {sp: (ds / sp / "puzzles.jsonl").read_bytes() for sp in ("train", "val", "eval")},
                {sp: (ds / "near_miss" / f"{sp}.jsonl").read_bytes() for sp in ("train", "val", "eval")},
            )
            (ds / "manifest.json").write_text(json.dumps(man, indent=2) + "\n")
            with self.assertRaisesRegex(RuntimeError, "canonical position key leakage"):
                P.verify_puzzle_dataset(ds)


if __name__ == "__main__":
    unittest.main()
