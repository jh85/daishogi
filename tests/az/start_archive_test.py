"""Tests for Stage 2: deterministic start archive, exact replay/history/ply
count/repetition planes, backward & visited start modes, schedules, and both
run_loop.py worker paths (static and --dynamic-games)."""
import base64
from collections import Counter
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
sys.path.insert(0, str(ROOT / "az"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import encode as enc  # noqa: E402
import make_start_archive as MSA  # noqa: E402
import model as M  # noqa: E402
import start_archive as SA  # noqa: E402
from encode_test import Cli  # noqa: E402
from selfplay_test import unpack_planes  # noqa: E402


class StartArchiveBuildAndSamplingTest(unittest.TestCase):
    def test_safe_attack_archive_determinism_proofs_weights_and_split_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            a1 = Path(tmp) / "arch_w1"
            a2 = Path(tmp) / "arch_w4"
            a3 = Path(tmp) / "arch_diff_w"
            a4 = Path(tmp) / "arch_diff_lim"
            m1 = MSA.build_archive(
                a1, seed=1, sources=("safe", "attack"),
                safe_games=60, attack_games=12, safe_max_plies=1500,
                attack_d_max=2, d_max=32, val_fraction=0.25, workers=1,
            )
            m2 = MSA.build_archive(
                a2, seed=1, sources=("safe", "attack"),
                safe_games=60, attack_games=12, safe_max_plies=1500,
                attack_d_max=2, d_max=32, val_fraction=0.25, workers=4,
            )
            # Byte-identical across worker counts and identical archive_id
            self.assertEqual(m1["archive_id"], m2["archive_id"])
            for name in ("games.jsonl", "entries.jsonl"):
                self.assertEqual((a1 / name).read_bytes(), (a2 / name).read_bytes())

            # Changing weights or ply limit MUST change archive_id
            m3 = MSA.build_archive(
                a3, seed=1, sources=("safe", "attack"),
                safe_games=60, attack_games=12, safe_max_plies=1500,
                attack_d_max=2, d_max=32, val_fraction=0.25,
                source_weights="safe=0.5,attack=0.2,selfplay=0.3,uniform=0.0", workers=4,
            )
            self.assertNotEqual(m1["archive_id"], m3["archive_id"])
            m4 = MSA.build_archive(
                a4, seed=1, sources=("safe", "attack"),
                safe_games=60, attack_games=12, safe_max_plies=1200,
                attack_d_max=2, d_max=32, val_fraction=0.25, workers=4,
            )
            self.assertNotEqual(m1["archive_id"], m4["archive_id"])

            # Engine verifies exact replay + all d=1,2,3 proofs on every safe mate game!
            vres = MSA.verify_archive(a1)
            self.assertEqual(vres["games_verified"], m1["counts"]["decisive_games"])
            self.assertEqual(vres["safe_proofs_verified"], m1["by_source"]["safe"]["decisive_games"])
            self.assertGreater(vres["safe_proofs_verified"], 0)
            self.assertGreater(m1["by_source"]["safe"]["train_games"], 0)
            self.assertGreater(m1["by_source"]["safe"]["val_games"], 0)

            # Check attack entries obey attack_d_max = 2, and safe d=1,2,3 have proof metadata only (no wdl)
            attack_ds = set()
            safe_proof_ds = set()
            for line in (a1 / "entries.jsonl").read_text().splitlines():
                e = json.loads(line)
                self.assertNotIn("wdl", e)
                if e["source"] == "attack":
                    attack_ds.add(e["distance"])
                elif e["source"] == "safe" and "proof" in e:
                    safe_proof_ds.add(e["distance"])
            self.assertEqual(attack_ds, {1, 2})
            self.assertEqual(safe_proof_ds, {1, 2, 3})

            # Only training-split entries sampled; empty selfplay redistributes 0.3 over safe(0.6)/attack(0.1)
            val_ids = {g["game_id"] for g in SA.load_archive_games(a1, split="val")}
            train_ids = {g["game_id"] for g in SA.load_archive_games(a1, split="train")}
            self.assertFalse(val_ids & train_ids)

            arch = SA.StartArchive(d_max=32)  # default weights: safe=0.6, attack=0.1, selfplay=0.3
            arch.load_dir(a1, split="train")
            rng = np.random.default_rng(7)
            src_counts = Counter()
            for _ in range(4000):
                spec = arch.sample(frontier_d=8, rng=rng, game_plies=64)
                gid = spec.entry_id.rsplit("_d", 1)[0]
                self.assertIn(gid, train_ids)
                self.assertNotIn(gid, val_ids)
                if spec.source == "attack":
                    self.assertIn(spec.distance, (1, 2))
                src_counts[spec.source] += 1
            self.assertAlmostEqual(src_counts["safe"] / 4000, 0.6 / 0.7, delta=0.03)
            self.assertAlmostEqual(src_counts["attack"] / 4000, 0.1 / 0.7, delta=0.03)
            self.assertEqual(src_counts["uniform"], 0)

            # Once selfplay has decisive games, weights match 0.6 / 0.1 / 0.3!
            arch.add_selfplay_game({
                "game_id": "g_sp1", "initial": SA.INITIAL,
                "moves": ["1k1j", "1e1f", "2k2j", "2e2f", "3k3j", "3e3f"],
                "result": 1, "truncated": False, "reason": "royals", "samples": [],
            })
            src_counts2 = Counter(arch.sample(frontier_d=8, rng=rng).source for _ in range(5000))
            self.assertAlmostEqual(src_counts2["safe"] / 5000, 0.6, delta=0.03)
            self.assertAlmostEqual(src_counts2["attack"] / 5000, 0.1, delta=0.025)
            self.assertAlmostEqual(src_counts2["selfplay"] / 5000, 0.3, delta=0.03)

    def test_session1_archive_still_loads_and_verifies(self):
        # Build a synthetic schema v1 (session 1) archive with source='random'
        with tempfile.TemporaryDirectory() as tmp:
            a1 = Path(tmp) / "v1_arch"
            # Generate 4 real uniform games first, then format as schema_version=1
            a_u = Path(tmp) / "tmp_u"
            MSA.build_archive(a_u, seed=3, sources=("uniform",), uniform_games=4, d_max=16, val_fraction=0.25)
            games = SA.load_archive_games(a_u)
            v1_games, v1_entries = [], []
            for g in games:
                g1 = dict(g)
                g1["source"] = "random"
                g1["game_id"] = f"random_s{g['seed']}"
                g1.pop("policy", None)
                v1_games.append(json.dumps(g1, separators=(",", ":"), sort_keys=True))
                init_stm = 0 if g1["initial_sfen"].split()[1] == "b" else 1
                for d in range(1, min(16, g1["length"]) + 1):
                    ply = g1["length"] - d
                    e = {
                        "entry_id": f"{g1['game_id']}_d{d}",
                        "game_id": g1["game_id"],
                        "source": "random",
                        "distance": d,
                        "ply": ply,
                        "stm": (init_stm + ply) % 2,
                        "winner": g1["result"],
                        "split": g1["split"],
                        "seed": g1["seed"],
                    }
                    v1_entries.append(json.dumps(e, separators=(",", ":"), sort_keys=True))
            gb = ("\n".join(v1_games) + "\n").encode("utf-8")
            eb = ("\n".join(v1_entries) + "\n").encode("utf-8")
            settings = {
                "schema_version": 1, "seed": 3, "games_requested": 4, "d_max": 16,
                "val_fraction": 0.25, "promotion": "default", "counter_strike": "default",
                "max_plies": 0, "sources": ["random"],
            }
            aid = SA.compute_archive_id(settings, gb, eb)
            a1.mkdir()
            (a1 / "games.jsonl").write_bytes(gb)
            (a1 / "entries.jsonl").write_bytes(eb)
            (a1 / "manifest.json").write_text(json.dumps({"archive_id": aid, **settings}, indent=2) + "\n")

            vres = MSA.verify_archive(a1)
            self.assertEqual(vres["schema_version"], 1)
            self.assertEqual(vres["games_verified"], len(games))
            # Loads and samples under BOTH default session 1b weights and explicit session 1 weights
            for weights in (None, {"random": 1.0, "selfplay": 1.0}):
                arch = SA.StartArchive(source_weights=weights, d_max=16)
                arch.load_dir(a1, split="train")
                spec = arch.sample(frontier_d=8, rng=np.random.default_rng(1), game_plies=32)
                self.assertEqual(spec.source, "random")
                self.assertTrue(spec.use_history)

    def test_determinism_replay_and_split_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            a1 = Path(tmp) / "arch1"
            a2 = Path(tmp) / "arch2"
            a3 = Path(tmp) / "arch3"
            m1 = MSA.build_archive(a1, seed=10, sources=("uniform",), uniform_games=8, d_max=32, val_fraction=0.25, workers=1)
            m2 = MSA.build_archive(a2, seed=10, sources=("uniform",), uniform_games=8, d_max=32, val_fraction=0.25, workers=4)
            m3 = MSA.build_archive(a3, seed=11, sources=("uniform",), uniform_games=8, d_max=32, val_fraction=0.25, workers=1)

            # Exact byte determinism from seed
            self.assertEqual(m1["archive_id"], m2["archive_id"])
            for name in ("games.jsonl", "entries.jsonl"):
                self.assertEqual((a1 / name).read_bytes(), (a2 / name).read_bytes())
            # Different seed -> different archive_id
            self.assertNotEqual(m1["archive_id"], m3["archive_id"])
            # Different d_max -> different archive_id
            a4 = Path(tmp) / "arch4"
            m4 = MSA.build_archive(a4, seed=10, sources=("uniform",), uniform_games=8, d_max=16, val_fraction=0.25)
            self.assertNotEqual(m1["archive_id"], m4["archive_id"])

            # Exact replay of every stored game via ./daishogi batch
            vres = MSA.verify_archive(a1)
            self.assertEqual(vres["games_verified"], m1["counts"]["decisive_games"])
            self.assertGreater(vres["train_games"], 0)
            self.assertGreater(vres["val_games"], 0)

            # Only training-split entries may ever be sampled as starts
            val_game_ids = {g["game_id"] for g in SA.load_archive_games(a1, split="val")}
            train_game_ids = {g["game_id"] for g in SA.load_archive_games(a1, split="train")}
            self.assertFalse(val_game_ids & train_game_ids)

            arch = SA.StartArchive(source_weights={"uniform": 1.0, "selfplay": 1.0}, d_max=32)
            arch.load_dir(a1, split="train")
            rng = np.random.default_rng(7)
            dist_counts = Counter()
            for _ in range(2000):
                spec = arch.sample(frontier_d=8, rng=rng, game_plies=64)
                self.assertEqual(spec.source, "uniform")
                self.assertEqual(spec.game_plies, 64)
                self.assertTrue(spec.use_history)
                self.assertIn(spec.distance, range(1, 9))
                gid = spec.entry_id.rsplit("_d", 1)[0]
                self.assertIn(gid, train_game_ids)
                self.assertNotIn(gid, val_game_ids)
                self.assertEqual(len(spec.prefix_moves), spec.start_ply)
                dist_counts[spec.distance] += 1
            # Uniform over d = 1..8 (expected 250 each)
            for d in range(1, 9):
                self.assertGreater(dist_counts[d], 180)
                self.assertLess(dist_counts[d], 320)

            # Verify every sampled unique start replays to an ongoing position
            gen = Cli([str(ROOT / "daishogi"), "batch"])
            try:
                for d in (1, 4, 8, 16, 32):
                    spec = arch.sample(frontier_d=d, rng=rng, game_plies=64)
                    gen.send(spec.position_command())
                    st = gen.cmd("status")
                    self.assertEqual(st, "status ongoing", f"{spec.entry_id}: {st}")
            finally:
                gen.close()

    def test_source_weights_and_selfplay_decisive_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            a1 = Path(tmp) / "arch"
            MSA.build_archive(a1, seed=5, sources=("uniform",), uniform_games=4, d_max=16, val_fraction=0.25)
            arch = SA.StartArchive(
                source_weights=SA.parse_source_weights("uniform=1.0,selfplay=3.0"),
                d_max=16,
            )
            arch.load_dir(a1, split="train")
            # Truncated and drawn games must NOT be added
            self.assertEqual(arch.add_selfplay_game({
                "game_id": "g_tr", "initial": SA.INITIAL, "moves": ["1k1j"] * 10,
                "result": 0, "truncated": True, "reason": "game_plies", "samples": [],
            }), 0)
            self.assertEqual(arch.add_selfplay_game({
                "game_id": "g_draw", "initial": SA.INITIAL, "moves": ["1k1j"] * 10,
                "result": 0, "truncated": False, "reason": "repetition", "samples": [],
            }), 0)
            # Decisive selfplay game IS added
            added = arch.add_selfplay_game({
                "game_id": "g_win", "initial": SA.INITIAL,
                "start": {"root_sfen": SA.INITIAL, "prefix_moves": ["1k1j", "1e1f"]},
                "start_ply": 2,
                "moves": ["2k2j", "2e2f", "3k3j", "3e3f", "4k4j", "4e4f"],
                "result": 1, "truncated": False, "reason": "royals", "samples": [],
            })
            self.assertEqual(added, 6)

            rng = np.random.default_rng(123)
            src_counts = Counter(arch.sample(6, rng).source for _ in range(4000))
            sp_frac = src_counts["selfplay"] / 4000
            self.assertAlmostEqual(sp_frac, 0.75, delta=0.03)

            # Save/load round trip of per-run self-play archive
            sp_path = Path(tmp) / "sp_state.json"
            arch.save_selfplay_state(sp_path)
            arch2 = SA.StartArchive(source_weights={"random": 1.0, "selfplay": 1.0}, d_max=16)
            arch2.load_dir(a1, split="train")
            self.assertEqual(arch2.load_selfplay_state(sp_path), 6)
            self.assertEqual(arch2.counts_by_source()["selfplay"], 6)


class FrontierScheduleTest(unittest.TestCase):
    def test_fixed_schedule(self):
        sched = SA.FrontierSchedule(mode="fixed", d0=8, d_max=256, ramp_iters=50)
        self.assertEqual(sched.frontier(0), 8)
        self.assertEqual(sched.frontier(25), 132)
        self.assertEqual(sched.frontier(50), 256)
        self.assertEqual(sched.frontier(100), 256)
        # Monotone non-decreasing
        vals = [sched.frontier(i) for i in range(60)]
        self.assertEqual(vals, sorted(vals))

    def test_adaptive_schedule_grows_and_never_shrinks(self):
        sched = SA.FrontierSchedule(
            mode="adaptive", d0=8, d_max=32, adaptive_factor=1.5,
            adaptive_threshold=0.5, adaptive_window=2, adaptive_min_games=2,
        )
        # Top quarter of [1, 8] is {6, 7, 8}
        self.assertEqual(sched.top_quarter_min(8), 6)
        dec_hi = {"start": {"distance": 7}, "truncated": False, "result": 1}
        tr_hi = {"start": {"distance": 8}, "truncated": True, "result": 0}
        dec_lo = {"start": {"distance": 2}, "truncated": False, "result": 1}

        # Iter 0: below window
        d, grew = sched.observe_iteration(0, [dec_hi, dec_lo])
        self.assertEqual((d, grew), (8, False))
        # Iter 1: 2/2 decisive in top quarter over window=2 -> grows 8 -> 12
        d, grew = sched.observe_iteration(1, [dec_hi])
        self.assertEqual((d, grew), (12, True))
        # Iter 2 & 3: 0% decisive -> must NEVER shrink!
        for it in (2, 3, 4):
            d, grew = sched.observe_iteration(it, [{"start": {"distance": 12}, "truncated": True, "result": 0}])
            self.assertEqual((d, grew), (12, False))
        # Round-trip serialization
        restored = SA.FrontierSchedule.from_dict(sched.to_dict())
        self.assertEqual(restored.frontier(5), 12)
        self.assertEqual(restored.history, sched.history)


class VisitedStateBufferTest(unittest.TestCase):
    def test_empty_fallback_capacity_uniformity_and_nonterminal(self):
        buf = SA.VisitedStateBuffer(capacity=10)
        rng = np.random.default_rng(1)
        # Empty fallback -> initial position
        empty_spec = buf.sample(rng, game_plies=64)
        self.assertEqual(empty_spec.source, "initial")
        self.assertFalse(empty_spec.use_history)
        self.assertEqual(empty_spec.game_plies, 0)

        # Add 3 games of 12 moves each -> 11 nonterminal positions per game (ply 1..11; ply 0 skipped)
        # Final terminal position (ply 12) is NEVER added!
        for g in range(3):
            moves = [f"m{g}_{k}" for k in range(12)]
            added = buf.add_game({
                "game_id": f"g{g}", "initial": SA.INITIAL, "moves": moves,
                "result": 1, "truncated": False, "reason": "royals", "samples": [],
            })
            self.assertEqual(added, 11)
        # Circular buffer capped at 10; holds only the newest 10 (ply 2..11 of g2)
        self.assertEqual(len(buf), 10)
        self.assertEqual(len(buf.traces), 1)  # evicted g0 and g1 traces garbage-collected!
        plies = sorted(s["ply"] for s in buf.slots)
        self.assertEqual(plies, list(range(2, 12)))

        # Uniform sampling check
        counts = Counter(buf.sample(rng, game_plies=50).start_ply for _ in range(5000))
        for p in range(2, 12):
            self.assertGreater(counts[p], 400)
            self.assertLess(counts[p], 600)
        s = buf.sample(rng, game_plies=50)
        self.assertEqual(s.mode, "visited")
        self.assertEqual(s.source, "visited")
        self.assertTrue(s.use_history)
        self.assertEqual(s.game_plies, 50)
        self.assertEqual(len(s.prefix_moves), s.start_ply)
        self.assertEqual(s.prefix_moves, [f"m2_{k}" for k in range(s.start_ply)])

        # Save / load round-trip
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "vis.json"
            buf.save(p)
            buf2 = SA.VisitedStateBuffer.load(p)
            self.assertEqual(len(buf2), 10)
            self.assertEqual(buf2.slots, buf.slots)
            self.assertEqual(buf2.traces, buf.traces)


class HistoryPlyAndRepetitionPlanesTest(unittest.TestCase):
    def test_exact_planes_repetition_state_and_game_plies_budget(self):
        az_bin = str(ROOT / "daishogi-az")
        # 8-ply cycle: startpos recurs at ply 0, ply 4, and ply 8 (repCount == 2!).
        cycle8 = ["11j11i", "5f5g", "11i11j", "5g5f", "11j11i", "5f5g", "11i11j", "5g5f"]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "g1"
            az = Cli([az_bin, "--ply-cap", "200"])
            try:
                self.assertEqual(az.cmd(f"position startpos moves {' '.join(cycle8)}"), "ok")
                enc_line = az.cmd("encode").split()
                self.assertEqual(enc_line[0], "planes")
                want_planes = np.array([float(x) for x in enc_line[1:]], dtype=np.float32).reshape(
                    enc.NUM_PLANES, enc.BOARD
                )
                # Confirm rep planes 111 & 112 are both 1.0, and progress is 8/200
                self.assertEqual(want_planes[111, 0], 1.0)
                self.assertEqual(want_planes[112, 0], 1.0)
                self.assertAlmostEqual(want_planes[113, 0], 8.0 / 200.0, places=5)

                # Now run selfplay --start history --game-plies 6 from this exact position
                line = az.cmd(
                    f"selfplay --games 1 --start history --game-plies 6 --sims 4 --batch 4 "
                    f"--seed 7 --start-mode backward --start-entry e_test "
                    f"--start-source random --start-distance 12 --out {out}"
                )
                self.assertIn("game 0:", line)
            finally:
                az.close()

            rec = json.loads(next(out.glob("game_*.json")).read_text())
            self.assertEqual(rec["start_ply"], 8)
            self.assertEqual(rec["start"]["mode"], "backward")
            self.assertEqual(rec["start"]["entry"], "e_test")
            self.assertEqual(rec["start"]["source"], "random")
            self.assertEqual(rec["start"]["distance"], 12)
            self.assertEqual(rec["start"]["game_plies"], 6)
            self.assertEqual(rec["start"]["prefix_moves"], cycle8)
            self.assertLessEqual(len(rec["moves"]), 6)
            if rec["truncated"]:
                self.assertEqual(rec["reason"], "game_plies")
                self.assertEqual(len(rec["moves"]), 6)
                self.assertIsNone(rec["outcome"])
            # First sample MUST have identical planes (including rep planes and progress = 8/200,
            # untouched by --game-plies 6!).
            s0 = rec["samples"][0]
            self.assertEqual(s0["ply"], 8)
            self.assertAlmostEqual(s0["progress"], 8.0 / 200.0, places=4)
            got_planes = unpack_planes(s0["planes"], s0["progress"])
            np.testing.assert_allclose(got_planes, want_planes, atol=1e-4)

    def test_budgeted_start_past_global_ply_cap_still_plays(self):
        az_bin = str(ROOT / "daishogi-az")
        # 12 legal moves with --ply-cap 10 and --game-plies 5: must play up to 5 plies!
        moves12 = ["1k1j", "1e1f", "2k2j", "2e2f", "3k3j", "3e3f",
                   "4k4j", "4e4f", "6k6j", "6e6f", "7k7j", "7e7f"]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "g_over"
            r = subprocess.run(
                [az_bin, "--ply-cap", "10"],
                input=(
                    f"position startpos moves {' '.join(moves12)}\n"
                    f"selfplay --games 1 --start history --game-plies 5 --sims 4 --batch 4 "
                    f"--seed 3 --out {out}\nquit\n"
                ),
                capture_output=True, text=True, check=True,
            )
            self.assertIn("game 0: 5 plies, game_plies", r.stdout)
            rec = json.loads(next(out.glob("game_*.json")).read_text())
            self.assertTrue(rec["truncated"])
            self.assertEqual(rec["reason"], "game_plies")
            self.assertEqual(rec["start_ply"], 12)
            self.assertEqual([s["ply"] for s in rec["samples"]], [12, 13, 14, 15, 16])
            self.assertEqual(rec["samples"][0]["progress"], 1.0)


class RunLoopStartModesSmokeTest(unittest.TestCase):
    def test_backward_and_visited_dynamic_and_static_with_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arch = root / "archive"
            MSA.build_archive(arch, seed=1, sources=("safe", "attack"), safe_games=40, attack_games=8, d_max=16, val_fraction=0.2)
            base_ckpt = root / "base.pt"
            torch.manual_seed(0)
            net = M.DaiNet(16, 1, 4)
            torch.save({"model": net.state_dict(), "step": 0,
                        "config": dict(d_model=16, blocks=1, heads=4)}, base_ckpt)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1")

            # 1. Backward mode with --dynamic-games (1 iter + resume 1 iter)
            run_b = root / "run_backward"
            base_cmd = [
                sys.executable, str(ROOT / "az/run_loop.py"),
                "--run-dir", str(run_b), "--workers", "2", "--games", "2", "--dynamic-games",
                "--sims", "4", "--batch", "4", "--temp-plies", "-1", "--full-prob", "1.0",
                "--mate-nodes", "0", "--probe-depth", "0", "--ply-cap", "30",
                "--game-plies", "12", "--start-mode", "backward", "--start-archive", str(arch),
                "--start-d0", "4", "--start-d-max", "12", "--start-ramp-iters", "4",
                "--init-start-prob", "0.25", "--value-target", "td-lambda", "--td-lambda", "0.9",
                "--skip-plies", "0", "--train-steps", "2", "--train-batch", "4",
                "--d-model", "16", "--blocks", "1", "--heads", "4", "--amp", "off",
                "--iterations", "1", "--seed", "7",
            ]
            r1 = subprocess.run(
                base_cmd + ["--init-from", str(base_ckpt), "--fresh-init"],
                capture_output=True, text=True, env=env, timeout=180,
            )
            self.assertEqual(r1.returncode, 0, r1.stdout[-1500:] + r1.stderr[-1500:])
            self.assertTrue((run_b / "start_state.json").exists())
            r2 = subprocess.run(base_cmd + ["--resume"], capture_output=True, text=True, env=env, timeout=180)
            self.assertEqual(r2.returncode, 0, r2.stdout[-1500:] + r2.stderr[-1500:])
            self.assertTrue((run_b / "ckpt/iter_0001.pt").exists())
            hist = [json.loads(x) for x in (run_b / "start_history.jsonl").read_text().splitlines() if x]
            self.assertEqual([h["iter"] for h in hist], [0, 1])
            self.assertEqual([h["frontier_d"] for h in hist], [4, 6])

            # 2. Visited mode with static workers (2 iters: iter 0 falls back to initial, iter 1 uses visited)
            run_v = root / "run_visited"
            v_cmd = [
                sys.executable, str(ROOT / "az/run_loop.py"),
                "--run-dir", str(run_v), "--init-from", str(base_ckpt), "--fresh-init",
                "--workers", "2", "--games", "2",
                "--sims", "4", "--batch", "4", "--temp-plies", "-1", "--full-prob", "1.0",
                "--mate-nodes", "0", "--probe-depth", "0", "--ply-cap", "20",
                "--game-plies", "10", "--start-mode", "visited", "--visited-capacity", "50",
                "--init-start-prob", "0.0", "--value-target", "outcome", "--skip-plies", "0",
                "--train-steps", "2", "--train-batch", "4",
                "--d-model", "16", "--blocks", "1", "--heads", "4", "--amp", "off",
                "--iterations", "2", "--seed", "13",
            ]
            rv = subprocess.run(v_cmd, capture_output=True, text=True, env=env, timeout=180)
            self.assertEqual(rv.returncode, 0, rv.stdout[-1500:] + rv.stderr[-1500:])
            self.assertTrue((run_v / "visited_buffer.json").exists())
            # Iter 0 games must have started from initial (buffer empty), iter 1 games from visited!
            g0 = [json.loads(p.read_text()) for p in (run_v / "games/iter_000000").rglob("game_*.json")]
            g1 = [json.loads(p.read_text()) for p in (run_v / "games/iter_000001").rglob("game_*.json")]
            self.assertEqual(len(g0), 4)
            self.assertEqual(len(g1), 4)
            self.assertTrue(all(r["start"]["source"] == "initial" for r in g0))
            self.assertTrue(all(r["start"]["source"] == "visited" for r in g1))
            self.assertTrue(all(r["start_ply"] >= 1 for r in g1))


class PuzzleStartArchiveTest(unittest.TestCase):
    def test_extend_archive_with_puzzles_near_miss_and_worker_selfplay(self):
        import make_puzzles as MP

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_arch = root / "base_arch"
            base_man = MSA.build_archive(
                base_arch, seed=5, sources=("safe", "attack"),
                safe_games=40, attack_games=12, safe_max_plies=1500,
                attack_d_max=2, d_max=32, val_fraction=0.25, workers=2,
            )

            pdir = root / "puzzles"
            MP.build_verified_dataset(
                pdir, seed=5, start_archive=str(base_arch),
                natural_max_back=5, constructed_families=14, constructed_reps=4,
                max_len=3, nodes=15000, complete_nodes=10000, workers=2,
            )

            # Collect held-out puzzle/near-miss IDs to assert zero leakage into starts
            heldout_ids = set()
            for sp in ("val", "eval"):
                for l in (pdir / sp / "puzzles.jsonl").read_text().splitlines():
                    if l.strip():
                        heldout_ids.add(json.loads(l)["puzzle_id"])
                for l in (pdir / "near_miss" / f"{sp}.jsonl").read_text().splitlines():
                    if l.strip():
                        heldout_ids.add(json.loads(l)["entry_id"])

            ext_arch = root / "ext_arch"
            ext_man = MSA.extend_archive_with_puzzles(
                base_arch, pdir, ext_arch, near_miss_distance=16
            )
            self.assertEqual(ext_man["schema_version"], 3)
            self.assertNotEqual(ext_man["archive_id"], base_man["archive_id"])
            self.assertGreater(ext_man["by_source"]["puzzle"]["train_entries"], 0)
            self.assertGreater(ext_man["by_source"]["near_miss"]["train_entries"], 0)
            self.assertEqual(ext_man["by_source"]["puzzle"]["val_entries"], 0)
            self.assertEqual(ext_man["by_source"]["near_miss"]["val_entries"], 0)

            # Verify full archive (games, safe proofs, standalone puzzle & near-miss entries)
            vres = MSA.verify_archive(ext_arch)
            self.assertEqual(vres["schema_version"], 3)
            self.assertGreater(vres["standalone_verified"], 0)

            # Check no held-out puzzles or near-miss ever entered entries.jsonl,
            # and no natural_safe puzzle was duplicated into `puzzle`.
            for l in (ext_arch / "entries.jsonl").read_text().splitlines():
                if not l.strip():
                    continue
                e = json.loads(l)
                if e["source"] == "puzzle":
                    self.assertEqual(e["split"], "train")
                    self.assertEqual(e["origin_source"], "constructed")
                    self.assertNotIn(e["puzzle_id"], heldout_ids)
                elif e["source"] == "near_miss":
                    self.assertEqual(e["split"], "train")
                    self.assertEqual(e["distance"], 16)
                    self.assertNotIn(e["near_miss_id"], heldout_ids)

            # Sample from StartArchive with puzzle + near_miss weights and play via daishogi-az
            weights = SA.parse_source_weights("puzzle=0.5,near_miss=0.5")
            arc = SA.StartArchive(source_weights=weights, d_max=32)
            arc.load_dir(ext_arch, split="train")
            rng = np.random.default_rng(11)
            # At frontier D=8, near_miss (d=16) is inactive; only puzzle is sampled.
            specs_d8 = [arc.sample(8, rng, game_plies=8) for _ in range(10)]
            self.assertTrue(all(s.source == "puzzle" for s in specs_d8))
            # At frontier D=20, both puzzle and near_miss are active!
            specs_d20 = [arc.sample(20, rng, game_plies=8) for _ in range(40)]
            seen_src = {s.source for s in specs_d20}
            self.assertEqual(seen_src, {"puzzle", "near_miss"})

            # Run daishogi-az on one sampled puzzle start and one sampled near_miss start
            pz_spec = next(s for s in specs_d20 if s.source == "puzzle")
            nm_spec = next(s for s in specs_d20 if s.source == "near_miss")
            for tag, spec in (("pz", pz_spec), ("nm", nm_spec)):
                out_d = root / f"sp_{tag}"
                script = (
                    f"{spec.position_command()}\n"
                    f"selfplay --games 1 --sims 4 --batch 2 --seed 42 --out {out_d} "
                    f"--mate-nodes 0 --probe-depth 0 {spec.selfplay_start_flags()} --eval random\n"
                    "quit\n"
                )
                proc = subprocess.run(
                    [str(ROOT / "daishogi-az")], input=script,
                    capture_output=True, text=True, check=True,
                )
                gfiles = list(out_d.glob("game_*.json"))
                self.assertEqual(len(gfiles), 1, proc.stdout + proc.stderr)
                rec = json.loads(gfiles[0].read_text())
                self.assertEqual(rec["start"]["source"], spec.source)
                self.assertEqual(rec["start"]["distance"], spec.distance)
                self.assertEqual(rec["start_ply"], spec.start_ply)

    def test_measure_refuses_mixed_archive_ids_unless_overridden(self):
        import argparse
        import measure_experiment as ME

        with tempfile.TemporaryDirectory() as tmp:
            exp = Path(tmp) / "exp"
            exp.mkdir(parents=True)
            (exp / "experiment_manifest.json").write_text(json.dumps({"exp_dir": str(exp)}))
            for rname, aid in (("A", "aaa111"), ("B", "bbb222")):
                rdir = exp / "runs" / rname / "seed_1"
                rdir.mkdir(parents=True)
                (rdir / "run_manifest.json").write_text(json.dumps({
                    "status": "completed",
                    "resolved": {
                        "run_name": rname, "seed": 1, "ply_cap": 60, "promotion": "",
                        "archive_id": aid, "value_factor": "outcome", "start_factor": "backward",
                        "value_target": "outcome", "start_mode": "backward", "mate_nodes": 0,
                    },
                }))
            args = argparse.Namespace(
                exp_dir=str(exp), runs=[], skip_strength=True, skip_solver_on=True,
                include_uniform_probe=False, allow_mixed_archive_ids=False,
                probe_max_games=0, cpu=True, gen=str(ROOT / "daishogi"),
                az=str(ROOT / "daishogi-az"), python=sys.executable,
                eval_games=2, eval_sims=4, eval_batch=2, eval_seed=1, eval_workers=1,
                eval_ckpts="last", eval_mate_nodes=0, eval_probe_depth=0, eval_probe_nodes=100,
                force_eval=False,
            )
            with self.assertRaisesRegex(RuntimeError, "different start archives"):
                ME.measure_and_summarize(args)
            args.allow_mixed_archive_ids = True
            summary = ME.measure_and_summarize(args)
            self.assertEqual(len(summary["per_seed_runs"]), 2)


if __name__ == "__main__":
    unittest.main()
