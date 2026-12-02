"""Material adjudication in self-play (daishogi-az selfplay --adjudicate-lead /
--adjudicate-plies, SelfplayConfig::adjudicateLead) and its run_loop.py
options. Needs ./daishogi-az (make daishogi-az)."""
import glob
import json
import subprocess
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'az'))
import run_loop as RL  # noqa: E402

# The start position with Gote's ranks 2-6 emptied: Gote keeps only its back
# rank, so Sente leads by far more than 20% of an army.
LOPSIDED = ("laknstircosigokigosicoirstknla/15/15/15/15/15/15/15/15/4GB5GB4/"
            "PAPAPAPAPAPAPAPAPAPAPAPAPAPAPA/ROFDSMVMBIDHDKFKDKDHBIVMSMFDRO/"
            "1VO1AB1EWKRLIPHEW1AB1VO1/RC1CS1FL1BTDEBT1FL1CS1RC/LAKNSTIRCOSIGOKIGOSICOIRSTKNLA b - 1")


def selfplay(options, cap=60):
    with tempfile.TemporaryDirectory() as tmp:
        r = subprocess.run(
            [str(ROOT / "daishogi-az"), "--ply-cap", str(cap)],
            input=f"position sfen {LOPSIDED}\n"
                  f"selfplay --games 1 --sims 4 --batch 4 --seed 7 --out {tmp} --start position"
                  f"{options}\nquit\n",
            capture_output=True, text=True, timeout=300)
        recs = [json.loads(Path(f).read_text()) for f in glob.glob(f"{tmp}/**/*.json", recursive=True)]
        return r, recs


class AdjudicationTest(unittest.TestCase):
    def test_lead_ends_the_game(self):
        r, recs = selfplay(" --adjudicate-lead 0.2 --adjudicate-plies 10")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(len(recs), 1)
        rec = recs[0]
        # The lead holds in positions 0..9: the game ends before the 10th move.
        self.assertEqual((rec["reason"], rec["result"], len(rec["moves"])), ("material", 1, 9))
        self.assertEqual(rec["selfplay"]["adjudication"], {"lead": 0.2, "plies": 10})
        for s in rec["samples"]:   # a full win for Sente, a loss for Gote
            self.assertEqual(s["z"], 1.0 if s["stm"] == 0 else 0.0)

    def test_off_by_default(self):
        r, recs = selfplay("", cap=30)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertNotEqual(recs[0]["reason"], "material")
        self.assertEqual(recs[0]["selfplay"]["adjudication"]["lead"], 0)

    def test_bad_values_rejected(self):
        for bad in (" --adjudicate-lead 1", " --adjudicate-lead -0.1",
                    " --adjudicate-lead 0.2 --adjudicate-plies 0"):
            r, _ = selfplay(bad)
            self.assertNotEqual(r.returncode, 0, bad)

    def test_run_loop_options(self):
        self.assertEqual(RL.adjudication_options(Namespace(adjudicate_lead=0.0, adjudicate_plies=50)), "")
        self.assertEqual(RL.adjudication_options(Namespace(adjudicate_lead=0.2, adjudicate_plies=50)),
                         " --adjudicate-lead 0.2 --adjudicate-plies 50")

    def test_both_selfplay_paths_get_it(self):
        # run_loop builds the self-play command in two places (static workers
        # and --dynamic-games); both use common_selfplay_options.
        a = Namespace(mate_nodes=5000, probe_depth=3, probe_nodes=2000, move_temp_early=1.0,
                      move_temp_late=1.0, move_temp_halflife=100.0, adjudicate_lead=0.2,
                      adjudicate_plies=50)
        self.assertTrue(RL.common_selfplay_options(a).endswith(
            " --adjudicate-lead 0.2 --adjudicate-plies 50"))
        src = (ROOT / "az/run_loop.py").read_text()
        uses = src.count("adjudication_options(a)") - src.count("def adjudication_options(a)")
        self.assertEqual(uses, 1)   # only via the shared options


if __name__ == '__main__':
    unittest.main()
