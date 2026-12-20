#!/usr/bin/env python3
"""AZ self-play/training loop orchestrator.

Ported from ../chushogi (az/run_loop.py, commit d578c81). Left out: the
mate-probe and safe-sampling options (dai shogi has no mate solver yet).

One eval server (GPU, --watch on the current checkpoint) + W self-play
workers (C++ daishogi-az, pipe eval) + the trainer. Each iteration:

  1. workers play G games each against the current checkpoint
  2. trainer trains on the accumulated buffer and publishes current.pt
     (atomic rename -> the eval server reloads it)

Usage: run_loop.py [--run-dir az/data/run1] [--workers 4] [--games 8]
                   [--sims 200] [--batch 32] [--train-steps 2000]
                   [--iterations 100] [--value-target blend] [--lam 0.5]
                   [--eval-servers N] [--resume] [--python PATH]
"""

import argparse
import concurrent.futures
import fcntl
import math
import json
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import socket
from selfplay_pool import run_dynamic


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


ROOT = Path(__file__).parent.parent
AZ = ROOT / "daishogi-az"


def wheels_at(a, it):
    """(material blend, capture prior) for iteration `it`: the training
    wheels at full strength until --wheels-taper-start, then linearly down
    to 0 over --wheels-taper-iters iterations (absolute iteration numbers,
    so a resumed run continues the schedule). No taper start: constant."""
    if a.wheels_taper_start is None:
        f = 1.0
    else:
        f = min(1.0, max(0.0, 1.0 - (it - a.wheels_taper_start) / a.wheels_taper_iters))
    return a.material_blend * f, a.capture_prior * f


def wheels_options(a, blend, prior):
    """Self-play options for the given wheels; empty once both are 0."""
    out = ""
    if blend > 0:
        out += f" --material-blend {blend:.6g} --material-blend-scale {a.material_blend_scale}"
    if prior > 0:
        out += f" --capture-prior {prior:.6g}"
    return out


def _checkpoint_weight_hash(py, path):
    """SHA-256 hex digest of checkpoint model weights via `py`."""
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); import model as M; "
        "print(M.weights_hash(sys.argv[2]))"
    )
    out = subprocess.check_output(
        [py, "-c", code, str(ROOT / "az"), str(path)], text=True
    ).strip()
    return out


def _copy_fresh_init(py, src, dst_current, dst_anchor):
    """Copy weights-only checkpoint (step=0, no optimizer state) to current.pt
    and anchor.pt, returning the deterministic weight hash."""
    code = (
        "import sys, torch; sys.path.insert(0, sys.argv[1]); import model as M; "
        "st = torch.load(sys.argv[2], map_location='cpu', weights_only=True); "
        "sd = st['model'] if isinstance(st, dict) and 'model' in st else st; "
        "cfg = M.net_config(st); "
        "clean = {'model': sd, 'step': 0, 'config': cfg}; "
        "torch.save(clean, sys.argv[3]); "
        "torch.save(clean, sys.argv[4]); "
        "print(M.weights_hash(sd))"
    )
    return subprocess.check_output(
        [py, "-c", code, str(ROOT / "az"), str(src), str(dst_current), str(dst_anchor)],
        text=True,
    ).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="az/data/run1")
    ap.add_argument("--az", default=str(AZ), help="self-play/search engine binary")
    ap.add_argument("--init-from", default="",
                    help="seed a new run from this checkpoint with a fresh replay directory")
    ap.add_argument("--fresh-init", action="store_true",
                    help="with --init-from, strip optimizer state and reset step to 0")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--eval-servers", type=int, default=1,
                    help="eval server processes sharing the GPU; workers "
                         "are sharded round-robin across them")
    ap.add_argument("--games", type=int, default=8, help="per worker per iter")
    ap.add_argument("--sims", type=int, default=200)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--train-steps", type=int, default=2000)
    ap.add_argument("--train-batch", type=int, default=256)
    ap.add_argument("--max-positions", type=int, default=1_000_000,
                    help="newest replay positions retained by the trainer")
    ap.add_argument("--iterations", type=int, default=100)
    ap.add_argument("--strength-every", type=int, default=0,
                    help="run paired checkpoint matches every N iterations (0=off)")
    ap.add_argument("--strength-pairs", type=int, default=20)
    ap.add_argument("--strength-sims", type=int, default=256)
    ap.add_argument("--strength-workers", type=int, default=4)
    ap.add_argument("--value-target",
                    choices=["z", "softz", "a0gb", "blend", "td", "outcome", "td-lambda"],
                    default="blend")
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--td-lambda", type=float, default=0.9,
                    help="passthrough to train.py for --value-target td-lambda")
    ap.add_argument("--td-source", choices=["search", "network"], default="search",
                    help="passthrough to train.py for --value-target td-lambda")
    ap.add_argument("--mask-truncated", action="store_true",
                    help="passthrough to train.py: mask value loss on truncated games")
    ap.add_argument("--skip-plies", type=int, default=4,
                    help="passthrough to train.py: skip samples with ply < skip-plies")
    ap.add_argument("--lr-decay-steps", type=int, default=0,
                    help="passthrough to train.py: cosine horizon in total "
                         "steps (0 = constant 1e-4 after warmup)")
    ap.add_argument("--lr", type=float, default=0,
                    help="passthrough to train.py peak LR (0 = its default)")
    ap.add_argument("--optimizer", choices=["adamw", "muon_adamw"], default="adamw")
    ap.add_argument("--d-model", type=int, default=256,
                    help="network size of a new run (a resumed run keeps its own)")
    ap.add_argument("--blocks", type=int, default=6)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--amp", choices=["bf16", "off"], default="bf16",
                    help="passthrough to train.py")
    ap.add_argument("--muon-lr-scale", type=float, default=1.)
    ap.add_argument("--muon-warmup-steps", type=int, default=50)
    ap.add_argument("--dynamic-games", action="store_true", help="assign individual games to free workers")
    ap.add_argument("--eval-max-batch", type=int, default=0)
    ap.add_argument("--eval-batch-wait-ms", type=float, default=1.0)
    ap.add_argument("--eval-tcp-nodelay", action="store_true")
    ap.add_argument("--temp-plies", type=int, default=20, help="sample first N plies; -1 samples throughout")
    ap.add_argument("--root-policy-temp", type=float, default=1.0)
    ap.add_argument("--move-temp-early", type=float, default=1.0,
                    help="move temperature at ply 0 (visits^(1/T) sampling); see --move-temp-late")
    ap.add_argument("--move-temp-late", type=float, default=1.0,
                    help="temperature the schedule decays to: T = late + (early - late) * 0.5^(ply / halflife)")
    ap.add_argument("--move-temp-halflife", type=float, default=100.0, help="schedule half-life in plies")
    ap.add_argument("--material-blend", type=float, default=0.0,
                    help="self-play search leaf value = (1-L)*net + L*material (exchange-aware "
                         "material score; see MctsConfig::materialBlend); 0 = the network alone")
    ap.add_argument("--material-blend-scale", type=float, default=0.05,
                    help="material score unit: tanh(material lead / one army / scale)")
    ap.add_argument("--capture-prior", type=float, default=0.0,
                    help="self-play search: share of each node's prior moved to captures that "
                         "win material after the exchange (MctsConfig::capturePrior); 0 = off")
    ap.add_argument("--wheels-taper-start", type=int, default=None,
                    help="iteration from which --material-blend and --capture-prior decrease "
                         "linearly to 0 (default: constant)")
    ap.add_argument("--wheels-taper-iters", type=int, default=0,
                    help="iterations the taper takes; at --wheels-taper-start + this, "
                         "self-play searches with the network alone")
    ap.add_argument("--full-prob", type=float, default=1.0,
                    help="playout cap randomization: share of moves with the full "
                         "--sims search (recorded); the rest use --fast-sims, unrecorded")
    ap.add_argument("--fast-sims", type=int, default=32)
    # Mate solver (chushogi's defaults): root budget, in-tree probe depth and
    # budget; 0 disables. Used by self-play and the strength tournaments.
    ap.add_argument("--mate-nodes", type=int, default=5000,
                    help="root mate-solver budget per move (0=off)")
    ap.add_argument("--probe-depth", type=int, default=3,
                    help="in-tree mate probe depth (0=off)")
    ap.add_argument("--probe-nodes", type=int, default=2000)
    ap.add_argument("--sample-fraction", type=float, default=1.0,
                    help="passthrough to train.py")
    ap.add_argument("--cap-score-max", type=float, default=0.0,
                    help="passthrough to train.py: material scoring of capped games")
    ap.add_argument("--material-weight", type=float, default=0.0,
                    help="passthrough to train.py: auxiliary short-horizon material loss")
    ap.add_argument("--material-horizon", type=int, default=64,
                    help="passthrough to train.py")
    ap.add_argument("--short-term-weight", type=float, default=0.0,
                    help="passthrough to train.py: auxiliary short-term value loss")
    ap.add_argument("--soft-policy-weight", type=float, default=0.0,
                    help="passthrough to train.py: auxiliary soft policy loss")
    ap.add_argument("--soft-policy-temp", type=float, default=4.0,
                    help="passthrough to train.py")
    ap.add_argument("--value-fraction", type=float, default=1.0,
                    help="passthrough to train.py: value loss on this share of rows")
    ap.add_argument("--value-game-cap", type=int, default=0,
                    help="passthrough to train.py: per-game value-loss weight cap N (0 = off)")
    ap.add_argument("--puzzle-dirs", nargs="*", default=[],
                    help="passthrough to train.py: proven puzzle train dirs for batch anchor")
    ap.add_argument("--puzzle-fraction", type=float, default=0.0,
                    help="passthrough to train.py: share of each batch drawn from --puzzle-dirs")
    ap.add_argument("--puzzle-policy-weight", type=float, default=1.0,
                    help="passthrough to train.py: policy-loss weight of puzzle anchor rows")
    ap.add_argument("--puzzle-value-weight", type=float, default=None,
                    help="passthrough to train.py: value-loss weight of puzzle anchor rows")
    ap.add_argument("--cap-score-scale", type=float, default=0.1,
                    help="passthrough to train.py")
    ap.add_argument("--train-lock", default="", help="shared file lock to serialize GPU training across branches")
    ap.add_argument("--stop-file", default="", help="finish the current iteration and stop when this file exists")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--python", default=sys.executable,
                    help="interpreter for eval_server.py / train.py")
    ap.add_argument("--promotion", choices=["chu", "honshogi"], default="",
                    help="promotion rule passed to every engine, referee included (default: the binaries' compiled-in rule; see docs/RULES.md)")
    ap.add_argument("--ply-cap", type=int, default=1500,
                    help="game draw cap in plies for self-play and tournaments "
                         "(daishogi-az --ply-cap; the network's progress plane is ply / cap)")
    # Start-position modes (section 3): initial (default), backward, visited.
    ap.add_argument("--start-mode", choices=["initial", "backward", "visited"], default="initial",
                    help="where self-play games start (initial | backward | visited)")
    ap.add_argument("--start-archive", nargs="*", default=[],
                    help="one or more backward-start archive directories (required for backward mode)")
    ap.add_argument("--start-source-weights", default="safe=0.6,attack=0.1,selfplay=0.3,uniform=0.0",
                    help="comma-separated source=weight pairs for backward mode")
    ap.add_argument("--no-selfplay-archive", action="store_true",
                    help="disable adding this run's own decisive games to its backward archive")
    ap.add_argument("--init-start-prob", type=float, default=0.1,
                    help="probability of starting from the initial position in backward/visited mode")
    ap.add_argument("--game-plies", type=int, default=256,
                    help="max plies beyond non-initial start before truncation")
    ap.add_argument("--start-schedule", choices=["fixed", "adaptive"], default="fixed",
                    help="frontier D schedule for backward starts")
    ap.add_argument("--start-d0", type=int, default=8,
                    help="initial frontier distance D0 for backward starts")
    ap.add_argument("--start-d-max", type=int, default=256,
                    help="maximum frontier distance D_max for backward starts")
    ap.add_argument("--start-ramp-iters", type=int, default=50,
                    help="iterations for linear ramp from D0 to D_max (fixed schedule)")
    ap.add_argument("--start-adaptive-factor", type=float, default=1.5,
                    help="growth factor when adaptive schedule advances D")
    ap.add_argument("--start-adaptive-threshold", type=float, default=0.5,
                    help="top-quarter decisive-rate threshold for adaptive schedule")
    ap.add_argument("--start-adaptive-window", type=int, default=3,
                    help="recent iteration window for adaptive schedule")
    ap.add_argument("--visited-capacity", type=int, default=20000,
                    help="per-run circular buffer size for visited-state starts")
    ap.add_argument("--resume", action="store_true",
                    help="continue iteration numbering after existing "
                         "iter_*.pt checkpoints in the run dir")
    a = ap.parse_args()
    if min(a.workers, a.eval_servers, a.games, a.train_steps,
           a.train_batch, a.max_positions, a.strength_pairs,
           a.strength_sims, a.strength_workers) <= 0 or a.strength_every < 0:
        ap.error("counts must be positive; --strength-every may be zero")
    if not math.isfinite(a.root_policy_temp) or a.root_policy_temp <= 0:
        ap.error("root policy temperature must be finite and positive")
    if a.eval_max_batch < 0 or not math.isfinite(a.eval_batch_wait_ms) or a.eval_batch_wait_ms < 0:
        ap.error("inference batching settings must be finite and nonnegative")
    for name in ("move_temp_early", "move_temp_late", "move_temp_halflife"):
        if not math.isfinite(getattr(a, name)) or getattr(a, name) <= 0:
            ap.error(f"--{name.replace('_', '-')} must be finite and positive")
    if not 0 <= a.material_blend <= 1 or not a.material_blend_scale > 0:
        ap.error("--material-blend must be in [0, 1] and --material-blend-scale positive")
    if not 0 <= a.capture_prior <= 1:
        ap.error("--capture-prior must be in [0, 1]")
    if a.wheels_taper_start is not None and a.wheels_taper_iters <= 0:
        ap.error("--wheels-taper-start needs a positive --wheels-taper-iters")
    if a.temp_plies < -1:
        ap.error("--temp-plies must be -1 or nonnegative")
    if not math.isfinite(a.muon_lr_scale) or a.muon_lr_scale <= 0 or a.muon_warmup_steps < 0:
        ap.error("invalid Muon scale/warmup")
    if not math.isfinite(a.td_lambda) or not (0.0 <= a.td_lambda <= 1.0):
        ap.error("--td-lambda must be finite and in [0, 1]")
    if a.skip_plies < 0:
        ap.error("--skip-plies must be nonnegative")
    if a.value_target == "td-lambda" and a.full_prob < 1.0:
        ap.error("--value-target td-lambda requires --full-prob 1.0 so every ply has a sample")
    if not math.isfinite(a.init_start_prob) or not (0.0 <= a.init_start_prob <= 1.0):
        ap.error("--init-start-prob must be finite and in [0, 1]")
    if a.game_plies <= 0:
        ap.error("--game-plies must be positive")
    if a.start_d0 < 1 or a.start_d_max < a.start_d0:
        ap.error("require 1 <= --start-d0 <= --start-d-max")
    if a.start_ramp_iters < 0 or a.visited_capacity <= 0:
        ap.error("--start-ramp-iters must be >= 0 and --visited-capacity positive")
    if a.start_mode == "backward" and not a.start_archive:
        ap.error("--start-mode backward requires at least one --start-archive directory")
    if not (0.0 <= a.puzzle_fraction < 1.0):
        ap.error("--puzzle-fraction must be in [0, 1)")
    if a.puzzle_fraction > 0.0 and not a.puzzle_dirs:
        ap.error("--puzzle-fraction > 0 requires --puzzle-dirs")
    if a.puzzle_policy_weight < 0.0:
        ap.error("--puzzle-policy-weight must be nonnegative")
    if a.puzzle_value_weight is not None and a.puzzle_value_weight < 0.0:
        ap.error("--puzzle-value-weight must be nonnegative")
    if a.value_game_cap < 0:
        ap.error("--value-game-cap must be nonnegative")
    a.az = str(Path(a.az).resolve())
    engine = ([a.az] + (["--promotion", a.promotion] if a.promotion else [])
              + (["--ply-cap", str(a.ply_cap)] if a.ply_cap != 1500 else []))

    run = Path(a.run_dir).resolve()
    games_dir = run / "games"
    ckpt_dir = run / "ckpt"
    games_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    current = ckpt_dir / "current.pt"
    if current.exists() and not a.resume:
        ap.error("run already has current.pt; use --resume or a new --run-dir")
    init_weight_hash = ""
    if a.init_from:
        if current.exists():
            ap.error("--init-from requires a new run without current.pt")
        if a.fresh_init:
            init_weight_hash = _copy_fresh_init(a.python, a.init_from, current, ckpt_dir / "anchor.pt")
        else:
            shutil.copyfile(a.init_from, current)
            shutil.copyfile(a.init_from, ckpt_dir / "anchor.pt")
            init_weight_hash = _checkpoint_weight_hash(a.python, current)
    (run / "loop_config.json").write_text(json.dumps(vars(a), indent=2) + "\n")

    log = open(run / "loop.log", "a")

    def say(msg):
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    if init_weight_hash:
        say(f"[loop] initialized current.pt and anchor.pt from {a.init_from} "
            f"(weights_sha256={init_weight_hash})")

    def start_server(port):
        extra = ["--max-batch", str(a.eval_max_batch), "--batch-wait-ms", str(a.eval_batch_wait_ms)]
        if a.eval_tcp_nodelay:
            extra.append("--tcp-nodelay")
        p = subprocess.Popen(
            [a.python, str(ROOT / "az/eval_server.py"), "--port", str(port),
             "--checkpoint", str(current), "--watch", *extra],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        ready = threading.Event()

        def drain():  # keep stdout drained so the server never blocks on it
            for line in p.stdout:
                log.write(line)
                log.flush()
                if "serving" in line:
                    ready.set()

        threading.Thread(target=drain, daemon=True).start()
        return p, ready

    servers = []
    for _ in range(a.eval_servers):
        port = free_port()
        servers.append((port,) + start_server(port))

    try:
        deadline = time.time() + 120
        for _, _, ready in servers:
            ready.wait(max(deadline - time.time(), 0.0))
        say(f"[loop] {len(servers)} eval server(s) on "
            + ", ".join(f":{port}" for port, _, _ in servers))

        it0 = 0
        if a.resume:
            existing = sorted(ckpt_dir.glob("iter_*.pt"))
            if existing:
                it0 = int(existing[-1].stem.split("_")[1]) + 1
            say(f"[loop] resuming {current} at iter {it0}")

        # Initialize start-position archive / schedule / visited-state buffer.
        archive = None
        schedule = None
        visited_buf = None
        start_state_path = run / "start_state.json"
        selfplay_archive_path = run / "selfplay_archive" / "state.json"
        visited_buf_path = run / "visited_buffer.json"
        start_history_path = run / "start_history.jsonl"
        if a.start_mode != "initial":
            import numpy as np
            import start_archive as SA
            if a.start_mode == "backward":
                weights = SA.parse_source_weights(a.start_source_weights)
                if a.no_selfplay_archive:
                    weights["selfplay"] = 0.0
                archive = SA.StartArchive(source_weights=weights, d_max=a.start_d_max)
                for adir in a.start_archive:
                    m = archive.load_dir(adir, split="train")
                    say(f"[loop] loaded start archive {adir} "
                        f"(archive_id={m.get('archive_id', '')[:16]}, "
                        f"train_entries={m.get('counts', {}).get('train_entries', '?')})")
                if a.resume and selfplay_archive_path.exists() and not a.no_selfplay_archive:
                    n_sp = archive.load_selfplay_state(selfplay_archive_path)
                    say(f"[loop] restored {n_sp} per-run decisive self-play archive entries")
                if a.resume and start_state_path.exists():
                    st = json.loads(start_state_path.read_text())
                    schedule = SA.FrontierSchedule.from_dict(st["schedule"])
                    say(f"[loop] restored frontier schedule ({schedule.mode}, D={schedule.frontier(it0)})")
                else:
                    schedule = SA.FrontierSchedule(
                        mode=a.start_schedule,
                        d0=a.start_d0,
                        d_max=a.start_d_max,
                        ramp_iters=a.start_ramp_iters,
                        adaptive_factor=a.start_adaptive_factor,
                        adaptive_threshold=a.start_adaptive_threshold,
                        adaptive_window=a.start_adaptive_window,
                    )
            elif a.start_mode == "visited":
                if a.resume and visited_buf_path.exists():
                    visited_buf = SA.VisitedStateBuffer.load(
                        visited_buf_path, capacity=a.visited_capacity
                    )
                    say(f"[loop] restored visited-state buffer ({len(visited_buf)}/{visited_buf.capacity})")
                else:
                    visited_buf = SA.VisitedStateBuffer(capacity=a.visited_capacity)

        mate = (f" --mate-nodes {a.mate_nodes} --probe-depth {a.probe_depth}"
                f" --probe-nodes {a.probe_nodes}")
        if (a.move_temp_early, a.move_temp_late) != (1.0, 1.0):
            mate += (f" --move-temp-early {a.move_temp_early} --move-temp-late {a.move_temp_late}"
                     f" --move-temp-halflife {a.move_temp_halflife}")
        for it in range(it0, it0 + a.iterations):
            if a.stop_file and Path(a.stop_file).exists():
                say("[loop] stopped at completed iteration boundary")
                break
            t0 = time.time()
            model_id = (f"iter_{it:04d}_{_checkpoint_weight_hash(a.python, current)[:12]}"
                        if current.exists() else f"iter_{it:04d}_untrained")
            blend, prior = wheels_at(a, it)
            wheels = wheels_options(a, blend, prior)  # appended to every self-play command
            if a.material_blend > 0 or a.capture_prior > 0:
                say(f"[loop] iter {it}: material blend {blend:.4g}, capture prior {prior:.4g}")

            # Deterministically sample per-game starts for this iteration.
            frontier_d = None
            start_specs = None
            if a.start_mode != "initial":
                start_rng = np.random.default_rng(
                    (a.seed * 1_000_003 + it * 97 + 17) & ((1 << 64) - 1)
                )
                start_specs = {}
                if a.start_mode == "backward":
                    frontier_d = schedule.frontier(it)
                    for w in range(a.workers):
                        for g in range(a.games):
                            if start_rng.random() < a.init_start_prob:
                                start_specs[(w, g)] = SA.initial_start_spec(mode="backward")
                            else:
                                start_specs[(w, g)] = archive.sample(
                                    frontier_d, start_rng, game_plies=a.game_plies
                                )
                    say(f"[loop] iter {it}: start_mode=backward D={frontier_d} "
                        f"sources={archive.counts_by_source()}")
                elif a.start_mode == "visited":
                    for w in range(a.workers):
                        for g in range(a.games):
                            if visited_buf.empty or start_rng.random() < a.init_start_prob:
                                start_specs[(w, g)] = SA.initial_start_spec(mode="visited")
                            else:
                                start_specs[(w, g)] = visited_buf.sample(
                                    start_rng, game_plies=a.game_plies
                                )
                    say(f"[loop] iter {it}: start_mode=visited "
                        f"buffer={len(visited_buf)}/{visited_buf.capacity}")

            if a.dynamic_games:
                options=(f"--temp-plies {a.temp_plies} --sims {a.sims} --batch {a.batch} "
                         f"--root-policy-temp {a.root_policy_temp}"
                         f" --full-prob {a.full_prob} --fast-sims {a.fast_sims}"
                         f" --model-id {model_id}{mate}{wheels}")
                total_plies,total_games=run_dynamic(engine,[s[0] for s in servers],a.workers,a.games,
                    a.seed,it,games_dir/f"iter_{it:06d}",options,start_specs=start_specs)
            elif start_specs is not None:
                # Static workers with per-game start positions (backward/visited).
                def run_static_worker(w):
                    port = servers[w % len(servers)][0]
                    base_seed = a.seed + it * 100003 + w * 101
                    lines = []
                    for g in range(a.games):
                        spec = start_specs[(w, g)]
                        gdir = games_dir / f"iter_{it:06d}" / f"worker_{w:04d}" / f"game_{g:04d}"
                        gid = f"it{it:06d}_w{w:04d}_g{g:04d}"
                        if spec.use_history:
                            lines.append(spec.position_command())
                        lines.append(
                            f"selfplay --games 1 --sims {a.sims} "
                            f"--temp-plies {a.temp_plies} --root-policy-temp {a.root_policy_temp} "
                            f"--batch {a.batch} --seed {base_seed + g} --out {gdir} "
                            f"--full-prob {a.full_prob} --fast-sims {a.fast_sims} "
                            f"--model-id {model_id} --game-id {gid} "
                            f"{spec.selfplay_start_flags()}{mate}{wheels} "
                            f"--eval pipe --port {port}"
                        )
                    lines.append("quit")
                    script = "\n".join(lines) + "\n"
                    with subprocess.Popen(
                        engine, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE, text=True
                    ) as proc:
                        stdout, stderr = proc.communicate(script)
                    matches = re.findall(r"game 0: (\d+) plies", stdout)
                    if proc.returncode or len(matches) != a.games:
                        raise RuntimeError(
                            f"static worker {w} failed ({proc.returncode}): "
                            f"{stderr[-1000:]} {stdout[-500:]}"
                        )
                    return sum(int(x) for x in matches), len(matches)

                with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
                    wres = list(pool.map(run_static_worker, range(a.workers)))
                total_plies = sum(x[0] for x in wres)
                total_games = sum(x[1] for x in wres)
            else:
                procs = []
                for w in range(a.workers):
                    # Isolate iterations and workers: PID-based record names can
                    # otherwise overwrite old games after PID reuse.
                    worker_dir = games_dir / f"iter_{it:06d}" / f"worker_{w:04d}"
                    port = servers[w % len(servers)][0]
                    p = subprocess.Popen(engine, stdin=subprocess.PIPE,
                                         stdout=subprocess.PIPE, text=True)
                    seed = a.seed + it * 100003 + w * 101
                    gid = f"it{it:06d}_w{w:04d}"
                    p.stdin.write(
                        f"selfplay --games {a.games} --sims {a.sims} "
                        f"--temp-plies {a.temp_plies} --root-policy-temp {a.root_policy_temp} --batch {a.batch} --seed {seed} --out {worker_dir} "
                        f"--full-prob {a.full_prob} --fast-sims {a.fast_sims} "
                        f"--model-id {model_id} --game-id {gid}{mate}{wheels} "
                        f"--eval pipe --port {port}\n")
                    p.stdin.flush()
                    procs.append(p)
                total_plies = 0
                total_games = 0
                for p in procs:
                    for _ in range(a.games):
                        line = p.stdout.readline()
                        m = re.search(r"game \d+: (\d+) plies", line)
                        if m:
                            total_plies += int(m.group(1))
                            total_games += 1
                    p.stdin.write("quit\n")
                    p.stdin.flush()
                    p.wait()
            if total_games != a.workers*a.games:
                raise RuntimeError(f"incomplete self-play iteration: {total_games} games")
            say(f"[loop] iter {it}: {total_games} games, "
                f"avg plies {total_plies / max(total_games, 1):.0f}, "
                f"self-play {time.time() - t0:.0f}s")

            # Update per-run start archive / frontier schedule / visited buffer.
            if a.start_mode != "initial":
                iter_records = []
                for gf in sorted((games_dir / f"iter_{it:06d}").rglob("game_*.json")):
                    try:
                        iter_records.append(json.loads(gf.read_text()))
                    except (json.JSONDecodeError, OSError):
                        continue
                n_dec = sum(
                    1 for r in iter_records
                    if not r.get("truncated", r.get("reason") in ("plycap", "game_plies"))
                    and r.get("result") in (1, -1)
                )
                n_trunc = sum(
                    1 for r in iter_records
                    if r.get("truncated", r.get("reason") in ("plycap", "game_plies"))
                )
                hist_row = {
                    "iter": it,
                    "start_mode": a.start_mode,
                    "frontier_d": frontier_d,
                    "games": len(iter_records),
                    "decisive": n_dec,
                    "truncated": n_trunc,
                }
                if a.start_mode == "backward":
                    added_sp = 0
                    if not a.no_selfplay_archive:
                        for r in iter_records:
                            added_sp += archive.add_selfplay_game(r)
                        archive.save_selfplay_state(selfplay_archive_path)
                    next_d, grew = schedule.observe_iteration(it, iter_records)
                    start_state_path.write_text(json.dumps({
                        "start_mode": a.start_mode,
                        "last_iter": it,
                        "archive_ids": archive.archive_ids,
                        "schedule": schedule.to_dict(),
                    }, indent=2) + "\n")
                    hist_row["selfplay_entries_added"] = added_sp
                    hist_row["next_frontier_d"] = next_d
                    hist_row["grew"] = grew
                    if grew:
                        say(f"[loop] iter {it}: adaptive frontier grew to D={next_d}")
                elif a.start_mode == "visited":
                    added_v = sum(visited_buf.add_game(r) for r in iter_records)
                    visited_buf.save(visited_buf_path)
                    hist_row["visited_added"] = added_v
                    hist_row["visited_size"] = len(visited_buf)
                with open(start_history_path, "a", encoding="utf-8") as hf:
                    hf.write(json.dumps(hist_row) + "\n")

            t0 = time.time()
            cmd = [a.python, str(ROOT / "az/train.py"), "--games-dirs",
                   str(games_dir), "--out", str(current),
                   "--steps", str(a.train_steps), "--batch",
                   str(a.train_batch), "--seed", str(a.seed + it * 100003),
                   "--max-positions", str(a.max_positions),
                   "--value-target", a.value_target, "--lam", str(a.lam),
                   "--td-lambda", str(a.td_lambda), "--td-source", a.td_source,
                   "--skip-plies", str(a.skip_plies),
                   *(["--mask-truncated"] if a.mask_truncated else []),
                   "--optimizer", a.optimizer, "--muon-lr-scale", str(a.muon_lr_scale),
                   "--muon-warmup-steps", str(a.muon_warmup_steps),
                   "--d-model", str(a.d_model), "--blocks", str(a.blocks),
                   "--heads", str(a.heads), "--amp", a.amp,
                   "--sample-fraction", str(a.sample_fraction),
                   "--cap-score-max", str(a.cap_score_max),
                   "--cap-score-scale", str(a.cap_score_scale),
                   "--value-fraction", str(a.value_fraction),
                   "--value-game-cap", str(a.value_game_cap),
                   "--material-weight", str(a.material_weight),
                   "--material-horizon", str(a.material_horizon)]
            if a.short_term_weight > 0:
                cmd += ["--short-term-weight", str(a.short_term_weight)]
            if a.soft_policy_weight > 0:
                cmd += ["--soft-policy-weight", str(a.soft_policy_weight),
                        "--soft-policy-temp", str(a.soft_policy_temp)]
            if a.puzzle_dirs and a.puzzle_fraction > 0.0:
                cmd += ["--puzzle-dirs", *[str(Path(d).resolve()) for d in a.puzzle_dirs],
                        "--puzzle-fraction", str(a.puzzle_fraction),
                        "--puzzle-policy-weight", str(a.puzzle_policy_weight)]
                if a.puzzle_value_weight is not None:
                    cmd += ["--puzzle-value-weight", str(a.puzzle_value_weight)]
            if a.lr_decay_steps:
                cmd += ["--lr-decay-steps", str(a.lr_decay_steps)]
            if a.lr:
                cmd += ["--lr", str(a.lr)]
            if current.exists():
                cmd += ["--init-from", str(current)]
            if a.train_lock:
                with open(a.train_lock, "a") as lock:
                    say("[loop] waiting for GPU training lock")
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    t = subprocess.run(cmd, capture_output=True, text=True)
            else:
                t = subprocess.run(cmd, capture_output=True, text=True)
            (run / f"train_{it:06d}.log").write_text(t.stdout + t.stderr)
            if t.returncode != 0:
                say("[loop] trainer failed:\n" + t.stdout[-1500:] +
                    t.stderr[-1500:])
                return 1
            last = [x for x in t.stdout.splitlines() if " loss " in x]
            say(f"[loop] iter {it}: trained {a.train_steps} steps in "
                f"{time.time() - t0:.0f}s; {last[-1] if last else 'no log'}")
            # archive per-iteration checkpoints for A/B strength matches
            shutil.copy(current, ckpt_dir / f"iter_{it:04d}.pt")
            if a.strength_every and (it + 1) % a.strength_every == 0:
                anchor = ckpt_dir / "anchor.pt"
                if not anchor.exists():
                    shutil.copyfile(ckpt_dir / "iter_0000.pt", anchor)
                previous = ckpt_dir / f"iter_{max(0, it-a.strength_every):04d}.pt"
                candidates = [str(anchor)]
                if previous.exists():
                    candidates.append(str(previous))
                candidates.append(str(ckpt_dir / f"iter_{it:04d}.pt"))
                result_dir = run / "strength" / f"iter_{it:06d}"
                result_dir.parent.mkdir(exist_ok=True)
                with open(run / f"strength_{it:06d}.log", "w") as strength_log:
                    result = subprocess.run(
                        [a.python, str(ROOT / "az/checkpoint_tournament.py"),
                         "--checkpoints", *candidates, "--pairs", str(a.strength_pairs),
                         "--sims", str(a.strength_sims),
                         "--mate-nodes", str(a.mate_nodes), "--probe-depth", str(a.probe_depth),
                         "--probe-nodes", str(a.probe_nodes), "--workers",
                         str(a.strength_workers), "--az", a.az,
                         *(["--promotion", a.promotion] if a.promotion else []),
                         "--ply-cap", str(a.ply_cap),
                         "--eval-max-batch", str(a.eval_max_batch),
                         "--eval-batch-wait-ms", str(a.eval_batch_wait_ms),
                         *(["--eval-tcp-nodelay"] if a.eval_tcp_nodelay else []),
                         "--out", str(result_dir)],
                        stdout=strength_log, stderr=subprocess.STDOUT, cwd=ROOT)
                if result.returncode:
                    say(f"[loop] strength evaluation failed; see strength_{it:06d}.log")
                    return 1
                say(f"[loop] strength results: {result_dir / 'summary.json'}")
        say("[loop] finished")
        return 0
    finally:
        for _, p, _ in servers:
            p.terminate()
        log.close()


if __name__ == "__main__":
    sys.exit(main())
