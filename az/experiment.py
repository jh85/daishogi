#!/usr/bin/env python3
"""Reproducible experiment launcher for backward-start self-play and TD(lambda).

Composed from orthogonal factors plus named presets so session 2 can add a
third factor (starting weights / tsume anchor) without rewriting the launcher:
  - Factor 1: VALUE_TARGETS  (outcome, td-lambda, td-lambda-h64, td-lambda-net, legacy-blend)
  - Factor 2: START_MODES    (backward, visited, initial)
  - Factor 3: INIT_WEIGHTS   (random; extensible in session 2 for tsume-pretrained weights)

Named presets in the comparison table (--runs all):
  A, C, A-visited, C-visited, A-initial, C-initial, R-solver, R-legacy
Additional sensitivity presets:
  C-h64 (--td-lambda 0.984375), C-network (--td-source network)

Every run for a given seed starts from the exact same randomly initialized
base model with a fresh optimizer, scheduler, counters, replay directory,
consistent current.pt and anchor.pt, and audited weight hashes. Incompatible
--resume attempts are rejected before launching.
"""

import argparse
from dataclasses import dataclass
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

import make_start_archive as MSA  # noqa: E402
import start_archive as SA  # noqa: E402


# --- Factor definitions ------------------------------------------------------

VALUE_TARGETS: Dict[str, dict] = {
    "outcome": {
        "value_target": "outcome",
        "mask_truncated": True,
        "lam": 0.5,
        "td_lambda": 0.9,
        "td_source": "search",
    },
    "td-lambda": {
        "value_target": "td-lambda",
        "mask_truncated": False,
        "lam": 0.5,
        "td_lambda": 0.9,
        "td_source": "search",
    },
    "td-lambda-h64": {
        "value_target": "td-lambda",
        "mask_truncated": False,
        "lam": 0.5,
        "td_lambda": 0.984375,  # 1 - 1/64 (mean horizon 64)
        "td_source": "search",
    },
    "td-lambda-net": {
        "value_target": "td-lambda",
        "mask_truncated": False,
        "lam": 0.5,
        "td_lambda": 0.9,
        "td_source": "network",
    },
    "legacy-blend": {
        "value_target": "blend",
        "mask_truncated": False,
        "lam": 0.5,
        "td_lambda": 0.9,
        "td_source": "search",
    },
}

START_MODES: Dict[str, dict] = {
    "backward": {"start_mode": "backward"},
    "visited": {"start_mode": "visited"},
    "initial": {"start_mode": "initial"},
}

# Extension point for session 2 (e.g. tsume-pretrained starting weights).
INIT_WEIGHTS: Dict[str, dict] = {
    "random": {"init_weights_mode": "random"},
}


@dataclass(frozen=True)
class RunPreset:
    name: str
    value_factor: str
    start_factor: str
    init_factor: str = "random"
    mate_solver: bool = False
    description: str = ""


RUN_PRESETS: Dict[str, RunPreset] = {
    "A": RunPreset("A", "outcome", "backward", "random", False,
                   "Final outcome (truncated masked), backward starts"),
    "C": RunPreset("C", "td-lambda", "backward", "random", False,
                   "TD(lambda=0.9, search), backward starts"),
    "A-visited": RunPreset("A-visited", "outcome", "visited", "random", False,
                           "Final outcome (truncated masked), Go-Exploit-style visited starts"),
    "C-visited": RunPreset("C-visited", "td-lambda", "visited", "random", False,
                           "TD(lambda=0.9, search), Go-Exploit-style visited starts"),
    "A-initial": RunPreset("A-initial", "outcome", "initial", "random", False,
                           "Final outcome (truncated masked), initial position only"),
    "C-initial": RunPreset("C-initial", "td-lambda", "initial", "random", False,
                           "TD(lambda=0.9, search), initial position only"),
    "R-solver": RunPreset("R-solver", "outcome", "backward", "random", True,
                          "Final outcome (truncated masked), backward starts, mate solver ON"),
    "R-legacy": RunPreset("R-legacy", "legacy-blend", "initial", "random", True,
                          "Legacy blend (lam=0.5, plycap as draw), initial starts, repository defaults"),
    # Sensitivity presets for C (section 6)
    "C-h64": RunPreset("C-h64", "td-lambda-h64", "backward", "random", False,
                       "Sensitivity: C with td-lambda=0.984375 (mean horizon 64)"),
    "C-network": RunPreset("C-network", "td-lambda-net", "backward", "random", False,
                           "Sensitivity: C with td-source=network"),
}

TABLE_RUNS: List[str] = [
    "A", "C", "A-visited", "C-visited", "A-initial", "C-initial", "R-solver", "R-legacy"
]

# Settings that MUST match on --resume; changing any of these makes a resume incompatible.
COMPATIBILITY_KEYS = (
    "run_name",
    "seed",
    "value_factor",
    "start_factor",
    "init_factor",
    "value_target",
    "mask_truncated",
    "lam",
    "td_lambda",
    "td_source",
    "start_mode",
    "mate_nodes",
    "probe_depth",
    "probe_nodes",
    "d_model",
    "blocks",
    "heads",
    "optimizer",
    "lr",
    "lr_decay_steps",
    "sims",
    "batch",
    "temp_plies",
    "root_policy_temp",
    "full_prob",
    "ply_cap",
    "game_plies",
    "init_start_prob",
    "start_schedule",
    "start_d0",
    "start_d_max",
    "start_ramp_iters",
    "start_source_weights",
    "no_selfplay_archive",
    "visited_capacity",
    "promotion",
    "archive_id",
    "base_weight_hash",
)


def git_info() -> dict:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=ROOT, text=True
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=ROOT, text=True
            ).strip()
        )
        return {"commit": commit, "branch": branch, "dirty": dirty}
    except Exception:
        return {"commit": "unknown", "branch": "unknown", "dirty": None}


def device_info(python_bin: str) -> dict:
    code = (
        "import json, torch; "
        "cuda = torch.cuda.is_available(); "
        "print(json.dumps({"
        "'torch': torch.__version__, "
        "'cuda': cuda, "
        "'device': torch.cuda.get_device_name(0) if cuda else 'cpu'"
        "}))"
    )
    try:
        info = json.loads(subprocess.check_output([python_bin, "-c", code], text=True).strip())
    except Exception as e:
        info = {"torch": "unknown", "cuda": False, "device": f"error: {e}"}
    info["cpus"] = os.cpu_count()
    info["platform"] = platform.platform()
    return info


def ensure_base_model(python_bin: str, base_path: Path, seed: int,
                      d_model: int, blocks: int, heads: int) -> str:
    """Create (if missing) a randomly initialized base checkpoint for `seed`
    and return its deterministic weights_hash. Never overwrites an existing
    base checkpoint; validates architecture if it already exists."""
    base_path.parent.mkdir(parents=True, exist_ok=True)
    code = """
import os, sys, torch
sys.path.insert(0, sys.argv[1])
import model as M
path, seed, dm, bl, hd = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
if os.path.exists(path):
    st = torch.load(path, map_location='cpu', weights_only=True)
    cfg = M.net_config(st)
    assert (cfg['d_model'], cfg['blocks'], cfg['heads']) == (dm, bl, hd), f'base model arch mismatch: {cfg} vs {(dm, bl, hd)}'
    print(M.weights_hash(st))
else:
    torch.manual_seed(seed)
    net = M.DaiNet(dm, bl, hd)
    st = {'model': net.state_dict(), 'step': 0, 'config': {'d_model': dm, 'blocks': bl, 'heads': hd, 'init_seed': seed}}
    tmp = path + '.tmp'
    torch.save(st, tmp)
    os.replace(tmp, path)
    print(M.weights_hash(st))
"""
    return subprocess.check_output(
        [python_bin, "-c", code, str(ROOT / "az"), str(base_path),
         str(seed), str(d_model), str(blocks), str(heads)],
        text=True,
    ).strip()


def checkpoint_weight_hash(python_bin: str, ckpt_path: Path) -> str:
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); import model as M; "
        "print(M.weights_hash(sys.argv[2]))"
    )
    return subprocess.check_output(
        [python_bin, "-c", code, str(ROOT / "az"), str(ckpt_path)],
        text=True,
    ).strip()


def resolve_run_spec(
    preset: RunPreset,
    seed: int,
    a: argparse.Namespace,
    archive_dir: Optional[Path],
    archive_id: str,
    base_model_path: Path,
    base_weight_hash: str,
    run_dir: Path,
) -> dict:
    """Resolve all parameters for one (preset, seed) run."""
    vf = VALUE_TARGETS[preset.value_factor]
    sf = START_MODES[preset.start_factor]
    inf = INIT_WEIGHTS[preset.init_factor]
    mate_nodes = a.solver_mate_nodes if preset.mate_solver else 0
    probe_depth = a.solver_probe_depth if preset.mate_solver else 0
    probe_nodes = a.solver_probe_nodes

    resolved = {
        "run_name": preset.name,
        "description": preset.description,
        "seed": int(seed),
        "value_factor": preset.value_factor,
        "start_factor": preset.start_factor,
        "init_factor": preset.init_factor,
        **vf,
        **sf,
        **inf,
        "mate_nodes": int(mate_nodes),
        "probe_depth": int(probe_depth),
        "probe_nodes": int(probe_nodes),
        # Fixed experiment invariants (section 0)
        "material_blend": 0.0,
        "capture_prior": 0.0,
        "cap_score_max": 0.0,
        "material_weight": 0.0,
        "short_term_weight": 0.0,
        "soft_policy_weight": 0.0,
        "value_fraction": 1.0,
        "sample_fraction": 1.0,
        "puzzle_fraction": 0.0,
        "full_prob": 1.0,
        "fast_sims": int(a.fast_sims),
        # Pinned shared training/search config
        "d_model": int(a.d_model),
        "blocks": int(a.blocks),
        "heads": int(a.heads),
        "optimizer": a.optimizer,
        "lr": float(a.lr),
        "lr_decay_steps": int(a.lr_decay_steps),
        "amp": a.amp,
        "workers": int(a.workers),
        "eval_servers": int(a.eval_servers),
        "games": int(a.games),
        "dynamic_games": bool(a.dynamic_games),
        "sims": int(a.sims),
        "batch": int(a.batch),
        "temp_plies": int(a.temp_plies),
        "root_policy_temp": float(a.root_policy_temp),
        "eval_max_batch": int(a.eval_max_batch),
        "eval_batch_wait_ms": float(a.eval_batch_wait_ms),
        "eval_tcp_nodelay": bool(a.eval_tcp_nodelay),
        "train_steps": int(a.train_steps),
        "train_batch": int(a.train_batch),
        "max_positions": int(a.max_positions),
        "skip_plies": int(a.skip_plies),
        "iterations": int(a.iterations),
        "ply_cap": int(a.ply_cap),
        "game_plies": int(a.game_plies),
        "init_start_prob": float(a.init_start_prob),
        "start_schedule": a.start_schedule,
        "start_d0": int(a.start_d0),
        "start_d_max": int(a.start_d_max),
        "start_ramp_iters": int(a.start_ramp_iters),
        "start_source_weights": a.start_source_weights,
        "no_selfplay_archive": bool(a.no_selfplay_archive),
        "visited_capacity": int(a.visited_capacity),
        "promotion": a.promotion,
        "archive_dir": str(archive_dir) if (sf["start_mode"] == "backward" and archive_dir) else "",
        "archive_id": archive_id if sf["start_mode"] == "backward" else "",
        "base_model_path": str(base_model_path),
        "base_weight_hash": base_weight_hash,
        "run_dir": str(run_dir),
    }
    return resolved


def build_run_loop_command(spec: dict, python_bin: str, az_bin: str, resume: bool) -> List[str]:
    cmd = [
        python_bin, str(ROOT / "az/run_loop.py"),
        "--run-dir", spec["run_dir"],
        "--az", az_bin,
        "--python", python_bin,
        "--workers", str(spec["workers"]),
        "--eval-servers", str(spec["eval_servers"]),
        "--games", str(spec["games"]),
        "--sims", str(spec["sims"]),
        "--batch", str(spec["batch"]),
        "--temp-plies", str(spec["temp_plies"]),
        "--root-policy-temp", str(spec["root_policy_temp"]),
        "--full-prob", "1.0",
        "--fast-sims", str(spec["fast_sims"]),
        "--mate-nodes", str(spec["mate_nodes"]),
        "--probe-depth", str(spec["probe_depth"]),
        "--probe-nodes", str(spec["probe_nodes"]),
        "--material-blend", "0",
        "--capture-prior", "0",
        "--cap-score-max", "0",
        "--material-weight", "0",
        "--short-term-weight", "0",
        "--soft-policy-weight", "0",
        "--value-fraction", "1.0",
        "--sample-fraction", "1.0",
        "--value-target", spec["value_target"],
        "--lam", str(spec["lam"]),
        "--td-lambda", str(spec["td_lambda"]),
        "--td-source", spec["td_source"],
        "--skip-plies", str(spec["skip_plies"]),
        "--train-steps", str(spec["train_steps"]),
        "--train-batch", str(spec["train_batch"]),
        "--max-positions", str(spec["max_positions"]),
        "--optimizer", spec["optimizer"],
        "--lr", str(spec["lr"]),
        "--lr-decay-steps", str(spec["lr_decay_steps"]),
        "--d-model", str(spec["d_model"]),
        "--blocks", str(spec["blocks"]),
        "--heads", str(spec["heads"]),
        "--amp", spec["amp"],
        "--iterations", str(spec["iterations"]),
        "--ply-cap", str(spec["ply_cap"]),
        "--seed", str(spec["seed"]),
        "--start-mode", spec["start_mode"],
        "--init-start-prob", str(spec["init_start_prob"]),
        "--game-plies", str(spec["game_plies"]),
        "--start-schedule", spec["start_schedule"],
        "--start-d0", str(spec["start_d0"]),
        "--start-d-max", str(spec["start_d_max"]),
        "--start-ramp-iters", str(spec["start_ramp_iters"]),
        "--start-source-weights", spec["start_source_weights"],
        "--visited-capacity", str(spec["visited_capacity"]),
        "--eval-max-batch", str(spec["eval_max_batch"]),
        "--eval-batch-wait-ms", str(spec["eval_batch_wait_ms"]),
    ]
    if spec["mask_truncated"]:
        cmd.append("--mask-truncated")
    if spec["dynamic_games"]:
        cmd.append("--dynamic-games")
    if spec["eval_tcp_nodelay"]:
        cmd.append("--eval-tcp-nodelay")
    if spec["no_selfplay_archive"]:
        cmd.append("--no-selfplay-archive")
    if spec["promotion"]:
        cmd += ["--promotion", spec["promotion"]]
    if spec["start_mode"] == "backward" and spec["archive_dir"]:
        cmd += ["--start-archive", spec["archive_dir"]]
    if resume:
        cmd.append("--resume")
    else:
        cmd += ["--init-from", spec["base_model_path"], "--fresh-init"]
    return cmd


def check_resume_compatibility(existing_manifest: dict, new_spec: dict) -> None:
    """Reject incompatible resumes with an actionable diff."""
    prev = existing_manifest.get("resolved", {})
    diffs = []
    for k in COMPATIBILITY_KEYS:
        old_v = prev.get(k)
        new_v = new_spec.get(k)
        if old_v != new_v:
            diffs.append(f"  {k}: existing={old_v!r} vs requested={new_v!r}")
    if diffs:
        raise RuntimeError(
            f"Incompatible --resume for {new_spec['run_name']} seed {new_spec['seed']} "
            f"in {new_spec['run_dir']}:\n" + "\n".join(diffs)
        )


def collect_checkpoint_hashes(python_bin: str, ckpt_dir: Path) -> Dict[str, str]:
    hashes: Dict[str, str] = {}
    if not ckpt_dir.exists():
        return hashes
    for p in sorted(ckpt_dir.glob("*.pt")):
        hashes[p.name] = checkpoint_weight_hash(python_bin, p)
    return hashes


def audit_run_outputs(python_bin: str, run_dir: Path, base_weight_hash: str) -> dict:
    """Audit initial weights, first-worker model_id, and post-update weight hashes."""
    ckpt_dir = run_dir / "ckpt"
    hashes = collect_checkpoint_hashes(python_bin, ckpt_dir)
    anchor_hash = hashes.get("anchor.pt", "")
    if anchor_hash != base_weight_hash:
        raise RuntimeError(
            f"anchor.pt weight hash mismatch in {run_dir}: "
            f"got {anchor_hash!r}, expected {base_weight_hash!r}"
        )
    # Check that iteration-0 self-play workers used the intended base weights.
    iter0_dir = run_dir / "games" / "iter_000000"
    iter0_models = set()
    if iter0_dir.exists():
        for gf in sorted(iter0_dir.rglob("game_*.json")):
            try:
                rec = json.loads(gf.read_text())
                if rec.get("model_id"):
                    iter0_models.add(rec["model_id"])
            except (json.JSONDecodeError, OSError):
                continue
    expected_prefix = base_weight_hash[:12]
    for mid in iter0_models:
        if expected_prefix not in mid:
            raise RuntimeError(
                f"iter 0 worker used unexpected model_id {mid!r} "
                f"(expected base hash prefix {expected_prefix!r})"
            )
    iter_ckpts = sorted(k for k in hashes if k.startswith("iter_"))
    updated = any(hashes[k] != base_weight_hash for k in iter_ckpts)
    return {
        "base_weight_hash": base_weight_hash,
        "anchor_weight_hash": anchor_hash,
        "iter0_model_ids": sorted(iter0_models),
        "checkpoint_hashes": hashes,
        "weights_updated": updated,
    }


def apply_smoke_defaults(a: argparse.Namespace) -> None:
    """Apply fast smoke defaults for any option left at None."""
    smoke = {
        "d_model": 64,
        "blocks": 2,
        "heads": 4,
        "workers": 2,
        "eval_servers": 1,
        "games": 4,
        "sims": 16,
        "batch": 4,
        "fast_sims": 8,
        "temp_plies": -1,
        "root_policy_temp": 1.25,
        "train_steps": 4,
        "train_batch": 8,
        "max_positions": 50_000,
        "skip_plies": 0,
        "iterations": 2,
        "ply_cap": 60,
        "game_plies": 20,
        "init_start_prob": 0.2,
        "start_d0": 4,
        "start_d_max": 16,
        "start_ramp_iters": 4,
        "visited_capacity": 500,
        "archive_safe_games": 80,
        "archive_attack_games": 32,
        "archive_uniform_games": 24,
        "archive_safe_max_plies": 1500,
        "archive_attack_d_max": 2,
        "archive_d_max": 32,
        "eval_max_batch": 64,
        "lr": 1e-3,
        "lr_decay_steps": 1000,
        "solver_mate_nodes": 500,
        "solver_probe_depth": 3,
        "solver_probe_nodes": 500,
    }
    full = {
        "d_model": 256,
        "blocks": 6,
        "heads": 8,
        "workers": 8,
        "eval_servers": 1,
        "games": 8,
        "sims": 128,
        "batch": 16,
        "fast_sims": 32,
        "temp_plies": -1,
        "root_policy_temp": 1.25,
        "train_steps": 100,
        "train_batch": 256,
        "max_positions": 500_000,
        "skip_plies": 4,
        "iterations": 50,
        "ply_cap": 1500,
        "game_plies": 256,
        "init_start_prob": 0.1,
        "start_d0": 8,
        "start_d_max": 256,
        "start_ramp_iters": 50,
        "visited_capacity": 20_000,
        "archive_safe_games": 2000,
        "archive_attack_games": 400,
        "archive_uniform_games": 200,
        "archive_safe_max_plies": 1500,
        "archive_attack_d_max": 2,
        "archive_d_max": 256,
        "eval_max_batch": 256,
        "lr": 1e-3,
        "lr_decay_steps": 50_000,
        "solver_mate_nodes": 5000,
        "solver_probe_depth": 3,
        "solver_probe_nodes": 2000,
    }
    defaults = smoke if a.smoke else full
    for k, v in defaults.items():
        if getattr(a, k) is None:
            setattr(a, k, v)


def select_presets(run_args: List[str]) -> List[RunPreset]:
    names: List[str] = []
    for item in run_args:
        for tok in item.split(","):
            tok = tok.strip()
            if not tok:
                continue
            if tok == "all":
                for r in TABLE_RUNS:
                    if r not in names:
                        names.append(r)
            elif tok in RUN_PRESETS:
                if tok not in names:
                    names.append(tok)
            else:
                raise ValueError(
                    f"unknown run {tok!r}; choose 'all' or from {sorted(RUN_PRESETS.keys())}"
                )
    if not names:
        raise ValueError("no runs selected")
    return [RUN_PRESETS[n] for n in names]


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exp-dir", required=True,
                    help="root directory for this experiment (isolated base_models/, archive/, runs/)")
    ap.add_argument("--runs", nargs="+", default=["all"],
                    help="run names ('all' for the 8 table runs, or e.g. A C A-initial C-h64 C-network)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1],
                    help="one or more experiment seeds")
    ap.add_argument("--smoke", action="store_true",
                    help="use small fast smoke-test defaults")
    ap.add_argument("--dry-run", action="store_true",
                    help="print resolved settings and commands without running")
    ap.add_argument("--resume", action="store_true",
                    help="resume existing run directories (rejects incompatible settings)")
    ap.add_argument("--start-archive", default="",
                    help="existing backward-start archive dir (auto-generated under exp-dir/archive if omitted)")
    ap.add_argument("--archive-seed", type=int, default=1,
                    help="seed for auto-generated start archive")
    ap.add_argument("--archive-sources", default="safe,attack",
                    help="comma-separated policies for auto-generated archive (safe,attack,uniform)")
    ap.add_argument("--archive-games", type=int, default=None,
                    help="legacy fallback game count for uniform-only archives")
    ap.add_argument("--archive-safe-games", type=int, default=None)
    ap.add_argument("--archive-attack-games", type=int, default=None)
    ap.add_argument("--archive-uniform-games", type=int, default=None)
    ap.add_argument("--archive-safe-max-plies", type=int, default=None,
                    help="ply limit for safe archive generation (default: global --ply-cap for full, 1500 for smoke)")
    ap.add_argument("--archive-attack-d-max", type=int, default=None)
    ap.add_argument("--archive-d-max", type=int, default=None)
    ap.add_argument("--archive-val-fraction", type=float, default=0.2)
    ap.add_argument("--archive-workers", type=int, default=0)
    # Optional custom-factor mode (or Session 2 init weights hook)
    ap.add_argument("--init-weights-path", default="",
                    help="optional pre-saved starting checkpoint overriding random base init (session 2 hook)")
    # Shared pinned settings (None = filled from smoke or full defaults)
    ap.add_argument("--d-model", type=int, default=None)
    ap.add_argument("--blocks", type=int, default=None)
    ap.add_argument("--heads", type=int, default=None)
    ap.add_argument("--optimizer", choices=["adamw", "muon_adamw"], default="adamw")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--lr-decay-steps", type=int, default=None)
    ap.add_argument("--amp", choices=["bf16", "off"], default="bf16")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--eval-servers", type=int, default=None)
    ap.add_argument("--games", type=int, default=None)
    ap.add_argument("--no-dynamic-games", dest="dynamic_games", action="store_false", default=True)
    ap.add_argument("--sims", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--fast-sims", type=int, default=None)
    ap.add_argument("--temp-plies", type=int, default=None)
    ap.add_argument("--root-policy-temp", type=float, default=None)
    ap.add_argument("--eval-max-batch", type=int, default=None)
    ap.add_argument("--eval-batch-wait-ms", type=float, default=1.0)
    ap.add_argument("--eval-tcp-nodelay", action="store_true", default=True)
    ap.add_argument("--train-steps", type=int, default=None)
    ap.add_argument("--train-batch", type=int, default=None)
    ap.add_argument("--max-positions", type=int, default=None)
    ap.add_argument("--skip-plies", type=int, default=None)
    ap.add_argument("--iterations", type=int, default=None)
    ap.add_argument("--ply-cap", type=int, default=None)
    ap.add_argument("--game-plies", type=int, default=None)
    ap.add_argument("--init-start-prob", type=float, default=None)
    ap.add_argument("--start-schedule", choices=["fixed", "adaptive"], default="fixed")
    ap.add_argument("--start-d0", type=int, default=None)
    ap.add_argument("--start-d-max", type=int, default=None)
    ap.add_argument("--start-ramp-iters", type=int, default=None)
    ap.add_argument("--start-source-weights", default=SA.DEFAULT_SOURCE_WEIGHTS_STR)
    ap.add_argument("--no-selfplay-archive", action="store_true")
    ap.add_argument("--visited-capacity", type=int, default=None)
    ap.add_argument("--solver-mate-nodes", type=int, default=None)
    ap.add_argument("--solver-probe-depth", type=int, default=None)
    ap.add_argument("--solver-probe-nodes", type=int, default=None)
    ap.add_argument("--promotion", choices=["chu", "honshogi"], default="")
    ap.add_argument("--cpu", action="store_true", help="force CPU (CUDA_VISIBLE_DEVICES='')")
    ap.add_argument("--az", default=str(ROOT / "daishogi-az"))
    ap.add_argument("--gen", default=str(ROOT / "daishogi"))
    ap.add_argument("--python", default=sys.executable)
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    ap = build_arg_parser()
    a = ap.parse_args(argv)
    apply_smoke_defaults(a)
    if a.cpu:
        a.amp = "off"
    presets = select_presets(a.runs)
    SA.parse_source_weights(a.start_source_weights)

    exp_dir = Path(a.exp_dir).resolve()
    az_bin = str(Path(a.az).resolve())
    gen_bin = str(Path(a.gen).resolve())

    needs_archive = any(START_MODES[p.start_factor]["start_mode"] == "backward" for p in presets)
    archive_dir: Optional[Path] = None
    archive_id = ""
    archive_gen_sec = 0.0

    if a.start_archive:
        archive_dir = Path(a.start_archive).resolve()
        manifest = SA.read_archive_manifest(archive_dir)
        archive_id = manifest["archive_id"]
    elif needs_archive:
        archive_dir = exp_dir / "archive"
        if (archive_dir / "manifest.json").exists():
            manifest = SA.read_archive_manifest(archive_dir)
            archive_id = manifest["archive_id"]
        elif a.dry_run:
            archive_id = "<will-be-generated>"
        else:
            t0 = time.time()
            safe_mp = a.archive_safe_max_plies if a.smoke else (
                a.archive_safe_max_plies if a.archive_safe_max_plies != 1500 else a.ply_cap
            )
            manifest = MSA.build_archive(
                archive_dir,
                seed=a.archive_seed,
                games=a.archive_games,
                d_max=a.archive_d_max,
                val_fraction=a.archive_val_fraction,
                gen_bin=gen_bin,
                promotion=a.promotion,
                sources=a.archive_sources,
                safe_games=a.archive_safe_games,
                attack_games=a.archive_attack_games,
                uniform_games=a.archive_uniform_games,
                safe_max_plies=safe_mp,
                attack_max_plies=safe_mp,
                attack_d_max=a.archive_attack_d_max,
                source_weights=a.start_source_weights,
                workers=a.archive_workers,
            )
            archive_gen_sec = time.time() - t0
            archive_id = manifest["archive_id"]
            print(f"[exp] built archive {archive_dir} in {archive_gen_sec:.2f}s "
                  f"(archive_id={archive_id[:16]})", flush=True)

    ginfo = git_info()
    dinfo = device_info(a.python)
    if a.cpu:
        dinfo["device"] = "cpu (forced)"
        dinfo["cuda"] = False

    # Prepare one shared base model per seed (or explicit --init-weights-path).
    base_models: Dict[int, dict] = {}
    for seed in a.seeds:
        if a.init_weights_path:
            bpath = Path(a.init_weights_path).resolve()
            bhash = checkpoint_weight_hash(a.python, bpath) if bpath.exists() else "<missing>"
        else:
            bpath = exp_dir / "base_models" / f"seed_{seed}" / "base.pt"
            if a.dry_run and not bpath.exists():
                bhash = f"<will-be-generated-seed-{seed}>"
            else:
                bhash = ensure_base_model(a.python, bpath, seed, a.d_model, a.blocks, a.heads)
        base_models[seed] = {"path": str(bpath), "weights_sha256": bhash}

    planned = []
    for seed in a.seeds:
        bpath = Path(base_models[seed]["path"])
        bhash = base_models[seed]["weights_sha256"]
        for preset in presets:
            run_dir = exp_dir / "runs" / preset.name / f"seed_{seed}"
            spec = resolve_run_spec(
                preset, seed, a, archive_dir, archive_id, bpath, bhash, run_dir
            )
            manifest_path = run_dir / "run_manifest.json"
            if a.resume:
                if not manifest_path.exists():
                    raise RuntimeError(
                        f"--resume requested but no run_manifest.json in {run_dir}"
                    )
                existing = json.loads(manifest_path.read_text())
                check_resume_compatibility(existing, spec)
            elif (run_dir / "ckpt" / "current.pt").exists() and not a.dry_run:
                raise RuntimeError(
                    f"run directory {run_dir} already has current.pt; pass --resume or use a new --exp-dir"
                )
            cmd = build_run_loop_command(spec, a.python, az_bin, resume=a.resume)
            planned.append((preset, seed, run_dir, spec, cmd))

    if a.dry_run:
        summary = {
            "dry_run": True,
            "exp_dir": str(exp_dir),
            "git": ginfo,
            "device": dinfo,
            "archive_dir": str(archive_dir) if archive_dir else "",
            "archive_id": archive_id,
            "base_models": {str(k): v for k, v in base_models.items()},
            "runs": [
                {"run_name": p.name, "seed": s, "run_dir": str(rd), "command": cmd, "resolved": sp}
                for p, s, rd, sp, cmd in planned
            ],
        }
        print(json.dumps(summary, indent=2))
        return 0

    exp_dir.mkdir(parents=True, exist_ok=True)
    exp_manifest_path = exp_dir / "experiment_manifest.json"
    exp_manifest = json.loads(exp_manifest_path.read_text()) if exp_manifest_path.exists() else {}
    exp_manifest.update({
        "exp_dir": str(exp_dir),
        "git": ginfo,
        "device": dinfo,
        "smoke": bool(a.smoke),
        "seeds": sorted(set(exp_manifest.get("seeds", []) + list(a.seeds))),
        "archive_dir": str(archive_dir) if archive_dir else exp_manifest.get("archive_dir", ""),
        "archive_id": archive_id or exp_manifest.get("archive_id", ""),
        "archive_generation_seconds": (
            archive_gen_sec if archive_gen_sec > 0
            else exp_manifest.get("archive_generation_seconds", 0.0)
        ),
        "base_models": {**exp_manifest.get("base_models", {}),
                        **{str(k): v for k, v in base_models.items()}},
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    })
    exp_manifest_path.write_text(json.dumps(exp_manifest, indent=2) + "\n")

    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    if a.cpu:
        env["CUDA_VISIBLE_DEVICES"] = ""

    for preset, seed, run_dir, spec, cmd in planned:
        run_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = run_dir / "run_manifest.json"
        if manifest_path.exists():
            rman = json.loads(manifest_path.read_text())
        else:
            rman = {
                "resolved": spec,
                "git": ginfo,
                "device": dinfo,
                "launches": [],
                "total_elapsed_seconds": 0.0,
            }
        rman["status"] = "running"
        rman["last_command"] = cmd
        manifest_path.write_text(json.dumps(rman, indent=2) + "\n")

        print(f"[exp] launching {preset.name} (seed {seed}, resume={a.resume}) -> {run_dir}",
              flush=True)
        t0 = time.time()
        proc = subprocess.run(cmd, env=env, cwd=ROOT)
        elapsed = time.time() - t0
        launch_entry = {
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)),
            "resume": bool(a.resume),
            "iterations": int(a.iterations),
            "returncode": proc.returncode,
            "elapsed_seconds": round(elapsed, 3),
            "command": cmd,
        }
        rman["launches"].append(launch_entry)
        rman["total_elapsed_seconds"] = round(
            float(rman.get("total_elapsed_seconds", 0.0)) + elapsed, 3
        )
        if proc.returncode != 0:
            rman["status"] = "failed"
            manifest_path.write_text(json.dumps(rman, indent=2) + "\n")
            raise RuntimeError(
                f"run {preset.name} (seed {seed}) failed with exit code {proc.returncode}; "
                f"see {run_dir / 'loop.log'}"
            )
        audit = audit_run_outputs(a.python, run_dir, spec["base_weight_hash"])
        rman["audit"] = audit
        rman["status"] = "completed"
        manifest_path.write_text(json.dumps(rman, indent=2) + "\n")
        print(f"[exp] completed {preset.name} (seed {seed}) in {elapsed:.1f}s "
              f"(anchor={audit['anchor_weight_hash'][:12]}, "
              f"ckpts={len(audit['checkpoint_hashes'])}, "
              f"updated={audit['weights_updated']})", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
