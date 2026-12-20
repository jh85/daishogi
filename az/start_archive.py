"""Start-position archive, frontier schedules, and Go-Exploit-style visited-state
buffer for backward-start self-play.

Supports three self-play start modes:
  - initial:  standard startpos (existing repository behavior)
  - backward: sample late positions from decisive random games + this run's
              own decisive games (plus optional extra sources such as tsume
              puzzles in session 2), controlled by a frontier distance D
  - visited:  Go-Exploit-style baseline (simplest variant): uniform sampling
              from a per-run fixed-size circular buffer of nonterminal
              positions visited in this run's own self-play games

Every non-initial start carries its full move history (root SFEN + prefix
moves) and source ply count so repetition state, perpetual-check state and
the encoder's progress plane (ply / cap) are exact.
"""

from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import buffer as B
from eval_match import INITIAL


@dataclass
class StartSpec:
    mode: str = "initial"              # initial | backward | visited
    source: str = "initial"            # initial | random | selfplay | visited | ...
    entry_id: str = ""
    distance: Optional[int] = None
    use_history: bool = False
    root_sfen: str = INITIAL
    prefix_moves: List[str] = field(default_factory=list)
    start_ply: int = 0
    game_plies: int = 0                # 0 = global ply cap; > 0 = per-game ply budget
    stm: Optional[int] = None

    def position_command(self) -> str:
        if not self.prefix_moves:
            return f"position sfen {self.root_sfen}"
        return f"position sfen {self.root_sfen} moves {' '.join(self.prefix_moves)}"

    def selfplay_start_flags(self) -> str:
        parts = [
            "--start", "history" if self.use_history else "startpos",
            "--game-plies", str(self.game_plies),
            "--start-mode", self.mode,
            "--start-source", self.source,
        ]
        if self.entry_id:
            parts.extend(["--start-entry", self.entry_id])
        if self.distance is not None:
            parts.extend(["--start-distance", str(self.distance)])
        return " ".join(parts)


def initial_start_spec(mode: str = "initial") -> StartSpec:
    return StartSpec(
        mode=mode,
        source="initial",
        entry_id="",
        distance=None,
        use_history=False,
        root_sfen=INITIAL,
        prefix_moves=[],
        start_ply=0,
        game_plies=0,
        stm=0,
    )


def compute_archive_id(settings: dict, games_bytes: bytes, entries_bytes: bytes) -> str:
    """Deterministic SHA-256 identifier that changes with archive contents and settings."""
    h = hashlib.sha256()
    h.update(json.dumps(settings, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    h.update(b"\n--games--\n")
    h.update(games_bytes)
    h.update(b"\n--entries--\n")
    h.update(entries_bytes)
    return h.hexdigest()


DEFAULT_SOURCE_WEIGHTS_STR = "safe=0.6,attack=0.1,selfplay=0.3,uniform=0.0"
DEFAULT_SOURCE_WEIGHTS: Dict[str, float] = {
    "safe": 0.6,
    "attack": 0.1,
    "selfplay": 0.3,
    "uniform": 0.0,
}
DEFAULT_EXTENDED_SOURCE_WEIGHTS_STR = (
    "safe=0.5,attack=0.1,selfplay=0.25,puzzle=0.1,near_miss=0.05,uniform=0.0"
)
DEFAULT_EXTENDED_SOURCE_WEIGHTS: Dict[str, float] = {
    "safe": 0.5,
    "attack": 0.1,
    "selfplay": 0.25,
    "puzzle": 0.1,
    "near_miss": 0.05,
    "uniform": 0.0,
}


def parse_source_weights(spec: str) -> Dict[str, float]:
    """Parse 'safe=0.6,attack=0.1,selfplay=0.3' into a validated {source: weight} dict."""
    if not spec or not spec.strip():
        return dict(DEFAULT_SOURCE_WEIGHTS)
    out: Dict[str, float] = {}
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"invalid source weight {item!r}; expected name=weight")
        name, raw = item.split("=", 1)
        name = name.strip()
        w = float(raw.strip())
        if not name:
            raise ValueError(f"empty source name in {item!r}")
        if not math.isfinite(w) or w < 0.0:
            raise ValueError(f"source weight for {name!r} must be finite and >= 0, got {w!r}")
        out[name] = w
    if not out or sum(out.values()) <= 0.0:
        raise ValueError("at least one source must have a positive weight")
    return out


def read_archive_manifest(archive_dir) -> dict:
    p = Path(archive_dir) / "manifest.json"
    if not p.exists():
        raise FileNotFoundError(f"start archive manifest not found: {p}")
    return json.loads(p.read_text())


def load_archive_games(
    archive_dir,
    split: Optional[str] = None,
    source: Optional[str] = None,
) -> List[dict]:
    """Load source game records from an archive directory, optionally filtered
    by split ('train'/'val') and/or source ('safe'/'attack'/'uniform'/'random')."""
    games_path = Path(archive_dir) / "games.jsonl"
    out = []
    if not games_path.exists():
        return out
    with open(games_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            g = json.loads(line)
            if split is not None and g.get("split") != split:
                continue
            if source is not None and g.get("source") != source:
                continue
            out.append(g)
    return out


class StartArchive:
    """Training-split backward-start archive supporting multiple configurable
    sources (safe, attack, uniform/legacy random, per-run decisive self-play,
    and optional additional sources such as puzzles in session 2)."""

    def __init__(
        self,
        source_weights: Optional[Dict[str, float]] = None,
        d_max: int = 256,
        max_selfplay_games: int = 2000,
    ):
        self.source_weights: Dict[str, float] = dict(
            source_weights if source_weights is not None else DEFAULT_SOURCE_WEIGHTS
        )
        self.d_max = int(d_max)
        self.max_selfplay_games = int(max_selfplay_games)
        self.archive_ids: List[str] = []
        self.games: Dict[str, dict] = {}
        # source -> distance -> list of entry dicts
        self.by_source: Dict[str, Dict[int, List[dict]]] = {}
        self.selfplay_game_order: List[str] = []

    def load_dir(self, archive_dir, split: str = "train") -> dict:
        """Load entries of `split` (training only during self-play!) from an archive dir."""
        d = Path(archive_dir)
        manifest = read_archive_manifest(d)
        if manifest.get("archive_id"):
            self.archive_ids.append(manifest["archive_id"])
        games_path = d / "games.jsonl"
        if games_path.exists():
            with open(games_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    g = json.loads(line)
                    if g.get("split") != split:
                        continue
                    self.games[g["game_id"]] = g
        entries_path = d / "entries.jsonl"
        if not entries_path.exists():
            raise FileNotFoundError(f"start archive entries not found: {entries_path}")
        loaded = 0
        with open(entries_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                e = json.loads(line)
                if e.get("split") != split:
                    continue
                if e.get("game_id") is not None:
                    if e["game_id"] not in self.games:
                        # Guard: never allow an entry whose game belongs to another split
                        continue
                else:
                    # Standalone entry (e.g. constructed puzzle or near-miss): must have initial_sfen
                    if not e.get("initial_sfen"):
                        continue
                src = e["source"]
                dist = int(e["distance"])
                self.by_source.setdefault(src, {}).setdefault(dist, []).append(e)
                loaded += 1
        if loaded == 0:
            raise ValueError(f"no {split!r}-split entries loaded from {d}")
        return manifest

    def add_selfplay_game(self, rec: dict, game_key: Optional[str] = None) -> int:
        """If `rec` is a decisive self-play game under the rules, add the
        positions d = 1..min(d_max, len(moves)) plies before its end to this
        run's private 'selfplay' source. Returns number of entries added."""
        if B.is_record_corrupt_or_interrupted(rec) or B.is_record_truncated(rec):
            return 0
        outcome = rec.get("outcome") if "outcome" in rec and rec["outcome"] is not None else rec.get("result")
        if outcome not in (1, -1):
            return 0
        moves = rec.get("moves") or []
        if not moves:
            return 0
        start_meta = rec.get("start") or {}
        prefix = list(start_meta.get("prefix_moves") or [])
        root_sfen = start_meta.get("root_sfen") or rec.get("initial") or INITIAL
        full_moves = prefix + list(moves)
        total_len = len(full_moves)
        gid = game_key or rec.get("game_id") or f"sp_{len(self.selfplay_game_order)}"
        if gid in self.games:
            return 0

        # Evict oldest self-play game if above ring cap.
        if self.max_selfplay_games > 0 and len(self.selfplay_game_order) >= self.max_selfplay_games:
            old_gid = self.selfplay_game_order.pop(0)
            self._remove_selfplay_game(old_gid)

        game_obj = {
            "game_id": gid,
            "source": "selfplay",
            "split": "train",
            "initial_sfen": root_sfen,
            "moves": full_moves,
            "length": total_len,
            "result": int(outcome),
            "reason": rec.get("reason", ""),
        }
        self.games[gid] = game_obj
        self.selfplay_game_order.append(gid)

        # Infer side to move per self-play ply from recorded samples when present.
        samples = rec.get("samples") or []
        stm_by_offset = {}
        start_ply = int(rec.get("start_ply", len(prefix)))
        for s in samples:
            if "ply" in s and "stm" in s:
                stm_by_offset[int(s["ply"]) - start_ply] = int(s["stm"])

        n_add = min(self.d_max, len(moves))
        src_map = self.by_source.setdefault("selfplay", {})
        for d in range(1, n_add + 1):
            offset = len(moves) - d
            ply = total_len - d
            stm = stm_by_offset.get(offset, ply % 2)
            entry = {
                "entry_id": f"{gid}_d{d}",
                "game_id": gid,
                "source": "selfplay",
                "distance": d,
                "ply": ply,
                "stm": stm,
                "winner": int(outcome),
                "split": "train",
                "seed": None,
            }
            src_map.setdefault(d, []).append(entry)
        return n_add

    def _remove_selfplay_game(self, gid: str) -> None:
        self.games.pop(gid, None)
        src_map = self.by_source.get("selfplay")
        if not src_map:
            return
        empty_ds = []
        for d, lst in src_map.items():
            lst[:] = [e for e in lst if e.get("game_id") != gid]
            if not lst:
                empty_ds.append(d)
        for d in empty_ds:
            del src_map[d]

    def save_selfplay_state(self, path) -> None:
        """Persist this run's private decisive self-play archive for resume."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        games = [self.games[gid] for gid in self.selfplay_game_order if gid in self.games]
        entries = []
        for d, lst in sorted(self.by_source.get("selfplay", {}).items()):
            entries.extend(lst)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps({"games": games, "entries": entries}) + "\n")
        tmp.replace(p)

    def load_selfplay_state(self, path) -> int:
        p = Path(path)
        if not p.exists():
            return 0
        data = json.loads(p.read_text())
        for g in data.get("games", []):
            gid = g["game_id"]
            if gid not in self.games:
                self.games[gid] = g
                self.selfplay_game_order.append(gid)
        count = 0
        src_map = self.by_source.setdefault("selfplay", {})
        for e in data.get("entries", []):
            if e.get("game_id") in self.games:
                src_map.setdefault(int(e["distance"]), []).append(e)
                count += 1
        return count

    def active_sources(self, frontier_d: int) -> List[Tuple[str, float, List[int]]]:
        """Sources with positive weight and at least one entry in [1, frontier_d].
        When a pool is empty, its weight is naturally redistributed over the
        active sources (normalizing active weights to sum to 1).
        Legacy session-1 archives (whose source is named 'random') remain
        loadable and usable even under default session-1b weights."""
        out = []
        for src in sorted(self.by_source.keys()):
            if src in self.source_weights:
                w = self.source_weights[src]
            elif src == "random":
                # Backward compatibility for session-1 archives loaded under default weights.
                w = self.source_weights.get("uniform", 0.0)
                if w <= 0.0 and "safe" not in self.by_source and "attack" not in self.by_source:
                    w = self.source_weights.get("safe", 1.0)
            else:
                w = 0.0
            if w <= 0.0:
                continue
            ds = sorted(d for d, lst in self.by_source[src].items() if 1 <= d <= frontier_d and lst)
            if ds:
                out.append((src, w, ds))
        return out

    def entry_to_spec(self, entry: dict, game_plies: int, mode: str = "backward") -> StartSpec:
        if "game_id" in entry and entry["game_id"] in self.games:
            g = self.games[entry["game_id"]]
            ply = int(entry["ply"])
            prefix = list(g["moves"][:ply])
            root_sfen = g["initial_sfen"]
        else:
            # Standalone entry (e.g. puzzle SFEN + optional prefix moves in session 2)
            root_sfen = entry["initial_sfen"]
            prefix = list(entry.get("prefix_moves", []))
            ply = int(entry.get("ply", len(prefix)))
        return StartSpec(
            mode=mode,
            source=entry["source"],
            entry_id=entry["entry_id"],
            distance=int(entry["distance"]),
            use_history=True,
            root_sfen=root_sfen,
            prefix_moves=prefix,
            start_ply=ply,
            game_plies=int(game_plies),
            stm=entry.get("stm"),
        )

    def sample(self, frontier_d: int, rng: np.random.Generator, game_plies: int = 256) -> StartSpec:
        """Sample a source by weight, then sample d uniformly from [1, frontier_d],
        then sample an entry uniformly at that distance."""
        active = self.active_sources(frontier_d)
        if not active:
            return initial_start_spec(mode="backward")
        weights = np.array([w for _, w, _ in active], dtype=np.float64)
        weights /= weights.sum()
        s_idx = int(rng.choice(len(active), p=weights))
        src, _, ds = active[s_idx]
        d = int(ds[int(rng.integers(0, len(ds)))])
        pool = self.by_source[src][d]
        entry = pool[int(rng.integers(0, len(pool)))]
        return self.entry_to_spec(entry, game_plies=game_plies, mode="backward")

    def counts_by_source(self) -> Dict[str, int]:
        return {
            src: sum(len(lst) for lst in dmap.values())
            for src, dmap in sorted(self.by_source.items())
        }


class FrontierSchedule:
    """Frontier distance D schedule for backward starts.

    - fixed: D rises linearly from d0 to d_max over ramp_iters iterations.
    - adaptive: D grows by `factor` when the decisive rate of games started in
      the top quarter of [1, D] meets `threshold` over the last `window`
      iterations. D never shrinks.
    """

    def __init__(
        self,
        mode: str = "fixed",
        d0: int = 8,
        d_max: int = 256,
        ramp_iters: int = 50,
        adaptive_factor: float = 1.5,
        adaptive_threshold: float = 0.5,
        adaptive_window: int = 3,
        adaptive_min_games: int = 1,
    ):
        if mode not in ("fixed", "adaptive"):
            raise ValueError(f"schedule mode must be 'fixed' or 'adaptive', got {mode!r}")
        if d0 < 1 or d_max < d0:
            raise ValueError(f"require 1 <= d0 <= d_max, got d0={d0}, d_max={d_max}")
        if ramp_iters < 0:
            raise ValueError(f"ramp_iters must be >= 0, got {ramp_iters}")
        if adaptive_factor <= 1.0 or not math.isfinite(adaptive_factor):
            raise ValueError(f"adaptive_factor must be > 1, got {adaptive_factor}")
        if not (0.0 <= adaptive_threshold <= 1.0):
            raise ValueError(f"adaptive_threshold must be in [0, 1], got {adaptive_threshold}")
        if adaptive_window < 1 or adaptive_min_games < 1:
            raise ValueError("adaptive_window and adaptive_min_games must be >= 1")
        self.mode = mode
        self.d0 = int(d0)
        self.d_max = int(d_max)
        self.ramp_iters = int(ramp_iters)
        self.adaptive_factor = float(adaptive_factor)
        self.adaptive_threshold = float(adaptive_threshold)
        self.adaptive_window = int(adaptive_window)
        self.adaptive_min_games = int(adaptive_min_games)
        # Adaptive state
        self.current_d = int(d0)
        self.iters_since_growth = 0
        self.history: List[dict] = []

    def frontier(self, iteration: int) -> int:
        if self.mode == "fixed":
            if self.ramp_iters <= 0 or iteration >= self.ramp_iters:
                return self.d_max
            if iteration <= 0:
                return self.d0
            val = int(round(self.d0 + (self.d_max - self.d0) * (iteration / self.ramp_iters)))
            return max(self.d0, min(self.d_max, val))
        return self.current_d

    @staticmethod
    def top_quarter_min(d: int) -> int:
        return max(1, int(math.ceil(0.75 * d)))

    def observe_iteration(self, iteration: int, records: Sequence[dict]) -> Tuple[int, bool]:
        """Update schedule after iteration `iteration`. Returns (new_D, grew)."""
        if self.mode != "adaptive":
            return self.frontier(iteration + 1), False
        d = self.current_d
        lo = self.top_quarter_min(d)
        total = decisive = 0
        for rec in records:
            st = rec.get("start") or {}
            dist = st.get("distance")
            if dist is None:
                continue
            dist = int(dist)
            if lo <= dist <= d:
                total += 1
                if not B.is_record_truncated(rec) and rec.get("result") in (1, -1):
                    decisive += 1
        self.history.append({"iter": int(iteration), "d": d, "decisive": decisive, "total": total})
        self.iters_since_growth += 1
        grew = False
        if self.current_d < self.d_max and self.iters_since_growth >= self.adaptive_window:
            recent = self.history[-self.adaptive_window:]
            rec_dec = sum(x["decisive"] for x in recent)
            rec_tot = sum(x["total"] for x in recent)
            if rec_tot >= self.adaptive_min_games and (rec_dec / rec_tot) >= self.adaptive_threshold:
                new_d = min(self.d_max, max(self.current_d + 1, int(round(self.current_d * self.adaptive_factor))))
                if new_d > self.current_d:
                    self.current_d = new_d
                    self.iters_since_growth = 0
                    grew = True
        return self.current_d, grew

    def to_dict(self) -> dict:
        return {
            "mode": self.mode,
            "d0": self.d0,
            "d_max": self.d_max,
            "ramp_iters": self.ramp_iters,
            "adaptive_factor": self.adaptive_factor,
            "adaptive_threshold": self.adaptive_threshold,
            "adaptive_window": self.adaptive_window,
            "adaptive_min_games": self.adaptive_min_games,
            "current_d": self.current_d,
            "iters_since_growth": self.iters_since_growth,
            "history": self.history,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "FrontierSchedule":
        obj = cls(
            mode=data["mode"],
            d0=data["d0"],
            d_max=data["d_max"],
            ramp_iters=data["ramp_iters"],
            adaptive_factor=data.get("adaptive_factor", 1.5),
            adaptive_threshold=data.get("adaptive_threshold", 0.5),
            adaptive_window=data.get("adaptive_window", 3),
            adaptive_min_games=data.get("adaptive_min_games", 1),
        )
        obj.current_d = int(data.get("current_d", obj.d0))
        obj.iters_since_growth = int(data.get("iters_since_growth", 0))
        obj.history = list(data.get("history", []))
        return obj


class VisitedStateBuffer:
    """Go-Exploit-style per-run fixed-size circular buffer of nonterminal
    positions visited in that run's own self-play games, each stored with its
    full move history. Samples uniformly; falls back to initial position when
    empty."""

    def __init__(self, capacity: int = 20_000):
        if capacity <= 0:
            raise ValueError(f"visited buffer capacity must be positive, got {capacity}")
        self.capacity = int(capacity)
        self.slots: List[dict] = []
        self.cursor: int = 0
        self.total_added: int = 0
        # trace_id -> {"root_sfen": str, "moves": List[str], "refs": int}
        self.traces: Dict[str, dict] = {}
        self._next_trace_id: int = 0

    def __len__(self) -> int:
        return len(self.slots)

    @property
    def empty(self) -> bool:
        return len(self.slots) == 0

    def _add_slot(self, slot: dict) -> None:
        tid = slot["trace_id"]
        self.traces[tid]["refs"] += 1
        if len(self.slots) < self.capacity:
            self.slots.append(slot)
        else:
            idx = self.cursor % self.capacity
            old = self.slots[idx]
            old_tid = old["trace_id"]
            self.traces[old_tid]["refs"] -= 1
            if self.traces[old_tid]["refs"] <= 0:
                del self.traces[old_tid]
            self.slots[idx] = slot
            self.cursor = (self.cursor + 1) % self.capacity
        self.total_added += 1

    def add_game(self, rec: dict) -> int:
        """Harvest every nonterminal position visited during `rec` (ply >= 1,
        strictly before the game's final move completes). Returns positions added."""
        if B.is_record_corrupt_or_interrupted(rec):
            return 0
        moves = rec.get("moves") or []
        if not moves:
            return 0
        start_meta = rec.get("start") or {}
        prefix = list(start_meta.get("prefix_moves") or [])
        root_sfen = start_meta.get("root_sfen") or rec.get("initial") or INITIAL
        full_moves = prefix + list(moves)
        start_ply = int(rec.get("start_ply", len(prefix)))

        samples = rec.get("samples") or []
        stm_by_offset = {}
        for s in samples:
            if "ply" in s and "stm" in s:
                stm_by_offset[int(s["ply"]) - start_ply] = int(s["stm"])

        positions = []
        for offset in range(len(moves)):
            ply = len(prefix) + offset
            if ply < 1:
                continue  # initial startpos is covered by init_start_prob
            positions.append((ply, stm_by_offset.get(offset, ply % 2)))
        if not positions:
            return 0

        tid = f"t{self._next_trace_id}"
        self._next_trace_id += 1
        # Store only the moves needed up to the deepest harvested ply (never the last terminal move)
        max_ply = max(p for p, _ in positions)
        self.traces[tid] = {
            "root_sfen": root_sfen,
            "moves": full_moves[:max_ply],
            "refs": 0,
        }
        gid = rec.get("game_id") or tid
        for ply, stm in positions:
            self._add_slot({
                "entry_id": f"vis_{gid}_p{ply}",
                "trace_id": tid,
                "ply": ply,
                "stm": stm,
            })
        if self.traces.get(tid, {}).get("refs", 0) <= 0:
            self.traces.pop(tid, None)
        return len(positions)

    def sample(self, rng: np.random.Generator, game_plies: int = 256) -> StartSpec:
        """Sample uniformly from the circular buffer; return initial position if empty."""
        if not self.slots:
            return initial_start_spec(mode="visited")
        slot = self.slots[int(rng.integers(0, len(self.slots)))]
        tr = self.traces[slot["trace_id"]]
        ply = int(slot["ply"])
        return StartSpec(
            mode="visited",
            source="visited",
            entry_id=slot["entry_id"],
            distance=None,
            use_history=True,
            root_sfen=tr["root_sfen"],
            prefix_moves=list(tr["moves"][:ply]),
            start_ply=ply,
            game_plies=int(game_plies),
            stm=slot.get("stm"),
        )

    def save(self, path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps({
            "capacity": self.capacity,
            "cursor": self.cursor,
            "total_added": self.total_added,
            "next_trace_id": self._next_trace_id,
            "traces": self.traces,
            "slots": self.slots,
        }) + "\n")
        tmp.replace(p)

    @classmethod
    def load(cls, path, capacity: Optional[int] = None) -> "VisitedStateBuffer":
        p = Path(path)
        data = json.loads(p.read_text())
        cap = int(capacity) if capacity is not None else int(data["capacity"])
        buf = cls(capacity=cap)
        if cap == int(data["capacity"]):
            buf.cursor = int(data["cursor"])
            buf.total_added = int(data.get("total_added", len(data["slots"])))
            buf._next_trace_id = int(data.get("next_trace_id", len(data["traces"])))
            buf.traces = dict(data["traces"])
            buf.slots = list(data["slots"])
        else:
            # Re-ingest into new capacity if resized
            traces = data["traces"]
            for tid, tr in traces.items():
                buf.traces[tid] = {"root_sfen": tr["root_sfen"], "moves": tr["moves"], "refs": 0}
            buf._next_trace_id = int(data.get("next_trace_id", len(traces)))
            for slot in data["slots"]:
                buf._add_slot(slot)
            for tid in [k for k, v in buf.traces.items() if v["refs"] <= 0]:
                del buf.traces[tid]
        return buf
