"""Replay buffer for AZ self-play records.

Ported from ../chushogi (az/buffer.py, commit d578c81).

Reads game JSON records produced by daishogi-az selfplay and serves shuffled
training batches: bit-packed planes (+ progress), sparse visit-count policy
targets, and the three value targets (z / rootQ for soft-Z / A0GB leaf).

Value-target selection lives here: --value-target z|softz|a0gb|blend with
blend y = (1-lambda) * z + lambda * rootQ  (lc0's q-blend recommendation).
"""

import base64
import json
import zlib
from pathlib import Path

import numpy as np

import encode as E
import material as MT
import model as M

SHORT_TERM_HORIZONS = (16, 64, 256)   # plies; one per model.SHORT_TERM_HEADS
TRUNCATION_REASONS = frozenset({"plycap", "game_plies", "budget", "truncated"})
INTERRUPTED_REASONS = frozenset({"interrupted", "aborted", "error"})


def is_record_truncated(rec):
    """True if a self-play record ended by truncation (ply cap or per-game ply
    budget) rather than a rules outcome (royal capture, no moves, repetition,
    perpetual check)."""
    if "truncated" in rec:
        return bool(rec["truncated"])
    return rec.get("reason") in TRUNCATION_REASONS


def is_record_corrupt_or_interrupted(rec):
    """True for malformed, interrupted or aborted records that must be excluded."""
    if not isinstance(rec, dict):
        return True
    if not isinstance(rec.get("samples"), list):
        return True
    if rec.get("interrupted") or rec.get("reason") in INTERRUPTED_REASONS:
        return True
    if rec.get("reason") == "near_miss":
        return True
    return False


def _validate_wdl_rows(arr, name, ctx=""):
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3 or arr.shape[0] == 0:
        raise ValueError(f"{ctx}{name} must have shape (T, 3) with T > 0, got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{ctx}{name} contains non-finite values")
    if (arr < -1e-6).any():
        raise ValueError(f"{ctx}{name} contains negative probabilities")
    sums = arr.sum(axis=1)
    if (np.abs(sums - 1.0) > 1e-3).any():
        raise ValueError(f"{ctx}{name} rows must sum to 1 (got min={sums.min():.6f}, max={sums.max():.6f})")
    arr = np.clip(arr, 0.0, None)
    arr = arr / arr.sum(axis=1, keepdims=True)
    return arr


def lambda_targets(x, stm, last_wdl, lam=0.9):
    """Network source TD(lambda) targets for one game trajectory.

    x[t] is the raw pre-search WDL output [win, draw, loss] at s[t] from stm[t]'s
    perspective. last_wdl is the observed rules outcome from stm[-1]'s perspective,
    or None for a truncated game (bootstraps from x[-1], which should be masked
    in the value loss). Gamma = 1, intermediate rewards = 0, no horizon cutoff.
    """
    if not np.isfinite(lam) or not (0.0 <= lam <= 1.0):
        raise ValueError(f"lam must be finite and in [0, 1], got {lam!r}")
    x = _validate_wdl_rows(x, "x")
    stm = np.asarray(stm)
    T = len(stm)
    if stm.ndim != 1 or T == 0 or x.shape != (T, 3):
        raise ValueError(f"stm/x shape mismatch: stm {stm.shape}, x {x.shape}")
    if not np.isin(stm, (0, 1)).all():
        raise ValueError("stm values must be 0 (sente) or 1 (gote)")
    if last_wdl is not None:
        last_wdl = _validate_wdl_rows(np.asarray(last_wdl, dtype=np.float64).reshape(1, 3),
                                      "last_wdl")[0]
    y = np.empty_like(x)
    y[-1] = x[-1] if last_wdl is None else last_wdl   # None: truncated game
    for t in range(T - 2, -1, -1):
        future = (1.0 - lam) * x[t + 1] + lam * y[t + 1]
        # Swap win and loss when the player changes. Draw stays in the middle.
        y[t] = future[::-1] if stm[t] != stm[t + 1] else future
    return y


def search_targets(q, stm, last_wdl, lam=0.9):
    """Search source TD(lambda) targets for one game trajectory.

    q[t] is the root search value (rootq) at s[t] in [0, 1], stm[t]'s perspective.
    The position's own root value has weight (1 - lam), matching short_term_targets.
    """
    if not np.isfinite(lam) or not (0.0 <= lam <= 1.0):
        raise ValueError(f"lam must be finite and in [0, 1], got {lam!r}")
    q = np.asarray(q, dtype=np.float64)
    if q.ndim != 1 or len(q) == 0:
        raise ValueError(f"q must be 1D non-empty, got shape {q.shape}")
    if not np.isfinite(q).all():
        raise ValueError("q contains non-finite values")
    if (q < -1e-6).any() or (q > 1.0 + 1e-6).any():
        raise ValueError(f"q values must be in [0, 1], got [{q.min()}, {q.max()}]")
    q = np.clip(q, 0.0, 1.0)
    c = np.stack([q, np.zeros_like(q), 1.0 - q], axis=1)
    return (1.0 - lam) * c + lam * lambda_targets(c, stm, last_wdl, lam)


def td_lambda_targets(rec, lam=0.9, source="search", path=None):
    """Compute frozen TD(lambda) value targets and per-ply value-loss masks for
    one complete self-play game record BEFORE any ply skipping, subsampling,
    replay trimming, or shuffling.

    Returns (targets (T, 3) float32, mask (T,) float32).
    Raises ValueError with an actionable message on incomplete or misaligned data.
    """
    ctx = f"{path}: " if path else ""
    if not np.isfinite(lam) or not (0.0 <= lam <= 1.0):
        raise ValueError(f"{ctx}--td-lambda must be finite and in [0, 1], got {lam!r}")
    if source not in ("search", "network"):
        raise ValueError(f"{ctx}--td-source must be 'search' or 'network', got {source!r}")
    samples = rec.get("samples")
    if not isinstance(samples, list) or len(samples) == 0:
        raise ValueError(f"{ctx}missing or empty samples list for td-lambda")
    T = len(samples)
    plies = []
    stm = []
    for k, s in enumerate(samples):
        if "ply" not in s or "stm" not in s:
            raise ValueError(f"{ctx}sample {k} missing 'ply' or 'stm'")
        p = int(s["ply"])
        st = int(s["stm"])
        if st not in (0, 1):
            raise ValueError(f"{ctx}sample {k} has invalid stm {st!r}")
        plies.append(p)
        stm.append(st)
    if "moves" in rec:
        moves = rec["moves"]
        if len(samples) != len(moves):
            raise ValueError(
                f"{ctx}incomplete or misaligned game for td-lambda: {len(samples)} samples "
                f"for {len(moves)} moves (every ply needs a sample; use --full-prob 1.0)")
        start_ply = int(rec.get("start_ply", 0))
        expected = list(range(start_ply, start_ply + len(moves)))
        if plies != expected:
            raise ValueError(
                f"{ctx}misaligned sample plies for td-lambda: expected consecutive plies "
                f"{expected[0]}..{expected[-1]}, got {plies[:5]}..{plies[-5:]}")
    else:
        expected = list(range(plies[0], plies[0] + T))
        if plies != expected:
            raise ValueError(
                f"{ctx}non-consecutive sample plies for td-lambda: expected "
                f"{expected[0]}..{expected[-1]}")

    truncated = is_record_truncated(rec)
    if truncated:
        last_wdl = None
    else:
        if "outcome" in rec and rec["outcome"] is not None:
            outcome = rec["outcome"]
        elif "result" in rec:
            outcome = rec["result"]
        else:
            raise ValueError(f"{ctx}non-truncated game missing 'outcome'/'result'")
        if outcome not in (-1, 0, 1):
            raise ValueError(f"{ctx}invalid game outcome {outcome!r}")
        if outcome == 0:
            last_wdl = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        else:
            last_won = (stm[-1] == 0 and outcome == 1) or (stm[-1] == 1 and outcome == -1)
            last_wdl = np.array([1.0, 0.0, 0.0] if last_won else [0.0, 0.0, 1.0],
                                dtype=np.float64)

    mask = np.ones(T, dtype=np.float32)
    if source == "search":
        q = []
        for k, s in enumerate(samples):
            if "rootq" not in s:
                raise ValueError(f"{ctx}sample {k} (ply {plies[k]}) missing 'rootq'")
            q.append(s["rootq"])
        try:
            y = search_targets(q, stm, last_wdl, lam=lam)
        except ValueError as e:
            raise ValueError(f"{ctx}{e}") from e
    else:
        x = []
        for k, s in enumerate(samples):
            if "net_wdl" not in s:
                raise ValueError(
                    f"{ctx}sample {k} (ply {plies[k]}) missing 'net_wdl' (raw pre-search WDL "
                    f"required for --td-source network)")
            row = s["net_wdl"]
            if not isinstance(row, (list, tuple)) or len(row) != 3:
                raise ValueError(
                    f"{ctx}sample {k} (ply {plies[k]}) has invalid 'net_wdl': {row!r}")
            x.append(row)
        try:
            y = lambda_targets(x, stm, last_wdl, lam=lam)
        except ValueError as e:
            raise ValueError(f"{ctx}{e}") from e
        if truncated:
            mask[-1] = 0.0
    return y.astype(np.float32), mask


def piece_fate(initial_sfen, moves, sample_plies, sample_stms, horizon):
    """Our counterpart of KataGo's ownership targets: for each sample, which
    squares hold a piece and which of those pieces is captured within the
    next `horizon` plies. Replays square occupancy only (piece identities
    moving with the moves); captures happen on a move's last square and,
    for two-step (lion-power) moves, on the first step's square.

    -> (occupied, captured): bool arrays (len(sample_plies), 225) in each
    sample's canonical frame (flipped for Gote to move, as the planes)."""
    pos = E.Position(initial_sfen)
    occ = np.full(M.BOARD, -1, dtype=np.int64)
    ids = [s for s, pc in enumerate(pos.board) if pc]
    occ[ids] = np.arange(len(ids))
    capture_ply = np.full(len(ids), np.iinfo(np.int64).max // 2, dtype=np.int64)
    want = {p: i for i, p in enumerate(sample_plies)}
    snaps = [None] * len(sample_plies)
    for q, m in enumerate(moves + [None]):
        if q in want:
            snaps[want[q]] = occ.copy()
        if m is None or q >= max(sample_plies, default=-1) + horizon:
            break
        squares, _ = E.split_squares(m)
        frm, to = squares[0], squares[-1]
        mover = occ[frm]
        if mover < 0:
            raise ValueError(f"ply {q}: no piece on the from-square of {m}")
        if len(squares) == 3 and occ[squares[1]] >= 0 and squares[1] != frm:
            capture_ply[occ[squares[1]]] = q          # first step captures
            occ[squares[1]] = -1
        if to != frm:
            occ[frm] = -1
            if occ[to] >= 0:
                capture_ply[occ[to]] = q
            occ[to] = mover
    occupied = np.zeros((len(sample_plies), M.BOARD), dtype=bool)
    captured = np.zeros_like(occupied)
    for i, (p, stm) in enumerate(zip(sample_plies, sample_stms)):
        o = snaps[i]
        if o is None:
            continue
        has = o >= 0
        cap = np.zeros(M.BOARD, dtype=bool)
        cap[has] = capture_ply[o[has]] - p < horizon
        if stm == 1:       # canonical frame: the 180-degree flip
            has, cap = has[::-1], cap[::-1]
        occupied[i], captured[i] = has, cap
    return occupied, captured


def opponent_reply(moves, ply, stm):
    """Policy index (in the sample's canonical frame) of the opponent's reply
    to the move played at `ply`, or -1 at the game's end."""
    if ply + 1 >= len(moves):
        return -1
    m = moves[ply + 1]
    return E.move_to_index(E.flip_usi_move(m) if stm == 1 else m)


def short_term_targets(samples, length, final_sente, horizons=SHORT_TERM_HORIZONS):
    """KataGo's short-term value targets for one game: per sample, the
    search's root value (rootq) averaged over the following plies with
    exponential weights of mean horizon H, (1 - l) * sum_t l^(t - ply) v(t),
    l = 1 - 1/H. Root values are only known at the recorded (full-search)
    plies, so each one stands for the plies up to the next; the weight
    beyond the game's end goes to the final result.

    samples: the record's samples (ply ascending); length: the game's plies;
    final_sente: sente's final score in [0, 1].
    -> (len(samples), len(horizons)) float32 targets in [-1, 1], the side
    to move's view (2 * score - 1)."""
    n = len(samples)
    out = np.zeros((n, len(horizons)), dtype=np.float32)
    if n == 0:
        return out
    ply = np.array([s["ply"] for s in samples], dtype=np.float64)
    stm = np.array([s.get("stm", 0) for s in samples])
    q = np.array([s["rootq"] for s in samples], dtype=np.float64)
    v = np.where(stm == 0, q, 1.0 - q)                  # sente's view
    nxt = np.append(ply[1:], max(float(length), ply[-1]))
    for h, H in enumerate(horizons):
        lam = 1.0 - 1.0 / H
        t = final_sente
        for i in range(n - 1, -1, -1):
            keep = lam ** (nxt[i] - ply[i])
            t = (1.0 - keep) * v[i] + keep * t
            out[i, h] = t if stm[i] == 0 else 1.0 - t
    return 2.0 * out - 1.0


class Buffer:
    def __init__(self, games_dirs, max_positions=1_000_000, skip_plies=4,
                 sample_fraction=1.0, cap_score_max=0.0,
                 cap_score_scale=MT.DEFAULT_SCALE, material_horizon=0,
                 material_scale=MT.DEFAULT_CHANGE_SCALE, short_term=False,
                 fate_horizon=0, opponent=False, surprise=False,
                 td_lambda=None, td_source="search"):
        """sample_fraction < 1 keeps that share of each game's positions,
        chosen by a hash of (file, ply) so the choice is stable across
        reloads. A game's ~1,000 positions share one result; training on all
        of them lets the value head memorize games (see az/README.md).

        cap_score_max > 0 scores games that hit the ply cap by material
        (az/material.py): their z target becomes a partial win for the side
        ahead, at most cap_score_max. Records without a final position
        (written before it was recorded) stay draws.

        material_horizon > 0 gives each position a short-horizon material
        target (material.change_target, for the auxiliary material head):
        the material change over the next material_horizon plies. Records
        without a "material" list (older ones, puzzles) get nan.

        short_term gives each position the short-term value targets
        (short_term_targets; capped games end at their material score when
        cap_score_max > 0, else a draw). Records without rootq get nan.

        fate_horizon > 0 gives each position the piece-fate targets
        (piece_fate; packed bits in fate_occ / fate_cap). opponent gives the
        opponent-reply targets (opponent_reply; -1 = none). surprise reads
        each game's "<name>.surprise.npy" sidecar (one KL per sample, from
        az/surprise.py; nan if missing).

        td_lambda in [0, 1] computes frozen TD(lambda) targets per game BEFORE
        skipping opening plies, filtering samples, trimming replay, or shuffling
        (td_source = "search" or "network"). Rows with explicit "wdl" labels
        (puzzles) keep those labels and never receive TD targets."""
        if max_positions <= 0:
            raise ValueError("max_positions must be positive")
        if skip_plies < 0:
            raise ValueError("skip_plies must be nonnegative")
        if not 0 < sample_fraction <= 1:
            raise ValueError("sample_fraction must be in (0, 1]")
        if td_lambda is not None:
            if not np.isfinite(td_lambda) or not (0.0 <= td_lambda <= 1.0):
                raise ValueError(f"td_lambda must be finite and in [0, 1], got {td_lambda!r}")
            if td_source not in ("search", "network"):
                raise ValueError(f"td_source must be 'search' or 'network', got {td_source!r}")
        threshold = int(sample_fraction * 2**32)
        self.packed = []      # (M.PACKED_BYTES,) uint8
        self.progress = []    # float16
        self.pol_idx = []     # list of int32 arrays
        self.pol_p = []       # list of float32 arrays
        self.pol_mask = []    # float32: 1.0 = train policy, 0.0 = masked (e.g. losing / incomplete puzzle)
        self.z = []           # float32
        self.rootq = []
        self.a0gb = []
        self.cap_t = []       # material score (stm view) of capped games, else nan
        self.wdl = []         # explicit [win, draw, loss] target (puzzle records), else nan
        self.mat_t = []       # short-horizon material target (stm view), else nan
        self.st_t = []        # short-term value targets (stm view, [-1, 1]), else nan
        nan_st = np.full(len(SHORT_TERM_HORIZONS), np.nan, dtype=np.float32)
        nan_td = np.full(3, np.nan, dtype=np.float32)
        self.fate_occ = []    # packed (29,) uint8: occupied squares (canonical)
        self.fate_cap = []    # packed: of those, captured within fate_horizon plies
        self.opp = []         # opponent-reply policy index, -1 = none
        self.surprise = []    # KL(search policy || network prior), nan = unknown
        self.truncated = []   # bool: True for non-puzzle rows from truncated games
        self.td_wdl = []      # (3,) float32 frozen TD(lambda) target when td_lambda is set
        self.td_mask = []     # float32 value-loss mask for td-lambda (0 at T-1 of truncated net)
        self.game_idx = []    # int64 per-row source file index (for per-game value capping)
        no_fate = np.zeros((M.BOARD + 7) // 8, dtype=np.uint8)
        armies = {}
        self.cap_score_max = cap_score_max
        self._td_lambda = td_lambda
        self._td_source = td_source
        files = []
        for d in games_dirs:
            files.extend(sorted(Path(d).rglob("game_*.json")))
        # Filenames contain process IDs, not chronological iteration numbers.
        # Read newest first and stop at the window rather than decoding the
        # entire history only to throw most of it away.
        files.sort(key=lambda p: (p.stat().st_mtime_ns, str(p)), reverse=True)
        for file_gid, f in enumerate(files):
            try:
                rec = json.loads(f.read_text())
            except (json.JSONDecodeError, OSError):
                continue  # a game being written right now
            if is_record_corrupt_or_interrupted(rec):
                continue
            rec_truncated = is_record_truncated(rec)
            start_ply = int(rec.get("start_ply", 0))
            t_sente = float("nan")
            if cap_score_max > 0 and rec.get("reason") == "plycap" and rec.get("final"):
                t_sente = MT.cap_score(rec["initial"], rec["final"],
                                       cap_score_max, cap_score_scale)
            balance = rec.get("material") if material_horizon > 0 else None
            if balance:
                init = rec["initial"]
                if init not in armies:
                    armies[init] = MT.material(init)[0]
            st_rows = None
            if short_term and rec["samples"] and all("rootq" in x for x in rec["samples"]):
                first = rec["samples"][0]
                z_sente = first["z"] if first.get("stm", 0) == 0 else 1.0 - first["z"]
                if not np.isnan(t_sente):
                    z_sente = 0.5 + 0.5 * t_sente
                st_rows = short_term_targets(
                    rec["samples"], start_ply + len(rec.get("moves", [])), z_sente)
            td_rows = td_mask_rows = None
            if td_lambda is not None:
                samples = rec["samples"]
                all_explicit = bool(samples) and all("wdl" in x for x in samples)
                if not all_explicit:
                    if samples or len(rec.get("moves", [])) > 0:
                        td_rows, td_mask_rows = td_lambda_targets(
                            rec, lam=td_lambda, source=td_source, path=f)
            fate_rows = None
            if fate_horizon > 0 and rec["samples"] and "moves" in rec and "initial" in rec:
                fate_rows = piece_fate(rec["initial"], rec["moves"],
                                       [x["ply"] - start_ply for x in rec["samples"]],
                                       [x.get("stm", 0) for x in rec["samples"]], fate_horizon)
                fate_rows = (np.packbits(fate_rows[0], axis=1), np.packbits(fate_rows[1], axis=1))
            kl = None
            if surprise:
                side = f.with_name(f.stem + ".surprise.npy")
                if side.exists():
                    kl = np.load(side)
                    if len(kl) != len(rec["samples"]):
                        kl = None
            for k in range(len(rec["samples"]) - 1, -1, -1):
                smp = rec["samples"][k]
                if smp.get("near_miss"):
                    continue
                has_explicit = "wdl" in smp
                is_puzzle_row = has_explicit or rec.get("reason") in ("puzzle", "tsume")
                if not is_puzzle_row and smp["ply"] < skip_plies:
                    continue
                if threshold < 2**32 and zlib.crc32(
                        f"{f.name}:{f.parent}:{smp['ply']}".encode()) >= threshold:
                    continue
                self.packed.append(
                    np.frombuffer(base64.b64decode(smp["planes"]),
                                  dtype=np.uint8).copy())
                self.progress.append(np.float16(smp["progress"]))
                raw_pol = smp.get("policy") or []
                idx = np.array([i for i, _ in raw_pol], dtype=np.int64)
                p = np.array([p for _, p in raw_pol],
                             dtype=np.float32)
                if len(p) > 0:
                    p = p / max(float(p.sum()), 1e-9)
                pmask = float(smp.get("policy_mask", 1.0)) if len(idx) > 0 else 0.0
                self.pol_idx.append(idx)
                self.pol_p.append(p)
                self.pol_mask.append(1.0 if pmask > 0.0 else 0.0)
                self.z.append(smp["z"])
                self.rootq.append(smp["rootq"])
                self.a0gb.append(smp["a0gb"])
                self.cap_t.append(t_sente if smp.get("stm", 0) == 0 else -t_sente)
                self.wdl.append(smp["wdl"] if has_explicit else [float("nan")] * 3)
                self.truncated.append(False if has_explicit else rec_truncated)
                if has_explicit:
                    self.td_wdl.append(np.asarray(smp["wdl"], dtype=np.float32))
                    self.td_mask.append(1.0)
                elif td_rows is not None:
                    self.td_wdl.append(td_rows[k])
                    self.td_mask.append(float(td_mask_rows[k]))
                else:
                    self.td_wdl.append(nan_td)
                    self.td_mask.append(1.0)
                self.mat_t.append(
                    MT.change_target(balance, smp["ply"] - start_ply, smp.get("stm", 0), armies[init],
                                     material_horizon, material_scale)
                    if balance else float("nan"))
                self.st_t.append(st_rows[k] if st_rows is not None else nan_st)
                self.fate_occ.append(fate_rows[0][k] if fate_rows is not None else no_fate)
                self.fate_cap.append(fate_rows[1][k] if fate_rows is not None else no_fate)
                self.opp.append(opponent_reply(rec["moves"], smp["ply"] - start_ply, smp.get("stm", 0))
                                if opponent and "moves" in rec else -1)
                self.surprise.append(kl[k] if kl is not None else np.nan)
                self.game_idx.append(file_gid)
                if len(self.packed) >= max_positions:
                    break
            if len(self.packed) >= max_positions:
                break
        for lst in (self.packed, self.progress, self.pol_idx, self.pol_p, self.pol_mask,
                    self.z, self.rootq, self.a0gb, self.cap_t, self.wdl, self.mat_t,
                    self.st_t, self.fate_occ, self.fate_cap, self.opp, self.surprise,
                    self.truncated, self.td_wdl, self.td_mask, self.game_idx):
            lst.reverse()
        self.pol_mask = np.asarray(self.pol_mask, dtype=np.float32)
        self.game_idx = np.asarray(self.game_idx, dtype=np.int64)
        self.progress = np.asarray(self.progress, dtype=np.float16)
        self.z = np.asarray(self.z, dtype=np.float32)
        self.rootq = np.asarray(self.rootq, dtype=np.float32)
        self.a0gb = np.asarray(self.a0gb, dtype=np.float32)
        self.cap_t = np.asarray(self.cap_t, dtype=np.float32)
        self.mat_t = np.asarray(self.mat_t, dtype=np.float32)
        self.wdl = np.asarray(self.wdl, dtype=np.float32).reshape(-1, 3)
        self.st_t = np.asarray(self.st_t, dtype=np.float32).reshape(-1, len(SHORT_TERM_HORIZONS))
        nb = (M.BOARD + 7) // 8
        self.fate_occ = np.asarray(self.fate_occ, dtype=np.uint8).reshape(-1, nb)
        self.fate_cap = np.asarray(self.fate_cap, dtype=np.uint8).reshape(-1, nb)
        self.opp = np.asarray(self.opp, dtype=np.int64)
        self.surprise = np.asarray(self.surprise, dtype=np.float32)
        self.truncated = np.asarray(self.truncated, dtype=bool)
        self.td_wdl = np.asarray(self.td_wdl, dtype=np.float32).reshape(-1, 3)
        self.td_mask = np.asarray(self.td_mask, dtype=np.float32)

    def fate(self, idx):
        """-> (occupied, captured) bool arrays (len(idx), 225)."""
        occ = np.unpackbits(self.fate_occ[idx], axis=1)[:, :M.BOARD].astype(bool)
        cap = np.unpackbits(self.fate_cap[idx], axis=1)[:, :M.BOARD].astype(bool)
        return occ, cap

    def __len__(self):
        return len(self.packed)

    def value_targets(self, mode, lam, td_horizon=SHORT_TERM_HORIZONS[-1]):
        """-> (N, 3) WDL-ish target distribution.

        With material scoring of capped games (cap_score_max > 0), "blend"
        and "td" mix the "z" targets (final results, capped games scored by
        material) with a search-based target, (1 - lam) * z + lam * search:
          blend  the position's own root value rootQ, as [q, 0, 1 - q]
          td     its short-term value target over td_horizon plies (the root
                 values averaged ahead, the final result beyond the game's
                 end; needs short_term=True), as [(1 + t) / 2, 0, (1 - t) / 2].
        Rows without the search target keep the z target.

        "td-lambda" returns the frozen per-game TD(lambda) targets computed
        when loading the buffer (requires td_lambda=... on Buffer). Rows with
        explicit "wdl" labels (puzzles) keep those labels.
        "outcome" uses exact rules outcomes like "z"; use value_mask("outcome")
        to mask truncated games from the value loss."""
        if mode == "td-lambda":
            if self.cap_score_max > 0:
                raise ValueError("--value-target td-lambda cannot be combined with --cap-score-max > 0")
            if self._td_lambda is None:
                raise ValueError("--value-target td-lambda requires Buffer(..., td_lambda=...)")
            out = self.td_wdl.copy()
            explicit = ~np.isnan(self.wdl[:, 0])
            out[explicit] = self.wdl[explicit]
            return out.astype(np.float32)
        if mode == "outcome":
            if self.cap_score_max > 0:
                raise ValueError("--value-target outcome cannot be combined with --cap-score-max > 0")
            mode = "z"
        if self.cap_score_max > 0 and mode in ("blend", "td"):
            base = self.value_targets("z", lam)
            if mode == "blend":
                q = self.rootq
                search = np.stack([q, np.zeros_like(q), 1.0 - q], axis=1)
                ok = np.isfinite(q)
            else:
                t = self.st_t[:, SHORT_TERM_HORIZONS.index(td_horizon)]
                search = np.stack([(1.0 + t) / 2, np.zeros_like(t), (1.0 - t) / 2], axis=1)
                ok = np.isfinite(t)
            out = base.copy()
            out[ok] = (1.0 - lam) * base[ok] + lam * search[ok]
            explicit = ~np.isnan(self.wdl[:, 0])
            out[explicit] = self.wdl[explicit]
            return out.astype(np.float32)
        if mode == "td":
            raise ValueError("--value-target td needs material scoring of capped games")
        if self.cap_score_max > 0 and mode != "z":
            raise ValueError("material scoring of capped games needs --value-target z, blend or td")
        z, q, a = self.z, self.rootq, self.a0gb
        if mode == "z":
            v = z
        elif mode == "softz":
            v = q
        elif mode == "a0gb":
            v = a
        elif mode == "blend":
            v = (1.0 - lam) * z + lam * q
        else:
            raise ValueError(f"unknown value target mode: {mode!r}")
        # scalar v (win prob, stm view) -> [win, draw, loss] target
        out = np.zeros((len(v), 3), dtype=np.float32)
        out[:, 0] = v
        out[:, 2] = 1.0 - v
        if mode == "z":
            out[z == 0.5] = [0.0, 1.0, 0.0]  # exact draw label
            capped = ~np.isnan(self.cap_t)
            if capped.any():
                t = self.cap_t[capped]
                out[capped] = np.stack([np.maximum(t, 0), 1.0 - np.abs(t),
                                        np.maximum(-t, 0)], axis=1)
            explicit = ~np.isnan(self.wdl[:, 0])
            out[explicit] = self.wdl[explicit]
        elif mode == "blend":  # draws keep their draw mass, scaled by 1-lam
            d = z == 0.5
            out[d] = np.stack([(1.0 - lam) * 0.0 + lam * q[d],
                               np.full(d.sum(), 1.0 - lam),
                               (1.0 - lam) * 0.0 + lam * (1.0 - q[d])],
                              axis=1).astype(np.float32)
        explicit = ~np.isnan(self.wdl[:, 0])
        out[explicit] = self.wdl[explicit]
        return out

    def value_mask(self, mode, mask_truncated=False):
        """-> (N,) float32 per-row value-loss mask (1.0 = train value, 0.0 = mask).

        - td-lambda: 1.0 everywhere except t = T-1 of truncated games under
          td_source == "network".
        - outcome (or z/other with mask_truncated=True): 0.0 on all rows of
          truncated games; 1.0 on rules outcomes (wins, losses, rules draws).
        - Explicit WDL rows (puzzles) are always unmasked (1.0)."""
        n = len(self)
        if n == 0:
            return np.zeros(0, dtype=np.float32)
        explicit = ~np.isnan(self.wdl[:, 0])
        if mode == "td-lambda":
            mask = self.td_mask.copy()
            mask[explicit] = 1.0
            return mask
        if mode == "outcome" or mask_truncated:
            mask = (~self.truncated).astype(np.float32)
            mask[explicit] = 1.0
            return mask
        return np.ones(n, dtype=np.float32)

    def value_game_weights(self, wdl_mask, cap=0):
        """Apply per-game value-loss cap `cap` (0 = off) to `wdl_mask`.

        For each self-play game in the buffer, let `n` be the number of its
        non-puzzle rows with `wdl_mask > 0`. Each of those rows gets its
        value-loss weight multiplied by `min(1, cap / n)`. Puzzle rows
        (explicit WDL) keep weight 1.0; masked rows (`wdl_mask == 0`) stay 0.

        Returns `(weights (N,) float32, stats dict)`.
        """
        if cap < 0:
            raise ValueError(f"value_game_cap must be >= 0, got {cap!r}")
        mask = np.asarray(wdl_mask, dtype=np.float32)
        n_rows = len(mask)
        if n_rows == 0:
            return mask.copy(), {
                "cap": int(cap), "total_games": 0, "capped_games": 0,
                "raw_weight_sum": 0.0, "kept_weight_sum": 0.0, "kept_share": 1.0,
            }
        explicit = ~np.isnan(self.wdl[:, 0])
        sp_active = (~explicit) & (mask > 0.0)
        gids = self.game_idx
        active_gids = gids[sp_active]
        raw_sum = float(mask.astype(np.float64).sum())
        if len(active_gids) == 0:
            return mask.copy(), {
                "cap": int(cap), "total_games": 0, "capped_games": 0,
                "raw_weight_sum": raw_sum, "kept_weight_sum": raw_sum,
                "kept_share": 1.0,
            }
        uniq_g, inv, counts = np.unique(active_gids, return_inverse=True, return_counts=True)
        total_games = int(len(uniq_g))
        if cap == 0:
            return mask.copy(), {
                "cap": 0, "total_games": total_games, "capped_games": 0,
                "raw_weight_sum": raw_sum, "kept_weight_sum": raw_sum,
                "kept_share": 1.0,
            }
        scale_per_game = np.minimum(1.0, float(cap) / counts.astype(np.float64))
        capped_games = int(np.sum(counts > cap))
        out = mask.astype(np.float64, copy=True)
        out[sp_active] *= scale_per_game[inv]
        # Explicit WDL (puzzle) rows unconditionally keep their weight (1.0)
        out[explicit] = mask[explicit].astype(np.float64)
        kept_sum = float(out.sum())
        kept_share = (kept_sum / raw_sum) if raw_sum > 0.0 else 1.0
        return out.astype(np.float32), {
            "cap": int(cap),
            "total_games": total_games,
            "capped_games": int(capped_games),
            "raw_weight_sum": raw_sum,
            "kept_weight_sum": kept_sum,
            "kept_share": kept_share,
        }

    def batch(self, idx):
        """-> packed planes, progress, sparse policy targets."""
        packed = np.stack([self.packed[i] for i in idx])
        prog = self.progress[idx].astype(np.float32)
        return packed, prog, ([self.pol_idx[i] for i in idx],
                              [self.pol_p[i] for i in idx])
