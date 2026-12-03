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
                 fate_horizon=0, opponent=False, surprise=False):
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
        az/surprise.py; nan if missing)."""
        if max_positions <= 0:
            raise ValueError("max_positions must be positive")
        if not 0 < sample_fraction <= 1:
            raise ValueError("sample_fraction must be in (0, 1]")
        threshold = int(sample_fraction * 2**32)
        self.packed = []      # (M.PACKED_BYTES,) uint8
        self.progress = []    # float16
        self.pol_idx = []     # list of int32 arrays
        self.pol_p = []       # list of float32 arrays
        self.z = []           # float32
        self.rootq = []
        self.a0gb = []
        self.cap_t = []       # material score (stm view) of capped games, else nan
        self.wdl = []         # explicit [win, draw, loss] target (puzzle records), else nan
        self.mat_t = []       # short-horizon material target (stm view), else nan
        self.st_t = []        # short-term value targets (stm view, [-1, 1]), else nan
        nan_st = np.full(len(SHORT_TERM_HORIZONS), np.nan, dtype=np.float32)
        self.fate_occ = []    # packed (29,) uint8: occupied squares (canonical)
        self.fate_cap = []    # packed: of those, captured within fate_horizon plies
        self.opp = []         # opponent-reply policy index, -1 = none
        self.surprise = []    # KL(search policy || network prior), nan = unknown
        no_fate = np.zeros((M.BOARD + 7) // 8, dtype=np.uint8)
        armies = {}
        self.cap_score_max = cap_score_max
        files = []
        for d in games_dirs:
            files.extend(sorted(Path(d).rglob("game_*.json")))
        # Filenames contain process IDs, not chronological iteration numbers.
        # Read newest first and stop at the window rather than decoding the
        # entire history only to throw most of it away.
        files.sort(key=lambda p: (p.stat().st_mtime_ns, str(p)), reverse=True)
        for f in files:
            try:
                rec = json.loads(f.read_text())
            except (json.JSONDecodeError, OSError):
                continue  # a game being written right now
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
                st_rows = short_term_targets(rec["samples"], len(rec.get("moves", [])), z_sente)
            fate_rows = None
            if fate_horizon > 0 and rec["samples"] and "moves" in rec and "initial" in rec:
                fate_rows = piece_fate(rec["initial"], rec["moves"],
                                       [x["ply"] for x in rec["samples"]],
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
                if smp["ply"] < skip_plies:
                    continue
                if threshold < 2**32 and zlib.crc32(
                        f"{f.name}:{f.parent}:{smp['ply']}".encode()) >= threshold:
                    continue
                self.packed.append(
                    np.frombuffer(base64.b64decode(smp["planes"]),
                                  dtype=np.uint8).copy())
                self.progress.append(np.float16(smp["progress"]))
                idx = np.array([i for i, _ in smp["policy"]], dtype=np.int64)
                p = np.array([p for _, p in smp["policy"]],
                             dtype=np.float32)
                p = p / max(p.sum(), 1e-9)
                self.pol_idx.append(idx)
                self.pol_p.append(p)
                self.z.append(smp["z"])
                self.rootq.append(smp["rootq"])
                self.a0gb.append(smp["a0gb"])
                self.cap_t.append(t_sente if smp.get("stm", 0) == 0 else -t_sente)
                self.wdl.append(smp.get("wdl", [float("nan")] * 3))
                self.mat_t.append(
                    MT.change_target(balance, smp["ply"], smp.get("stm", 0), armies[init],
                                     material_horizon, material_scale)
                    if balance else float("nan"))
                self.st_t.append(st_rows[k] if st_rows is not None else nan_st)
                self.fate_occ.append(fate_rows[0][k] if fate_rows is not None else no_fate)
                self.fate_cap.append(fate_rows[1][k] if fate_rows is not None else no_fate)
                self.opp.append(opponent_reply(rec["moves"], smp["ply"], smp.get("stm", 0))
                                if opponent and "moves" in rec else -1)
                self.surprise.append(kl[k] if kl is not None else np.nan)
                if len(self.packed) >= max_positions:
                    break
            if len(self.packed) >= max_positions:
                break
        for lst in (self.packed, self.progress, self.pol_idx, self.pol_p,
                    self.z, self.rootq, self.a0gb, self.cap_t, self.wdl, self.mat_t,
                    self.st_t, self.fate_occ, self.fate_cap, self.opp, self.surprise):
            lst.reverse()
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
        Rows without the search target keep the z target."""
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
        else:  # blend
            v = (1.0 - lam) * z + lam * q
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
        return out

    def batch(self, idx):
        """-> packed planes, progress, sparse policy targets."""
        packed = np.stack([self.packed[i] for i in idx])
        prog = self.progress[idx].astype(np.float32)
        return packed, prog, ([self.pol_idx[i] for i in idx],
                              [self.pol_p[i] for i in idx])
