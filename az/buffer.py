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

import material as MT
import model as M

SHORT_TERM_HORIZONS = (16, 64, 256)   # plies; one per model.SHORT_TERM_HEADS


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
                 material_scale=MT.DEFAULT_CHANGE_SCALE, short_term=False):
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
        cap_score_max > 0, else a draw). Records without rootq get nan."""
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
                if len(self.packed) >= max_positions:
                    break
            if len(self.packed) >= max_positions:
                break
        for lst in (self.packed, self.progress, self.pol_idx, self.pol_p,
                    self.z, self.rootq, self.a0gb, self.cap_t, self.wdl, self.mat_t,
                    self.st_t):
            lst.reverse()
        self.progress = np.asarray(self.progress, dtype=np.float16)
        self.z = np.asarray(self.z, dtype=np.float32)
        self.rootq = np.asarray(self.rootq, dtype=np.float32)
        self.a0gb = np.asarray(self.a0gb, dtype=np.float32)
        self.cap_t = np.asarray(self.cap_t, dtype=np.float32)
        self.mat_t = np.asarray(self.mat_t, dtype=np.float32)
        self.wdl = np.asarray(self.wdl, dtype=np.float32).reshape(-1, 3)
        self.st_t = np.asarray(self.st_t, dtype=np.float32).reshape(-1, len(SHORT_TERM_HORIZONS))

    def __len__(self):
        return len(self.packed)

    def value_targets(self, mode, lam):
        """-> (N, 3) WDL-ish target distribution."""
        if self.cap_score_max > 0 and mode != "z":
            raise ValueError("material scoring of capped games needs --value-target z")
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
