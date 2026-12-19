"""AlphaZero network for dai shogi (PyTorch).

Ported from ../chushogi (az/model.py, commit d578c81), resized for the
15x15 board. JHBR3-BT4-style transformer over the 225 board squares:
  - per-square input embedding from the 114 input planes
  - pre-norm transformer trunk
  - policy head: Q@K^T per-square pair projections -> the 225x225 from-to
    matrix (x2: normal + promotion), plus a per-square MLP producing the
    64 double-move (two-step lion-power) logits per from-square
  - value head: pooled -> 3-way WDL
  - material head (training only): pooled -> tanh scalar, the short-horizon
    material change (az/material.py change_target). An auxiliary target in
    the KataGo sense: it shapes the trunk; the search never reads it.
  - short-term value head (training only): pooled -> tanh x 3, the search's
    root value averaged over the next ~16 / 64 / 256 plies (KataGo's
    short-term value targets; az/buffer.py short_term_targets).
  - soft policy head (training only): a second from-to / double-move policy
    trained on the visit distribution raised to 1/T, T = 4 (KataGo's
    auxiliary soft policy target).
  - piece-fate head (training only): per square, a logit for "the piece on
    this square is captured within the next H plies" (our counterpart of
    KataGo's ownership map; az/buffer.py piece_fate).
  - opponent-reply head (training only): a third policy predicting the
    opponent's next move (KataGo's auxiliary opponent policy target).

Policy layout (115,650): [from-to 50,625 | from-to-promote 50,625 |
double-move 14,400], matching src/az/encode.cpp.
"""

import torch
import torch.nn as nn

FILES = RANKS = 15
BOARD = FILES * RANKS                       # 225
NUM_PLANES = 114
BINARY_PLANES = NUM_PLANES - 1              # the progress plane is sent separately
PACKED_BYTES = (BINARY_PLANES * BOARD + 7) // 8   # 3,179
POLICY_MOVE = BOARD * BOARD
POLICY_DOUBLE = BOARD * 64
POLICY_SIZE = 2 * POLICY_MOVE + POLICY_DOUBLE     # 115,650
SHORT_TERM_HEADS = 3                              # horizons, az/buffer.py


class Block(nn.Module):
    def __init__(self, d, heads, ffn_mult=4):
        super().__init__()
        self.n1 = nn.RMSNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.n2 = nn.RMSNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, ffn_mult * d), nn.GELU(),
                                 nn.Linear(ffn_mult * d, d))

    def forward(self, x):
        h = self.n1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        x = x + self.ffn(self.n2(x))
        return x


class DaiNet(nn.Module):
    def __init__(self, d_model=256, blocks=6, heads=8):
        super().__init__()
        self.embed = nn.Linear(NUM_PLANES, d_model)
        self.pos = nn.Parameter(torch.randn(1, BOARD, d_model) * 0.02)
        self.trunk = nn.ModuleList(Block(d_model, heads)
                                   for _ in range(blocks))
        self.norm = nn.RMSNorm(d_model)
        self.q1 = nn.Linear(d_model, 64)
        self.k1 = nn.Linear(d_model, 64)
        self.q2 = nn.Linear(d_model, 64)
        self.k2 = nn.Linear(d_model, 64)
        self.dbl = nn.Sequential(nn.Linear(d_model, 128), nn.GELU(),
                                 nn.Linear(128, 64))
        self.vpool = nn.Linear(d_model, 8)
        self.vfc = nn.Sequential(nn.Linear(8 * BOARD, 256), nn.GELU(),
                                 nn.Linear(256, 3))
        self.mpool = nn.Linear(d_model, 4)
        self.mfc = nn.Sequential(nn.Linear(4 * BOARD, 128), nn.GELU(),
                                 nn.Linear(128, 1))
        self.tpool = nn.Linear(d_model, 4)
        self.tfc = nn.Sequential(nn.Linear(4 * BOARD, 128), nn.GELU(),
                                 nn.Linear(128, SHORT_TERM_HEADS))
        self.sq1 = nn.Linear(d_model, 64)
        self.sk1 = nn.Linear(d_model, 64)
        self.sq2 = nn.Linear(d_model, 64)
        self.sk2 = nn.Linear(d_model, 64)
        self.sdbl = nn.Sequential(nn.Linear(d_model, 128), nn.GELU(),
                                  nn.Linear(128, 64))
        self.fate = nn.Sequential(nn.Linear(d_model, 64), nn.GELU(), nn.Linear(64, 1))
        self.oq1 = nn.Linear(d_model, 64)
        self.ok1 = nn.Linear(d_model, 64)
        self.oq2 = nn.Linear(d_model, 64)
        self.ok2 = nn.Linear(d_model, 64)
        self.odbl = nn.Sequential(nn.Linear(d_model, 128), nn.GELU(),
                                  nn.Linear(128, 64))

    def _trunk(self, planes):
        b = planes.shape[0]
        x = planes.reshape(b, NUM_PLANES, BOARD).permute(0, 2, 1)  # B,225,114
        x = self.embed(x) + self.pos
        for blk in self.trunk:
            x = blk(x)
        return self.norm(x)

    @staticmethod
    def _policy(x, q1, k1, q2, k2, dbl):
        b = x.shape[0]
        m1 = torch.matmul(q1(x), k1(x).transpose(1, 2))            # B,225,225
        m2 = torch.matmul(q2(x), k2(x).transpose(1, 2))
        return torch.cat([m1.reshape(b, -1), m2.reshape(b, -1),
                          dbl(x).reshape(b, -1)], dim=1)

    def _material(self, x):
        b = x.shape[0]
        return torch.tanh(self.mfc(self.mpool(x).reshape(b, 4 * BOARD))).squeeze(1)

    def forward(self, planes, material=False):
        """planes: (B, 114, 15, 15) -> (policy logits (B, 115650), wdl (B, 3)),
        plus the material head's (B,) prediction in (-1, 1) if `material`."""
        b = planes.shape[0]
        x = self._trunk(planes)
        policy = self._policy(x, self.q1, self.k1, self.q2, self.k2, self.dbl)
        wdl = self.vfc(self.vpool(x).reshape(b, 8 * BOARD))
        if material:
            return policy, wdl, self._material(x)
        return policy, wdl

    def forward_aux(self, planes, soft_policy=True, opponent_policy=False):
        """Training: a dict with "policy", "wdl", "material" (B,),
        "short_term" (B, 3) in (-1, 1), "fate" (B, 225) logits, and the
        policy logits "soft" / "opponent" (B, 115650) when asked for."""
        b = planes.shape[0]
        x = self._trunk(planes)
        out = dict(
            policy=self._policy(x, self.q1, self.k1, self.q2, self.k2, self.dbl),
            wdl=self.vfc(self.vpool(x).reshape(b, 8 * BOARD)),
            material=self._material(x),
            short_term=torch.tanh(self.tfc(self.tpool(x).reshape(b, 4 * BOARD))),
            fate=self.fate(x).squeeze(-1))
        if soft_policy:
            out["soft"] = self._policy(x, self.sq1, self.sk1, self.sq2, self.sk2, self.sdbl)
        if opponent_policy:
            out["opponent"] = self._policy(x, self.oq1, self.ok1, self.oq2, self.ok2, self.odbl)
        return out


MATERIAL_PREFIXES = ("mpool.", "mfc.")
SHORT_TERM_PREFIXES = ("tpool.", "tfc.")
SOFT_POLICY_PREFIXES = ("sq1.", "sk1.", "sq2.", "sk2.", "sdbl.")
FATE_PREFIXES = ("fate.",)
OPPONENT_PREFIXES = ("oq1.", "ok1.", "oq2.", "ok2.", "odbl.")
AUX_PREFIXES = (MATERIAL_PREFIXES + SHORT_TERM_PREFIXES + SOFT_POLICY_PREFIXES
                + FATE_PREFIXES + OPPONENT_PREFIXES)


def load_weights(net, state_dict):
    """Load a checkpoint's weights. Checkpoints from before an auxiliary
    (training-only) head lack its weights; those keep their fresh
    initialization.
    -> True if the material head was in the checkpoint (i.e. trained)."""
    missing, unexpected = net.load_state_dict(state_dict, strict=False)
    bad = [k for k in missing if not k.startswith(AUX_PREFIXES)]
    if bad or unexpected:
        raise RuntimeError(f"checkpoint mismatch: missing {bad}, unexpected {unexpected}")
    return not any(k.startswith(MATERIAL_PREFIXES) for k in missing)


def net_config(state):
    """Network size saved by train.py in a checkpoint (defaults otherwise)."""
    cfg = state.get("config", {}) if isinstance(state, dict) else {}
    return dict(d_model=cfg.get("d_model", 256), blocks=cfg.get("blocks", 6),
                heads=cfg.get("heads", 8))


def weights_hash(src):
    """Deterministic SHA-256 hex digest of model weights only (independent of
    optimizer state, step counter, config metadata or pickle framing).
    `src` may be a path (str/Path), a DaiNet, a checkpoint dict, or a state_dict."""
    import hashlib
    from pathlib import Path
    if isinstance(src, (str, Path)):
        state = torch.load(src, map_location="cpu", weights_only=True)
        sd = state["model"] if isinstance(state, dict) and "model" in state else state
    elif isinstance(src, nn.Module):
        sd = src.state_dict()
    elif isinstance(src, dict) and "model" in src:
        sd = src["model"]
    else:
        sd = src
    h = hashlib.sha256()
    for k in sorted(sd.keys()):
        t = sd[k].detach().cpu().contiguous()
        h.update(k.encode("utf-8"))
        h.update(b"\0")
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        # Convert bf16/fp16/fp32 tensors via uint8 byte view without numpy bf16 issues.
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def unpack_batch(raw, progress):
    """Bit-packed planes -> torch tensor (B, 114, 15, 15).

    raw: bytes, B * PACKED_BYTES; progress: float array of B (ply / cap).
    """
    import numpy as np
    rows = np.frombuffer(raw, dtype=np.uint8).reshape(-1, PACKED_BYTES)
    b = rows.shape[0]
    bits = np.unpackbits(rows, axis=1)[:, :BINARY_PLANES * BOARD]
    planes = np.zeros((b, NUM_PLANES, RANKS, FILES), dtype=np.float32)
    planes[:, :BINARY_PLANES] = bits.reshape(b, BINARY_PLANES, RANKS, FILES)
    planes[:, BINARY_PLANES] = np.asarray(progress, dtype=np.float32)[:, None, None]
    return torch.from_numpy(planes)


def unpack_batch_device(raw, progress, device, dtype=torch.float32):
    """unpack_batch on the device: only the packed bytes are uploaded and the
    bits are expanded there (MSB first, as numpy.unpackbits)."""
    import numpy as np
    rows = torch.from_numpy(np.frombuffer(raw, dtype=np.uint8).reshape(-1, PACKED_BYTES).copy())
    rows = rows.to(device, non_blocking=True)
    b = rows.shape[0]
    shifts = torch.arange(7, -1, -1, device=device, dtype=torch.uint8)
    bits = ((rows.unsqueeze(-1) >> shifts) & 1).reshape(b, -1)[:, :BINARY_PLANES * BOARD]
    planes = torch.empty((b, NUM_PLANES, RANKS, FILES), device=device, dtype=dtype)
    planes[:, :BINARY_PLANES] = bits.reshape(b, BINARY_PLANES, RANKS, FILES).to(dtype)
    prog = torch.as_tensor(np.asarray(progress, dtype=np.float32)).to(device)
    planes[:, BINARY_PLANES] = prog.to(dtype)[:, None, None]
    return planes
