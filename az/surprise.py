#!/usr/bin/env python3
"""Policy surprise sidecars for KataGo-style surprise weighting (train.py
--surprise-weight).

For every sample of every game under GAMES_ROOT/iter_K, the KL divergence of
the search's policy target from the prior of the network that played the
game (checkpoint K-1: iteration K's games come from the network trained
through iteration K-1), over the legal moves the record lists:
KL = sum p log(p / q). Positions where the search overruled the network,
in our games largely the winning captures the training wheels found, get a
large KL. Writes <game>.surprise.npy next to each game record (float32, one
per sample); existing sidecars are kept.

Usage: surprise.py GAMES_ROOT CKPT_DIR --iters FIRST LAST
"""
import argparse
import base64
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model as M  # noqa: E402


def game_kl(net, rec, device):
    """-> float32 array, KL per sample of the record."""
    out = np.zeros(len(rec["samples"]), dtype=np.float32)
    for s in range(0, len(rec["samples"]), 256):
        chunk = rec["samples"][s:s + 256]
        packed = b"".join(base64.b64decode(x["planes"]) for x in chunk)
        planes = M.unpack_batch_device(packed, [x["progress"] for x in chunk], device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            logits = net(planes)[0].float().cpu().numpy()
        for r, x in enumerate(chunk):
            idx = np.array([i for i, _ in x["policy"]], dtype=np.int64)
            p = np.array([v for _, v in x["policy"]], dtype=np.float64)
            p /= max(p.sum(), 1e-12)
            row = logits[r, idx].astype(np.float64)
            row -= row.max()
            logq = row - np.log(np.exp(row).sum())
            nz = p > 0
            out[s + r] = float((p[nz] * (np.log(p[nz]) - logq[nz])).sum())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("games_root")
    ap.add_argument("ckpt_dir")
    ap.add_argument("--iters", nargs=2, type=int, required=True)
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    total = 0
    for k in range(a.iters[0], a.iters[1] + 1):
        d = Path(a.games_root) / f"iter_{k:06d}"
        ck = Path(a.ckpt_dir) / f"iter_{k - 1:04d}.pt"
        if not d.is_dir() or not ck.exists():
            print(f"skip iteration {k}: {'no games' if not d.is_dir() else 'no ' + ck.name}", flush=True)
            continue
        files = [f for f in sorted(d.rglob("game_*.json"))
                 if not f.with_name(f.stem + ".surprise.npy").exists()]
        if not files:
            continue
        state = torch.load(ck, map_location="cpu", weights_only=True)
        net = M.DaiNet(**M.net_config(state)).to(device).eval()
        M.load_weights(net, state["model"])
        kls = []
        for f in files:
            kl = game_kl(net, json.loads(f.read_text()), device)
            np.save(f.with_name(f.stem + ".surprise.npy"), kl)
            kls.append(kl)
        kl = np.concatenate(kls)
        total += len(kl)
        print(f"iteration {k}: {len(files)} games, {len(kl)} positions, KL mean {kl.mean():.3f}, "
              f"median {np.median(kl):.3f}, 99th percentile {np.percentile(kl, 99):.3f}", flush=True)
    print(f"done: {total} positions", flush=True)


if __name__ == "__main__":
    main()
