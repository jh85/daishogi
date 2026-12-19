# Backward-Start Self-Play and TD(λ) Value Targets for Dai Shogi AlphaZero

This document describes the reproducible experiment framework built on commit
`359d3b5` (`daishogi`, branch `backward-starts`) to test whether building value
understanding **backward from the end of the game** breaks the 1,500-ply draw-cap
bottleneck in Dai Shogi AlphaZero self-play.

> **Scope of Session 1:** This session implements self-play starts, truncation
> handling, TD(λ) value targets, the reproducible launcher, and measurement/summary
> tooling. No tsume (proven-mate) pretraining is included yet; Session 2 will add
> tsume-pretrained starting weights and puzzle archive sources on top of the
> factorized launcher (`INIT_WEIGHTS`) and multi-source `StartArchive`.

---

## 1. Research Question and Pre-Registered Expectations

Dai Shogi games typically last 300–2,000 plies. Under standard initial-position
self-play with a 1,500-ply cap, once the agent stops blundering its last royal,
most games hit the cap and teach only "draw".

We test two mechanisms:

1. **Backward starts (`--start-mode backward`).** Begin self-play near the end of
   decisive games (distance $d \in [1, D]$ plies before the final capture) and
   ramp the frontier $D$ linearly from $D_0$ (default 8) to $D_{\max}$ (default
   256), while rehearsing shorter distances uniformly and mixing in initial-position
   games with probability `--init-start-prob` (default 0.1).
2. **Short-horizon TD(λ) targets (`--value-target td-lambda`).** Train the WDL
   value head on TD(λ) targets built over the remaining trajectory ($\gamma = 1$,
   zero intermediate rewards, no hard horizon cutoff) with the rules outcome as
   the boundary and bootstrapping at truncation.

### Research questions

1. Do backward starts produce more decisive games and better value predictions
   than starting from the initial position only, or than restarting from arbitrary
   visited states?
2. Does the TD(λ) value target improve value accuracy and playing strength under
   each start mode?

### Pre-registered expectations (recorded before any long run)

- **Decisive rate:** Backward starts will yield a higher decisive game rate than
  both Go-Exploit-style visited-state starts and initial-position starts.
- **Backward wave:** On the held-out distance probe, raw-network value accuracy
  (AUC and cross-entropy for predicting the winner) will rise at short distances
  to the end first, then propagate backward to larger distances over training.

### Caveat to watch closely

A position $d$ plies before the end of a *uniformly random* game is near the end
only under random play. Once the agent avoids leaving its last royal capturable,
many positions $d$ plies before a random capture may no longer end quickly. We
therefore measure and report the decisive rate broken down by **start mode,
source (`random`, `selfplay`, `visited`, `initial`), and start distance**.

---

## 2. Experimental Design and Run Table

| Run | Value target | Self-play starts | Mate solver in self-play |
| --- | --- | --- | --- |
| `A` | Final outcome (`outcome`, truncated masked) | `backward` | Off (`0 / 0`) |
| `C` | TD(λ), $\lambda = 0.9$, search source | `backward` | Off (`0 / 0`) |
| `A-visited` | Final outcome (`outcome`, truncated masked) | `visited` (Go-Exploit-style) | Off (`0 / 0`) |
| `C-visited` | TD(λ), $\lambda = 0.9$, search source | `visited` (Go-Exploit-style) | Off (`0 / 0`) |
| `A-initial` | Final outcome (`outcome`, truncated masked) | `initial` | Off (`0 / 0`) |
| `C-initial` | TD(λ), $\lambda = 0.9$, search source | `initial` | Off (`0 / 0`) |
| `R-solver` | Final outcome (`outcome`, truncated masked) | `backward` | On (`5000 / 3 / 2000`) |
| `R-legacy` | `blend`, `--lam 0.5` (ply cap as draw) | `initial` (repository defaults) | On (`5000 / 3 / 2000`) |

**Go-Exploit-style baseline (`visited` mode):** `A-visited` and `C-visited` keep a
per-run fixed-size circular buffer (`--visited-capacity`, default 20,000) of
nonterminal positions visited in that run's own self-play games (stored with full
move history) and sample starts uniformly with no distance schedule, falling back
to the initial position while empty. This is the simplest Go-Exploit-style
variant (inspired by Trudeau & Bowling 2023), not a reproduction of that paper.

### Sensitivity runs for `C`

Two additional named presets in `az/experiment.py` probe TD(λ) sensitivity on top
of `C`:

- **`C-h64`:** `--td-lambda 0.984375` ($\lambda = 1 - 1/64$, mean horizon 64 plies)
- **`C-network`:** `--td-source network` (raw pre-search frozen network WDL instead
  of MCTS `rootq`)

### Fixed invariants across runs (unless the table specifies otherwise)

- **Shared base model per seed:** `az/experiment.py` saves one randomly initialized
  base model `base_models/seed_<S>/base.pt` per seed and initializes every run of
  that seed from it via `--init-from ... --fresh-init` (fresh optimizer, scheduler,
  step counter `0`, fresh replay, identical `current.pt` and `anchor.pt`). Weight
  hashes (`weights_sha256`) are audited across `base.pt`, `anchor.pt`, iter-0
  worker `model_id`s, and post-update checkpoints.
- **Immediate royal capture and root royal filter:** The search always plays an
  immediate capture of the last royal (`immediateWin`), and `rootRoyalFilter`
  remains at its existing defaults (`false` in self-play, opt-in `--royal-filter`
  in `go az`). Neither temperature sampling nor Dirichlet noise can override
  immediate wins, proven mates, or the root royal filter.
- **Mate solver off in self-play:** Explicitly overridden to `--mate-nodes 0
  --probe-depth 0` in all runs except `R-solver` and `R-legacy`.
- **No training wheels or auxiliary losses:** `--material-blend 0`,
  `--capture-prior 0`, `--cap-score-max 0`, all auxiliary head weights `0`,
  `--puzzle-fraction 0`, `--full-prob 1.0`, no wheels taper.
- **Pinned shared config:** Architecture (`d_model`, `blocks`, `heads`), search
  (`sims`, `batch`, `temp-plies`, `root-policy-temp`), replay (`max-positions`,
  `skip-plies`), optimizer, LR schedule, promotion rules, and `--ply-cap` are
  identical across runs.

---

## 3. Technical Details: Truncation, History, and TD(λ)

### Truncation vs. rules outcomes

Every self-play game record distinguishes:

- **Rules outcomes (`"truncated": false`, `"outcome": 1 | 0 | -1`):** Royal
  capture (`royals`), no legal moves (`nomoves`), fourfold repetition draw
  (`repetition`), or perpetual check (`perpetual`) adjudicated by `dai::Game`.
- **Truncations (`"truncated": true`, `"outcome": null`):** Reaching the global
  `--ply-cap` (`reason: "plycap"`) or the per-game ply budget `--game-plies`
  (`reason: "game_plies"`). Legacy `"result": 0` is kept for backwards
  compatibility with older scripts, while `az/buffer.py` and metrics treat
  truncations strictly separately from rules draws.

How each target handles truncated games:

- **`td-lambda` (search source):** Bootstraps from `q[T-1]` (`rootq` at the last
  recorded ply); all plies contribute to the value loss.
- **`td-lambda` (network source):** Bootstraps from `x[T-1]` (raw pre-search WDL
  at the last ply), and **masks the value loss at $t = T - 1$** so the network is
  not trained on its own unbacked prediction.
- **`outcome` (`--value-target outcome` / `--mask-truncated`):** Masks the value
  loss on **every** position of a truncated game while keeping the full policy
  loss. Rules draws (`repetition`) remain unmasked with target `[0, 1, 0]`.
- **`R-legacy` (`--value-target blend --lam 0.5`):** Preserves existing repository
  behavior with `plycap` counted as a draw.

### Frozen TD(λ) targets

Each self-play sample records both `rootq` and `net_wdl` (the raw pre-search WDL
output of the frozen network at every ply, including immediate-win and root-mate
plies), together with `model_id`, `game_id`, and `selfplay` configuration.
Targets are computed in one float64 backward pass per complete game **before**
opening-ply skipping, subsampling, replay trimming, or shuffling, with zero
gradients into targets.

> **Important:** Because `rootq` and `net_wdl` are recorded once from the frozen
> network that generated the game, TD(λ) targets are **frozen and not refreshed**
> as newer checkpoints train while the game stays in the replay window. Rows with
> explicit `"wdl"` labels (puzzles) keep their explicit label and never receive TD
> targets.

### Exact history, repetition state, and progress plane

`daishogi-az` supports `selfplay --start history` following a `position startpos|sfen
... moves ...` command. Non-initial starts preserve:

- Exact `dai::Game` history for fourfold repetition and perpetual check
- Exact repetition input planes (planes 111 and 112)
- Exact source ply count `start_ply` for the progress plane `min(ply / plyCap(), 1.0)`

The per-game ply budget `--game-plies` (default 256 for non-initial starts; 0 =
global `--ply-cap` for initial starts) counts plies played after the start
position and does **not** alter the encoder's denominator (`plyCap()`).

---

## 4. Recommended Order for Long Runs

Do **not** launch all 8 runs and multiple seeds immediately. Follow this staged
order:

1. **First wave (one seed, core triad):** Run `A`, `C`, and `A-initial` on seed 1.
2. **Inspect the signal before scaling:** Run `az/measure_experiment.py` and check:
   - The decisive rate by start mode, source, and start distance
     (`summary/selfplay_by_source_distance.csv`) — verify whether backward starts
     actually finish decisively under non-blundering search and at which distances.
   - The held-out distance probe (`summary/random_probe.csv`) — check whether raw
     network AUC rises at short distances first and moves backward.
3. **Second wave:** If the wave and decisive rates behave as expected, launch the
   remaining table runs (`A-visited`, `C-visited`, `C-initial`, `R-solver`,
   `R-legacy`) on seed 1, then additional seeds (`--seeds 2 3 ...`) and the two
   `C` sensitivity runs (`C-h64`, `C-network`).

---

## 5. Copyable Commands (from a Clean Checkout)

All generated archives, games, checkpoints, probes, and summaries live under
`az/data/` (ignored by `.gitignore` so nothing generated enters version control).

### 5.1 Build and run existing + new tests

```sh
make -j4 daishogi daishogi-az
make test
make mate-test
make az-test AZPY=~/venv/bin/python
```

### 5.2 Generate and verify a deterministic start archive

No trained network is required. Source games are split into `train` and `val`
(held-out) before deriving positions; only `train` entries are ever sampled as
self-play starts.

```sh
# Small archive (CPU smoke / quick check)
~/venv/bin/python az/make_start_archive.py \
  --out az/data/archive_smoke --seed 1 --games 40 --d-max 64 --verify-after

# Full experiment archive (500 decisive random games, D_max=256)
~/venv/bin/python az/make_start_archive.py \
  --out az/data/archive_s1 --seed 1 --games 500 --d-max 256 --verify-after

# Standalone verification of an existing archive
~/venv/bin/python az/make_start_archive.py --verify az/data/archive_s1
```

### 5.3 Dry-run inspection of resolved settings and commands

```sh
~/venv/bin/python az/experiment.py \
  --exp-dir az/data/exp_full --runs all --seeds 1 --dry-run
```

### 5.4 Small CPU-friendly smoke example (all 8 runs or a single run)

```sh
# Single run (e.g. C) on CPU
~/venv/bin/python az/experiment.py \
  --exp-dir az/data/smoke_cpu --runs C --seeds 1 --smoke --cpu \
  --d-model 32 --blocks 1 --heads 4 --workers 2 --games 4 \
  --sims 8 --batch 4 --train-steps 4 --train-batch 8 --iterations 2 \
  --ply-cap 40 --game-plies 16 --archive-games 20 --archive-d-max 32

# All 8 table runs on CPU (or omit --cpu on GPU)
~/venv/bin/python az/experiment.py \
  --exp-dir az/data/smoke_all --runs all --seeds 1 --smoke \
  --d-model 64 --blocks 2 --heads 4 --workers 2 --games 4 \
  --sims 16 --batch 4 --train-steps 4 --train-batch 8 --iterations 2 \
  --ply-cap 60 --game-plies 20 --archive-games 24 --archive-d-max 32
```

### 5.5 Resuming a run (and incompatible-resume protection)

Pass the exact same shared configuration plus `--resume` and `--iterations K` to
add `K` more iterations (restoring optimizer moments, step counter, frontier
schedule, per-run decisive self-play archive, and visited-state buffer). Changing
any pinned setting (e.g. `--ply-cap`, `--d-model`, `--game-plies`, `--start-archive`)
is rejected before launching.

```sh
~/venv/bin/python az/experiment.py \
  --exp-dir az/data/smoke_all --runs C --seeds 1 --smoke --resume --iterations 2 \
  --d-model 64 --blocks 2 --heads 4 --workers 2 --games 4 \
  --sims 16 --batch 4 --train-steps 4 --train-batch 8 \
  --ply-cap 60 --game-plies 20 --archive-games 24 --archive-d-max 32
```

### 5.6 Full configurable GPU experiment (recommended staged order)

```sh
# 1. Build shared archive once
~/venv/bin/python az/make_start_archive.py \
  --out az/data/exp_v1/archive --seed 1 --games 500 --d-max 256 --verify-after

# 2. First wave: A, C, and A-initial on seed 1
~/venv/bin/python az/experiment.py \
  --exp-dir az/data/exp_v1 --start-archive az/data/exp_v1/archive \
  --runs A C A-initial --seeds 1 \
  --d-model 256 --blocks 6 --heads 8 \
  --workers 8 --games 8 --sims 128 --batch 16 \
  --train-steps 100 --train-batch 256 --max-positions 500000 \
  --iterations 50 --ply-cap 1500 --game-plies 256 \
  --start-d0 8 --start-d-max 256 --start-ramp-iters 50 --init-start-prob 0.1

# 3. Evaluate & inspect decisive rate by distance and the distance probe
~/venv/bin/python az/measure_experiment.py \
  --exp-dir az/data/exp_v1 --eval-games 20 --eval-sims 128 --eval-batch 16 \
  --eval-mate-nodes 5000 --eval-probe-depth 3 --eval-probe-nodes 2000

# 4. Remaining table runs + sensitivity runs (C-h64, C-network) + more seeds
~/venv/bin/python az/experiment.py \
  --exp-dir az/data/exp_v1 --start-archive az/data/exp_v1/archive \
  --runs A-visited C-visited C-initial R-solver R-legacy --seeds 1 \
  --d-model 256 --blocks 6 --heads 8 \
  --workers 8 --games 8 --sims 128 --batch 16 \
  --train-steps 100 --train-batch 256 --max-positions 500000 \
  --iterations 50 --ply-cap 1500 --game-plies 256 \
  --start-d0 8 --start-d-max 256 --start-ramp-iters 50 --init-start-prob 0.1

~/venv/bin/python az/experiment.py \
  --exp-dir az/data/exp_v1 --start-archive az/data/exp_v1/archive \
  --runs C-h64 C-network --seeds 1 \
  --d-model 256 --blocks 6 --heads 8 \
  --workers 8 --games 8 --sims 128 --batch 16 \
  --train-steps 100 --train-batch 256 --max-positions 500000 \
  --iterations 50 --ply-cap 1500 --game-plies 256 \
  --start-d0 8 --start-d-max 256 --start-ramp-iters 50 --init-start-prob 0.1

# Multi-seed replication (e.g. seeds 2 and 3)
~/venv/bin/python az/experiment.py \
  --exp-dir az/data/exp_v1 --start-archive az/data/exp_v1/archive \
  --runs all --seeds 2 3 \
  --d-model 256 --blocks 6 --heads 8 \
  --workers 8 --games 8 --sims 128 --batch 16 \
  --train-steps 100 --train-batch 256 --max-positions 500000 \
  --iterations 50 --ply-cap 1500 --game-plies 256 \
  --start-d0 8 --start-d-max 256 --start-ramp-iters 50 --init-start-prob 0.1
```

### 5.7 Outputs produced by `az/measure_experiment.py`

Under `<exp-dir>/summary/`:

- `summary.json` — full structured report (experiment metadata, separate archive
  generation time, probe metadata, per-seed accounting, aggregate mean/std/SEM,
  paired differences, per-iteration self-play stats, random-probe & eval-probe
  curves, strength matches)
- `runs_per_seed.csv` — per-seed accounting (games, plies, updates, elapsed
  seconds, W/D/L, truncation rate, decisive games/hour)
- `selfplay_by_iter.csv` — per-iteration decisive rate, truncation rate, plies
  after start, and frontier `D`
- `selfplay_by_source_distance.csv` — decisive rate and length broken down by
  `(run_name, seed, start_mode, source, distance)`
- `random_probe.csv` — held-out random-game distance probe (AUC, binary CE,
  3-way WDL CE per distance and overall at every checkpoint including iter 0)
- `eval_probe.csv` — second distance probe built from pooled decisive evaluation
  games (reported separately)
- `strength.csv` — paired-color vs-random win rate, score `(W + 0.5 D)/N`, cap
  rate, and mean plies for both `solver=off` (primary) and `solver=on`
- `paired_differences.csv` — paired deltas between start modes under each value
  target and between value targets under each start mode

---

## 6. Smoke Run Pipeline Check

> **Pipeline check only:** The numbers below come from a small 2-iteration smoke
> run (`64 × 2 × 4` net, 16 sims, 32 games/run, 8 training updates, `--ply-cap 120`,
> `--game-plies 32`, `D0=4`, `D_max=16`, `ramp=4`, seed 1, NVIDIA GB10,
> `az/data/backward_starts_smoke`, archive generation 0.70 s for 30 games).
> Treat them strictly as an end-to-end pipeline verification, not as scientific
> results.

All 8 table runs started from the identical base checkpoint
(`weights_sha256=b9fb43ae8455...`), passed anchor/iter-0 weight-hash audits,
produced finite losses, updated weights, and completed both distance probes
(held-out random probe: 90 positions from 6 held-out games; pooled eval probe:
72 positions from 6 decisive eval games) and paired-color vs-random strength
matches (solver OFF and ON).

### Per-run summary (smoke, seed 1, 32 games / 8 updates each)

| Run | Start mode | Value target | Decisive | Truncated | Mean plies | Elapsed (s) | Decisive / hr |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `A` | `backward` | `outcome` | 26/32 (81.2%) | 6/32 (18.8%) | 20.8 | 30.4 | 3,078 |
| `C` | `backward` | `td-lambda` | 28/32 (87.5%) | 4/32 (12.5%) | 12.9 | 23.7 | 4,245 |
| `A-visited` | `visited` | `outcome` | 7/32 (21.9%) | 25/32 (78.1%) | 74.4 | 45.3 | 556 |
| `C-visited` | `visited` | `td-lambda` | 10/32 (31.2%) | 22/32 (68.8%) | 70.2 | 35.0 | 1,029 |
| `A-initial` | `initial` | `outcome` | 10/32 (31.2%) | 22/32 (68.8%) | 110.8 | 42.3 | 850 |
| `C-initial` | `initial` | `td-lambda` | 13/32 (40.6%) | 19/32 (59.4%) | 107.5 | 52.7 | 888 |
| `R-solver` | `backward` | `outcome` | 28/32 (87.5%) | 4/32 (12.5%) | 18.9 | 30.8 | 3,272 |
| `R-legacy` | `initial` | `blend` | 12/32 (37.5%) | 20/32 (62.5%) | 108.6 | 44.4 | 973 |

### Decisive rate by start mode, source, and distance (pooled across smoke runs)

| Start mode | Source | Distance `d` | Games | Decisive | Truncated | Mean plies after start |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `backward` | `initial` | — | 10 | 3 (30.0%) | 7 (70.0%) | 112.9 |
| `backward` | `random` | 1 | 13 | 13 (100.0%) | 0 (0.0%) | 1.0 |
| `backward` | `random` | 2 | 9 | 6 (66.7%) | 3 (33.3%) | 13.1 |
| `backward` | `random` | 3 | 20 | 20 (100.0%) | 0 (0.0%) | 1.2 |
| `backward` | `random` | 4 | 16 | 16 (100.0%) | 0 (0.0%) | 7.5 |
| `backward` | `random` | 6 | 2 | 2 (100.0%) | 0 (0.0%) | 2.0 |
| `backward` | `selfplay` | 1 | 6 | 6 (100.0%) | 0 (0.0%) | 1.0 |
| `backward` | `selfplay` | 2 | 7 | 7 (100.0%) | 0 (0.0%) | 3.1 |
| `backward` | `selfplay` | 3 | 2 | 2 (100.0%) | 0 (0.0%) | 7.0 |
| `backward` | `selfplay` | 4 | 6 | 5 (83.3%) | 1 (16.7%) | 16.0 |
| `backward` | `selfplay` | 5 | 4 | 2 (50.0%) | 2 (50.0%) | 26.0 |
| `backward` | `selfplay` | 6 | 1 | 0 (0.0%) | 1 (100.0%) | 32.0 |
| `visited` | `initial` | — | 34 | 12 (35.3%) | 22 (64.7%) | 110.6 |
| `visited` | `visited` | — | 30 | 5 (16.7%) | 25 (83.3%) | 28.9 |
| `initial` | `initial` | — | 96 | 35 (36.5%) | 61 (63.5%) | 109.0 |
