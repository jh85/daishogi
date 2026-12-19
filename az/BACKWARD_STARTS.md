# Backward-Start Self-Play and TD(λ) Value Targets for Dai Shogi AlphaZero

This document describes the reproducible experiment framework built on commit
`359d3b5` (`daishogi`, branch `backward-starts`) to test whether building value
understanding **backward from the end of the game** breaks the 1,500-ply draw-cap
bottleneck in Dai Shogi AlphaZero self-play.

> **Scope of Sessions 1 and 1b:** Session 1 implemented TD(λ) value targets,
> explicit truncation handling, backward and visited-state start modes, the
> reproducible launcher, and measurement tooling. Session 1b replaced the
> default uniformly random start source and distance probe with `safe` true-mate
> games plus short-distance `attack` starts, and added start-behavior
> diagnostics. No tsume pretraining is included yet; Session 2 will add
> tsume-pretrained starting weights (`INIT_WEIGHTS`) and puzzle sources on top
> of this framework.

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
- **Backward wave:** On the held-out `safe`-mate distance probe, raw-network
  value accuracy (cross-entropy per distance and pooled AUC) will improve at
  short distances to the end first, then propagate backward to larger distances.

### Why uniformly random starts were replaced (Session 1b)

A review of 400 uniformly random games showed that a last royal first becomes
capturable at a median of ply 217, but uniform players miss a median of 59 royal
captures and play another 426 plies. Three plies before the end, the side to
move could already capture the last royal in 87% of positions (74% at $d = 5$),
so the search's immediate-win rule fired immediately on ply 1 (mean 1.2 plies at
$d = 3$ in Session 1's smoke run).

Session 1b therefore extends `./daishogi play` with `--policy uniform|attack|safe`
(sharing `dai::findRoyalCapture` and `dai::hangsLastRoyal` in `src/movegen.*`
with MCTS) and rebuilds both the default start archive and the primary distance
probe on `safe` true-mate games:

- **`safe` (new default archive source, weight 0.6):** Always captures the
  opponent's last royal if possible; otherwise chooses uniformly among legal
  moves that do not leave its own last royal capturable (falling back to all
  legal moves only when no safe move exists). Every royal-capture ending is
  verified to be a **true mate** (the loser has 0 safe moves at $d = 2$).
  Generated with ply limit equal to the global ply cap (`1500` by default) so
  every stored position's progress plane is unclamped. Metadata-only proofs at
  $d = 1$ (win by capture), $d = 2$ (no safe move, loss), and $d = 3$ (proven
  winning move) are recorded in the archive for Session 2 (never used as
  training labels here).
- **`attack` (weight 0.1, `--attack-d-max 2`):** Captures the opponent's last
  royal when possible, otherwise plays uniformly. Kept only for $d \in \{1, 2\}$:
  at $d = 1$ an immediate royal capture is available, and at $d = 2$ the mover
  must avoid hanging its royal.
- **`selfplay` (weight 0.3):** The run's own decisive self-play games, private
  to each run (never shared across runs).
- **`uniform` (weight 0.0 by default):** Retained as an optional comparison
  source. Schema-v1 archives built by Session 1 still load and verify cleanly.

When any source pool is empty (e.g., `selfplay` at iteration 0), its weight is
redistributed proportionally over the active sources.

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

- **`C-h64`:** `--td-lambda 0.984375` ($\lambda = 1 - 1/64$, mean horizon 64 plies)
- **`C-network`:** `--td-source network` (raw pre-search frozen network WDL instead
  of MCTS `rootq`)

### Fixed invariants across runs (unless the table specifies otherwise)

- **Shared base model per seed:** `az/experiment.py` saves one randomly initialized
  base model `base_models/seed_<S>/base.pt` per seed and starts every run of that
  seed from it via `--init-from ... --fresh-init` (fresh optimizer, scheduler,
  step counter `0`, fresh replay, identical `current.pt` and `anchor.pt`). Weight
  hashes (`weights_sha256`) are audited across `base.pt`, `anchor.pt`, iter-0
  worker `model_id`s, and post-update checkpoints.
- **Immediate royal capture and root royal filter:** The search always plays an
  immediate capture of the last royal (`immediateWin`), and `rootRoyalFilter`
  remains at its existing defaults (`false` in self-play, opt-in `--royal-filter`
  in `go az`). Temperature sampling and Dirichlet noise cannot override immediate
  wins, proven mates, or the root royal filter.
- **Mate solver off in self-play:** Explicitly set to `--mate-nodes 0
  --probe-depth 0` in all runs except `R-solver` and `R-legacy`.
- **No training wheels or auxiliary losses:** `--material-blend 0`,
  `--capture-prior 0`, `--cap-score-max 0`, all auxiliary head weights `0`,
  `--puzzle-fraction 0`, `--full-prob 1.0`, no wheels taper.

---

## 3. Technical Details: Truncation, History, TD(λ), and Probes

### Truncation vs. rules outcomes

- **Rules outcomes (`"truncated": false`, `"outcome": 1 | 0 | -1`):** Royal
  capture (`royals`), no legal moves (`nomoves`), fourfold repetition draw
  (`repetition`), or perpetual check (`perpetual`) adjudicated by `dai::Game`.
- **Truncations (`"truncated": true`, `"outcome": null`):** Global `--ply-cap`
  (`reason: "plycap"`) or per-game ply budget `--game-plies` (`reason: "game_plies"`).
  - **`td-lambda` (search):** bootstraps from `q[T-1]`; all rows unmasked.
  - **`td-lambda` (network):** bootstraps from `x[T-1]`; last row $t = T - 1$ masked.
  - **`outcome`:** masks value loss on every position of a truncated game, keeping
    policy loss; rules draws stay unmasked as `[0, 1, 0]`.
  - **`R-legacy`:** legacy `blend` with `plycap` counted as a draw.

### Frozen TD(λ) targets

Each self-play sample records both `rootq` and `net_wdl` (raw pre-search WDL of
the frozen network at every ply, including immediate-win and root-mate plies),
plus `model_id`, `game_id`, and `selfplay` configuration. Targets are computed
in one float64 backward pass per complete game **before** ply skipping,
subsampling, replay trimming, or shuffling, with zero gradients into targets.
Targets are **frozen and not refreshed** while the game remains in the replay
window. Rows with explicit `"wdl"` labels (puzzles) keep their explicit label
and never receive TD targets.

### Exact history, repetition state, and progress plane

`daishogi-az` supports `selfplay --start history` after `position startpos|sfen
... moves ...`, preserving exact `dai::Game` repetition/perpetual-check state,
repetition planes (111–112), and source ply count `start_ply` for the progress
plane `min(ply / plyCap(), 1.0)`. `--game-plies` counts plies after the start
and does not alter the encoder's denominator (`plyCap()`).

### Distance probes

- **Primary probe (`safe_probe`):** Built from held-out (`val`) `safe` true-mate
  games at $d \in \{1, 2, 3, 5, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256\}$.
  Labels at $d \le 3$ are exact game-theoretic outcomes under mate play. Note
  that at any single fixed distance $d$ in royal-capture games, all positions
  share the same parity relative to the final capture (odd $d$ = side to move
  wins, even $d$ = side to move loses), so per-distance accuracy is measured by
  cross-entropy (`ce`, `wdl_ce`), while `distance="all"` reports pooled AUC
  across winning and losing distances.
- **Evaluation probe (`eval_probe`):** Built at summary time from decisive
  evaluation games pooled across all runs and checkpoints (strictly excluded
  from training), reported separately.
- **Legacy uniform probe (`uniform_probe`):** Built and reported only when
  `--include-uniform-probe` is passed to `az/measure_experiment.py`.

---

## 4. Recommended Order for Long Runs

Do **not** launch all 8 runs and multiple seeds immediately:

1. **First wave (one seed, core triad):** Run `A`, `C`, and `A-initial` on seed 1.
2. **Inspect the signal before scaling:** Run `az/measure_experiment.py` and check:
   - `summary/selfplay_pooled_by_source_distance.csv` — decisive rate, ply-1
     share, $\le 3$-ply share, median/mean plies after start, and start-STM win
     split across `safe`, `attack`, `selfplay`, and `initial`.
   - `summary/safe_probe.csv` — whether raw-network value CE and pooled AUC
     improve at short distances first and move backward.
3. **Second wave:** Launch the remaining table runs (`A-visited`, `C-visited`,
   `C-initial`, `R-solver`, `R-legacy`), additional seeds (`--seeds 2 3 ...`),
   and the two `C` sensitivity runs (`C-h64`, `C-network`).

---

## 5. Copyable Commands (from a Clean Checkout)

All generated archives, games, checkpoints, probes, and summaries live under
`az/data/` (ignored by `.gitignore`).

### 5.1 Build and run tests

```sh
make -j4 daishogi daishogi-az
make test
make mate-test
make az-test AZPY=~/venv/bin/python
```

### 5.2 Generate and verify a deterministic `safe` + `attack` start archive

No trained network is required. Parallel `--workers` run deterministic seed
chunks and produce byte-identical output.

```sh
# Smoke archive (~4 s on 8 cores: 200 safe attempts + 40 attack games, d=1..3 proofs verified)
~/venv/bin/python az/make_start_archive.py \
  --out az/data/archive_smoke --seed 1 --sources safe,attack \
  --safe-games 200 --attack-games 40 --safe-max-plies 1500 \
  --attack-d-max 2 --d-max 64 --verify-after

# Full archive (~40 s on 8 cores: 2000 safe attempts ~220 true mates + 400 attack games)
~/venv/bin/python az/make_start_archive.py \
  --out az/data/archive_s1 --seed 1 --sources safe,attack \
  --safe-games 2000 --attack-games 400 --safe-max-plies 1500 \
  --attack-d-max 2 --d-max 256 --verify-after

# Optional: include legacy uniform source (weight 0 by default) for comparison
~/venv/bin/python az/make_start_archive.py \
  --out az/data/archive_s1_with_uniform --seed 1 --sources safe,attack,uniform \
  --safe-games 2000 --attack-games 400 --uniform-games 200 \
  --safe-max-plies 1500 --attack-d-max 2 --d-max 256 --verify-after

# Standalone verification of an existing archive (supports both session 1 and 1b schemas)
~/venv/bin/python az/make_start_archive.py --verify az/data/archive_s1
```

### 5.3 Dry-run inspection

```sh
~/venv/bin/python az/experiment.py \
  --exp-dir az/data/exp_full --runs all --seeds 1 --dry-run
```

### 5.4 Small CPU-friendly smoke example (single run or all 8 runs)

```sh
# Single run (C) on CPU
~/venv/bin/python az/experiment.py \
  --exp-dir az/data/smoke_cpu --runs C --seeds 1 --smoke --cpu \
  --d-model 32 --blocks 1 --heads 4 --workers 2 --games 4 \
  --sims 8 --batch 4 --train-steps 4 --train-batch 8 --iterations 2 \
  --ply-cap 40 --game-plies 16 --archive-safe-games 80 --archive-attack-games 20

# All 8 table runs (omit --cpu on GPU)
~/venv/bin/python az/experiment.py \
  --exp-dir az/data/smoke_all --runs all --seeds 1 --smoke \
  --d-model 64 --blocks 2 --heads 4 --workers 4 --games 4 \
  --sims 16 --batch 4 --train-steps 4 --train-batch 8 --iterations 2 \
  --ply-cap 120 --game-plies 32 --archive-safe-games 200 --archive-attack-games 40 \
  --archive-d-max 64
```

### 5.5 Resuming a run

Pass the exact same pinned settings plus `--resume` and `--iterations K`.
Incompatible resumes (different target, start mode, archive ID, architecture,
caps, weights, etc.) are rejected before launching.

```sh
~/venv/bin/python az/experiment.py \
  --exp-dir az/data/smoke_all --runs C --seeds 1 --smoke --resume --iterations 2 \
  --d-model 64 --blocks 2 --heads 4 --workers 4 --games 4 \
  --sims 16 --batch 4 --train-steps 4 --train-batch 8 \
  --ply-cap 120 --game-plies 32 --archive-safe-games 200 --archive-attack-games 40 \
  --archive-d-max 64
```

### 5.6 Full configurable GPU experiment (staged order)

```sh
# 1. Build shared safe + attack archive once
~/venv/bin/python az/make_start_archive.py \
  --out az/data/exp_v1/archive --seed 1 --sources safe,attack \
  --safe-games 2000 --attack-games 400 --safe-max-plies 1500 \
  --attack-d-max 2 --d-max 256 --verify-after

# 2. First wave: A, C, and A-initial on seed 1
~/venv/bin/python az/experiment.py \
  --exp-dir az/data/exp_v1 --start-archive az/data/exp_v1/archive \
  --runs A C A-initial --seeds 1 \
  --d-model 256 --blocks 6 --heads 8 \
  --workers 8 --games 8 --sims 128 --batch 16 \
  --train-steps 100 --train-batch 256 --max-positions 500000 \
  --iterations 50 --ply-cap 1500 --game-plies 256 \
  --start-d0 8 --start-d-max 256 --start-ramp-iters 50 --init-start-prob 0.1 \
  --start-source-weights safe=0.6,attack=0.1,selfplay=0.3,uniform=0.0

# 3. Evaluate & inspect decisive rate by distance and the primary safe probe
~/venv/bin/python az/measure_experiment.py \
  --exp-dir az/data/exp_v1 --eval-games 20 --eval-sims 128 --eval-batch 16 \
  --eval-mate-nodes 5000 --eval-probe-depth 3 --eval-probe-nodes 2000

# 4. Remaining table runs, sensitivity runs (C-h64, C-network), and extra seeds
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
```

### 5.7 Outputs produced by `az/measure_experiment.py`

Under `<exp-dir>/summary/`:

- `summary.json` — full structured report (experiment metadata, separate archive
  generation time, primary `safe_probe` + `eval_probe`, per-seed accounting,
  aggregate mean/std/SEM, paired differences, self-play stats, strength matches)
- `runs_per_seed.csv` — per-seed accounting (games, plies, updates, elapsed time,
  W/D/L, truncation rate, decisive games/hour)
- `selfplay_by_iter.csv` — per-iteration decisive rate, ply-1 and $\le 3$-ply
  shares, truncation rate, mean/median plies, start-STM win split, frontier `D`
- `selfplay_by_source_distance.csv` — per-run breakdown by `(start_mode, source, distance)`
- `selfplay_pooled_by_source_distance.csv` — pooled breakdown across runs with
  `decided_ply1_rate`, `decided_le3_rate`, `mean`/`median` plies, and `start_stm_wins`/`start_opp_wins`
- `safe_probe.csv` — primary held-out `safe`-mate distance probe (per distance and `all`, including iter 0)
- `eval_probe.csv` — second distance probe from pooled decisive evaluation games
- `uniform_probe.csv` — legacy uniform probe (written only with `--include-uniform-probe`)
- `strength.csv` — paired-color vs-random win rate, score `(W + 0.5 D)/N`, cap rate,
  mean plies for `solver=off` (primary) and `solver=on`
- `paired_differences.csv` — paired deltas between start modes under each value
  target and between value targets under each start mode

---

## 6. Smoke Run Pipeline Check (Session 1b `safe` + `attack` Archive)

> **Pipeline check only:** The numbers below come from a small 2-iteration smoke
> run (`64 × 2 × 4` net, 16 sims, 32 games/run, 8 training updates, `--ply-cap 120`,
> `--game-plies 32`, `D0=4`, `D_max=16`, `ramp=4`, seed 1, NVIDIA GB10,
> `az/data/backward_starts_smoke_1b`). Treat them strictly as end-to-end pipeline
> verification, not scientific comparisons.

### Archive generation yield and timing

- Benchmark (`--policy safe`, 1,000 games, 3,000-ply limit, 1 core, 2m54s):
  **169/1,000** royal captures (16.9%, **169/169 true mates**), **4** repetitions,
  **827** cutoffs; **112** mates within 1,500 plies; median mate length **1,197**
  plies (mean 1,265.5, min 135). Matches reference figures (173 royal captures,
  2 repetitions, 116 within 1,500, median 1,226).
- Benchmark (`--policy attack`, 400 games, 1 core, 13.4s):
  **400/400** decisive royal captures (100%), median length **224** plies (mean
  250.8, min 40, max 817; reference median ~218).
- Smoke archive (`az/data/backward_starts_smoke_1b/archive`, 8 cores,
  `archive_id=80c9da16cf8ad9e4...`):
  - `safe` (200 attempts, `max_plies=1500`): **21** true mates (10.5% yield,
    median 984 plies, 3.77 s); 17 train + 4 val games; all 21 `d=1..3` proofs
    verified in `./daishogi batch`.
  - `attack` (40 games, `attack_d_max=2`): **40** decisive (100% yield, median
    209 plies, 0.20 s); 32 train + 8 val games.

### Per-run summary (smoke, seed 1, 32 games / 8 updates each)

All 8 runs shared `base.pt` (`weights_sha256=b9fb43ae8455...`), passed anchor and
iter-0 worker `model_id` audits, produced finite losses, updated weights, and
completed the primary `safe_probe` (60 positions from 4 held-out `safe` mates),
`eval_probe` (120 positions from 10 pooled decisive eval games), and vs-random
strength matches (solver OFF and ON).

| Run | Start mode | Value target | Decisive | Truncated | Mean / Med plies | Elapsed (s) | Decisive / hr |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `A` | `backward` | `outcome` | 27/32 (84.4%) | 5/32 (15.6%) | 16.1 / 4.0 | 26.3 | 3,702 |
| `C` | `backward` | `td-lambda` | 27/32 (84.4%) | 5/32 (15.6%) | 15.4 / 4.0 | 24.9 | 3,901 |
| `A-visited` | `visited` | `outcome` | 10/32 (31.2%) | 22/32 (68.8%) | 70.2 / 67.0 | 36.1 | 998 |
| `C-visited` | `visited` | `td-lambda` | 10/32 (31.2%) | 22/32 (68.8%) | 73.0 / 86.5 | 47.2 | 762 |
| `A-initial` | `initial` | `outcome` | 11/32 (34.4%) | 21/32 (65.6%) | 110.1 / 120.0 | 50.3 | 788 |
| `C-initial` | `initial` | `td-lambda` | 11/32 (34.4%) | 21/32 (65.6%) | 109.8 / 120.0 | 54.0 | 734 |
| `R-solver` | `backward` | `outcome` | 28/32 (87.5%) | 4/32 (12.5%) | 11.8 / 3.0 | 27.1 | 3,715 |
| `R-legacy` | `initial` | `blend` | 8/32 (25.0%) | 24/32 (75.0%) | 110.7 / 120.0 | 53.8 | 536 |

### Pooled start diagnostics by mode, source, and distance (smoke)

| Start mode | Source | `d` | Games | Decisive | Ply-1% | ≤3-ply% | Mean / Med plies | Start-STM W / Opp W (STM%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `backward` | `safe` | 1 | 18 | 18 (100.0%) | 100.0% | 100.0% | 1.0 / 1.0 | 18 / 0 (100.0%) |
| `backward` | `safe` | 2 | 12 | 12 (100.0%) | 0.0% | 100.0% | 2.0 / 2.0 | 0 / 12 (0.0%) |
| `backward` | `safe` | 3 | 12 | 12 (100.0%) | 0.0% | 50.0% | 6.2 / 4.0 | 10 / 2 (83.3%) |
| `backward` | `safe` | 4 | 18 | 13 (72.2%) | 0.0% | 5.6% | 14.2 / 6.0 | 0 / 13 (0.0%) |
| `backward` | `safe` | 6 | 3 | 3 (100.0%) | 0.0% | 0.0% | 20.7 / 28.0 | 0 / 3 (0.0%) |
| `backward` | `attack` | 1 | 3 | 3 (100.0%) | 100.0% | 100.0% | 1.0 / 1.0 | 3 / 0 (100.0%) |
| `backward` | `attack` | 2 | 6 | 3 (50.0%) | 0.0% | 50.0% | 17.0 / 17.0 | 0 / 3 (0.0%) |
| `backward` | `selfplay` | 1 | 4 | 4 (100.0%) | 100.0% | 100.0% | 1.0 / 1.0 | 4 / 0 (100.0%) |
| `backward` | `selfplay` | 2 | 3 | 3 (100.0%) | 0.0% | 66.7% | 2.7 / 2.0 | 0 / 3 (0.0%) |
| `backward` | `selfplay` | 3 | 3 | 3 (100.0%) | 0.0% | 100.0% | 3.0 / 3.0 | 3 / 0 (100.0%) |
| `backward` | `selfplay` | 4 | 4 | 4 (100.0%) | 0.0% | 0.0% | 7.0 / 7.0 | 0 / 4 (0.0%) |
| `backward` | `selfplay` | 5 | 4 | 3 (75.0%) | 0.0% | 0.0% | 24.0 / 26.0 | 0 / 3 (0.0%) |
| `backward` | `initial` | — | 6 | 1 (16.7%) | 0.0% | 0.0% | 116.5 / 120.0 | 1 / 0 (100.0%) |
| `visited` | `initial` | — | 34 | 14 (41.2%) | 0.0% | 0.0% | 109.7 / 120.0 | 8 / 6 (57.1%) |
| `visited` | `visited` | — | 30 | 6 (20.0%) | 0.0% | 3.3% | 28.5 / 32.0 | 2 / 4 (33.3%) |
| `initial` | `initial` | — | 96 | 30 (31.2%) | 0.0% | 0.0% | 110.2 / 120.0 | 10 / 20 (33.3%) |

Unlike Session 1's `uniform` archive (where `d = 3` ended on ply 1 in ~87% of
games), under `safe` starts **0% of games at $d \ge 2$** trigger an immediate-win
capture on ply 1: `d = 2` ends cleanly in exactly 2 plies (0/12 STM wins, true
mate), `d = 3` ends in median 4.0 plies (10/12 STM wins, real 3-ply tactics),
and `d = 4` ends in median 6.0 plies (72.2% decisive).
