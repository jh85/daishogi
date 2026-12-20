# Backward-Start Self-Play, TD(λ) Targets, Tsume Pretraining, and the Puzzle Anchor for Dai Shogi AlphaZero

This document describes the reproducible experiment framework built on commit
`359d3b5` (`daishogi`, branch `backward-starts`) to test whether building value
understanding **backward from the end of the game** breaks the 1,500-ply draw-cap
bottleneck in Dai Shogi AlphaZero self-play.

> **Scope of Sessions 1, 1b, 2, and 1c:** Session 1 implemented TD(λ) value targets,
> explicit truncation handling, backward and visited-state start modes, the
> reproducible launcher, and measurement tooling. Session 1b replaced the
> default uniformly random start source and distance probe with `safe` true-mate
> games plus short-distance `attack` starts, and added start-behavior
> diagnostics. Session 2 adds verified offline tsume puzzle & near-miss
> generation (`src/proof.*`, `tools/puzzlegen`, `az/make_puzzles.py`),
> schema-v3 extended start archives (`puzzle` and `near_miss` sources),
> puzzle-only supervised pretraining (`az/pretrain.py`), the 5% puzzle anchor
> in self-play batches (`B`, `D`, `D-visited`, `D-initial`), raw-network puzzle
> / near-miss overconfidence tracking, held-out middlegame/endgame strength
> matches against a frozen opponent, and 2×2 interaction accounting. Session 1c
> upgrades the distance probes to 14 adjacent odd/even pairs with within-game
> `paired_acc` and `--out-dir` read-only measurement, and adds the per-game
> value-loss cap `--value-game-cap N`.

---

## 1. Research Question and Pre-Registered Expectations

Dai Shogi games typically last 300–2,000 plies. Under standard initial-position
self-play with a 1,500-ply cap, once the agent stops blundering its last royal,
most games hit the cap and teach only "draw".

We test three mechanisms:

1. **Backward starts (`--start-mode backward`).** Begin self-play near the end of
   decisive games (distance $d \in [1, D]$ plies before the final capture) and
   ramp the frontier $D$ linearly from $D_0$ (default 8) to $D_{\max}$ (default
   256), while rehearsing shorter distances uniformly and mixing in initial-position
   games with probability `--init-start-prob` (default 0.1).
2. **Short-horizon TD(λ) targets (`--value-target td-lambda`).** Train the WDL
   value head on TD(λ) targets built over the remaining trajectory ($\gamma = 1$,
   zero intermediate rewards, no hard horizon cutoff) with the rules outcome as
   the boundary and bootstrapping at truncation.
3. **Tsume pretraining and the puzzle anchor (`init_factor = tsume`).** Train
   the network on verified proven mates before self-play (`az/pretrain.py`,
   default policy weight `1.0`, value weight `0.25`) and mix 5% proven training
   puzzles into every later self-play batch (`--puzzle-fraction 0.05`) with the
   same loss weights and proven labels (never TD targets), so exact endgame
   knowledge stays anchored while spreading backward.

### Research questions

1. Do backward starts produce more decisive games and better value predictions
   than starting from the initial position only, or than restarting from arbitrary
   visited states?
2. Does each of the puzzle anchor and the TD(λ) value target help when backward
   starts are on? Do the two need each other (positive interaction)?
3. Does the full method (`D`) beat the same method with visited-state starts
   (`D-visited`) and initial-position-only starts (`D-initial`)?

### Pre-registered predictions (recorded before any long run)

- **Decisive rate:** Backward starts will yield a higher decisive game rate than
  both Go-Exploit-style visited-state starts and initial-position starts.
- **Backward wave:** On the held-out `safe`-mate distance probe, raw-network
  value accuracy (cross-entropy per distance and pooled AUC) will improve at
  short distances to the end first, then propagate backward to larger distances.
- **Session 2 main 2×2 & start-mode predictions:**
  - `C` is no better than `A` (without the anchor, TD(λ) alone does not gain).
  - `D` beats `B` (with the anchor, TD(λ) propagates exact endgame value backward).
  - The 2×2 interaction `(D - C) - (B - A)` is positive.
  - `D` beats both `D-visited` and `D-initial`.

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

## 2. Experimental Design and Run Tables

### Session 2 main 2×2 + start-mode comparison (`--runs tsume`)

| Run | Initial weights | Proven puzzles in each batch | Value target | Self-play starts |
| --- | --- | --- | --- | --- |
| `A` | Random initialization (`base.pt`) | none (`0%`) | Final outcome (`outcome`, truncated masked) | `backward` |
| `B` | Tsume pretrained (`pretrained.pt`) | `5%` (`pw=1.0, vw=0.25`) | Final outcome (`outcome`, truncated masked) | `backward` |
| `C` | Same weights as `A` (`base.pt`) | none (`0%`) | TD(λ), $\lambda = 0.9$, search source | `backward` |
| `D` | Same weights as `B` (`pretrained.pt`) | `5%` (`pw=1.0, vw=0.25`) | TD(λ), $\lambda = 0.9$, search source | `backward` |
| `D-visited` | Same weights as `B` (`pretrained.pt`) | `5%` (`pw=1.0, vw=0.25`) | TD(λ), $\lambda = 0.9$, search source | `visited` (Go-Exploit-style) |
| `D-initial` | Same weights as `B` (`pretrained.pt`) | `5%` (`pw=1.0, vw=0.25`) | TD(λ), $\lambda = 0.9$, search source | `initial` (initial position only) |

> **Important (archive comparability):** Adding the `puzzle` and `near_miss`
> start sources creates a schema-v3 archive with a new `archive_id`. All four
> arms of the main 2×2 (`A`, `B`, `C`, `D`) **must** use the same extended
> archive: `A` and `C` must be rerun on the extended archive before comparing
> them with `B` and `D`. `az/measure_experiment.py` refuses to compare runs
> with different `archive_id`s unless `--allow-mixed-archive-ids` is explicitly
> passed.

### Session 1 full reference table (`--runs all`)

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

### Per-game value cap (`--value-game-cap N`)

Long decisive games (especially those starting from the initial position) can
contribute hundreds of correlated rows that share a single outcome, allowing
final-outcome runs to memorize a handful of long games. `--value-game-cap N`
(default `0` = off; available on `az/train.py`, `az/run_loop.py`, and
`az/experiment.py`) bounds each self-play game's total value-loss contribution:

- For each self-play game in the replay buffer, let $n$ be the number of its
  rows whose value mask is positive for the active value target. Every such
  row has its value-loss weight multiplied by $\min(1, N / n)$.
- Applied via per-row weights (no subsampling and **no** batch
  renormalization); policy loss and all auxiliary losses are unchanged.
- Puzzle rows (explicit WDL labels, whether in `--puzzle-dirs` or the buffer)
  always keep weight `1`, and masked rows (such as truncated games under
  `outcome`) remain `0`.
- Applies uniformly to every value target (`outcome`, `td-lambda`, `blend`,
  etc.) and prints one summary line per training call reporting the cap, how
  many games were capped, and the share of total value weight kept.
- Recorded in resolved run settings and the run manifest, and checked by
  `--resume` compatibility (`COMPATIBILITY_KEYS`; older manifests without the
  key count as `0`).

### Distance probes

- **Why adjacent odd/even pairs are required (parity problem):** In a decisive
  royal-capture game, the winner makes the final move. At $d$ plies before the
  end, the side to move is therefore always the winner when $d$ is odd and
  always the loser when $d$ is even. Any single fixed distance has only one
  label (leaving single-distance AUC undefined), and a pooled AUC across
  unbalanced distances confounds "who is winning" with "how near is the end".
- **Paired probe distances:** `PROBE_DISTANCES` consists of 14 adjacent
  odd/even pairs:
  `(1,2)`, `(3,4)`, `(5,6)`, `(7,8)`, `(11,12)`, `(15,16)`, `(23,24)`,
  `(31,32)`, `(47,48)`, `(63,64)`, `(95,96)`, `(127,128)`, `(191,192)`,
  `(255,256)`.
- **Primary probe (`safe_probe`):** Built from held-out (`val`) `safe` true-mate
  games at all 28 distances. Labels at $d \le 3$ are exact game-theoretic
  outcomes under mate play.
  - `safe_probe.csv` keeps one row per distance (plus `distance="all"`) and
    adds `mean_p_win` (mean conditional win probability `p_win_cond` for the
    side to move).
  - `safe_probe_pairs.csv` reports one row per adjacent pair (e.g. `3-4`) plus
    an `all_pairs` row (unweighted mean across pairs) with columns `pair`,
    `n_pos`, `n_neg`, `auc`, `ce`, `ce_pos`, `ce_neg`, `mean_p_win_pos`,
    `mean_p_win_neg`, `n_games_paired`, and `paired_acc`. Here `pos` is the
    winner-to-move position (odd $d$), `neg` is the loser-to-move position
    (even $d$), and `paired_acc` is the within-game share (over games
    contributing both positions of the pair) where `wl_score` at odd $d$
    exceeds `wl_score` at even $d$.
  - `summary.json` and `paired_differences.csv` report `safe_probe_auc_all_pairs`
    next to the legacy pooled `safe_probe_auc_all`.
- **Evaluation probe (`eval_probe`):** Built at summary time from decisive
  evaluation games pooled across all runs and checkpoints (strictly excluded
  from training), producing both `eval_probe.csv` and `eval_probe_pairs.csv`.
- **Probe cache & `--out-dir DIR`:** Probe caches store the distance list in
  their metadata JSON and a per-row `game_idx` array in `.npz`; caches built
  with a different distance list or missing `game_idx` are rebuilt
  automatically. Passing `--out-dir DIR` to `az/measure_experiment.py` writes
  summary files (`DIR/summary/`), probe caches (`DIR/probes/`), and any eval
  artifacts under `DIR` while leaving `--exp-dir` completely untouched. Older
  experiment directories created at `c0a76cc` (schema-v2 archive, run manifests
  without Session 2 fields) can be measured directly in read-only mode with
  `--runs A C --skip-strength --out-dir DIR`.
- **Legacy uniform probe (`uniform_probe`):** Built and reported only when
  `--include-uniform-probe` is passed to `az/measure_experiment.py`.

### Verified offline puzzles, proof conventions, and synthetic history (Session 2)

- **Actual plies to termination:** All puzzle depths record actual plies through
  the terminal move (including the final royal capture). One complete multi-leg
  Lion move counts as **1 ply**. Under this convention (matching
  `tools/puzzlegen.cpp`), an immediate capture of the last royal takes `1` ply,
  a conventional one-move mating threat ("1-te tsume": threat + reply + capture)
  takes `3` plies, a 3-move mate takes `5` plies, and a 5-move mate takes `7`
  plies. Proven losing defender positions take even plies (`2`, `4`, `6`).
- **Bounded full-legal-move proof search (`src/proof.*`, `tools/puzzlegen --verify-tsv`):**
  Uses `dai::Game` adjudication as the authority (capture of **all** enemy
  royals including King and Prince `+DE`, no legal moves, fourfold repetition,
  perpetual check, active `--promotion` and `--counter-strike` rules).
  Single-royal `MateSolver` (`src/mate.h`) is used only as a fast candidate move
  hint; every proven win is verified by covering **every** legal defender reply
  (including non-evasions, immediate counter-wins, Prince creation by `DE`
  promotion, and repetitions). Multi-royal positions and non-checking wins use
  the bounded full-legal-move fallback. Exhausted proof budgets return
  `unknown_budget` and are excluded (never turned into false losses or draws).
- **Exact shortest vs. upper bound and policy masking:** Proven wins distinguish
  `bound_type = "exact"` (all shorter depths disproved full-width) from
  `"upper_bound"`. Policy targets are uniform over all equally short proven
  winning first moves only when the shortest solution set is proved complete by
  full-width search within `--complete-nodes`; otherwise (and on all proven
  losing defender positions) the proven WDL value label is kept and policy loss
  is masked (`policy_mask = 0.0`). All-masked minibatches are handled safely.
- **Two primary sources + near-miss set:**
  - `natural_safe` (`synthetic=false`): re-verifies `d = 1, 2, 3` and searches
    further back (`d = 4..9`) in `safe`-policy games with full move history,
    strictly preserving the start archive's `train`/`val` split (archive `val`
    games are split into held-out `val` and `eval`, never entering `train`).
  - `constructed` (`synthetic=true`): seeded, varied, engine-validated setups
    near the royals (both colors, varied material, Lions, Prince/multi-royal).
    Split by puzzle family **before** variations or losing children are created.
  - `near_miss`: positions with at least one royal-attacking move and no proven
    win within the bound. Stored separately under `near_miss/{train,val,eval}.jsonl`
    for overconfidence evaluation (`near_miss_mean_p_win`) and train-split start
    positions — **never** supervised value labels. Search-labelled contrast
    positions (`make_puzzles.py --contrast`) are not proven and never enter
    verified supervised sets.
  - Cross-split canonical deduplication uses `(board, side, rule-relevant
    lion_capture, rep_count)` invariant under 180° color flip (`eval > val > train`).
- **Initial history assumed for synthetic positions:** Single-position initial
  history with `rep_count = 0`, `lion_capture = '-'`, and progress plane from
  the synthetic `move_number` (`ply = move_number - 1`).
- **Extended schema-v3 start archive:** Adds train-split `constructed` proven
  puzzles (distance `d` = proven plies to termination; `natural_safe` excluded
  so safe-random mates are not added twice) and train-split non-duplicated
  `near_miss` positions (nominal distance default `16`). Held-out `val`/`eval`
  puzzles and near-miss positions are never used for training or as starts.
  Default extended source weights:
  `safe=0.5,attack=0.1,selfplay=0.25,puzzle=0.1,near_miss=0.05,uniform=0.0`.

---

## 4. Recommended Order for Long Runs

Do **not** launch the full sweep and multiple seeds immediately:

1. **First wave (one seed, `D` and `A`):** Run `D` (full method: tsume
   pretraining + 5% puzzle anchor + TD(λ) + backward starts) and `A` (baseline:
   random init + no anchor + final outcome + backward starts) on seed 1 using
   the **same** extended schema-v3 archive.
2. **Inspect the backward wave before scaling:** Run `az/measure_experiment.py`
   and inspect:
   - `summary/safe_probe_pairs.csv` and `summary/safe_probe.csv` — check
     whether per-pair AUC and within-game `paired_acc` move backward from short
     pairs (`1-2`, `3-4`, …) to longer pairs in `D`.
   - `summary/puzzle_metrics.csv` — verify `D` retains raw-net puzzle accuracy
     without catastrophic forgetting and monitor `near_miss_mean_p_win`.
   - `summary/selfplay_pooled_by_source_distance.csv` — decisive rate, ply-1
     share, $\le 3$-ply share, median/mean plies after start across `safe`,
     `attack`, `puzzle`, `near_miss`, `selfplay`, and `initial`.
3. **Full sweep (only if the wave moves in `D`):** Launch the remaining Session
   2 table runs (`B`, `C`, `D-visited`, `D-initial`) on seed 1, then scale to
   additional seeds (`--seeds 2 3 ...`) and optional Session 1 reference runs
   (`A-visited`, `C-visited`, `A-initial`, `C-initial`, `R-solver`, `R-legacy`,
   `C-h64`, `C-network`).

---

## 5. Copyable Commands (from a Clean Checkout)

All generated puzzles, archives, games, checkpoints, probes, and summaries live
under `az/data/` (ignored by `.gitignore`).

### 5.1 Build and run tests

```sh
make -j4 daishogi daishogi-az tools/puzzlegen
make test
make mate-test
make az-test AZPY=~/venv/bin/python
```

### 5.2 Generate and verify puzzles + extended start archive (offline, no trained net)

No trained network or self-play run is required. Parallel `--workers` run
deterministic chunks and produce identical `dataset_id` / `archive_id`.

```sh
# 1. Build base safe + attack start archive (schema v2)
~/venv/bin/python az/make_start_archive.py \
  --out az/data/exp_tsume/archive_base --seed 1 --sources safe,attack \
  --safe-games 2000 --attack-games 400 --safe-max-plies 1500 \
  --attack-d-max 2 --d-max 256 --verify-after

# 2. Generate & verify offline puzzle + near-miss dataset (preserving archive split)
~/venv/bin/python az/make_puzzles.py \
  --out az/data/exp_tsume/puzzles --seed 1 \
  --start-archive az/data/exp_tsume/archive_base \
  --constructed-families 200 --constructed-reps 10 \
  --max-len 7 --nodes 100000 --complete-nodes 50000 --verify-after

# 3. Extend start archive with train-split constructed puzzles & near-miss (schema v3, new archive_id)
~/venv/bin/python az/make_start_archive.py \
  --base-archive az/data/exp_tsume/archive_base \
  --puzzle-dataset az/data/exp_tsume/puzzles \
  --out az/data/exp_tsume/archive --near-miss-distance 16 --verify-after

# Standalone verification commands
~/venv/bin/python az/make_puzzles.py --verify az/data/exp_tsume/puzzles
~/venv/bin/python az/make_start_archive.py --verify az/data/exp_tsume/archive
```

### 5.3 Standalone puzzle-only pretraining (no `--games-dirs` or workers)

```sh
~/venv/bin/python az/pretrain.py \
  --dataset az/data/exp_tsume/puzzles \
  --init-from az/data/exp_tsume/base_models/seed_1/base.pt \
  --out az/data/exp_tsume/pretrained_models/seed_1/pretrained.pt \
  --seed 1 --steps 500 --batch 256 --lr 1e-3 \
  --policy-weight 1.0 --value-weight 0.25 --also-eval-final

# Standalone raw-network puzzle & near-miss evaluation (no search)
~/venv/bin/python az/puzzle_eval.py \
  az/data/exp_tsume/pretrained_models/seed_1/pretrained.pt \
  --dataset az/data/exp_tsume/puzzles --split val
```

### 5.4 Dry-run inspection

```sh
# Session 2 6-row table (A, B, C, D, D-visited, D-initial)
~/venv/bin/python az/experiment.py \
  --exp-dir az/data/exp_tsume --runs tsume --seeds 1 --dry-run

# Session 1 8-row table (still available unchanged)
~/venv/bin/python az/experiment.py \
  --exp-dir az/data/exp_s1 --runs all --seeds 1 --dry-run
```

### 5.5 Small CPU-friendly smoke example (single run or all 6 Session 2 runs)

```sh
# Single run (D) on CPU
~/venv/bin/python az/experiment.py \
  --exp-dir az/data/smoke_cpu_d --runs D --seeds 1 --smoke --cpu \
  --d-model 32 --blocks 2 --heads 4 --workers 2 --games 4 \
  --sims 8 --batch 4 --train-steps 4 --train-batch 8 --iterations 2 \
  --ply-cap 80 --game-plies 24 --skip-plies 0 \
  --archive-safe-games 100 --archive-attack-games 24 --archive-d-max 32 \
  --puzzle-constructed-families 24 --puzzle-constructed-reps 6 \
  --puzzle-max-len 5 --puzzle-nodes 25000 --puzzle-complete-nodes 15000 \
  --pretrain-steps 20 --pretrain-batch 16 --pretrain-warmup-steps 4

# All 6 Session 2 runs (A, B, C, D, D-visited, D-initial) on CPU (omit --cpu on GPU)
~/venv/bin/python az/experiment.py \
  --exp-dir az/data/tsume_anchor_smoke --runs tsume --seeds 1 --smoke --cpu \
  --d-model 32 --blocks 2 --heads 4 --workers 2 --games 4 \
  --sims 8 --batch 4 --train-steps 4 --train-batch 8 --iterations 2 \
  --ply-cap 80 --game-plies 24 --skip-plies 0 \
  --archive-safe-games 100 --archive-attack-games 24 --archive-d-max 32 \
  --puzzle-constructed-families 24 --puzzle-constructed-reps 6 \
  --puzzle-max-len 5 --puzzle-nodes 25000 --puzzle-complete-nodes 15000 \
  --pretrain-steps 20 --pretrain-batch 16 --pretrain-warmup-steps 4 \
  --start-d0 4 --start-d-max 16 --start-ramp-iters 4

# Evaluate & summarize the smoke run (add --out-dir DIR to leave --exp-dir untouched)
~/venv/bin/python az/measure_experiment.py \
  --exp-dir az/data/tsume_anchor_smoke --eval-games 4 --eval-sims 8 --eval-batch 4 \
  --eval-mate-nodes 200 --eval-probe-depth 2 --eval-probe-nodes 200 \
  --heldout-start-pairs 2 --heldout-game-plies 16 --eval-ckpts last --cpu

# Read-only re-measurement of an older c0a76cc experiment directory into a separate output directory
~/venv/bin/python az/measure_experiment.py \
  --exp-dir az/data/exp_old_ac --runs A C --skip-strength \
  --out-dir az/data/exp_old_ac_paired_probe
```

### 5.6 Resuming a run

Pass the exact same pinned settings plus `--resume` and `--iterations K`.
Incompatible resumes (different target, start mode, archive ID, puzzle dataset
ID, pretrained checkpoint hash, anchor fraction/weights, architecture, caps,
etc.) are rejected before launching.

```sh
~/venv/bin/python az/experiment.py \
  --exp-dir az/data/tsume_anchor_smoke --runs D --seeds 1 --smoke --cpu --resume --iterations 2 \
  --d-model 32 --blocks 2 --heads 4 --workers 2 --games 4 \
  --sims 8 --batch 4 --train-steps 4 --train-batch 8 \
  --ply-cap 80 --game-plies 24 --skip-plies 0 \
  --archive-safe-games 100 --archive-attack-games 24 --archive-d-max 32 \
  --puzzle-constructed-families 24 --puzzle-constructed-reps 6 \
  --puzzle-max-len 5 --puzzle-nodes 25000 --puzzle-complete-nodes 15000 \
  --pretrain-steps 20 --pretrain-batch 16 --pretrain-warmup-steps 4 \
  --start-d0 4 --start-d-max 16 --start-ramp-iters 4
```

### 5.7 Full configurable GPU experiment (recommended staged order)

```sh
# 1. Build base archive, verified puzzles, and extended schema-v3 archive (see 5.2 above)

# 2. First wave: D and A on seed 1 (check whether the backward wave moves in D)
~/venv/bin/python az/experiment.py \
  --exp-dir az/data/exp_tsume \
  --start-archive az/data/exp_tsume/archive \
  --puzzle-dataset az/data/exp_tsume/puzzles \
  --runs D A --seeds 1 \
  --d-model 256 --blocks 6 --heads 8 \
  --workers 8 --games 8 --sims 128 --batch 16 \
  --train-steps 100 --train-batch 256 --max-positions 500000 \
  --pretrain-steps 500 --pretrain-batch 256 --pretrain-lr 1e-3 \
  --anchor-puzzle-fraction 0.05 --anchor-policy-weight 1.0 --anchor-value-weight 0.25 \
  --iterations 50 --ply-cap 1500 --game-plies 256 --value-game-cap 100 \
  --start-d0 8 --start-d-max 256 --start-ramp-iters 50 --init-start-prob 0.1 \
  --start-source-weights safe=0.5,attack=0.1,selfplay=0.25,puzzle=0.1,near_miss=0.05,uniform=0.0

# 3. Evaluate wave 1 and inspect safe_probe_pairs.csv, safe_probe.csv, and puzzle_metrics.csv
~/venv/bin/python az/measure_experiment.py \
  --exp-dir az/data/exp_tsume --eval-games 20 --eval-sims 128 --eval-batch 16 \
  --eval-mate-nodes 5000 --eval-probe-depth 3 --eval-probe-nodes 2000 \
  --heldout-start-pairs 8 --heldout-game-plies 256

# 4. Only if the wave moves in D: launch B, C, D-visited, D-initial (and extra seeds)
~/venv/bin/python az/experiment.py \
  --exp-dir az/data/exp_tsume \
  --start-archive az/data/exp_tsume/archive \
  --puzzle-dataset az/data/exp_tsume/puzzles \
  --runs B C D-visited D-initial --seeds 1 \
  --d-model 256 --blocks 6 --heads 8 \
  --workers 8 --games 8 --sims 128 --batch 16 \
  --train-steps 100 --train-batch 256 --max-positions 500000 \
  --pretrain-steps 500 --pretrain-batch 256 --pretrain-lr 1e-3 \
  --anchor-puzzle-fraction 0.05 --anchor-policy-weight 1.0 --anchor-value-weight 0.25 \
  --iterations 50 --ply-cap 1500 --game-plies 256 --value-game-cap 100 \
  --start-d0 8 --start-d-max 256 --start-ramp-iters 50 --init-start-prob 0.1 \
  --start-source-weights safe=0.5,attack=0.1,selfplay=0.25,puzzle=0.1,near_miss=0.05,uniform=0.0
```

### 5.8 Outputs produced by `az/measure_experiment.py`

Under `<exp-dir>/summary/` (or `<out-dir>/summary/` when `--out-dir DIR` is
given, with probe caches under `<out-dir>/probes/` and zero writes inside
`--exp-dir`):

- `summary.json` — full structured report (experiment metadata, separate archive
  and puzzle generation times, frozen opponent weight hash, primary `safe_probe`
  + `eval_probe` including both `safe_probe_auc_all_pairs` and legacy
  `safe_probe_auc_all`, raw-net puzzle metrics, per-seed accounting with
  pretraining cost charged to every pretrained run, aggregate mean/std/SEM,
  paired differences including `(D - C) - (B - A)`, self-play stats, vs-random
  and held-out-start strength matches)
- `runs_per_seed.csv` — per-seed accounting (games, plies, self-play +
  pretraining updates and elapsed time, W/D/L, truncation rate, decisive
  games/hour, archive/puzzle/weight hashes)
- `selfplay_by_iter.csv` — per-iteration decisive rate, ply-1 and $\le 3$-ply
  shares, truncation rate, mean/median plies, start-STM win split, frontier `D`
- `selfplay_by_source_distance.csv` — per-run breakdown by `(start_mode, source, distance)`
- `selfplay_pooled_by_source_distance.csv` — pooled breakdown across runs
- `safe_probe.csv` — primary held-out `safe`-mate distance probe per distance
  (28 distances in 14 odd/even pairs + `all`, including iter 0 and `mean_p_win`)
- `safe_probe_pairs.csv` — paired odd/even metrics (`pair`, `n_pos`, `n_neg`,
  `auc`, `ce`, `ce_pos`, `ce_neg`, `mean_p_win_pos`, `mean_p_win_neg`,
  `n_games_paired`, `paired_acc`) plus unweighted `all_pairs` mean
- `eval_probe.csv` — second distance probe from pooled decisive evaluation games
  (per distance + `all`, with `mean_p_win`)
- `eval_probe_pairs.csv` — paired odd/even metrics + `all_pairs` for the
  evaluation probe
- `puzzle_metrics.csv` — raw-network (no search) held-out puzzle WDL loss,
  policy top-1, policy mass, masked share, and near-miss `mean P(win)` at every
  checkpoint including iteration 0
- `uniform_probe.csv` — legacy uniform probe (written only with `--include-uniform-probe`)
- `strength.csv` — paired-color vs-random win rate, score, cap rate, mean plies
  for `solver=off` (primary) and `solver=on`
- `heldout_strength.csv` — paired-color matches from fixed held-out middlegame
  and endgame starts against one frozen opponent (default: seed-0 pretrained
  base model) for `solver=off` (primary) and `solver=on`
- `paired_differences.csv` — paired deltas (`B - A`, `D - C`, `C - A`, `D - B`,
  2×2 interaction `(D - C) - (B - A)`, `D - D-visited`, `D - D-initial`, plus
  Session 1 comparisons) with both `safe_probe_auc_all_pairs` and
  `safe_probe_auc_all`, and multi-seed std/SEM when available

---

## 6. Smoke Run Pipeline Check (Session 2 Tsume Pretraining & Puzzle Anchor)

> **Pipeline check only:** The numbers below come from a small 2-iteration CPU
> smoke run (`32 × 2 × 4` net, 8 sims, 16 games/run, 8 self-play updates, 20
> pretraining updates, `--ply-cap 80`, `--game-plies 24`, `D0=4`, `D_max=16`,
> `ramp=4`, seed 1, `az/data/tsume_anchor_smoke`). Treat them strictly as
> end-to-end pipeline verification, not scientific comparisons.

### Verified puzzle dataset, extended archive, and pretraining

- **Puzzle dataset** (`dataset_id=46ebaf683a80eb1c...`, 8.26 s): 73 verified
  supervised puzzles (58 train / 9 val / 6 eval; both `natural_safe` and
  `constructed`, wins and losses, 73 PVs replayed & 145 solution moves verified
  via `./daishogi batch`, zero split leakage) + 29 near-miss positions.
- **Extended schema-v3 archive** (`archive_id=b1e4e0a9271dc152...`, 2.55 s):
  34 games (`safe` + `attack`, 10 safe `d=1..3` proofs verified) + 48 standalone
  train-split starts (28 `puzzle` + 20 `near_miss` at `d=16`), 416 total entries
  verified OK.
- **Pretraining** (seed 1, `base=64e369eac96f...` → `pretrained=d7a02b43f800...`,
  20 steps, `batch=16`, `pw=1.0`, `vw=0.25`, 3.79 s):
  - Held-out `val` before: `wdl_loss=1.0164`, `policy_top1=0.0%`,
    `policy_mass=2.01%`, `near_miss_mean_p_win=0.3836`.
  - Held-out `val` after: `wdl_loss=0.5419`, `policy_top1=28.6%` (`66.7%`
    constructed, `100%` at `d=1`), `policy_mass=3.71%`,
    `near_miss_mean_p_win=0.7211`.

### Per-run summary (smoke, seed 1, 16 games / 8 self-play updates each)

`A` and `C` started from `base.pt` (`64e369eac96f...`) with `puzzle_fraction=0.0`;
`B`, `D`, `D-visited`, and `D-initial` all loaded the identical `pretrained.pt`
(`d7a02b43f800...`) with `puzzle_fraction=0.05` (`pw=1.0, vw=0.25`) and were
each charged the 20 pretraining updates / 3.79 s. All 6 runs passed weight-hash
audits, produced finite losses, updated weights, and completed `safe_probe`,
`eval_probe`, `puzzle_metrics`, vs-random strength, and held-out-start strength
against frozen `seed_1_pretrained` (`d7a02b43f800...`).

| Run | Init | Anchor | Target | Starts | Decisive | Total updates | Total time (s) | Val puzzle WDL loss (iter 2) | Near-miss P(win) (iter 2) |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `A` | random | 0% | `outcome` | `backward` | 11/16 (68.8%) | 8 | 41.1 | 0.9911 | 0.3939 |
| `B` | tsume | 5% | `outcome` | `backward` | 12/16 (75.0%) | 28 | 31.2 | 0.5423 | 0.7201 |
| `C` | random | 0% | `td-lambda` | `backward` | 11/16 (68.8%) | 8 | 39.3 | 0.9857 | 0.3926 |
| `D` | tsume | 5% | `td-lambda` | `backward` | 12/16 (75.0%) | 28 | 29.8 | 0.5472 | 0.7061 |
| `D-visited` | tsume | 5% | `td-lambda` | `visited` | 0/16 (0.0%) | 28 | 67.0 | 0.5474 | 0.7056 |
| `D-initial` | tsume | 5% | `td-lambda` | `initial` | 0/16 (0.0%) | 28 | 64.4 | 0.5473 | 0.7060 |

---

## 7. Prior Smoke Run Reference (Session 1b `safe` + `attack` Archive)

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
