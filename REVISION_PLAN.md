# Revision Plan — Professor Feedback Tracking

Tracks every item from the professor's feedback and follow-up call (verbatim/paraphrased notes
below), the action required for each, and current status. Updated live as work progresses —
this is the single source of truth for "did we miss anything from the professor."

## Status summary — written feedback

| # | Item | Status |
|---|------|--------|
| 1 | MM candidate threshold (1%) | **Done** |
| 2 | Noise cluster | **No action needed** (confirmation only) |
| 3 | Conference/journal targets | **No action needed** (informational) |
| 4a | AS spreads / correlation invalidity | **Done** |
| 4b | Quote-vs-market figure (bid/ask vs Fig. 8 style) | **Done** — figure built and written into Report 02 §8, recompiled and visually verified (caption corrected after review — the dollar-scale gap is subtle at full-day zoom, not "visibly wider" as first drafted) |
| 4c | Infinite-horizon AS variant (T → ∞) | **Done** — implemented, backtested, written into Report 02 §8.5 with table + figure, recompiled and visually verified |
| 4d | κ/A fit R² for SOL and ETH | **Done** |
| 5 | Adverse selection scope (flow toxicity out of scope) | **Done** |
| 6 | Report 03 encoder input frequency (high-freq LOB, not 30s) | **Running** — full corpus rebuild in progress (`lob_highfreq_full` tmux) |

## Status summary — follow-up call notes (see full section below)

| # | Item | Status |
|---|------|--------|
| C1 | Hourly episodes + rolling 72/24 train-test scheme | **In progress** — episode construction rewritten and restarted at hourly granularity |
| C2 | Disk/memory feasibility of high-frequency episode storage | **Contingent, not yet needed** — current 1s/day-level builds fit fine; only pursue non-persistent on-the-fly construction if that changes |
| C3 | Storage format (parquet/zarr) | **No action needed** — already on parquet, working fine |
| C4 | AS infinite-horizon | **Done** (professor's note was a status ack, not new work) |
| C5 | Swap/OOM monitoring | **Ongoing** — see Infrastructure Status below |
| C6 | Time-of-day feature encoding + ablation | **Not started** — downstream of RL training, noted for the state-encoding design |
| C7 | Start with CQL | **No action needed** — already the plan (Report 02 §5) |

**2026-08-27 overnight incident**: two background AS-benchmark jobs (finite rerun + infinite
variant) were silently killed when the harness process restarted overnight, with no completion
record. Separately, `lob_highfreq_full` died within its first minute on 2026-08-26 with no error
in its log and sat idle for ~21.5 hours before being noticed. All were relaunched via tmux
(survives harness restarts; Bash-background does not) and have since completed or are progressing
normally.

---

## Infrastructure status (live)

This is a heavily shared machine (128 cores, 251GB RAM, ~960 other users). Per the call notes'
explicit "check swap not full — don't OOM" instruction: swap usage has been climbing (0GB → 80GB
used over the course of today's jobs) but has stayed well short of full (255GB total, 175GB+ free
at every check so far). The single largest memory consumer observed is **another user's process**
(`carlo`, ~134GB RSS running `08_run_behaviour_modelling.py`) — not one of ours, and outside our
control; our own jobs' combined footprint has stayed in the 30-60GB range. No OOM has occurred.
Will keep checking `free -h` at each status check and flag immediately if swap gets tight.

---

## 1. MM candidate threshold

> "even thresholding at 1% you would still have 169 candidates, 600 million orders and 8.4
> million trades. That's a decent sample size anyways."

**Status: Done.** `mm_scoring.py` rerun at 1%: 169 rows (BTC 66/ETH 55/SOL 48), 100 distinct
addresses — matches the professor's cited numbers exactly. Cascaded through
`mm_floor_justification.py`, `mm_cluster_recheck.py` (also fixed a hardcoded "top 3%" label bug),
`mm_quantile_composition.py`, and Reports 00/01/02 text/tables/captions (swept for every stale
507/338/"top-3%" reference; a residual "106 of the 338" bug in Report 00's Cross-Coin Consistency
section was caught during a later verification pass and fixed to "44 of the 100", recomputed
directly from the candidate CSV).

## 2. Noise cluster

> "no issue with keeping the noise cluster"

**Status: No action needed.**

## 3. Conference / journal targets

> "ICAIF and AIFin deadlines have just passed... CAAW will probably announce in October and
> deadline should be January... Journals like QF, Annals of Operations Research, and Journal of
> Banking and Finance are also possible targets."

**Status: No action needed right now.** Worth remembering near submission time: CAAW (January) is
the nearest realistic full-paper deadline; ICAIF workshops (Sept-Oct) are a lower-stakes option
without a formal publication; QF/AOR/JBF as journal fallbacks.

## 4. AS benchmark implementation

### 4a. Correlation invalid on nonstationary series — Done
`as_vs_real_mm_spread.py` no longer displays the correlation number; Report 02 §8 explains the
Granger–Newbold spurious-correlation risk instead.

### 4b. Quote-vs-market figure — Done, needs report write-up

Built `as_quotes_vs_market.py` (fixed a lot-size bug during review: it was calling the backtest
without `lot_size`, silently defaulting to BTC's 0.01 for ETH and SOL too, which would have
understated their inventory accumulation and skewed the reservation price incorrectly). Produces
`figures/order_flow/15_as_quotes_vs_market.png` — AS's own quoted bid/ask price levels against
real best bid/ask, BTC 2025-12-17 / ETH 2025-12-10 / SOL 2025-12-09, Report 00 Fig. 8 style.
**Next**: add this figure + a paragraph to Report 02 §8, recompile.

### 4c. Infinite-horizon AS variant — Done, results in hand, needs write-up

Implemented per Guéant, Lehalle & Fernandez-Tapia (2013) Proposition 3 (`papers/Dealing with the
Inventory Risk.pdf`), verified sign convention directly from the paper's model-setup section.
`as_benchmark_infinite_full.py` backtests it against the same test days as the finite model, using
identical A/k/γ inputs. **Real result, genuinely striking**:

| Coin | Finite spread | Infinite spread | Finite equity | Infinite equity | Finite profitable | Infinite profitable |
|---|---|---|---|---|---|---|
| BTC | $116.64 | $13.19 | +$37.27 | **−$479.04** | 50% | 0% |
| ETH | $3.40 | $0.67 | −$21.72 | **−$826.75** | 16.7% | 0% |
| SOL | $0.22 | $0.036 | −$68.21 | **−$537.39** | 0% | 16.7% |

The infinite-horizon model quotes far tighter (no end-of-day inventory-risk widening term) and
gets severely adversely selected on every coin, losing far more than the finite model everywhere.
This is a genuine, reportable finding, not a bug: the finite model's "arbitrary" day-boundary
widening is doing real protective work against adverse selection that the theoretically more
principled infinite-horizon model cannot replicate, since its spread depends only on current
inventory and structural parameters, never on time-to-close. **Next**: write this up in Report 02
§8 as a direct comparison (table above + `figures/order_flow/16_as_finite_vs_infinite.png`,
already generated), framed as a real finding rather than an implementation gap.

**Note**: both 4b and 4c used the just-recalibrated η values (169-candidate set): BTC 2.666e-05,
ETH 3.281e-04, SOL 9.761e-03 (all higher than the old 507-candidate values, since the tighter
candidate set drops noisier, tighter-quoting addresses that pulled the old median down). The
finite-horizon backtest table in Report 02 §8 also needs updating with these new numbers (shown
in the table above as "Finite").

### 4d. κ/A fit R² for SOL and ETH — Done
R²=0.856 (BTC), 0.968 (ETH), 0.987 (SOL) — added to Report 02 §8. BTC is actually the weakest fit,
opposite of what the professor guessed — worth mentioning back to him.

## 5. Adverse selection scope — Done

Report 02 Limitations bullet reframed from apologetic TODO to a stated scope decision, per "it's
fine if AS loses money!"

## 6. Report 03 encoder input frequency

> "...you actually have the book diff data from which you should be able to reconstruct the order
> book states with arbitrary precision... Notice that you have a natural timescale which is block
> time (approx 70 milliseconds or 1 second)..."

**Status: Running.** `lob_reconstruction_highfreq.py` builds the 16-day × 3-coin corpus at 1s
resolution (measured practical ceiling — true block-time ~70-100ms would take ~9-10 days
single-threaded, infeasible). **Parallelized today**: originally a plain sequential loop (unlike
`episode_construction_full.py`, which already used `ProcessPoolExecutor`) — rewrote it the same
way (`--workers` flag, quiet per-worker tqdm to avoid garbled parallel log output). Running with
4 workers in `lob_highfreq_full` tmux; progressing much faster than the original single-threaded
estimate (many of the 16 days are low-volume weekend/festival days, cheaper than the profiled
busy-day extrapolation suggested) — see live ETA in chat, revised down from ~2 days to same-day.
**Once complete**: retrain the encoder, rewrite Report 03 §2 against both the 30s baseline and
Attn-LOB's published numbers.

---

## Follow-up call notes — full detail

### C1. Hourly episodes + rolling 72/24 train-test scheme

> "70ms if we use hours not days for episodes... problem of too few testing windows, flip by using
> 72 episodes (3 days), test next 24 - intraweek seasonality - 15000 episodes"

**Reading**: Report 02's existing Limitations already flag "test week cannot validate cross-regime
generalization" (only 4 fixed test days, all low-vol-tercile). The fix: redefine an **episode as
one hour** (not one full trading day — "72 episodes = 3 days" only works out to 24 episodes/day),
then use a **rolling walk-forward split**: train on a window of 72 one-hour episodes (3 days),
test on the next 24 (1 day), slide forward through the whole clean-day universe. This multiplies
the number of test windows dramatically (every day becomes a test fold against the 3 days before
it) and lets the model be evaluated across the full range of volatility regimes and days of the
week, addressing both the too-few-test-windows problem and giving a direct intraweek-seasonality
read.

**Uncertainty flagged, not yet resolved**: the "~15,000 episodes" figure doesn't fall out cleanly
from any candidate-universe count I can derive up front (169 candidate-coin rows × ~24h/day ×
various day-counts all overshoot or undershoot 15,000 depending on assumptions about which
candidates/days are included). Rather than guess the intended universe, the plan is to build the
actual hourly episode table and report the real count — if it's far from ~15,000, that's worth
raising with the professor directly rather than reverse-engineering his exact assumption.

**Status: In progress.** This directly affects `episode_construction_full.py`, which was already
69/93 (date, coin) pairs into a **day-level** build when this call note was reviewed. Decision
(user confirmed): stop the day-level run now rather than let it finish, since it would be
producing the wrong artifact. Rewrote the script:
- Market-state features (mid, recent_vol, recent_return, vol_regime) stay computed continuously
  across the whole day — their rolling look-back windows need continuity across hour boundaries.
- Agent-owned accumulated state (inventory, and everything derived from it: holding_pnl,
  inventory_cost, reward) now resets at each hour boundary via `groupby(hour_block)`, since each
  hour is its own independent episode with a flat starting position — the same convention the old
  day-level design already used at day boundaries, just applied one level finer.
- Added an `episode_id` column (`address|coin|date|hHH`) so a downstream replay-buffer loader can
  chunk correctly.
- Row count and per-day-coin compute cost are unchanged (same tick grid, same `TICK_S`); this is a
  bookkeeping change, not a new data-volume cost.
- Sanity-checked via `--profile-one-day` (2025-12-15, BTC): logic verified correct (inventory and
  `time_in_episode_s` both reset cleanly at every hour boundary), producing 1,512 distinct
  `episode_id` values from 63 active candidates over 24 hours — exactly 63 × 24, confirming one
  episode per candidate per active hour.

**⚠ Flagging before the full rebuild, not launching it yet**: scaling that count up (93 day-coin
pairs × ~55 avg candidates × 24 hours) projects to roughly **120,000 episodes total** — about 8×
the professor's "~15,000" figure, not a rounding-level mismatch. Rather than guess which
narrower universe he had in mind (fewer candidates? a per-coin rather than per-candidate episode?
restricted to a shorter date range?), this needs a decision before spending the compute on the
full rebuild: run the full 93-pair build as designed (per-candidate hourly episodes) and reconcile
the count with him afterward, or narrow the definition now to target ~15,000 directly. Not yet
launched pending that call.

### C2. Disk/memory feasibility of high-frequency episode storage

> "run out of disk space? non-persistent, build one episode, replay buffer... try on a single run
> - memory, try 70ms or 1s - investigate... only if data is too large to handle in memory or on
> disk"

**Reading**: a contingency, not an immediate instruction — if a future push to true block-time
(70ms) resolution for episodes (as opposed to just the encoder's LOB snapshots, item 6) makes
persisted storage impractical, build episodes on-the-fly directly into the RL replay buffer
without writing them to disk first. **Status: not needed yet** — current 1s-resolution LOB
snapshots and day/hour-level episode tables have measured, manageable disk and memory footprints
(single-digit GB per day-coin). Revisit only if a genuine 70ms episode build is attempted and
actually hits a disk/memory wall — per the professor's own conditional ("only if").

### C3. Storage format (parquet/zarr)

**Reading**: use a storage format that's fast to read/write and flexible to load incrementally.
**Status: no action needed** — already using parquet throughout (episodes, LOB snapshots), which
is already columnar and fast; zarr would matter more for dense N-dimensional array data, not the
row-oriented tables used here. Revisit only if a specific read/write bottleneck actually appears.

### C4. AS infinite-horizon — status acknowledgement

The call note "AS with infinite horizon - running now" reflects the state at the time of the
call, not new instruction. Superseded — see item 4c above, now done with results in hand.

### C5. Swap/OOM monitoring

> "check swap not full - don't OOM"

**Status: ongoing**, see Infrastructure Status section above. No OOM so far; will keep checking.

### C6. Time-of-day feature + ablation

> "Have a time slice feature, encode time of day - ablation study, intraday seasonality"

**Reading**: `episode_construction_full.py` already emits raw `hour` and `dow` integer columns.
The call note wants a proper **cyclical encoding** (e.g. sin/cos of hour-of-day) as an RL state
feature, tied to Report 01's intraday-periodicity finding, plus an ablation comparing the trained
agent with and without this feature. **Status: not started** — this is a feature-encoding
decision for the RL training pipeline itself (Report 02 §4/State design), not the raw episode
table, so it doesn't require touching `episode_construction_full.py` again; it can be applied as
a transform when episodes are loaded for training. Genuinely blocked on RL training starting.

### C7. Start with CQL

> "Start with CQL - see where we are"

**Status: no action needed** — already the plan (Report 02 §5, Algorithm Choice). Reads as
confirmation to get a first baseline result before iterating further, not new guidance.

---

## Currently running (tmux)

| Session | Job | Feeds into |
|---|---|---|
| `lob_highfreq_full` | Full 16-day × 3-coin LOB rebuild at 1s resolution, 4 parallel workers | Item 6, encoder retrain |
| `episode_construction_full` | **Paused** — awaiting the ~15,000 vs ~120,000 episode-count reconciliation above before relaunching | Item C1, all RL training work |

`as_benchmark_1pct` (finite + infinite chain) and `as_quotes_fig` have both **finished**, and
their results are now written into Report 02 §8 (items 4b/4c), recompiled and visually verified.

**Also caught during this verification pass, not yet fixed (out of scope for items 1-2)**:
Report 02's Limitations section (§9) has two bullets that read as stale — "CNN/attention encoder
pretraining is not yet run" and "Full-scale dataset construction is unrun" — both apparently
predating the encoder pretraining and dataset-construction work done earlier in this revision
cycle. Needs a check against the actual current state and a rewrite once the episode-construction
question above is resolved.

---

## Downstream Report 03 todo list

1. ~~Fold 4b/4c into Report 02 §8, recompile~~ — **done**.
1b. Fix the two stale Limitations bullets found during that pass (encoder pretraining, dataset
   construction) — not yet done.
2. Resolve the ~15,000 vs ~120,000 episode-count question, then relaunch
   `episode_construction_full.py` at hourly granularity (item C1), then implement the
   72-train/24-test rolling walk-forward split as a new step.
3. Add cyclical time-of-day feature + ablation (item C6) to the state design once training starts.
4. **RL Agent Training**
   - 4.1 Primary agent (AMM-ORL design): CQL (item C7), full state/action/reward, encoder
     embeddings from the high-frequency-retrained encoder (item 6) once available.
   - 4.2 Secondary agent (handcrafted-feature benchmark): same algorithm/reward, handcrafted
     state (spread, order-book imbalance, recent mid-price move, volatility), per Spooner et al.
     (AAMAS 2018). Isolates whether the learned encoder helps.
5. **Rolling walk-forward evaluation** — primary vs. secondary vs. AS benchmark (finite +
   infinite), across all rolling test folds, not just one fixed test week.
6. **Volatility-Regime Behaviour** — now directly testable across regimes given the rolling
   split's much broader day coverage (supersedes the old single-fixed-test-week limitation).
7. **Synthesis** — connects back to Report 00 (does the trained policy resemble real identified
   market makers' behaviour) and Report 01 (does it exploit the regimes characterized there).
8. **Limitations** — carried-forward and new limitations, same pattern as Reports 00-02.
