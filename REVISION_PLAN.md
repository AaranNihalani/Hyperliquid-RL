# Revision Plan — Professor Feedback Tracking

Tracks every item from the professor's feedback and follow-up call (verbatim/paraphrased notes
below), the action required for each, and current status. Updated live as work progresses —
this is the single source of truth for "did we miss anything from the professor."

## Dependency graph: current state → all reports finished

Green = done. Amber = actionable now. White = blocked, waiting on something above it.

```mermaid
graph TD
    A["[A] Verify episode-construction rewrite"] --> C["[C] Full episode build<br/>19 clean days × 3 coins, hourly, 70ms<br/>+ recent_intensity feature"]
    B["[B] Retrain encoder on 1s corpus"] --> D["[D] Write Report 03 §2<br/>encoder results vs. 30s baseline + Attn-LOB"]
    B --> R["[R] Resolution bridge<br/>encoder embedding refreshed 1/sec, held across 70ms ticks"]
    C --> E["[E] 72-train / 24-test<br/>rolling walk-forward split"]
    E --> F["[F] Rewrite Report 02 §2/§3/§6.2<br/>Episode Definition, Rolling Window, Split"]
    E --> G["[G] Calendar feature: one-hot<br/>hour/day-of-week + intensity feature"]
    E --> P["[P] Encoder-as-standalone benchmark<br/>encoder signal skews AS reservation price"]
    B --> P

    D --> H["[H] RL training — primary<br/>CQL + encoder embeddings"]
    G --> H
    R --> H
    G --> I["[I] RL training — secondary<br/>handcrafted-feature benchmark"]

    H --> J["[J] Rolling walk-forward evaluation<br/>primary vs. secondary vs. AS vs. encoder-standalone"]
    I --> J
    P --> J

    J --> K["[K] Volatility-regime behaviour section"]
    K --> L["[L] Synthesis<br/>ties back to Report 00/01 findings"]
    L --> M["[M] Limitations — Report 03"]
    F --> N
    M --> N["[N] Assemble + compile Report 03 in full"]
    N --> O["[O] ALL REPORTS FINISHED"]

    classDef done fill:#d9f2e3,stroke:#4c9a6a,stroke-width:1.5px,color:#1a1a1a;
    classDef actionable fill:#fdecc8,stroke:#d9a441,stroke-width:1.5px,color:#1a1a1a;
    classDef todo fill:#f5f5f5,stroke:#b0b0b0,stroke-width:1px,color:#1a1a1a;
    classDef blocked fill:#f8d7da,stroke:#c0392b,stroke-width:1.5px,color:#1a1a1a;

    class A,B,C,D,E,F,G,R done;
    class P actionable;
    class H blocked;
    class I,J,K,L,M,N,O todo;
```

Reports 00 and 01 are already done and are not on this graph — re-verified with a fresh
stale-reference sweep, no open items against either. **`[H]` is marked red/blocked, not just
"todo"**: see the data-coverage gap below — it isn't just waiting for prerequisites, it has a
real open problem to resolve first.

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
| 6 | Report 03 encoder input frequency (high-freq LOB, not 30s) | **Done** — retrained, 66.43% balanced accuracy (was 43.6%), checkpoint saved. Report 03 §2 write-up still to do ([D]) |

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

**Units mismatch resolved (not an 8x error)**: the ~120,000 figure was the WHOLE corpus's total
episode count; the professor's "~15,000" describes one ROLLING TRAINING WINDOW's episode count
("48 hours × 100 candidates × 3 coins ≈ 15,000" — confirmed directly). Once the rolling 72/24
split (item E) slices the full corpus into windows, each window naturally lands near that ~15K
scale. No design conflict.

**Day-universe bug found and fixed**: `episode_construction_full.py` was building on all 31 raw
calendar days (93 pairs), including weekends and the 3 festival days Report 01 explicitly
excludes elsewhere for data-quality reasons. Fixed to use Report 01's actual 19-day clean weekday
list (57 pairs) — also gives the rolling scheme proper day-of-week coverage for the
intraweek-seasonality goal.

**Tick resolution gap found and fixed**: the hourly redesign above only changed the episode
*boundary* (1 hour vs. 1 day) but left the internal sampling at the old 30s `tick_freq_s`.
Per direct confirmation ("RL should be 70ms, it is replicating traders who are high frequency"),
`process_day_coin` now takes a configurable `--tick-ms` and defaults to nothing (must be passed).

**Memory blowup found and fixed**: a `--profile-one-hour --tick-ms 70` test (BTC, one hour, 63
candidates) measured **16.4GB peak RSS** and 30MB on disk. Disk is a non-issue (full 57-pair
corpus ≈ 41GB against 11TB free). Memory is not: the original day-level design held every
candidate's full-day array in memory before writing once at the end, which would extrapolate to
~394GB for a single (date, coin) pair at 70ms — far over this machine's 251GB RAM, regardless of
worker count. Fixed by rewriting `process_day_coin` to write each hour's data to its own parquet
file (via `pyarrow.parquet.ParquetWriter`) as soon as one candidate's hour-slice is ready, instead
of accumulating the whole day across all candidates first. `episodes_full.parquet`'s final
concat/save was removed for the same reason — downstream training code reads the many small
per-(date, coin, hour) files directly instead.

**Status: verification running now** (`episode_profile_check` tmux, launched 07:11 2026-08-29) —
re-running the same 70ms/1hr profile against the rewritten code to confirm correctness and check
the real peak-memory number (expected near the ~16GB/hour figure, not the old ~394GB/day
extrapolation). Once confirmed, launch the full 57-pair build (19 clean days × 3 coins, hourly
episodes, 70ms ticks).

### C2. Disk/memory feasibility of high-frequency episode storage

> "run out of disk space? non-persistent, build one episode, replay buffer... try on a single run
> - memory, try 70ms or 1s - investigate... only if data is too large to handle in memory or on
> disk"

**Reading**: a contingency — if a push to true block-time (70ms) resolution for episodes makes
persisted storage impractical, build episodes on-the-fly directly into the replay buffer instead
of writing them to disk first. **Status: contingency triggered, resolved differently than
predicted.** A `--profile-one-hour --tick-ms 70` test found the wall was memory, not disk (disk
was a non-issue at 30MB/hour ≈ 41GB for the whole corpus). Rather than go all the way to
non-persistent replay-buffer construction, a lighter fix sufficed: write per-hour files
incrementally instead of holding a full day in memory (see item C1's status). Persisted files are
kept; the "only if too large" condition was met for the old architecture, not for storage itself.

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

## Currently running / done (tmux)

| Session | Job | Graph node | Status |
|---|---|---|---|
| `episode_profile_day` | Full 24h memory profile at 70ms (BTC, 2025-12-15) | [A] | ✅ **Done** |
| `episode_build_full` | Full episode build, 19 clean days × 3 coins, hourly, 70ms, 6 workers | [C] | ✅ **Done** |
| `encoder_retrain_highfreq` | Retraining the encoder on the 1s corpus, GPU | [B] | ✅ **Done** |

**[A] result: the per-hour-file memory fix is confirmed working.** Full 24-hour run, BTC,
70ms, all candidates: 24.5 min wall clock, exit 0, **peak RSS 19.1GB** (bounded, not the
old ~394GB/day extrapolation), 77.76M rows across 24 hour-files.

**[C] result — the full RL episode corpus exists.** Launched by the user directly (14:12:59
2026-08-29, avoiding the infrastructure issue below), completed in ~2h40min (much faster than the
~4h estimate): **57/57 (date, coin) pairs, 3,678,172,280 rows across 1,368 per-hour parquet
files** in `data/processed/episodes/`. This is the input for [E] (rolling walk-forward split).

**[B] result — encoder retraining finished successfully, via its own normal early stopping,
not killed.** Also launched by the user directly (14:15:10 2026-08-29). Stopped itself cleanly
at epoch 15 when `early_stop_patience=5` triggered (5 epochs with no val-balanced-accuracy
improvement) — this is the intended, designed behavior, not a crash; the tmux session then closed
itself as expected once the script's `run()` returned. **Final result: best val balanced accuracy
= 0.6643 at epoch 10** (per-class recall: down=0.790, flat=0.446, up=0.756), checkpoint saved to
`experiments/20260829_141510_lob_encoder_pretrain/encoder_best.pt`. Against the old 30-second-
resolution encoder's 43.6%, this is a genuine ~23-point improvement — strong, complete support
for the professor's frequency critique, ready to write up in Report 03 §2 ([D]).

**Infrastructure incident — root cause found on the SECOND recurrence, not the first.**
Both jobs died silently twice before landing correctly:
- **First diagnosis (incomplete)**: `loginctl show-user aaran` showed `Linger=no`. Enabling it
  (`loginctl enable-linger aaran`) seemed right but wasn't the full story — both jobs died again
  a third time (~3.5h later) despite `Linger=yes` holding throughout.
- **Actual root cause**: this harness's own shell lives in a specific login-session cgroup
  (`session-<N>.scope` under `/user.slice/user-1008.slice/`), not under the persistent
  `user@1008.service`. Sessions were observed cycling (two different session IDs seen within
  hours, both later gone). `KillUserProcesses` tears down everything in a session's own scope
  when that specific session ends — regardless of linger, which only stops the user *manager*
  (`user@1008.service`) from being torn down when *all* sessions end. Any tmux server started
  as a plain child of the current session dies when that session cycles, linger or not.
- **Actual fix, verified**: launch the tmux server via `systemd-run --user --scope --unit=<name>
  tmux new-session -d -s <name> '<command>'` instead of a bare `tmux new -d -s <name> '<command>'`.
  Confirmed via `/proc/<tmux-server-pid>/cgroup`: this places the server under
  `user@1008.service/app.slice/<unit>.scope` (persistent) rather than the session scope
  (ephemeral). This is now the standard launch pattern for any long-running detached job in this
  project going forward, not just these two.

**Two separate real code bugs were also found and fixed along the way** (not infrastructure):
1. The `--profile-one-hour` test used to first "verify" the per-hour-file memory fix couldn't
   actually test it — a single-hour test structurally cannot exercise a multi-hour accumulation
   bug. Peak RSS came back unchanged (16.4GB) because the test never touched the code path it was
   meant to check. Replaced with `--profile-one-day` (full 24h), which could actually confirm it
   (see [A]'s result above).
2. The encoder's `load_day_coin` dropped only the first tick (correct at the old 30s resolution,
   where the book always fully populates in one tick). At 1s resolution, ETH and SOL sometimes
   need two ticks -- the surviving NaN in row 1 silently poisoned `size_scaler_stats`'s mean/std
   to NaN, and the first relaunch attempt ran ~20 minutes on the GPU with `train_loss=nan` before
   being caught. Fixed by trimming to the actual first fully-populated row instead of a fixed
   count, plus made `size_scaler_stats` NaN-robust (`nanmean`/`nanstd`) as a backstop. Verified
   against real data (zero NaNs, correct scaler values for all 3 coins) before relaunching.

**Finished**: `lob_highfreq_full` (48/48 files, all present), `as_benchmark_1pct` (finite +
infinite chain), `as_quotes_fig` — all three folded into Report 02 §8 already. Report 02's
Limitations bullet on encoder pretraining was fixed (was stale, is now accurate); the
dataset-construction bullet was checked and is still accurate as originally written, not stale —
no fix needed there.

---

## [F] and the 4-report continuity pass

[F]'s literal scope (§2/§3/§6.2) expanded once the rewrite made other sections inconsistent —
fixing those was necessary to keep the report internally defensible, not optional polish:

- **§6.3 rewritten** ("Volatility Regime and the Test Week" → "...Across the Final-Evaluation
  Folds"): the old section's entire premise (a single homogeneous low-vol test week) is resolved
  by the rolling split, with real numbers — final-evaluation folds 10-15 (test days 2025-12-18,
  19, 22, 23, 26, 29) span 1 high/1 medium/4 low across all three coins, an improvement over the
  old design's complete absence of medium/high-vol test days even though the final-evaluation
  slice still skews low.
  *(Corrected 2026-08-30: an earlier version of this bullet and of §6.3 itself hand-derived the
  wrong 6 calendar days for folds 10-15 — off by one fold position vs. the real
  `rolling_fold_manifest.parquet` — and reported "2 high/1 med/3 low." Re-verified directly
  against the manifest; both this bullet and the report are now fixed.)*
- **New leakage finding**: the rolling split's earliest folds (0-4) overlap the encoder's own
  pretraining days (2025-12-01-05) — fold 0's test day is literally an encoder training day.
  Resolved by excluding folds 0-4 from all reported RL results (11 clean folds remain: 5-9 for
  hyperparameter validation, test days 2025-12-11/12/15/16/17; 10-15 for final evaluation, test
  days 2025-12-18/19/22/23/26/29) — a real methodological decision, not a formality, documented
  in §6.2 and as a new Limitations bullet.
- **§7.2 rewritten**: "Full-scale construction: scoped, not run" → "Full-scale construction,"
  since [C] completed it (3.68B rows, 1,368 files) — the old text was simply false once C landed.
- **§7.3 fixed**: still described the encoder's LOB corpus at the *old* 30-second/5-day scale
  (43,185 ticks, 15 pairs) — a direct factual contradiction against Report 03 §2's now-current
  1-second/16-day numbers, in the same document family describing the same corpus. Replaced with
  a cross-reference to Report 03 §2 rather than a second, competing set of numbers.
- **Two more Limitations bullets fixed**: "dataset construction is unrun" (done, per above) and
  "test week is short" (no longer a single week) replaced with an accurate description of the
  fold-overlap cost and the final-evaluation folds' calendar clustering.
- **Callback-language cleanup**: found and rewrote 4 instances of "an earlier version of this
  design..." / "an earlier pass of this analysis..." introduced during this same rewrite —
  direct violations of the standing no-callback-language rule, caught on self-review before
  being reported as done.
- **Cross-report fix in Report 01**: its own Limitations section cited the AS benchmark's *old*
  headline number ("profitable on 5 of 6 BTC test days") — stale since Report 02's η
  recalibration (item 4b/4c) changed this to 3 of 6. Fixed to match.
- **Verified**: all four reports recompile cleanly, zero undefined LaTeX references anywhere,
  no remaining stale AS-benchmark numbers, encoder-result numbers appear only in Report 03 (not
  duplicated/drifted elsewhere), 169/100 candidate counts consistent across all four reports.

## [R] Resolution bridge — done and verified; data gap found, decision made, being closed

Built `src/agents/encoder_bridge.py`: loads the frozen encoder checkpoint, recomputes the exact
size-normalization scaler from the fixed `threshold_reference_days` (not saved alongside the
checkpoint, so must be recomputed identically rather than guessed), computes one embedding per
second from that second's own 28-tick lookback window, and broadcasts it across the ~14
intervening 70ms RL ticks. Verified end-to-end on real data (BTC 2025-12-01): confirmed identical
across all ticks within one second, confirmed it changes at the next second boundary, confirmed a
clean `FileNotFoundError` (not a silent fallback) when asked for a day with no 1-second LOB data.

**That last check surfaced the real problem.** The 1-second LOB data needed to compute encoder
embeddings only existed for the encoder's own 16 pretrain/val days, plus the 6 days being built
for `[P]`'s evaluation. Checked directly against the 19-day RL clean universe: **8 of 19 days had
no 1-second LOB data at all — 2025-12-08, 09, 10, 11, 12, 15, 16, 29 — almost exactly the
hyperparameter-validation fold territory (folds 5-9's real test days per the manifest: 11, 12, 15,
16, 17, plus 08/09/10 from folds 5-9's train windows, plus 29 from fold 15's window)**. The
primary RL agent could not compute encoder embeddings for most of its own hyperparameter-
validation folds as things stood.

**Decision made (option (a) below, approved): build 1-second LOB data for all 8 remaining days.**
`lob_remaining_days` (tmux, started 2026-08-30 11:54:59, dates 2025-12-08/09/10/11/12/15/16/29)
is running now alongside `lob_p_days` (the original 6-day `[P]` build, dates 2025-12-17/18/19/
22/23/26). Once both finish, all 19 RL clean-universe days will have 1-second LOB coverage and
`[H]` is fully unblocked on this axis. Options considered and not taken:
- (b) Restrict hyperparameter validation to only the folds with coverage — rejected, needlessly
  weakens validation when the missing data is straightforward to build.
- (c) A fallback embedding (e.g. nearest available day's average) for uncovered days — rejected,
  weakest option, would need strong justification neither offered nor needed here.

*(Note, 2026-08-30: the fold-day list above was originally hand-derived and wrong — off by one
fold position (see the `[F]` correction above for the parallel Report 02 fix). Re-verified
directly against `data/processed/rolling_fold_manifest.parquet`; the real folds 5-9 test days are
11/12/15/16/17, and the real folds 10-15 test days are 18/19/22/23/26/29. The 8-day gap list
itself — 08/09/10/11/12/15/16/29 — was independently checked against the manifest and was already
correct; only the fold-label prose describing *why* those 8 days matter needed fixing.)*

## [P] Encoder-as-standalone benchmark — script drafted, blocked on the new LOB data

Built `src/research/benchmark/as_encoder_signal.py`: skews the existing finite-horizon AS model's
reservation price by `kappa * signal * sigma`, where `signal` is a small logistic-regression
probe's output (`P(up) - P(down)`, collapsing "flat" out) fit on top of the frozen encoder's own
embeddings -- a second thing that had to be resolved along the way: the saved encoder checkpoint
is backbone-only (the classification head was discarded after pretraining, by design, since the
RL agent only ever needs embeddings, not predictions), so `[P]` needed its own small probe rather
than reusing a saved head that doesn't exist. Reuses the exact same A/k/eta as the finite AS
variant already in Report 02 §8, sweeps `kappa` over [0, 0.5, 1, 2] (0 reproduces the finite model
exactly, as a sanity check). Event-driven (recomputes on every real trade, matching every other
AS variant), not tied to the RL episode's 70ms ticks -- a simple as-of lookup against the most
recent 1-second embedding, not the `[R]` broadcast logic (a different problem for a fixed-rate
consumer). Verified the module imports and loads cleanly; cannot run the actual backtest until
the new LOB days (`lob_p_days` tmux, in progress) finish.

Evaluates on the real final-evaluation fold days for every coin — 2025-12-18, 19, 22, 23, 26, 29
— matching how the finite/infinite AS variants already evaluate (6 shared test days per coin).
*(Note, 2026-08-30: an earlier draft of this script's `EVAL_DAYS` mapped one wrong day per coin —
including 2025-12-17, which is actually a hyperparameter-validation-fold day, not final-eval — a
symptom of the same fold-numbering bug. Fixed to loop over the correct shared 6-day set for all
three coins.)*

## Hyperparameters — confirmed as-is, no changes

Network size `[64,64,64,64]`, batch size 256, learning rate 3e-4, gamma 0.999, CQL alpha 5.0 all
stay at their CreditRL-precedent values already in the reports and config. `reward_dampening_eta`
(0.99, AMM-ORL's own value) and `open_close_weight` (1.0, matching AMM-ORL's own formula exactly)
added to `configs/base.yaml` -- previously claimed in Report 02's text but not actually present
in config; fixed both the code and the text to agree.

## Immediately actionable right now

- Nothing new is actionable until the three running jobs finish: `episode_build_full_v2`
  (adding `recent_intensity`), `lob_p_days` (6 days for `[P]`'s evaluation), and
  `lob_remaining_days` (the 8 gap-closing days for `[H]`, per the decision above).
- `[P]`'s actual backtest becomes runnable the moment `lob_p_days` finishes.
- `[H]` becomes fully unblocked on the data-coverage axis the moment `lob_remaining_days`
  finishes (still separately gated on the RL training code itself, which hasn't been built yet).

## Downstream todo list (matches the dependency graph above)

| Node | Item | Status |
|---|---|---|
| A | Verify episode-construction rewrite | ✅ **Done** — 19.1GB peak RSS confirmed |
| B | Retrain encoder on 1s corpus | ✅ **Done** — 66.43% balanced accuracy (was 43.6%) |
| C | Launch full episode build (19 clean days × 3 coins, hourly, 70ms) | 🟡 **Rebuilding** (`episode_build_full_v2`, adding `recent_intensity`) |
| D | Write Report 03 §2 (encoder results vs. 30s baseline + Attn-LOB) | ✅ **Done** — rewritten, compiled, visually verified |
| E | Implement 72-train/24-test rolling walk-forward split | ✅ **Done** — 16 folds, `data/processed/rolling_fold_manifest.parquet` |
| F | Rewrite Report 02 §2/§3/§6.2 (Episode Definition, Rolling Window, Split) | ✅ **Done** — plus a full 4-report continuity pass. Awaiting your review. |
| G | Calendar feature: one-hot hour/day-of-week + intensity feature | ✅ **Done** — `src/agents/features.py` verified; the *ablation* half is still blocked on `[H]` existing |
| R | Resolution bridge (encoder embedding, 1s refresh / 70ms hold) | ✅ **Done, verified** — but see the data-coverage gap above |
| P | Encoder-as-standalone benchmark | 🟡 **Script done, blocked on `lob_p_days`** |
| H | RL training — primary (CQL + encoder) | 🔴 **Blocked** — data-coverage decision made (build all 8 gap days), `lob_remaining_days` running; still needs the training code itself once data lands |
| I | RL training — secondary (handcrafted-feature benchmark) | Blocked on G's ablation design (feature itself is ready) |
| J | Rolling walk-forward evaluation vs. AS benchmark (finite + infinite + encoder-standalone) | Blocked on H, I, P |
| K | Volatility-regime behaviour section | Blocked on J |
| L | Synthesis (ties back to Report 00/01 findings) | Blocked on K |
| M | Limitations (Report 03) | Blocked on L |
| N | Assemble + compile Report 03 in full | Blocked on M, F |
| O | All reports finished | Blocked on N |
