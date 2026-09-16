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

    class A,B,C,D,E,F,G,R,P done;
    class I actionable;
    class H blocked;
    class J,K,L,M,N,O todo;
```

Reports 00 and 01 are already done and are not on this graph — re-verified with a fresh
stale-reference sweep, no open items against either. **`[P]` moved to done** (2026-09-05):
backtest complete and written up in Report 02 §8.6. **`[I]` moved to actionable/in-progress**
(amber): the training code is built and running, currently on its 3rd fix cycle (reward-formula
normalization, then `alpha_threshold` recalibration), not yet confirmed to actually converge.
**`[H]` stays blocked, but the reason has changed**: the original data-coverage gap closed weeks
ago; it's now blocked purely on `[I]` being confirmed stable first, per the deliberate staging
decision to de-risk the shared pipeline on the simpler agent before touching the encoder-based
one.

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
| `episode_build_full` | Full episode build, 19 clean days × 3 coins, hourly, 70ms, 6 workers | [C] | ✅ **Done** (superseded by v3 below) |
| `encoder_retrain_highfreq` | Retraining the encoder on the 1s corpus, GPU | [B] | ✅ **Done** |
| `lob_p_days` | 1s LOB build, 6 days for `[P]`'s evaluation (2025-12-17/18/19/22/23/26) | [P] | ✅ **Done** (18/18 pairs, finished ~13:20) |
| `episode_build_full_v2` | Rebuild adding `recent_intensity` feature | [C] | 🔴 **Crashed** — real bug, see below. Superseded by v3 |
| `episode_build_full_v3` | Same rebuild, with the crash fixed | [C] | ✅ **Done** (15:21:44, 3,678,172,280 rows / 1,368 files — identical to v1/v2's numbers) |
| `lob_remaining_days` | 1s LOB build, 8 gap-closing days for `[H]` (2025-12-08/09/10/11/12/15/16/29) | [H] | ✅ **Done** (24/24 pairs, ~14:26) |
| (bare background, not tmux) | `as_vs_real_mm_spread.py` / `as_quotes_vs_market.py` regen — fixing the `vs.\ ` title bug found in the audit | Figs. 14/15 | ✅ **Done** (~13:55/13:58, visually confirmed clean in recompiled Report 02) |
| `as_encoder_signal` (attempt 1, bare background) | `[P]`'s actual backtest, first attempt | [P] | 🔴 **Crashed** — CUDA OOM on a shared GPU, unbatched forward pass |
| `as_encoder_signal` (attempt 2, tmux, log `as_encoder_signal.log`) | `[P]`'s backtest, second attempt (batched + CPU) | [P] | 🔴 **Crashed overnight** — pandas datetime-unit mismatch in `.asof()`, see `[P]` section below |
| `as_encoder_signal` (attempt 3, tmux, log `as_encoder_signal_v2.log`) | `[P]`'s backtest, third attempt (unit fix added) | [P] | 🔴 **Ran to completion but output was wrong** — signal-skew scaling bug, see `[P]` section below |
| `as_encoder_signal` (attempt 4, tmux, log `as_encoder_signal_v3.log`) | `[P]`'s backtest, fourth attempt (scaling fix added) | [P] | 🟡 **Running** (started 2026-08-31 13:48) |

**`episode_build_full_v2` crashed with a real bug, not an infrastructure issue.** The new
`recent_intensity` feature (added earlier this session) does `set_index('minute')` on
`of_minute_intensity.parquet` without deduplicating first. 162 of that file's ~134,004 rows are
genuine duplicates: the 23:59:00 boundary minute gets logged once from each of two adjacent
calendar-day source files (a small real overlap in how the raw data was originally partitioned,
not corruption). When a trading-day window included one of those minutes, `.reindex()` hit two
rows claiming the same timestamp and raised `ValueError: cannot reindex on an axis with duplicate
labels`, killing the whole 57-task job near the end of its ~104-minute run (56/57 pairs had
already completed and their files are intact). Fixed by summing duplicate `(coin, minute)` rows
in `episode_construction_full.py` right after loading `INTENSITY`, verified, relaunched as
`episode_build_full_v3`.

**Correction to the systemd-run infrastructure note below**: re-checked `/proc/<pid>/cgroup` for
today's jobs and found `episode_build_full_v3` (launched with the exact `systemd-run --user
--scope --unit=... tmux new-session -d ...` pattern documented as verified-correct) sitting in
`session-<N>.scope`, **not** `user@1008.service/app.slice/...` as expected. Root cause: a tmux
server was already running under this session (from earlier `lob_p_days`/`lob_remaining_days`
launches, themselves plain `tmux new -d` without the wrapper); new `tmux new-session -d` calls
attach to that existing server rather than getting freshly isolated, regardless of wrapping the
new command in `systemd-run`. The wrapper only protects a launch that starts a genuinely new tmux
server. Separately verified this account's actual logind policy directly (`loginctl show-user
aaran`: `Linger=yes`; `/etc/systemd/logind.conf`: `KillUserProcesses` defaults to `no`) — both are
exactly the settings that keep user processes alive across session/SSH disconnects regardless of
which cgroup they land in, so today's jobs are not actually at risk from this, but the "verified
launch pattern" claim below should be read as "verified once, under different circumstances," not
as a guarantee that survives an already-running tmux server.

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

## [P] Encoder-as-standalone benchmark — script drafted, running (2026-08-31)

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
consumer). All data now exists (both LOB builds finished 2026-08-30) and the module imports and
loads cleanly.

Evaluates on the real final-evaluation fold days for every coin — 2025-12-18, 19, 22, 23, 26, 29
— matching how the finite/infinite AS variants already evaluate (6 shared test days per coin).
*(Note, 2026-08-30: an earlier draft of this script's `EVAL_DAYS` mapped one wrong day per coin —
including 2025-12-17, which is actually a hyperparameter-validation-fold day, not final-eval — a
symptom of the same fold-numbering bug. Fixed to loop over the correct shared 6-day set for all
three coins.)*

**Two real bugs found and fixed getting the actual backtest to run (2026-08-31), both caught by
letting it crash and root-causing rather than guessing:**
1. **CUDA out-of-memory on the first attempt.** `fit_signal_probe` built one giant unbatched
   forward-pass batch (all ~86,400 windows of a full day at once) instead of chunking like
   `per_second_embeddings` already does. This GPU is shared with other users' jobs (already
   ~21GB/23.5GB in use at the time), so the single 2.88GiB allocation attempt failed immediately.
   Fixed by batching in chunks of 512 (matching `encoder_bridge.py`'s own pattern), and separately
   switched this script's device to CPU outright -- the workload is inference through a
   106K-parameter encoder, not training, confirmed fast enough on CPU already (~11s per day-coin
   in `encoder_bridge.py`'s own benchmark), and this avoids contending with other users' GPU
   memory on a shared box entirely rather than just reducing this script's own footprint.
2. **`ValueError: Cannot losslessly convert units` on the second attempt** (overnight run, crashed
   on the very first `run_backtest_with_signal` call). Root-caused precisely rather than patched
   blindly: `read_trades`'s own `time` column is `datetime64[ns]`, but `pd.date_range(...)` on
   this pandas version resolves to `datetime64[us]` by default, so the `signal_series`'s index
   (built from `per_second_embeddings`' `tick_time`-derived index) ended up `[us]` while the
   trades being backtested are `[ns]`. `pandas.Series.asof()` refuses to compare across those two
   units rather than silently coercing. Reproduced the exact crash in an isolated 5-line repro
   first to confirm the diagnosis, then fixed by normalizing `signal_series.index.as_unit('ns')`
   once, right after construction, rather than at every `.asof()` call.

Relaunched a third time (2026-08-31, tmux session `as_encoder_signal`, log at
`/tmp/as_encoder_signal_v2.log`) with both fixes in place. This run didn't crash, but its own
*output* was the real problem: `kappa=0.5-2` produced equity of -\$2.6M to -\$11.9M and 400k+
fills/day (vs. `kappa=0`'s sane -\$103.70/242 fills), caught by reading the actual numbers rather
than just confirming no exception was thrown.

**Third bug, a design/scaling error rather than a crash.** `r = mid - q*ETA*sigma^2*time_left_frac
+ kappa*signal*sigma` -- the inventory term is scaled by `ETA` (~2.666e-5 for BTC), which is *why*
it stays sane despite `sigma` (day_sigma, absolute dollars, ~\$2,758) being large: `ETA` was
numerically calibrated so the model's average spread matches real market-maker spreads (Report 02
§8.2). The new signal term copied the "multiply by sigma" pattern by analogy but dropped the `ETA`
scaling entirely, making it ~1/ETA (~37,500x) too large relative to the ~\$60-100 spread it was
being added to -- pushing quotes completely outside any realistic range and causing the backtest
to trade against nearly every trade all day. This was never sanity-checked against real magnitudes
when the formula was first written (only that `kappa=0` reproduces the baseline exactly, a
mechanism check, not a magnitude check), and it doesn't throw an exception, so the crash-driven
"run it, read the traceback, fix" workflow that caught the first two bugs had no way to surface it.

**Fixed**: skew scaled by the model's own spread instead of raw `sigma` --
`kappa*signal*(spread/2)` -- making `kappa` an interpretable, bounded "fraction of a half-spread to
skew for a maximum-confidence signal" (kappa=1 = full half-spread skew for signal=+-1). Hand-
verified the new magnitude before relaunching: BTC's spread ranges ~\$13-\$216 across the day, so
at `kappa=2` (the sweep's max) the skew tops out at the full spread itself -- comparable to the
model's own quotes, not orders of magnitude beyond them.

Relaunched a fourth time (2026-08-31, tmux session `as_encoder_signal`, log at
`/tmp/as_encoder_signal_v3.log`) with the corrected formula; running on CPU, not yet finished.

## Full 4-report audit — 2026-08-30

User-requested comprehensive audit ("incredibly thorough, as if your life depends on it") of all
four reports, no changes during the audit itself. Run as 5 parallel agents (one per report, plus
one dedicated to cross-report/repo-wide consistency), each independently fact-checking against
real data files, source code, `configs/base.yaml`, and the actual PDFs in `papers/` rather than
re-reading the prose. 27 findings, most-severe first; 24 fixed and recompiled, 2 pending on the
background jobs above.

| # | Report(s) | Finding | Fixed? |
|---|---|---|---|
| 1 | 00 | Candidates #2/#3 swapped throughout the quote-footprint discussion (quote counts and dual-layer pattern attributed to the wrong address, 3 places) | ✅ |
| 2 | 02 | 70ms called "measured block time (Report 00)" when Report 00 measured ~83-89ms; self-contradicted 147 lines later. Fixed in report text, `configs/base.yaml` comment, and `episode_construction_full.py` comment | ✅ |
| 3 | 02/03 | Fabricated "train/validation raw-accuracy gap (≈65% vs ≈51-54%)" attributed to Report 03 — Report 03 never reports that pair of numbers; conflated two different metrics | ✅ (rewritten using genuinely available evidence) |
| 4 | 02 (figures) | Figs. 14/15 still showed the `vs.\ ` backslash artifact in the compiled PDF — source fixed earlier but images never regenerated | ✅ |
| 5 | 03 | `encoder_bridge.py`'s `DAYS_WITH_1S_LOB` was a hardcoded set that had gone stale relative to disk (claimed 6 days available, only 1 existed) | ✅ (root-caused: replaced with a live disk check, `has_1s_lob()`) |
| 6 | 02 | AS benchmark spread formula's σ²(T-t) term claimed "verified against the original paper" — the actual 2008 paper's spread has no such term (it cancels); this project's version is a deliberate practical extension, not a literature-verified identity | ✅ |
| 7 | 00 | Near-miss median MM score stale at the old top-3% cutoff (0.768); recomputed at the real top-1% cutoff = 0.870 (population median 0.475→0.472) | ✅ |
| 8 | 01 | Ceiling-hit tally said "6 of them BTC"; real breakdown is 5 BTC + 1 ETH + 1 SOL | ✅ |
| 9 | 03 | "FastLOB" misattributed to Attn-LOB (it's from the other Guo paper, AMM-ORL) | ✅ |
| 10 | 02 vs 03 | Report 02 said the encoder follows DeepLOB; Report 03/code docstring say Attn-LOB. Reconciled on Attn-LOB (matches the actual code) | ✅ |
| 11 | 02 & 03 | Encoder "106,627 parameters" was encoder+discarded-head; the deployed encoder alone is 106,432 | ✅ |
| 12 | 00 | Floor-loosening containment claimed "99.6-99.8%"; every actual table row shows 100.0% | ✅ |
| 13 | 02 | "Learning rate 3e-4, CreditRL precedent" cherry-picked one of CreditRL's 4 separate learning rates (only the critic's is 3e-4) | ✅ |
| 14 | 03 | Cited "Report 02 Section 6.2" for the weekend/festival-day breakdown; that's actually Report 01 Section 5 | ✅ |
| 15 | 02 | Fold-overlap description undercounted: folds 0 and 1's entire *train* sets also fall inside the encoder's pretraining window, not just their test days | ✅ |
| 16 | 02 | "Peak ~19.4GB/worker" vs. this file's own logged 19.1GB for the same profiling run | ✅ |
| 17 | 02 | §7.2 dataset row/file counts sourced from a build that was mid-rebuild at time of writing | ✅ (rebuild finished with identical numbers, no text change needed) |
| 18 | 01 | Gamma-ceiling refit and gamma-vs-volatility Spearman numbers had no generating script anywhere in the repo | ✅ (restored `order_flow_gamma_ceiling_refit.py` and `order_flow_gamma_drivers.py`, both verified to reproduce the reported numbers; one BTC correlation corrected −0.462/−0.489 → −0.467/−0.494) |
| 19 | 00 | Timestamp-granularity numbers (§2.4) had no generating script (`mm_timestamp_diagnosis.py` referenced but missing) | ✅ (restored, reproduces every number in the report exactly) |
| 20 | 00 | Maker/taker join resolution rate (93.2%/6.8%) only traceable to a single-day pilot, not the full-month pipeline | ✅ (text now says so honestly rather than implying full-pipeline provenance) |
| 21 | 02/03 | DeepLOB citation has no PDF in `papers/` | ✅ (resolved via #10) |
| 22 | 02 | Granger & Newbold citation has no PDF in `papers/` | ✅ (de-named, kept as generic statistical statement) |
| 23 | 00 | Inventory-turnover correlation "0.02-0.27" rounds incorrectly; real range is 0.02-0.26 | ✅ |
| 24 | 01 | "333 zero-minutes" ambiguous — actually 111 distinct minutes × 3 coins | ✅ |
| 25 | 03 | Attn-LOB "~7s window/~1.4s horizon" rests on an assumed inter-event rate the paper never states directly | ✅ (caveated) |
| 26 | 03 | ACF re-crosses significance at lag 30s; framing didn't acknowledge it | ✅ (caveated, doesn't change the window/horizon design) |
| 27 | (repo-wide) | Some figures in `figures/order_flow/` and `figures/eda/` are unreferenced by any report | informational, no fix needed |

**Bonus, found while fixing #17**: a real crash bug in `episode_construction_full.py` (see the
`episode_build_full_v2` crash writeup above) — not one of the 27 audit findings, since the audit
was of the reports, but caught in the same sitting.

All fixes verified against real data/code before being applied (not guessed), and all four
reports recompile cleanly with zero undefined cross-references after every fix. Full detail on
each individual fix is in the actual report diffs and commit history, not duplicated here.

## Hyperparameters — confirmed as-is, no changes

Network size `[64,64,64,64]`, batch size 256, learning rate 3e-4, gamma 0.999, CQL alpha 5.0 all
stay at their CreditRL-precedent values already in the reports and config. `reward_dampening_eta`
(0.99, AMM-ORL's own value) and `open_close_weight` (1.0, matching AMM-ORL's own formula exactly)
added to `configs/base.yaml` -- previously claimed in Report 02's text but not actually present
in config; fixed both the code and the text to agree.

## Immediately actionable right now

- **Full 4-report audit completed 2026-08-30** (user-requested, "incredibly thorough," 5 parallel
  agents each independently fact-checking one report or cross-report/repo-wide consistency
  against real data, code, config, and cited papers). 27 findings, ranked by severity; **all 26
  substantive findings are now fixed and recompiled** (item 27 was informational, no fix needed —
  see the dedicated audit section below for the full list). The last 2 were blocked on background
  jobs, both now finished and closed out:
  - ✅ Figures 14/15 regenerated (2026-08-30 ~13:55-13:58) and recompiled into Report 02 —
    visually confirmed clean `vs.` in both, no backslash artifact.
  - ✅ Report 02 §7.2's dataset row/file count reconfirmed: `episode_build_full_v3` finished
    (2026-08-30 15:21:44) with **3,678,172,280 rows / 1,368 files** — identical to what the report
    already stated, so no text change was needed. `episode_build_full_v2`'s crash (duplicate-
    minute bug, see above) did not corrupt or lose any of v1's numbers; v3 is a clean superset.
  - **All 26 substantive audit findings are now closed.** All four reports recompile with zero
    undefined references. `lob_remaining_days` also finished (24/24) — confirmed directly via
    `has_1s_lob()` that all 19 RL clean-universe days × 3 coins now have 1-second LOB coverage
    (90/90 checked, 0 missing). `[H]`'s data-coverage blocker is fully resolved; it now only
    depends on the RL training code itself, which hasn't been built yet.
  - **Bonus fix found while confirming figure regeneration**: `as_vs_real_mm_spread.py` had no
    `if __name__ == '__main__':` guard, so `as_quotes_vs_market.py`'s import of its `COIN_PARAMS`
    constant silently re-ran its entire ~37-minute backtest+figure-save pipeline as an import side
    effect every time. Fixed by gating the pipeline body behind the guard; verified the import now
    takes ~4s instead of ~37min and still exposes `COIN_PARAMS` correctly.
- `[P]`'s actual backtest becomes runnable now that `lob_p_days` has finished.
- `[H]` becomes fully unblocked on the data-coverage axis the moment `lob_remaining_days`
  finishes (still separately gated on the RL training code itself, which hasn't been built yet).

## `[H]`/`[I]` RL training design — decisions made 2026-08-31

Researched the full design directly against Report 02 §4 (state/action/reward spec), the actual
episode parquet schema, `data/processed/rolling_fold_manifest.parquet`, and confirmed library
availability, before proposing anything. Key facts established:

- **Library**: `d3rlpy` 2.8.1 is installed and is the project's actual intended library --
  `environment.yml` names it explicitly for "CQL, TD3+BC, BC, AWAC," and it's exactly what
  CreditRL used for their own CQL (their SAC-based variant). `environment.yml` pins
  `pytorch=2.4` but the live env has `torch 2.13.0` -- unverified compatibility, first thing to
  check before building anything.
- **Episode data already has everything needed**: `bid_offset`/`ask_offset` (the real candidate's
  own observed quotes -- offline RL learns from these as expert demonstrations, same paradigm as
  AMM-ORL/CreditRL) and a fully-computed `reward` column per tick. No reward logic needs
  reimplementing.
- **Scale concern surfaced, not yet solved**: each fold's training set is ~11,320 candidate-hour
  episodes at 70ms ticks -- on the order of 500-600M transition rows per fold. A dense observation
  array at that scale would be 200GB+ per fold, not practical to hold in memory (especially
  sharing this box with other users). **Subsampling per fold will be needed before any training
  run is affordable** -- this wasn't accounted for in the original dependency-graph scoping and
  needs its own decision (how many transitions per fold, sampled how) before `[I]`'s pilot run.

**Decisions made (user-approved)**:
1. **Build/pilot `[I]` (secondary, handcrafted-feature) before `[H]` (primary, encoder-based)** --
   faster path to a first real result, de-risks the shared plumbing (state builder, dataset
   builder, CQL trainer, backtest harness) before adding encoder complexity. Report 02's own
   Limitations section already flagged `[I]` as "the one that can actually be trained today."
2. **Adopt CreditRL's full d3rlpy hyperparameter set exactly**, not just the subset already in
   `configs/base.yaml`. Added to `configs/base.yaml`'s `agent:` section: `n_critics: 2`,
   `dropout_rate: 0.2`, `action_scaler: min_max`, `scaler: min_max`, `reward_scaler: min_max`,
   `n_action_samples: 10`, `alpha_threshold: 10`, `initial_alpha: 1.0`, `weight_decay: 1.0e-4`,
   `use_batch_norm: false`. Explicitly NOT adopted: CreditRL's `n_epochs=20` (this project uses
   `training.n_steps=100_000` gradient steps instead, since the per-fold dataset is orders of
   magnitude larger) and `q_func_factory='mean'` (already d3rlpy's own default, nothing to
   override). *(Report 02's own hyperparameter text and table need updating to reflect this --
   not yet done, flagged as a pending report change subject to the usual review-before-settled
   rule.)*

**Hyperparameter search cost, explained to the user**: a genuine grid search (3-5 candidate
configs x 5 tuning folds x 2 agents) would run roughly 22-37 hours of wall-clock compute, using a
rough 30-60 min per-(fold, config) estimate once subsampling is in place (dominated by GPU
contention uncertainty on this shared box, not raw step count -- 100,000 CQL gradient steps at
batch 256 on a [64,64,64,64] network is cheap per step). Recommended and agreed: start with a
single config on a single fold, only widen the search if that result looks clearly bad or
ambiguous, rather than committing to a grid upfront.

**Terminal-flag design**: `terminal=True` at the end of every hour-long episode, not per calendar
day. Justified because `inventory` is computed via `.groupby(hour_block).cumsum()` in
`episode_construction_full.py` -- it hard-resets to zero at every hour boundary by construction,
a genuine environment reset (not a wall-clock timeout on an otherwise-continuous process), so
there is nothing correct to bootstrap through across the boundary.

**Staging order agreed** (risk-reduction first, matching this project's own "pilot before
scaling" pattern used throughout episode construction / AS benchmark / encoder pretraining):
1. d3rlpy 2.8.1 + torch 2.13.0 compatibility check
2. `src/agents/state_builder.py` -- shared observation-vector assembly, encoder step swappable
3. `src/agents/rl_dataset.py` -- fold data -> `d3rlpy.dataset.MDPDataset` (with subsampling)
4. `src/agents/cql_trainer.py` -- thin wrapper around d3rlpy CQL using the config above
5. Pilot `[I]` on a single fold end-to-end
6. `src/research/rl/backtest_policy.py` -- evaluation harness reusing the AS-benchmark
   event-driven fill-simulation pattern (`as_benchmark_pilot.py`/`as_encoder_signal.py`), sourcing
   quotes from the trained policy instead of a closed-form formula
7. Pilot `[H]` on the same single fold, wiring `encoder_bridge.py` into `state_builder.py`
8. Hyperparameter tuning, folds 5-9 only, per the cost-scoping above
9. Full 11-fold (5-15) training + evaluation for both agents
10. `[J]` -- assemble the full primary vs. secondary vs. AS-finite vs. AS-infinite vs.
    `[P]`-encoder-standalone comparison

## `[H]`/`[I]` pipeline built and confirmed working end-to-end (2026-08-31)

Steps 1-6 of the staging above are built. **The secondary (`[I]`) pilot ran fully end-to-end**
(dataset build -> CQL train -> checkpoint save -> policy backtest, all with no crash) -- the
"just has to work" milestone, before any real training or the primary (`[H]`) pilot.

**Files**: `src/agents/state_builder.py` (shared observation assembly, primary/secondary
swappable), `src/agents/rl_dataset.py` (fold -> `d3rlpy.dataset.MDPDataset`, episode-level
subsampling), `src/agents/cql_trainer.py` (CreditRL's full hyperparameter set -> `CQLConfig`),
`src/research/rl/backtest_policy.py` (event-driven policy backtest, reusing the AS-benchmark
fill-simulation pattern), `src/research/rl/train_pilot.py` (the CLI entry point to actually run a
pilot -- usage in its own docstring).

**Five real bugs found and fixed getting there, each caught by running real data through the
pipeline rather than assumed correct from the design**:
1. **d3rlpy import fails entirely**: `ImportError: libstdc++.so.6: version 'CXXABI_1.3.15' not
   found`. The conda env actually HAS a new-enough libstdc++ (conda-forge's, up to CXXABI 1.3.17)
   but the dynamic linker finds the older system one first. Fix: run with
   `LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"` set (now documented in
   `cql_trainer.py`'s own docstring and required in every command below).
2. **NaN actions**: `bid_offset`/`ask_offset` are NaN whenever a real candidate wasn't quoting
   that side at a tick (Report 00's own ~76% average two-sided-coverage finding). No valid action
   to learn from on those ticks -- dropped in `rl_dataset.py`, along with a second, independent
   NaN source found the same way: `recent_vol` (and its derived `vol_regime`) has a genuine ~1.5%
   data gap in `2025-12-09_BTC_h06` specifically (same family as Report 01's documented capture
   gaps, not new corruption).
3. **Action space misdetected as discrete** (`action_size=3750`!): BTC's dollar-scale price
   offsets are frequently exact whole numbers (a tick-size artifact), which fooled d3rlpy's
   "are these actions all integers" auto-detection heuristic. Fixed by passing
   `action_space=ActionSpace.CONTINUOUS, action_size=2` explicitly to `MDPDataset` rather than
   relying on auto-detection.
4. **NaN policy output on the very first training step**: `MinMaxObservationScaler` divides by
   `(max - min)` with no zero-range guard, and several one-hot calendar columns are structurally
   constant-zero within any single fold (a 3-day training window only ever spans 3 of 7 `dow`
   values) -- a genuine `0/0`. Fixed by computing scaler bounds explicitly in `cql_trainer.py`
   (`_safe_min_max`) with a small epsilon widening any zero-range column, instead of letting
   d3rlpy auto-fit them.
5. **Backtest-only bug**: `market_row` (a `pandas.Series` pulled via `.loc[single_index]` from a
   mixed-dtype frame) silently coerces `hour`/`dow` to float, breaking
   `one_hot_calendar_features`'s integer indexing. Fixed by explicit `int()` casts before
   rebuilding the single-row calendar DataFrame in `backtest_policy.py`.

**Known, not-yet-solved performance issue**: the policy backtest calls a full neural-net forward
pass per real trade (unlike the AS benchmarks' cheap closed-form formula per trade) -- a real BTC
day has ~500K trades, so a full, uncapped backtest could take hours under today's system load
(measured load average 203/128 cores). Added `--max-trades` to `train_pilot.py` /
`run_policy_backtest` for pilot/sanity-check runs only (confirmed working: 200 trades in ~80s).
**The full 11-fold evaluation will need a batched-prediction optimization pass before it's
practical** -- not yet designed, flagged here rather than discovered later.

**Also fixed in passing**: `.gitignore` had a real bug (`*.pyoreports/tex/*.pdf` -- two rules
concatenated onto one line with no newline, meaning `reports/tex/*.pdf` was never actually being
ignored); fixed, and added `d3rlpy_logs/` (auto-generated per-run training logs/checkpoints).

**Commands for you to run the actual pilots** (per your request to run these yourself):
```
LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH" python3 src/research/rl/train_pilot.py \
    --agent secondary --fold 5 --n-steps 3000

LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH" python3 src/research/rl/train_pilot.py \
    --agent primary --fold 5 --n-steps 3000
```
Add `--max-trades 500` (or similar) to either command for a much faster sanity-check backtest
rather than the full (currently slow) day. Add `--device cuda` to use GPU (GPU was near-full from
other users' jobs as of this session -- check `nvidia-smi` first).

## `[H]`/`[I]` training diverged -- root cause found, fix in progress (2026-09-02)

**The overnight secondary-agent run (100,000 steps, fold 5) diverged completely**: `critic_loss`
grew from 195 to 1.3e17 over the run, monotonically, never converging; CQL's auto-tuned
conservatism weight (alpha) grew from 0.73 to 51,634 the same way. Same shared pipeline, so this
would hit `[H]` too once trained -- caught via `[I]`'s pilot first, exactly the point of doing it
in that order.

**Root cause, traced (not guessed) through the actual data**: some real Report 00 candidates
trade at very large scale (confirmed case: 319,290 units of SOL in one day, individual trades up
to 727 units; simulated inventory reached -34,982 within one hour of real trading, not a data
error). `inventory_cost = -inventory_penalty * inventory**2`, applied unconditionally every tick,
turns that into a single-tick reward of -122,357 against a normal tick's ~-0.02 -- six orders of
magnitude off. Not a one-off: **>0.5% of the entire 60.9M-transition fold (300,000+ transitions)**
shows this pattern. A separate, smaller, confirmed bug was also found and fixed in passing: ~0.14%
duplicate rows in the raw trades feed (real duplicates, present even reading a single day's file
alone, not a day-boundary artifact) -- deduped in `episode_construction_full.py`, but this is a
minor contributor, not the main driver.

**Researched how the two papers this project's RL design is based on handle this** (read both
papers' full text directly, not from memory):
- **AMM-ORL** (the paper Report 02's RL design follows) never hits this: their offline data comes
  from a policy already bounded by the deployment action limits, run through a simulator --
  inventory can't reach extreme values by construction. Their own inventory penalty is also
  **threshold-gated**: `IP_t = -Inv_t^2 if Inv_t > ip_thres else 0` (zero on normal ticks). Report
  02 already documents that this project replaced that with an always-on quadratic ("in place of
  AMM-ORL's threshold-gated coefficients") -- a conscious choice at the time, now shown to be a
  contributing cause. Note even AMM-ORL's own formula is unbounded *above* the threshold; it never
  needed a cap because their data structurally can't reach extreme values -- gating alone would
  not be sufficient for this project's real, unbounded data.
- **CreditRL** (real historical loan-pricing decisions as offline demonstrations, the closest
  analogue to this project's real-candidate approach) excludes anomalous records before training
  (<0.5% of ~200,000 loans). **Checked whether the same applies here and it doesn't**: excluding
  episodes that exceed `max_inventory=10` (the config's own, never-enforced bound) would remove
  **52% of SOL episodes, 32% of ETH, 7% of BTC** -- and would disproportionately cut the highest-
  volume, best-scoring candidates. Rejected: CreditRL's outliers are a true rare minority (<0.5%);
  ours are not once the real distribution is checked, so their fix doesn't transfer as-is.

**Fix actually adopted, found via further research rather than an ad-hoc reward-formula patch**:
d3rlpy has a built-in `QRQFunctionFactory` (Quantile Regression Q-function -- Dabney et al.,
"Distributional Reinforcement Learning with Quantile Regression," AAAI 2017, the same family used
in Rainbow DQN), a drop-in replacement for the default `MeanQFunctionFactory`. Standard mean/MSE-
based Q-learning has a gradient that scales with the size of the TD error, so one -122,357-reward
transition produces a gradient thousands of times larger than normal -- the actual mechanism
behind the observed runaway spiral. Quantile regression's pinball loss has a bounded gradient
regardless of target magnitude, so a single extreme transition mathematically cannot produce an
arbitrarily large parameter update. This is the established, peer-reviewed technique for exactly
this failure mode (heavy-tailed/outlier-prone rewards destabilizing mean-based Q-learning), and
critically **requires no change to the reward formula, the episode corpus, or discarding any
data** -- a one-line change in `src/agents/cql_trainer.py` (`q_func_factory=QRQFunctionFactory()`
instead of the implicit default), testable directly against the existing corpus with no rebuild.
Confirmed available in the installed d3rlpy 2.8.1.

**Empirically tested at small scale (2026-09-02), stable -- confirmed, with two honest caveats
not yet fully closed out.** Ran fold 5, secondary agent, 15 files (6.1M transitions, genuinely
includes outlier-scale data: reward min -2,118, action values up to 9,219), 2,000 steps. Result:
`critic_loss` stayed bounded across all 10 logged checkpoints (-51 to -83, actually shrinking
back to -56 by the end) and `alpha` declined smoothly (0.99 -> 0.81) -- a clean, unambiguous
contrast with the diverged run, where both were already exploding by the second checkpoint.
**User does not need to raise this with their supervisor** -- resolved, not an open question.

Two things keep this from being a fully closed, "verified at production scale" result, flagged
directly rather than glossed over:
1. The successful test also had the percentile-clipped scaler (`CLIP_PERCENTILES`, added during
   this same investigation) active -- the original diverged run did NOT have it. QR and the
   percentile clip were therefore never tested in isolation from each other; both are believed
   to help (QR's bounded gradient is the more fundamental fix, mathematically -- see above) but
   the fix as verified is "QR + clipping together," not "QR alone."
2. The confirmed trade-deduplication fix (episode_construction_full.py) exists only in the
   source script -- the actual episode corpus on disk has never been rebuilt with it, so
   tonight's training data still contains the ~0.14% duplicate rows. Known small contributor,
   not the main driver, but "fully fixed" should not be overstated while this is still true.
3. The successful test was at 10x smaller data scale and 50x fewer steps than the real training
   budget (15 files/2,000 steps vs. the intended 150 files/100,000 steps) -- the fuller 150-file
   set could in principle contain an even more extreme outlier than anything sampled in the
   15-file test. QR's bounded-gradient property is a per-step, scale-independent guarantee in
   theory, but this hasn't been confirmed empirically at the actual scale about to be committed
   to a multi-hour unattended run.

**Also updated**: Report 02's CQL-hyperparameter paragraph now documents this deviation from
CreditRL (whose own Table 4 specifies the default mean-based Q-function, not quantile
regression) -- recompiled, clean, pending the usual review-before-settled pass. A `notes.txt`
file drafted for a supervisor meeting was written then deleted at the user's request once the
open questions narrowed down to nothing worth raising externally given this result.

**Next step (recommended, not yet run)**: a medium-scale derisking run -- the real 150-file
dataset, but only ~5,000 steps and no backtest (~10-15 min) -- to close caveat 3 above before
committing to the full unattended 100,000-step overnight run.

## Full-scale run diverged again (2026-09-02 overnight) -- root cause fully resolved (2026-09-03)

The overnight run (QR critic + percentile-clipped scaling, full 150 files, 100,000 steps) was
launched despite the recommended derisking step being skipped for time. **It diverged again**,
less catastrophically than the first time but still clearly: `critic_loss` grew from 99,871
(step 40k) to 18,513,318 (step 100k), roughly doubling every epoch; `alpha` stayed bounded
(0.29-0.42, vs. the first run's explosion to 51,634) confirming QR helped, but wasn't
sufficient alone. The resulting backtest confirmed a broken policy: final inventory of 449.6
BTC / 2,664.8 ETH / 39,398 SOL, completely degenerate unhedged positions.

**Diagnosis**: the 2,000-step/15-file test that looked stable beforehand never actually
contained the real worst-case outlier (its worst reward was -2,118; the dataset's real worst
case is -122,357) -- it looked stable because it never got stress-tested, not because the fix
was sufficient. QR bounds the gradient per step, which prevents one catastrophic jump, but
doesn't shrink the actual dynamic range the critic has to represent; with rewards spanning six
orders of magnitude, even bounded updates can accumulate a steady drift over 100,000 steps.

**User's supervisor's notes, incorporated directly** (received during this investigation):
"rescale to common reference range - inventory", "diagnose explosion root cause fully - scale
and reinject on output", "RobustScaler", "underflow - check potential". Combined with further
analysis (including catching a real flaw in the first version of this fix before it was
implemented -- see below), this produced the final, verified methodology:

1. **`inventory_cost` normalized per-coin** (IQR of real |inventory|, `INVENTORY_SCALE` in
   `episode_construction_full.py`) -- a pure artificial regularizer with no real-dollar meaning
   to preserve, so normalizing it to a common reference is a correctness improvement.
2. **An initial version of this same idea, dividing `holding_pnl` by the same per-coin scale,
   was proposed and then rejected before implementation** -- caught when the user asked "are you
   sure this won't make things worse," which prompted re-checking rather than assuming. BTC's
   scale (0.217) is less than 1, so dividing by it *amplifies* rather than shrinks values;
   applied to `holding_pnl` (genuine dollar PnL, added directly to `trading_pnl` in the same
   sum), this would have distorted normal-case reward composition asymmetrically across coins,
   not just bounded the outlier tail. Division is fine for `inventory_cost` specifically (a pure
   regularizer where "recognizing a position as unusually large for that coin" is a correct
   property) but wrong for genuine PnL terms.
3. **`trading_pnl` and `holding_pnl` winsorized instead** -- capped at each coin's own 99.9th
   percentile of real *nonzero* magnitude (nonzero-restricted because both are exactly zero on
   most ticks, so a naive percentile would be 0 and clip away every real fill). Capping is a
   no-op below the threshold, so it cannot alter reward for the >99.9% of normal transitions,
   only bound the rare extreme tail -- the same technique CreditRL uses for its own real-world
   outliers, applied as a cap rather than an exclusion so no candidate is discarded.
4. **Robust (median/IQR) scaling** at the CQL preprocessing layer (`cql_trainer.py`,
   `_robust_bounds`, replacing the earlier percentile-clip `_safe_min_max`) and the **QR
   quantile-regression critic** (kept from before) remain as complementary, second/third layers
   of defense for whatever spread remains after the reward-formula fixes above.
5. **Underflow guards** throughout (`INVENTORY_SCALE_FLOOR`, `UNDERFLOW_FLOOR`).

**Verified against real data before declaring this done** (not just theorized): recomputed the
full fold-5 reward distribution with the fix applied. Worst-case single-tick reward: -122,707
(original) -> -45,556 (inventory-cost fix alone, full dataset) -> **-2,734 (dataset-wide, full
combined fix)** / **-714.88 (the specific worst episode, confirmed via the actual
`process_day_coin` production code path, not a standalone reconstruction)** -- a 99%+ reduction
with a hard, provable ceiling rather than a merely less-likely extreme. The percentile profile
(p0.1 through p99) is unaffected by the winsorization step, as expected, since capping only
touches the extreme tail.

**Report 02 updated** (reward-formula paragraph, Section~\ref{sec:state}) to describe both
adjustments and why AMM-ORL's own asymmetric holding-PnL dampening doesn't already cover this
(it only bounds favourable surprises, not adverse ones) -- recompiled, clean.

**Status**: implementation complete, verified numerically against real data via both a
standalone check and the actual production code path. **Not yet verified via an actual training
run** -- the corpus needs a rebuild (episode_construction_full.py's reward formula changed) and
then a real training run to confirm this actually stabilizes CQL in practice, not just that the
input data is now bounded. Given the derisking step was skipped once already and that directly
preceded the second divergence, do not skip it again.

## Third full run (2026-09-03/05 overnight) -- reward fix confirmed working, new failure mode found and fixed

The corpus was rebuilt (Stage 1, `run_full_pipeline.sh`) and the full 100,000-step training run
completed. Result was mixed, reported honestly rather than declared a win:

**The reward-formula fix genuinely worked**: `critic_loss` started far smaller than the previous
run (2,669 at step 20k vs. 99,871) and stayed smaller throughout (2.02M vs. 18.5M at step 100k --
a ~9x reduction). This confirms the inventory normalization + winsorization did what it was
designed to do.

**But training still diverged, via a different, new mechanism**: `alpha` (CQL's auto-tuned
conservatism weight) collapsed from 0.81 (step 10k) to 0.00066 (step 100k), while
`conservative_loss` drifted from -29.1 toward +0.008. Root cause, confirmed directly from
d3rlpy's own `CQLConfig` docstring (the exact Lagrangian-dual formula): `alpha_threshold` (tau)
thresholds the raw gap between out-of-distribution and in-distribution Q-value estimates -- below
tau, alpha shrinks; above it, grows. `alpha_threshold=10` is CreditRL's value, which is also just
d3rlpy's own library default (never actually customized by anyone for a specific domain) --
tuned to the original CQL paper's continuous-control benchmarks. This project's own logged gap
sits consistently negative-to-near-zero and never approaches 10, so the dual had no reachable
equilibrium and drove alpha to ~0 over the full run, disabling CQL's core protection partway
through training and letting the classic offline-RL failure mode (unchecked Q-value
overestimation, nothing live to correct it) reassert itself. Backtest confirmed a still-broken
policy (BTC: $1,205,590 equity, 863.5 final inventory -- a ~$75M unhedged position).

**Fix**: `configs/base.yaml`'s `agent.alpha_threshold` changed from 10 to **0**. Not a
domain-specific number picked to fit this data -- it's the formula's own domain-agnostic
reading ("no tolerance for OOD Q-values exceeding in-distribution ones"), and it's also where
this project's own observed gap is already trending. Report 02 updated (same paragraph as the
QR deviation) to document this as a second necessary deviation from CreditRL's un-customized
defaults, recompiled, clean, zero broken references.

**Verification attempted, inconclusive due to time constraints**: started a 5,000-step
verification run against the already-rebuilt corpus (no corpus rebuild needed this time, just
re-running Stage 2) but it was still loading the 150-file dataset when the session moved on --
no training-step results were captured. **This fix has not yet been empirically confirmed**,
only grounded in the exact mathematical mechanism read directly from d3rlpy's own source. Given
the pattern so far (two previous fixes that were theoretically sound but insufficient at full
scale), treat this the same way: real, but unproven until an actual run confirms alpha
stabilizes instead of collapsing.

**Handed back to the user** with both a fast verification-only command (training against the
already-built corpus, no rebuild) and the full run command, given time constraints prevented
completing the verification in-session. User launched the full `run_full_pipeline.sh` as-is
(redoing the corpus rebuild unnecessarily, since it was unchanged); killed shortly after when the
backtest's known performance issue came up again.

## Backtest speedup -- exact, not approximate (2026-09-05)

`backtest_policy.py`'s event-driven loop called `policy.predict()` once per real trade (~500K
trades/day for BTC), which is why the previous run's backtest phase alone took ~16 hours (20:49
to the next day 12:42) versus ~3 hours for training. Fixed by recognising that everything in the
observation except `inventory` is derived purely from real market data, not the agent's own
history, so it can be precomputed vectorized for the whole day at once
(`_precompute_observation_components`). `inventory` only changes on a fill, and fills are rare in
a healthy backtest (~0.05% of trades), so trades are processed in `CHUNK_SIZE=2000`-trade chunks:
speculatively batch-predict a whole chunk assuming inventory stays at its value from the chunk's
start, then walk it sequentially (cheap, no more NN calls) checking for fills. The moment a fill
actually changes inventory partway through a chunk, the remaining precomputed predictions in that
chunk are discarded (they assumed stale inventory) and a fresh chunk starts from the very next
trade with the corrected value -- every prediction actually used was computed with the inventory
genuinely in effect at that trade. This is mathematically identical to the original one-at-a-time
version, not an approximation, and was verified as such: reconstructed a minimal reference
implementation of the original sequential logic and diffed it against the new version on the same
300 real trades from a real (if still-broken) checkpoint -- exact match on final_equity, n_fills,
and final_inventory. Speedup at this small, high-fill-rate (18.7%, since the source policy is
degenerate) sample was modest (~1.5x, since frequent fills force frequent chunk restarts); for a
healthy policy at a realistic ~0.05% fill rate, most chunks would go through with zero restarts,
and the speedup should be dramatic (potentially 100-1000x) -- not yet observed on an actual
healthy policy, since none exists yet.

## Fourth full run (2026-09-05/06 overnight) -- alpha_threshold=0 caused the opposite failure (explosion), root-caused and fixed via the paper's fixed-alpha variant

The `alpha_threshold=10 -> 0` fix from the previous section was run overnight (full corpus rebuild
+ 100k-step training). Result: `alpha` exploded upward instead of collapsing --
1.39 (step 10k) -> 3.99 (20k) -> 12.06 (30k) -> 36.37 (40k) -> 109.5 (50k) -> 329.5 (60k) ->
991.6 (70k) -> 2985.5 (80k) -> 9021.2 (90k) -> **27,271.3 (100k)**, with `conservative_loss`
growing in lockstep (75.1 -> 1,305,263) and `critic_loss` almost entirely made up of it by the end
(1,305,408 total, 1,305,263 from the conservative term alone). Backtest confirmed a badly broken
policy (BTC: -$1,171,234.86 equity, -873.27 final inventory).

**Root cause, confirmed by reconstructing the raw gap from the logged numbers** (d3rlpy's
`conservative_loss` as logged = `alpha * conservative_weight * (raw_gap - alpha_threshold)`; with
`conservative_weight=5.0` and `alpha_threshold=0` fixed, `raw_gap = logged_loss / (alpha * 5.0)`):
at step 10k, `raw_gap = 75.1 / (1.39 * 5.0) = 10.8`; at step 100k, `raw_gap = 1,305,263 /
(27,271.3 * 5.0) = 9.6`. **The raw OOD-vs-data Q gap sits essentially flat around 9.6-10.8 for the
entire run, regardless of how large alpha gets.** This means the critic has a genuine, non-zero
floor on this gap that no amount of penalty pressure closes -- `alpha_threshold=0` asked the
Lagrangian dual to push the gap to <=0, which is structurally unreachable here, so the dual has no
equilibrium and alpha grows without bound. Confirmed directly in d3rlpy's source
(`cql_impl.py`): `update_alpha` does gradient ascent on `alpha` whenever
`conservative_loss = conservative_weight * (raw_gap - alpha_threshold)` is positive, with no
real upper bound (`clamp(0, 1e6)` is not a meaningful ceiling).

**This also surfaced a second, independent bug while investigating**: `backtest_policy.py`'s
`_load_market_features` produced NaN observations for the first ~60 seconds of every trading day
(`recent_vol`/`recent_return`/`vol_regime`/`mid` all need a rolling window or a first trade to
compute from something that hasn't accumulated yet at the day boundary). A NaN observation
produces a NaN policy action, and Python's `max(0.0, float('nan'))` silently evaluates to `0.0`,
collapsing the quote to sit exactly at mid -- identically, regardless of the actual trained
policy. Caught because SOL's backtest gave byte-identical results (equity $571.00, 56 fills,
72.0 final inventory) for two genuinely different checkpoints (confirmed different via a direct
raw-prediction diff on synthetic input first, ruling out "same weights"). Root-caused by
inspecting `policy.predict()`'s raw output directly (still NaN after a first, incomplete fix that
only backward-filled 2 of the 4 affected columns) rather than trusting NaN-count checks alone.
Fixed in `_load_market_features` by backward-filling all four columns (`mid`, `recent_vol`,
`recent_return`, `vol_regime`) from each day's first valid value, matching the same warm-up-gap
convention already used in `encoder_bridge.py`'s `broadcast_to_rl_ticks`. Verified: zero NaNs
anywhere in the observation, and the two checkpoints now produce genuinely different raw actions
on identical input. This is a **measurement** fix, not a training fix -- it does not touch why
training itself diverged, only restores the backtest's ability to tell a good policy from a bad
one.

**Fix for the training divergence**: checked the original CQL paper (Kumar et al., 2020) and its
reference implementation directly rather than guess a third threshold value. The paper offers two
variants: the Lagrangian dual (used in their own code for sparse-reward domains like AntMaze,
where a good fixed alpha is hard to guess) and a **fixed alpha with the dual disabled entirely**
(used for dense-reward domains like MuJoCo, closer to this project's own dense per-tick reward).
Two different analytically-chosen thresholds (10, then 0) have now both failed for the same
underlying reason -- this project's achievable gap floor (~10) isn't something that can be
guessed at, it's a property of this specific critic/data that a Lagrangian threshold has to
happen to match. Rather than search for the one number that currently sits at this run's floor
(itself liable to shift with any future change to network size, data, or reward scale), switched
to the paper's non-Lagrangian variant instead: `configs/base.yaml` gets a new
`agent.alpha_learning_rate: 0`, wired into `cql_trainer.py`'s `CQLConfig(...)` call. Confirmed
directly in d3rlpy's `cql.py`: `alpha_learning_rate=0` means `alpha_optim = None`, so
`update_alpha` is never called and `alpha` stays fixed at `initial_alpha` (1.0) for the entire
run -- a constant, bounded conservative penalty (`initial_alpha * conservative_weight ≈ 5.0` per
step) instead of an unbounded escalating one. `alpha_threshold` is left in the config as an inert
record of why the Lagrangian variant was abandoned, rather than deleted. Report 02's CQL-deviation
paragraph rewritten to cover the full history (both failed thresholds, the gap-floor diagnosis,
and the fixed-alpha fix per the paper's own precedent), recompiled, zero broken references.

**Not yet empirically confirmed** -- this is the 4th distinct training failure in a row (raw
outlier domination -> QR-insufficient-at-scale -> alpha-collapse -> alpha-explosion), and the
pattern so far is that a fix theoretically sound at the mechanism level has still needed a real
run to prove out. A validation run is the immediate next step.

## Fifth full run (2026-09-06/07 overnight) -- training finally numerically stable, but the actor collapsed to a state-independent constant action; root-caused and fixed via the same fixed-vs-auto-tuned pattern, applied to temperature this time

The fixed-alpha fix from the previous section was run overnight (`train_pilot.py`, no corpus
rebuild needed). **Training itself was finally stable, for the first time across 5 attempts**:
`alpha` held exactly at 1.0 for the entire run (dual disabled, as designed), `conservative_loss`
settled into a tight, bounded band (~48, vs. the previous run's 75 -> 1,305,263), and `critic_loss`
decreased monotonically and substantially (9,454 at step 10k -> 712 at step 100k). This is the
first run where the critic looks like it actually converged rather than diverged.

**But the backtest (run automatically by `train_pilot.py` against fold 5's test day,
2025-12-11) was catastrophically broken anyway**, proving a converged critic loss does not by
itself mean a usable policy:

| coin | equity | fills | final inventory |
|---|---|---|---|
| BTC | $3,429,392.43 | 459,105 | 2,607.27 |
| ETH | $741,415.72 | 272,529 | 17,446.50 |
| SOL | $766,678.54 | 132,079 | 161,870.00 |

Fill counts are 50-90% of the entire day's trade volume, and final inventory is thousands to
hundreds of thousands of units against a `max_inventory=10` design target -- nearly every single
trade filling, in one direction, all day.

**Root cause, confirmed by inspecting the raw policy output directly** (not inferred from the
backtest numbers alone): fed the same checkpoint real observations with inventory swept across
0, +5, -5 and otherwise varying market state -- the policy returned the exact same action every
time (BTC: `bid_offset=-12.71`, `ask_offset=-4.61`, standard deviation ~1e-6 across 2,000 distinct
real observations). Since both offsets are negative, `max(0.0, action)` in the backtest clips both
to exactly 0, so every quote sits at `bid=ask=mid` -- explaining the near-100% fill rate and
runaway one-directional inventory in one mechanism. This is actor collapse, a state-independent
policy, not the NaN-observation bug from the previous section (already fixed and confirmed absent
here) and not a critic-side divergence (the critic loss curve looks fine).

Traced to `temp` -- SAC's entropy-bonus coefficient (the term that keeps the actor exploring and
differentiating its output across states during training rather than collapsing to one fixed
action it thinks locally maximizes the critic). The training log shows `temp` decaying
geometrically from 1.04 (step 10k) to 0.00047 (step 100k), i.e. essentially to zero well before
the run finished. Confirmed directly in d3rlpy's `sac_impl.py`: `temp` is auto-tuned via a
Lagrangian dual structurally identical to the `alpha` mechanism from the previous section, against
a fixed target entropy of `-action_size` (`-2` here, the standard SAC default from Haarnoja et
al., 2018). Because our policy's entropy sat above that (trivially easy) target for the entire
run, the dual had nothing to push back against and drove `temp` toward 0 with no equilibrium --
the exact same failure shape (a Lagrangian dual whose constraint doesn't match this domain,
drifting to an extreme with no floor) as the alpha explosion two sections up, just acting on
exploration/state-differentiation instead of conservatism.

**Fix, following the same principle already applied to alpha**: rather than re-tune the entropy
target (same class of guessing-game that failed twice for alpha's threshold), disable the
auto-tuning entirely. Checked that this is standard, documented practice, not ad hoc: the original
SAC paper (Haarnoja et al., 2018) reports a fixed, non-auto-tuned temperature as one of its two
standard configurations for continuous control, and every major SAC implementation (e.g. Stable-
Baselines3's `ent_coef`, which accepts either `'auto'` or a fixed float, explicitly documented as
an alternative for auto-tuning instability) supports the same fixed-temperature option.
`configs/base.yaml` gets `agent.temp_learning_rate: 0` (wired into `cql_trainer.py`'s
`CQLConfig(...)`, disabling `temp_optim` exactly as `alpha_learning_rate: 0` disables `alpha_optim`)
and `agent.initial_temperature: 0.2` -- grounded in two independent references rather than picked
in isolation: it's the original SAC paper's own commonly-cited fixed value for continuous control,
and it's close to where this run's own `temp` sat (0.27 at step 30k) just before the pathological
collapse took hold, the same "paper precedent + our own run's early trajectory" logic already used
to justify `initial_alpha=1.0`.

**Not yet empirically confirmed** -- this is now the 5th distinct failure across 5 full runs
(raw outlier domination -> QR-insufficient-at-scale -> alpha-collapse -> alpha-explosion ->
actor-collapse-via-temp-decay), and every prior fix in this chain was mechanistically sound but
still needed a real run to prove out (the alpha fix, for instance, genuinely solved the critic-
divergence problem yet still shipped with this undiscovered actor-collapse issue underneath it).
A validation run is the immediate next step; given the pattern so far, a full 100k-step run should
be treated as still provisional until its backtest is inspected for state-dependent quoting
behavior specifically (varying offsets across different inventory/market conditions), not just a
converging loss curve or a superficially positive equity number.

## GPU default fix -- every training run so far had been running on CPU (2026-09-07)

While investigating why the fixed-alpha run (previous section) took ~21 hours, found that
`train_pilot.py`'s `--device` flag defaulted to `'cpu'` unconditionally, ignoring
`configs/base.yaml`'s own `experiment.device: cuda` -- that config key was never actually wired
into this script. **Every CQL training run to date, across all 5 fix-cycle attempts, trained on
CPU** despite two RTX 3090s on the same machine that were, at the time, mostly idle (running
unrelated jobs from other users at 96-98% utilization on both GPUs, but with 12-19GB free on
each -- checked directly via `nvidia-smi`).

Measured directly with a short test run (500 steps, `--device cuda:0`): ~0.06-0.09s/step on GPU
vs. ~0.6-1.1s/step on CPU, a **~10x speedup**, using under 400MB of GPU memory for this model (a
tiny 4x64-unit MLP, batch size 256) -- comfortably within the 12-19GB free on either GPU, no
memory-pressure risk confirmed before committing to a full run on it.

**Fix**: `train_pilot.py`'s `--device` default now reads `configs/base.yaml`'s
`experiment.device` (falling back to CPU only if CUDA is unavailable), matching the pattern
already used by `encoder/pretrain.py`, rather than a second, silently-inconsistent hardcoded
default. `--device` is still available as an explicit CLI override. `run_full_pipeline.sh`
updated with a comment explaining the new default rather than needing an explicit flag.
`as_encoder_signal.py`'s own separate, deliberate CPU choice (documented inline: avoids
contending with other users' GPU memory for an inference-only workload already fast enough on
CPU) was left untouched -- not the same bug, a different, already-justified tradeoff.

A 6th full run was launched immediately with this fix plus the temp fix from the previous
section (`--device cuda:0` explicit for this one run, to not depend on the fix having actually
taken effect silently) -- in progress as of this writing.

## Sixth full run's backtest exposed a collapsed critic, not just a collapsed actor -- alpha fix reverted after re-reading the CQL paper directly (2026-09-07)

The GPU run with both the alpha and temp fixes (previous two sections) trained cleanly
(critic_loss 8,176 -> 477 over 100k steps, alpha=1.0 and temp=0.2 both held exactly fixed, zero
drift) in 5,975.9s (~1h40m, vs. ~21h on CPU). But its backtest was bad across all three coins in
three different-looking ways: BTC catastrophic (-$1,175,006.06 equity, 110,881 fills, -874.97
final inventory), ETH badly negative (-$1,055.98, 394 fills, -20.20 inventory), SOL completely
inactive (0 fills, $0 equity all day).

**Root cause, confirmed by inspecting the policy's raw output directly**: the actor was still
outputting a fully constant action -- `bid_offset=1.2216`, `ask_offset=0.8374`, identical across
BTC/ETH/SOL and every inventory level tried. The temp fix (previous section) did not fix the
actor-collapse problem; it only stopped `temp` from decaying. The three different-looking
backtest failures are the SAME bug interacting differently with each coin's price scale: the same
fixed *dollar* offset is a ~0% relative spread against BTC's $90k+ price (near-continuous
crossing -> catastrophic fills) and a huge relative spread against SOL's ~$130 price (never
crossed -> 0 fills) -- not evidence of three separate bugs.

Going one level deeper: queried the critic directly, sweeping the action from -5 to +5 at a fixed
real state, and separately querying 10 different real states at a fixed action. **Q(s,a) came
back identical (3.2882) in both sweeps.** The critic itself had collapsed to a near-constant
function of everything, not just the actor riding on top of a healthy critic (as in the previous
section's diagnosis). With no gradient signal distinguishing any action from any other, the actor
settling on one arbitrary fixed action is the inevitable consequence, not an independent bug.

**Researched whether this is a known CQL pathology before proposing anything**: Cal-QL (Nakamoto
et al., 2023) and ACL-QL (2024) both document that a conservatism weight held fixed and too large
for the domain collapses/flattens the Q-function's ability to differentiate actions -- exactly
what was found here. This directly implicated the previous section's fix: disabling the
Lagrangian dual and fixing `alpha=1.0` applied CQL's full, undiminished conservative penalty from
step 1 for the entire run, with nothing to back it off if that turned out to be too strong.

**Re-read the CQL paper's own appendix directly** ("Choice of alpha", Kumar et al., 2020) rather
than continue reasoning from a paraphrase, and found the earlier justification for abandoning the
dual (and the corresponding Report 02 claim) was a misreading: the paper's OWN main D4RL Gym
MuJoCo results use the **Lagrangian variant with tau=10.0**, and state it "outperforms the version
with a fixed alpha on the gym-MuJoCo D4RL benchmarks" -- fixed alpha in their experiments is used
only for Atari (discrete actions, data-scarcity regime), never continuous control. This means:
1. tau=10.0 (the ORIGINAL library default this project moved away from) is the paper's own
   validated value for exactly this project's kind of domain, not an uncalibrated default as
   previously described.
2. This is independently corroborated by this project's own data: both the tau=0 run and the
   original tau=10 run showed the raw OOD-vs-data gap naturally settling around 9.6-10.8,
   regardless of alpha's very different magnitude in each ((1.39-27,271) vs. gradually shrinking
   toward 0) -- two different alpha regimes on the same critic/data pointing at the same number
   the paper arrived at independently.
3. Re-reading the original tau=10 run's own trajectory (conservative_loss: -29.1 at step 10k ->
   +0.008 at step 100k) shows alpha wasn't stuck in a stable collapse -- it was still visibly
   converging toward this exact equilibrium when the 100k-step budget ran out. Ending near 0 was
   a mid-convergence snapshot, misread at the time as a terminal failure.

**Fix**: reinstated the Lagrangian dual. `configs/base.yaml`: `alpha_threshold` back to `10`
(from 0); `alpha_learning_rate` set to `1e-5` (re-enabled, and lower than d3rlpy's own default
`1e-4`) specifically to slow the dual's early-training response, since the critic starts
essentially undifferentiated at step 0 and the gap is artificially low early on regardless of the
true long-run equilibrium -- a slower dual should track the gap's real trajectory rather than
overreact to its noisy start; `initial_alpha` raised from `1.0` to `2.0` to start closer to the
expected equilibrium and shorten the distance (and therefore overshoot risk) the now-slower dual
has to travel. The `temp` fix from the previous section is unaffected and kept as-is -- that
diagnosis (entropy target trivially satisfied, dual has no equilibrium) is independent of the
alpha mechanism.

Report 02's CQL-deviation paragraph rewritten to correct the earlier (wrong) claim about the
paper's MuJoCo precedent and narrate the full alpha saga honesty, recompiled, zero broken
references. Three papers pulled into `papers/` for direct reference rather than working from
paraphrases: `Conservative Q-Learning for Offline RL.pdf` (Kumar et al., 2020), `Soft Actor-Critic
Algorithms and Applications.pdf` (Haarnoja et al., 2018), `Cal-QL Calibrated Offline RL
Pre-Training.pdf` (Nakamoto et al., 2023).

**Not yet empirically confirmed** -- this is the 6th distinct training-pipeline failure across 6
full runs. A 7th run, with this alpha reversion plus the still-standing temp fix, is the next
validation step.

## Seventh full run: actor still constant under two different alpha regimes -- traced to weight_decay, not alpha (2026-09-07)

[Backfilled 2026-09-09: this section was missing from the log despite the corresponding code fix
already being committed (`d69c0fc`, "remove actor weight_decay after it collapsed the actor's
weights") -- added retroactively from that commit's own diagnosis, so the written record matches
what was actually found and fixed at the time.]

The 7th run (previous section's alpha reversion to the Lagrangian dual at `tau=10`, temp fix from
two sections earlier kept) still produced a fully state-independent constant action across
BTC/ETH/SOL -- the same symptom as the 6th run's collapsed critic, but now under a completely
different alpha regime (Lagrangian dual, not fixed `alpha=1.0`). That itself was informative: the
actor collapsing identically under two different alpha mechanisms ruled out alpha as the cause of
this specific symptom, regardless of which regime is in use.

**Root cause, found by inspecting the saved network directly, not just its output**: every actor
layer had collapsed to near-zero weights (abs_mean 0.001-0.002), while the critic's weights under
the identical `weight_decay=1e-4` stayed healthy (abs_mean 0.04-0.16). Same penalty applied to
both networks, very different outcome, because the actor's gradient is indirect (maximize the
critic's own estimate for whatever action it outputs) and much weaker than the critic's direct
TD-regression signal -- `weight_decay` simply won outright against the actor's weaker
counter-signal over 100k steps.

**Fix**: d3rlpy's own `AdamFactory` defaults `weight_decay` to 0; CreditRL's `1e-4` was one shared
value applied to both actor and critic optimizers, never separately validated for the actor
specifically. Split `configs/base.yaml`'s single `weight_decay` into `actor_weight_decay` (0,
reverted to library default) and `critic_weight_decay` (1e-4, kept -- confirmed healthy).

**Not yet empirically confirmed** -- this is the 7th distinct failure across 7 full runs. An 8th
run, with this weight_decay fix plus the still-standing alpha/temp fixes, is the next validation
step (see the following section for its result).

## Eighth full run: actor weights healthy but the whole encoder outputs exactly zero -- dying ReLU, fixed with swish (2026-09-07)

The 8th run (previous section's actor `weight_decay=0` fix) trained with the same alpha
trajectory as the 7th run (1.95 -> 0.80, still trending down, unaffected by the actor-only
weight_decay change, as expected) and produced a much better-looking backtest: BTC's final
inventory dropped from -875/-371 in the two previous runs to **-0.18**, and fills dropped from
110-127K to 23,402. ETH stayed modestly positive ($155.00, 308 fills, 5.6 inventory). SOL was
still fully inactive (0 fills, $0 equity).

**Verified before declaring progress**: inspected the actor's saved weights directly -- healthy
this time (abs_mean 0.06-0.10 across every layer, vs. the previous run's 0.001-0.002), confirming
the weight_decay fix worked exactly as intended. But the action was *still* perfectly constant
(`bid_offset=1.0590`, `ask_offset=1.0541`, std=0.0000) across BTC/ETH/SOL and every inventory
level -- a third, distinct mechanism, not the same one just fixed.

**Root cause, found by inspecting the encoder's own output** (not just the final action):
`encoded.mean()=0.0, encoded.std()=0.0, encoded.min()=0.0, encoded.max()=0.0` -- literally every
one of the 64 hidden units in the final encoder layer returned exactly zero, for all 3,000
genuinely different real observations tried. This is dying ReLU: every unit's pre-activation
landed negative for the whole input distribution, and since ReLU's own gradient is exactly zero
there too, gradient descent can never revive a dead unit once it happens -- permanent for the
rest of training. This explains why SOL had exactly 0 fills specifically: SOL's entire day only
ranged $129.83-$137.80 (mean tick-to-tick move $0.007, max single move $0.23 all day) against the
same constant ~$1.05 offset applied to every coin -- a quote that can never be reached given how
little SOL actually moved, while the identical offset against BTC's ~$90k price is a ~0.001% move
(near-constant crossing, 23,402 fills) and against ETH's price happened to land in between
(comparable order of magnitude to the AS baseline, but coincidentally, not because the policy is
coin-aware).

**Fix**: `configs/base.yaml` gets an explicit `agent.activation: swish` (was an unset, implicit
`'relu'`, d3rlpy's own library default, through all 8 runs so far), wired into both the actor's
and critic's `VectorEncoderFactory` in `cql_trainer.py` -- applied to both networks, not just the
actor, since the critic's own Q-values looked suspiciously flat in an earlier run too (previously
attributed to over-conservative fixed alpha), consistent with the same mechanism possibly having
affected it as well, and there being no strong evidence to treat the two networks differently.
`swish` ($x \cdot \text{sigmoid}(x)$) has a small but genuinely non-zero gradient everywhere,
including for negative inputs, so a unit can no longer get permanently stuck at exactly zero the
way it can under plain ReLU -- d3rlpy's only non-ReLU options are `gelu`/`tanh`/`swish`/`none`/
`geglu` (confirmed directly in its source, no `leaky_relu`); `swish` is the standard choice for
this exact failure mode in the literature.

**Not yet empirically confirmed** -- this is the 8th distinct failure across 8 full runs. A 9th
run, with this activation fix plus the still-standing alpha/temp/actor-weight_decay fixes, is the
next validation step.

## Ninth run: the scaler fix itself exposed a critic divergence, isolated and fixed with gradient clipping (2026-09-07)

Launched a 9th run with the swish fix alone (previous section), but killed it at step 20,000 once
the scaler bug below was found and needed a full dataset rebuild to test -- no full backtest from
this run. A 10th run, with both the swish fix and the scaler fix, was then launched.

**The 10th run diverged in a new, more severe way within its first checkpoint**: `critic_loss =
-4,485,407,109` and `conservative_loss = -8,261,544,037` at step 10,000 -- both catastrophically
large negative numbers, a different failure signature from anything seen in the previous 9 runs
(those were positive and in the thousands-to-millions range, not billions). Inspecting the saved
critic's weights directly confirmed a genuine explosion: abs_mean 1.0-3.1 across every layer, vs.
a healthy run's 0.02-0.05.

**Isolated the true cause by direct comparison rather than guessing**: reloaded the 9th run's
(killed, but partially trained) checkpoints at the same steps (10k, 20k) -- swish activation, but
still the OLD, buggy scaler bounds -- and its critic weights were healthy (abs_mean 0.02-0.05) at
both steps. This rules out swish as the cause. The scaler fix itself is what exposed this: the
old, technically-wrong bounds (see previous section, recent_return's degenerate-IQR window) were
accidentally crushing that feature's real signal to roughly 1/1000th of its true magnitude before
it ever reached the network -- and that accidental attenuation was quietly keeping the critic's
TD-bootstrap recursion (`Q(s,a) ~= r + gamma*Q(s',a')`, a well-documented deep-RL divergence mode
whose compounding-instability risk traces back to DQN's original stabilization tricks) numerically
tame. Correcting the scaler removed that accidental protection and exposed a pre-existing
instability that had never been triggered before, because `recent_return`'s real-scale signal had
never actually reached the network with meaningful magnitude in any prior run.

**Fix**: `configs/base.yaml` gets `agent.critic_grad_clip_norm: 1.0`, wired into
`cql_trainer.py`'s critic `AdamFactory(clip_grad_norm=...)` -- gradient-norm clipping, the
standard, near-universal safeguard against exactly this failure mode. Flagged explicitly as
different in kind from every other fix in this file: `1.0` is a commonly-used default across
published deep-RL implementations, not a value derived from this project's own measured data the
way `tau=10`, `swish`, or the scaler fix were. Applied to the critic optimizer only, matching the
specific measured evidence (the actor's weights were not checked in the diverged run, and the
actor's own optimizer was only just carefully re-tuned via the weight_decay fix -- no reason yet
to touch it further).

**Verification**: a short 3,000-step smoke test (not a full 100k-step run) launched first,
specifically to check the critic's weight norms stay bounded before committing another ~1.5-2
hour full run to an unvalidated new mechanism -- in progress as of this writing.

## Gradient clipping insufficient; the 10th run's genuine progress exposed a state-design gap, not a training bug -- action space switched from dollar offsets to bps-of-mid (2026-09-08)

The 10th run (gradient clipping, previous section) diverged even more severely than before:
`critic_loss` reached -1.9 to -2.05 trillion by steps 80k-90k (vs. billions in the run that
motivated adding clipping), confirming clipping alone doesn't fix this -- it bounds the size of
any single gradient update, but can't prevent many small, correctly-clipped updates from
compounding into a huge drift over 100,000 steps if there's a persistent, systematic bias, which
is a different problem than clipping is designed to solve. **However**, querying the final
checkpoint's actual Q(s,a) on real data returned small, sane values (~-0.0003 to -0.0005) --
strong evidence the astronomical training-time loss numbers are a numerical artifact of the CQL
conservative-penalty's log-sum-exp computation (exponentiating even moderately-sized Q-values can
overflow well before the underlying quantity is actually unreasonable) rather than proof the
trained model is meaningless.

**Checking the actual policy output confirmed real progress**: for the first time across 10 runs,
the actor's bid/ask offsets genuinely varied with inventory -- a ~10-unit swing between flat and a
+/-5 position, on all three coins, non-trivial relative to the tiny within-inventory-level std
(0.02-0.5). This is the market-making skew behavior the whole exercise is meant to produce.

**But offsets were nearly identical in absolute dollar terms across BTC/ETH/SOL** (all in the
35-64 range), which is catastrophic given the ~700x price-scale gap between them: proportionally
near-zero on BTC (16,854 fills, near-continuous crossing) and proportionally enormous on SOL (0
fills, never once reached). Traced this to the actual state design, not a training bug: the
"secondary" agent's observation (Report 02) is `[recent_vol, recent_intensity, recent_return]`
plus inventory/time/calendar/vol-regime -- it never includes `mid` or any other price-scale
signal, so there is no way, even with perfect training, for this policy to know which coin it's
quoting. Every previous fix in this file was a bug in the training *mechanics*; this is a gap in
the state/action *design* that no amount of further training-dynamics debugging would close.

**Options considered** (put to the user for a decision rather than picked unilaterally, given
this is a design choice, not a bug fix): (A) add `mid` to the observation and hope the network
learns to condition on it; (B) change the action space to a spread relative to mid (basis points)
instead of raw dollars, converting to dollars only at the point a quote is actually constructed;
(C) train a separate policy per coin; (D) a full relative-unit rework of P&L/reward terms too.
**Chose (B)**: matches the convention the AS benchmark itself already uses throughout Report 02
(reservation-price deltas are relative to mid, not absolute dollars) rather than inventing a new
one, and fixes the failure mode by construction (the same learned bps value is automatically the
right proportional spread on every coin) rather than hoping the network infers the right scaling
from a raw price feature (A) or giving up on a single generalized cross-coin policy (C).

**Implementation**: `episode_construction_full.py`'s action-label computation changed from
`bid_offset = mid - own_bid` (dollars) to `bid_offset = (mid - own_bid) / mid * 10000` (basis
points; ask_offset symmetric) -- basis points rather than a raw fraction (~0.0007) specifically to
avoid reintroducing a near-zero-magnitude column at risk of the same degenerate-IQR scaler bug
fixed 2026-09-07. `backtest_policy.py`'s quote-construction step updated to convert the policy's
bps output back to a dollar offset using the CURRENT mid at that point in the backtest (`bid =
mid - bps/10000*mid`), since the same bps value corresponds to a different dollar amount as price
moves through the day. No change needed to `rl_dataset.py` (reads whatever units the episode
columns are already in), the reward computation (`trading_pnl`/`holding_pnl` come from actual
fills, never from `bid_offset`/`ask_offset`), or the scaler machinery (`_robust_bounds` refits
from whatever units the action data is actually in).

**Verified directly on real, already-existing data before touching the pipeline further**:
applying the same bps conversion post-hoc to the OLD (dollar-unit) episode files' real
`bid_offset` values showed the fix does what's intended -- BTC/ETH/SOL's old dollar-mean offsets
spanned two orders of magnitude (-16.33, 4.19, 0.13), while the same data in bps terms lands in a
comparable single-to-low-double-digit range across all three (-1.78, 12.97, 9.79).

**Not yet run** -- this requires a full corpus rebuild (Stage 1, `episode_construction_full.py`,
~2 hours) since `bid_offset`/`ask_offset` are baked into the per-hour episode parquet files, every
existing file is now stale under the new definition. Held pending explicit sign-off before
launching either the rebuild or the subsequent training run, given the time cost (~4 hours total)
and this project's track record of further hidden issues surfacing at each stage.

## The bps action-space run confirmed the coin-scale fix but exposed the critic divergence is real, not benign -- switched from CQL to Cal-QL after 4 unsuccessful alpha-targeted fixes (2026-09-09)

The full pipeline run with the bps action space (previous section) rebuilt the corpus cleanly
(3,678,172,280 rows, ~2h) and trained for 100k steps (~1h50m). Its backtest: BTC/ETH/SOL all
`equity=$0.00, fills=0`. Checking the final actor's raw output directly showed why: offsets had
drifted to ~30bps for all three coins by step 100k (up from ~4-5bps at step 60k) -- and this
project's own trade data shows the single largest tick-to-tick move all day, for any of the three
coins, tops out at 16.9-19.3bps (99th percentile only 1.7-3.8bps). A ~30bps offset is
mechanically un-fillable regardless of coin, confirming the bps fix itself worked exactly as
intended (all three coins now get the same, coin-appropriate proportional offset -- the original
problem this run set out to fix) while revealing a new one.

**Backtesting the already-saved step-60,000 checkpoint (free, no retraining) ruled out "just use
an earlier checkpoint" as a fix**: BTC +$127,291/60,644 fills/+604.7 inventory, ETH
+$36,352/35,926/+3,557.6, SOL +$676,250/88,351/**+168,646** -- large positive equity, but from a
completely unhedged, runaway one-directional position, not genuine market-making (the same
"spread too tight, near-continuous crossing" pathology from the very first failed run, now
recurring at the bps level). The actor oscillates between too-tight (runaway inventory) and
too-wide (zero fills) rather than settling on a moderate, sensible spread at any point in the run
-- cherry-picking a checkpoint that happens to look better was explicitly rejected as exactly the
"tune until fold 5 looks good" methodology this project has been trying to avoid throughout.

**Given this was the 4th unsuccessful fix specifically targeting the same underlying critic-
divergence/actor-instability problem** (`alpha_threshold` 0, fixed `alpha=1.0`, `alpha_threshold`
10 reinstated, gradient clipping -- REVISION_PLAN.md's dedicated sections above), treating it as
another alpha-adjacent hyperparameter guess was abandoned in favour of working from the actual
CQL math. The conservative penalty is `alpha * (E_{s~D,a~pi}[Q(s,a)] - E_{s,a~D}[Q(s,a)] - tau)`
-- designed to push down Q-value estimates for actions the policy would take but the data doesn't
support, with **no floor on how far down it can go**. Over 100k steps, gradient descent can
satisfy this penalty by driving those estimates toward unboundedly negative values instead of
learning a genuinely calibrated value function -- consistent with everything observed:
`conservative_loss` growing monotonically more negative without bound (reaching -1.4 trillion by
this run's end) and an actor trained to maximize this same increasingly-corrupted critic drifting
erratically rather than converging.

This is not specific to this project: it is the named, documented failure mode Cal-QL (Nakamoto
et al., 2023 -- already pulled into `papers/` during the earlier alpha investigation) exists to
fix, stating plainly that "conservative offline RL methods... produce Q-value estimates that are
dramatically underestimated compared to true returns." Their fix: floor the policy-sampled
Q-value used in the conservative penalty at the dataset's own empirical value,
`max(Q(s,a), V(s))`.

**Checked whether this needs a custom implementation before assuming so**: d3rlpy has Cal-QL
natively built in (`CalQLConfig`/`CalQL`). Read its source directly -- `CalQLConfig` is a strict
subclass of `CQLConfig` (identical hyperparameters, confirmed by inspection, not assumed), and
its entire behavioural difference from CQL is one line, `torch.maximum(values, returns_to_go)`,
exactly the paper's formula. `returns_to_go` (the Monte-Carlo value estimate) is computed
automatically by d3rlpy from the dataset's own existing reward trajectory (`need_returns_to_go`
property triggers this internally) -- no changes needed to episode construction or the dataset
pipeline.

**Fix**: `cql_trainer.py`'s `build_cql_config` now returns `CalQLConfig` instead of `CQLConfig`,
every other hyperparameter (alpha, temp, actor weight_decay, swish, gradient clipping, bps
actions) unchanged. Verified directly: `algo.need_returns_to_go` returns `True`, confirming the
calibration mechanism is actually active, not silently falling back to plain CQL behaviour.
`train_pilot.py`'s docstring/log message updated for accuracy.

**Not yet run** -- held pending explicit sign-off per standing practice, given the corpus (already
correct under the bps fix) doesn't need rebuilding again, only a new training run (~1h50m +
backtest).

## Plain Cal-QL insufficient -- its calibration only covers part of the conservative penalty, extended to cover the rest (2026-09-09)

Ran the Cal-QL switch (previous section). One genuine, real improvement: `actor_loss`, which
oscillated wildly under plain CQL (-4,380 at one checkpoint, -965 at another), stayed smooth and
stable throughout (settling at ~-0.27 from step 20k onward). But `critic_loss`/`conservative_loss`
still diverged almost identically to the pre-Cal-QL run: -988B by step 80k (vs. -772B on the
equivalent CQL run at the same step) -- Cal-QL alone did not fix the underlying problem.

**Diagnosed by re-reading d3rlpy's actual computation, not by guessing again.** CQL's conservative
penalty combines three components into one log-sum-exp: two policy-sampled terms
(`policy_values_t`, `policy_values_tp1`) and one uniformly-random-action term (`random_values`,
the critic evaluated on actions sampled uniformly across the whole action range).
`CalQLImpl._compute_policy_is_values` -- the ONLY method Cal-QL overrides -- floors the two policy
terms at the dataset's own empirical return (`max(Q, V(s))`). It never touches
`_compute_random_is_values`. That term stays completely uncalibrated in d3rlpy's own
implementation. Since the actor trains against the (now-calibrated) policy terms and its loss
genuinely stabilized, while the critic's loss (which incorporates the still-uncalibrated random
term) kept diverging almost unchanged, the random-action term is the strongly-implicated remaining
source: the critic evaluated on far-out-of-distribution random actions apparently still
extrapolates to unboundedly extreme values, exactly what Cal-QL's calibration principle is meant
to prevent, just not wired up to this code path.

**Fix**: `src/agents/full_cal_ql.py`, a new module defining `FullyCalibratedQLImpl` (subclasses
d3rlpy's `CalQLImpl`, overriding `_compute_conservative_loss` to also floor `random_values` at the
same `returns_to_go` used for the policy terms -- confirmed the broadcasting is identical:
`returns_to_go` is `(batch, 1)`, `random_values` is `(n_critics, batch, n_action_samples)`, and
`torch.maximum` left-pads `returns_to_go` to `(1, batch, 1)` the same way it already does for the
policy terms) and `FullyCalibratedQLConfig`/`FullyCalibratedQL` (thin subclasses of d3rlpy's
`CalQLConfig`/`CalQL`, reusing its entire construction and reassigning the built impl's class in
place -- safe since the new impl class adds no `__init__`-time state, only the one overridden
method). This is the identical, published Cal-QL formula applied to a gap in one library's
implementation of it, not a new invention. `cql_trainer.py` now builds
`FullyCalibratedQLConfig` instead of `CalQLConfig`.

**Verified before committing to a full run**: a synthetic-data smoke test (5,000 random
transitions, 5 gradient steps) confirmed the impl class correctly swaps to
`FullyCalibratedQLImpl` after `build_with_dataset`, and a real training step executes without any
shape/broadcasting error.

**Not yet run at full scale** -- pending explicit sign-off. No corpus rebuild needed (only the
algorithm class changed, not the data).

## The real source of the divergence: an unstable calibration floor over very long episodes, not the random-action term (2026-09-09)

The extended-Cal-QL run (previous section) completed at full scale: `critic_loss` still reached
-918B by step 100k, barely different from plain Cal-QL's -988B -- calibrating the random-action
term did not meaningfully help either. Backtest: BTC +$61,923/358,824 fills/+30.8 inventory, ETH
-$733/222,657/+30.9, SOL +$15/9,188/+32.0 -- still excessive churn, though notably all three
coins converged to a similar, moderate inventory this time rather than one runaway direction.

**Root-caused by direct instrumentation of the real trained model, not by guessing again.**
Checked each candidate mechanism in turn against real data: data-action `Q(s,a)` on 2,000 real
training transitions is small and sane (mean -1.65, tight range) -- ruling out the data term.
Raw random-action `Q` values (before flooring) are also small and sane (-59.8 to ~0) -- ruling out
the random term itself being the raw source, and confirming the floor mechanically works
(`torch.maximum` correctly clamps values up when tested directly). The actual problem is the floor
value itself: `returns_to_go`, computed via d3rlpy's `_compute_return_to_go` using this model's
own real fitted reward scaler, measured across many real transitions: **mean -269, std 3,561,
range -35,886 to +4,456**. Cal-QL's calibration assumes this Monte-Carlo return estimate is a
reasonably stable, bounded quantity -- true in the short, fixed-length episodes (hundreds of
steps) it was validated on (D4RL/MuJoCo). This project's episodes are hour-long blocks at 70ms
resolution, tens of thousands of ticks each -- a far longer horizon for the discounted sum to
accumulate over, and far more opportunity for a single outlier reward to dominate it. When an
occasional return-to-go of several thousand becomes the floor for a whole batch, it stops gently
calibrating the conservative penalty and starts overriding it with something enormous.

**Fix**: clip `returns_to_go` to `1/(1-gamma)` (1000 for this project's `gamma=0.999`) before use
as the calibration floor, in `src/agents/full_cal_ql.py`'s `FullyCalibratedQLImpl`. Not an
arbitrary number: it's the actual mathematical bound on a discounted geometric sum of unit-scale
(post-reward-scaling) rewards -- any return-to-go beyond it reflects the long-episode Monte-Carlo
estimate's own instability, not a genuinely larger value than the reward scale permits. Verified
with a synthetic-data smoke test (impl class swap + a real training step, no errors) before
committing to a full run.

**Cross-checked against this project's own literature blueprint before this fix** (CreditRL,
Khraishi & Okhrati 2022; AMM-ORL, Guo et al.): confirmed CreditRL uses plain library-default CQL
(alpha_threshold=10, alpha_learning_rate=0.0001, initial_alpha=1, all untouched defaults) and
reports no comparable divergence -- consistent with this being a domain-specific interaction
(episode length) rather than a generic CQL defect neither paper needed to solve. Also confirmed,
directly from AMM-ORL's own text, that CQL is their best-performing and most stable algorithm in
head-to-head comparison against TD3+BC/AWAC/BC for market-making specifically ("TD3+BC had poor
stability during training... CQL converges slower but has stable results and performs the best in
most cases") -- ruling out switching to TD3+BC as a "safer" alternative, since the literature this
project is built on found the opposite in this exact domain. Also noted AMM-ORL's own training
budget (10k initial + 30k fine-tuning steps) is far shorter than this project's 100k; worth
checking early checkpoints of the next run against that budget too, independent of whether this
fix fully resolves the divergence.

**Not yet run at full scale** -- pending explicit sign-off. No corpus rebuild needed.

## Decisive isolating diagnostic: the divergence was never in CQL/Cal-QL at all -- reverted the two unhelpful extensions, gamma investigation launched (2026-09-09/10)

The returns_to_go-clipping run (previous section) produced a critic-loss trajectory statistically
indistinguishable from the run before it (-14.9M vs -10.9M at step 10k, -32.8B vs -26.6B at step
30k) -- a third consecutive fix targeting the conservative-penalty/calibration mechanism with zero
measurable effect. Rather than propose a fourth adjustment to the same mechanism, ran a clean
isolating diagnostic instead of guessing again: **`conservative_weight=0`**, disabling CQL's
conservative penalty entirely (`conservative_loss` confirmed exactly `0.0` at every checkpoint --
the penalty was genuinely off, not just small).

**The critic still diverged.** `critic_loss`: 126.6 (10k) -> 4,349 (20k) -> 124,174 (30k) ->
3,017,983 (40k) -- exponential blow-up, now growing unboundedly *positive* instead of negative.
This is decisive: with the penalty completely removed, there is nothing left to have caused a
negative-direction divergence, so the positive-direction one it produces instead is the plain,
undocumented Q-learning overestimation bias that CQL/Cal-QL's penalty exists to counteract in the
first place -- not a new bug, the well-known failure mode conservative offline RL methods are
built to prevent. Combined with every previous run (alpha 0 to 27,271, conservative_weight 0 to
5, all of which diverged, just in whichever direction the current penalty strength happened to
push): the divergence was never caused by CQL's conservative penalty or Cal-QL's calibration
specifically. Every configuration of that mechanism diverges; the mechanism only controls which
direction. The real problem is upstream, in the underlying TD-bootstrap process itself, most
likely: `gamma=0.999` gives an effective horizon of `1/(1-gamma) ~= 1,000` ticks, and this
project's episodes are tens of thousands of ticks long -- directly consistent with the wildly
unstable `returns_to_go` values measured a section ago (std 3,561, range -35,886 to +4,456), all
symptoms of the same long-horizon bootstrap compounding a small per-step bias into something
enormous, regardless of which direction the bias happens to point.

**Reverted the two extensions that this diagnostic confirmed were never addressing the real
mechanism**, rather than leave unearned complexity in the codebase now that they're known not to
matter: `src/agents/full_cal_ql.py` (both `FullyCalibratedQLImpl`'s random-action-term calibration
and its `returns_to_go` clipping) deleted entirely; `cql_trainer.py` reverted to building plain
d3rlpy `CalQLConfig`. The base switch from CQL to Cal-QL itself is kept -- unlike the two
extensions, it had a genuine, independently measured benefit (`actor_loss` stabilized, no longer
oscillating wildly) that holds regardless of what turned out to actually be driving the
critic-level divergence.

**Next diagnostic, launched**: `gamma=0.99` (effective horizon ~100 ticks, an order of magnitude
less room for the same bias to compound), `conservative_weight` left at its normal value (5.0) to
isolate gamma as the only variable. 40,000-step run, same short-diagnostic pattern as the
`conservative_weight=0` test above -- not yet a proposed permanent config change, held pending this
result.

## Root cause of the recurring actor collapse found: conservative_weight=5.0 flattens the critic's real, learnable action-dependence -- calibrated to 0.1 (2026-09-10)

The `gamma=0.99` diagnostic (previous section) didn't fix the loss divergence (nearly identical
trajectory to `gamma=0.999`), but its backtest looked deceptively good (small equity, low fills,
near-zero inventory on all three coins) -- checking the actual policy output showed why: still a
fully constant action (~4.43bps, std 0.0001-0.0004, indistinguishable by coin or inventory), just
one that happened to land on a plausible-looking magnitude by coincidence. This is the same
constant-action-collapse symptom that has now recurred under at least three genuinely different,
already-fixed mechanisms (actor `weight_decay`, dead ReLU, and now again with both of those
healthy) -- a pattern that pointed toward something more structural than a fourth one-off bug.

**Root-caused by directly measuring the critic's actual shape, not just its output on one sweep.**
Checked `Q(s,a)` sensitivity on real training states at the (`gamma=0.99`, `conservative_weight=5`)
checkpoint: **exactly constant** (2.936653) across a +/-20bps action sweep, at every state tried.
Checked the same thing on the already-saved `conservative_weight=0` diagnostic checkpoint (had to
re-register the deleted `FullyCalibratedQLConfig` class as a stub just to deserialize the old
checkpoint -- its network structure is identical to plain Cal-QL, only its loss computation
differed, which doesn't matter for reading saved weights): **smoothly, monotonically decreasing**
as the offset widens (0.4223 -> 0.4177), an economically sensible relationship matching the reward
formula's own `spread_cost` term (`-spread_penalty * (ask - bid)`).

This is decisive: CQL's conservative penalty, at `conservative_weight=5.0`, was never letting the
critic learn from the real, existing action-dependent reward signal at all -- confirmed the signal
genuinely exists by checking real data directly: fills are extremely rare (**3 out of 257,143
ticks, 0.001%**, for one real candidate's real trading day), so `trading_pnl` (the only fill-gated
reward term) is a mere **0.21% of total reward variance**. But `spread_cost` -- a direct, dense,
per-tick function of the agent's own quoted spread, gated on nothing -- is **13.3%** of reward
variance. `holding_pnl` (state-driven, no action-dependence: exogenous price movement acting on
past inventory) dominates at 86.7%. The action-dependent signal is real but modest, and at
`conservative_weight=5.0` the penalty was completely overwhelming it rather than refining it.

**Why CreditRL's own validated value (5.0) doesn't transfer**: in their domain (consumer loan
pricing), every action has an immediate, direct outcome (the customer accepts or rejects the
offered price) -- there is no analog to a resting limit order that sits unfilled 99.999% of the
time. Their reward's action-dependence is never at risk of being drowned out by a large,
action-independent component the way this project's `holding_pnl` can do here. This is not a
project-specific invention: Cal-QL (Nakamoto et al., 2023) and ACL-QL (2024) both explicitly
document that a conservatism weight fixed too large for the domain flattens the Q-function's
ability to differentiate actions -- already cited in this file when reasoning about `alpha`, but
never checked against `conservative_weight` (the fixed multiplier `alpha` itself is applied on top
of) until now.

**Calibration sweep**: `conservative_weight` in `{0.1, 0.5, 1.0, 2.0}`, 15,000 steps each (short
proxy, not a full run), dataset built once and reused across all four to save time. Checked both
the loss trajectory and the actual Q-vs-action shape at the end of each:

| conservative_weight | critic_loss @ 5k / 10k / 15k | Q-shape (-20bps -> +20bps) |
|---|---|---|
| 0.1 | 213 -> 308 -> **483** | smooth, monotonic, sensible: 13.14 -> 12.91 |
| 0.5 | 2,308 -> 8,618 -> **-21,509** | mostly sensible, one erratic outlier at +20bps (1,083) |
| 1.0 | 5,942 -> -73,343 -> **-2,396,487** | smooth, monotonic, sensible: 10.29 -> 3.90 |
| 2.0 | 8,779 -> -1,354,576 -> **-42,338,228** | sensible direction but visibly flatter (2.54 -> 2.46) |

`0.1` is the clear standout: the only value that stayed numerically bounded across the full 15k
steps, with a clean, sensible Q-shape. Every larger value reproduced the same divergence pattern,
arriving faster and more severely as the weight increased -- `0.5` is already ~40x larger in
magnitude than `0.1` at the same step count, `1.0` thousands of times larger, `2.0` tens of
thousands of times larger.

**Fix**: `configs/base.yaml`'s `agent.cql_alpha` (-> `conservative_weight`) changed from `5.0` to
`0.1`. Verified the build picks it up correctly.

**Not yet validated at full scale** -- the 15k-step sweep is a short proxy, and every divergence
seen in this project so far has been exponential, so `0.1` could still diverge later in a full
100,000-step run. That full run is the real test, launched now.

## Report 02 vs. the actual reward code: a real discrepancy found and fixed, not just dead config (2026-09-10)

While auditing the config for genuinely dead/unused keys (in the same pass that found
`env.max_inventory` is declared but never read anywhere), two more flagged keys turned out to be
something much more serious than dead config: `reward_dampening_eta` and `open_close_weight`.

**Report 02 explicitly describes the reward as implementing all five of AMM-ORL's components**,
with exact formulas: `R_t = TP_t + DP_t + OCR_t + IP_t + SP_t`, where `DP_t = HP_t - max(0,
eta*HP_t)` is the asymmetrically-dampened holding PnL and `OCR_t` is the open/close shaping term.
**The actual code never implemented either one.** Checked the full git history of
`episode_construction_full.py`'s reward line, not just the current version: from its very first
commit through every subsequent change, the formula has always been `trading_pnl + holding_pnl
(raw, undampened) + inventory_cost` (+ `spread_cost`/`txn_cost` added later) -- DP and OCR were
never present at any point. This is not a regression; the report's description was never matched
by the implementation, from the start. `reward_dampening_eta`/`open_close_weight` were declared in
the config with fully-worked-out formulas in their own comments, describing exactly what they
should do, but neither was ever actually wired into the reward computation -- confirmed with a
repo-wide search (`grep -rn "dampen\|OCR\|open_close"` across all of `src/`) turning up zero
implementation.

**What this does and doesn't affect**: every training run in this project so far -- all ~19+ full
and diagnostic runs across the entire CQL/Cal-QL debugging saga -- used the same (undampened,
no-OCR) reward. Every diagnostic conclusion reached during that saga (the critic-divergence
mechanism, the `conservative_weight=5.0` flattening finding, the calibration sweep) remains
internally consistent, since all of it measured the same actual reward function throughout, just
not the one the report describes. This is a documentation/implementation mismatch discovered
during a routine cleanup pass, not a hidden variable that silently corrupted the debugging already
done.

**Fix**: implemented both missing terms in `episode_construction_full.py`. `holding_pnl` is now
dampened (`HP_t - max(0, eta*HP_t)`) *after* the existing winsorization, not instead of it --
AMM-ORL's dampening only reduces the favourable tail (`max(0, eta*HP_t)` is zero whenever `HP_t`
is negative), so it does not by itself protect against the large adverse holding swings the
winsorization already exists for; the two are complementary. Added `open_close_reward`
(`open_close_weight * (|Inv_{t-1}| - |Inv_t|)`, zero whenever `Inv_{t-1}=0`), matching AMM-ORL's
own piecewise definition exactly. Verified both formulas on a small synthetic example before
touching real data: dampening shrinks positive holding-PnL values to ~1% of their raw value while
leaving negative ones completely untouched (matches the asymmetric intent exactly), and OCR is
zero when starting flat, positive when moving back toward flat, negative when growing further from
flat.

`reward_dampening_eta` and `open_close_weight` moved from `agent:` to `env:` in
`configs/base.yaml` while fixing this -- they are reward-formula constants consumed by episode
construction, not CQL/agent hyperparameters, and living under `agent:` (alongside genuinely
CQL-specific settings) likely contributed to them being declared but never actually checked
against the reward computation for this long. `env.max_inventory` (confirmed genuinely dead, never
read anywhere in the codebase, no formula ever referenced it) was deleted in the same pass.

**This requires a full corpus rebuild and full retrain from scratch** -- `bid_offset`/`ask_offset`
and now `holding_pnl`/`open_close_reward`/`reward` are all baked into the per-hour episode parquet
files, so every existing file is stale under the corrected reward. This does NOT invalidate any of
the CQL/Cal-QL methodology work (alpha, temp, weight_decay, swish, gradient clipping,
conservative_weight calibration) -- all of that remains valid and is expected to carry over, since
none of it depended on the specific composition of the reward, only on its general shape
(dense-but-modest action-dependent signal, dominated by a state-driven component). The currently-
running `conservative_weight=0.1` validation (trained on the OLD, incomplete reward) is being kept
running to completion anyway, since its loss-divergence-rate question is a property of the CQL
mechanism that should transfer regardless of the reward's exact composition -- but its backtest/
policy result will need to be re-validated once retrained on the corrected reward, not treated as
final.

**What is a fact vs. a carried-forward hypothesis going into the corrected-reward run.** Facts
(architecture/optimizer mechanics, independent of what the reward numerically contains): QR
quantile critic, Lagrangian alpha (tau=10), fixed temperature, zero actor weight_decay, swish
activation, critic gradient clipping, bps-of-mid action space, gamma=0.999. These do not depend on
reward composition and are not being re-litigated. Carried-forward hypothesis, NOT a validated
constant: `conservative_weight=0.1`. That number was calibrated against the OLD reward's measured
variance decomposition (holding_pnl 86.7% / spread_cost 13.3% / trading_pnl 0.2%). Dampening
(shrinks holding_pnl's favourable tail) and OCR (a new, directly action-dependent term tied to
inventory) change that mix -- most likely making the reward *more* action-sensitive, which could
mean 0.1 is now too conservative, or could still be fine. We do not know until we measure it
again. Accordingly, once this run produces checkpoints, we re-run the same two diagnostics that
originally found the `conservative_weight=5.0` bug -- the `Q(s,a)` sensitivity sweep across an
action range, and the per-checkpoint loss growth-RATE (must decay toward zero, not just stay
smaller in absolute terms) -- against the new checkpoints, rather than assuming last time's
number and last time's "looks bounded" read transfer unchanged. Only after both checks pass do we
treat this run as validated and move to the AS-benchmark comparison.

## Downstream todo list (matches the dependency graph above)

| Node | Item | Status |
|---|---|---|
| A | Verify episode-construction rewrite | ✅ **Done** — 19.1GB peak RSS confirmed |
| B | Retrain encoder on 1s corpus | ✅ **Done** — 66.43% balanced accuracy (was 43.6%) |
| C | Launch full episode build (19 clean days × 3 coins, hourly, 70ms) | ✅ **Done** — `episode_build_full_v3`, 3,678,172,280 rows / 1,368 files, `recent_intensity` included (v2 crashed on a real duplicate-minute bug, fixed and rebuilt clean) |
| D | Write Report 03 §2 (encoder results vs. 30s baseline + Attn-LOB) | ✅ **Done** — rewritten, compiled, visually verified |
| E | Implement 72-train/24-test rolling walk-forward split | ✅ **Done** — 16 folds, `data/processed/rolling_fold_manifest.parquet` |
| F | Rewrite Report 02 §2/§3/§6.2 (Episode Definition, Rolling Window, Split) | ✅ **Done** — plus a full 4-report continuity pass. Awaiting your review. |
| G | Calendar feature: one-hot hour/day-of-week + intensity feature | ✅ **Done** — `src/agents/features.py` verified; the *ablation* half is still blocked on `[H]` existing |
| R | Resolution bridge (encoder embedding, 1s refresh / 70ms hold) | ✅ **Done, verified** — data-coverage gap fully closed, all 19 days × 3 coins confirmed |
| P | Encoder-as-standalone benchmark | ✅ **Done** — backtest complete (2026-08-31, all 72 rows) and written up in Report 02 §8.6 (2026-09-05), recompiled clean. Finding: `kappa=0.5` gives BTC a modest genuine improvement (mean equity -$8.4 -> +$12.7, same 3/6 days profitable, magnitude shifted not day-count), but hurts ETH/SOL at any positive kappa, and `kappa=2` is catastrophic for all three coins (self-crossing, same mechanism as the infinite-horizon AS failure). A real, nuanced, coin-specific finding, not a clean win. |
| H | RL training — primary (CQL + encoder) | 🔴 **Blocked on `[I]` being confirmed stable first** — shares the exact same pipeline/fixes as `[I]` below, but has never been run even once by design (deliberate staging: secondary agent piloted first since it's simpler and de-risks the shared plumbing) |
| I | RL training — secondary (handcrafted-feature benchmark) | 🟡 **CQL/Cal-QL calibration validated on the corrected reward; one open item remains (inventory imbalance).** Root cause of the original actor-collapse found and calibrated (`conservative_weight=5.0` flattened the critic's action-dependence; recalibrated to `0.1`). After the reward-formula fix (dampening + OCR), re-validated from first principles rather than assuming the old result transferred: (1) the critic_loss "spike" at steps 60k-80k is confirmed, via direct per-checkpoint Q-magnitude measurement, to be TD-bootstrap convergence (mean(Q) plateaus by 90k-100k), not divergence; (2) a fresh calibration sweep on the corrected reward (`{0.02, 0.05, 0.1, 0.2}`) confirms `0.1` remains well-calibrated -- not measurably worse than smaller values, while `0.2` is confirmed too high (Q-sensitivity sign inverts, actions become erratic). `configs/base.yaml` unchanged. Still open: the full 100k-step run's backtest showed large one-directional inventory buildup (BTC +48, ETH -26) -- not explained by `conservative_weight` per the sweep above, needs a direct inventory-conditioning check before `[I]` is fully done; found and fixed 19+ real bugs/gaps across the data/scaling/reward-formula/CQL-algorithm/backtest-measurement/network-architecture/state-design layers (see the dedicated writeups above) |
| J | Rolling walk-forward evaluation vs. AS benchmark (finite + infinite + encoder-standalone) | Blocked on H, I, P |
| K | Volatility-regime behaviour section | Blocked on J |
| L | Synthesis (ties back to Report 00/01 findings) | Blocked on K |
| M | Limitations (Report 03) | Blocked on L |
| N | Assemble + compile Report 03 in full | Blocked on M, F |
| O | All reports finished | Blocked on N |

## Action plan: here to completion (added 2026-09-10, evening)

Sequenced, concrete steps from the currently-running corrected-reward `[I]` job through to
`[O]`. Dates are estimates, not commitments -- see the calendar estimate below the table for the
optimistic/realistic/pessimistic range and its reasoning (single-GPU, sequential-job assumption).

**[I] -- validate the corrected-reward secondary-agent run**
1. Let the current `full_pipeline` tmux job finish (corpus rebuild done 19:49; 100k-step train
   in progress, on pace to finish ~23:45-00:00).
2. Compute the per-checkpoint loss growth-RATE table (`%change` between consecutive checkpoints
   for `critic_loss`/`actor_loss`, the same table just produced for the old-reward `rl_cw01`
   run) -- looking for it to decay toward zero by the end, not merely stay smaller in absolute
   terms, and treating a late-run spike-then-settle pattern (what `rl_cw01` showed at steps
   60k-80k) as a real concern, not a pass.
3. Run the `Q(s,a)` sensitivity sweep (+/-20bps) against the final checkpoint -- confirm a
   smooth, non-flat, economically sensible shape, not a re-collapse.
4. Re-run the reward variance decomposition (trading_pnl / holding_pnl / open_close_reward /
   spread_cost / inventory_cost shares) on the corrected reward -- confirm whether adding
   dampening + OCR shifted the mix enough that `conservative_weight=0.1` needs re-calibrating
   (flagged above as a real possibility, not yet checked).
5. If any of steps 2-4 fail: diagnose from the new variance decomposition first (most likely
   culprit given the reward composition changed) before trying another blind weight sweep.
   Update this file with the finding either way.
6. Only once 2-4 all pass: mark `[I]` ✅ validated, unblocking `[H]`.

**[H] -- primary agent (CQL + encoder), first run ever**
7. Point the same pipeline at the primary-agent config (encoder embeddings + resolution
   bridge), fold 5, same calibrated hyperparameters as validated `[I]`.
8. Launch the pilot run. Since this exact pipeline has never executed end-to-end, budget for at
   least one debugging iteration on the encoder-specific plumbing (resolution bridge refresh
   timing, embedding-dimension mismatches) before it trains cleanly.
9. Apply the same three checks as `[I]` (loss growth-rate, Q-sensitivity, variance decomposition
   sanity) before marking `[H]` validated.

**[J] -- 16-fold x 2-agent rolling walk-forward evaluation**
10. Confirm `rolling_fold_manifest.parquet`'s 16 folds resolve correctly against the rebuilt
    (corrected-reward) episode corpus.
11. Decide compute strategy before launching 32 runs: sequential on one GPU (~6 days of
    continuous compute) vs. parallelizing across additional hardware if available -- ask before
    committing to a multi-day sequential queue if there's a faster option.
12. Launch and track all 32 runs (16 folds x {primary, secondary}) systematically -- consistent
    experiment naming, one line per run in this file's log as each completes, not a silent batch.
13. Collect backtest metrics per fold/agent.
14. Compare against the AS benchmark table (Report 02: BTC mean equity +$37.27 (3/6 days
    profitable), ETH -$21.72 (1/6), SOL -$68.21 (0/6)) -- noting that benchmark is a 6-day
    average per coin, not directly comparable fold-for-fold to a single walk-forward test day,
    and stating that caveat explicitly wherever the comparison is written up.

**[K]-[N] -- writing**
15. `[K]` Volatility-regime behaviour section -- real analysis against `[J]`'s actual output, not
    written until `[J]` numbers exist.
16. `[L]` Synthesis tying back to Report 00/01 findings.
17. `[M]` Limitations section for Report 03.
18. `[N]` Assemble + compile Report 03 in full; re-verify all 4 reports compile with zero broken
    references (the same pymupdf check used throughout this project).
19. `[O]` All reports finished.

**Calendar estimate** (given 2026-09-10, single GPU, sequential jobs -- see full reasoning
already discussed with Aaran):
- Optimistic (no further real bugs): ~13 days -> **2026-09-23**
- Realistic (matches this project's actual bug-discovery rate so far -- 19+ genuine bugs found
  in `[I]` alone): ~21 days -> **2026-10-01**
- Pessimistic (another methodology-level gap surfaces in `[H]` or `[J]`, forcing another
  corpus rebuild + retrain across folds, as happened once already with the reward-formula gap):
  +7-10 days -> **2026-10-08 to 2026-10-15**

Plan around early October, not late September -- every "should be the last fix" moment this
session has cost 1-3 extra days once actually checked, and `[J]` is the first time the corrected
reward + calibrated `conservative_weight` gets stress-tested across 16 different market regimes
rather than one pilot fold, which is exactly the kind of test that has found real problems before.

## [I] re-validation results on the corrected reward (2026-09-11): does not pass -- likely needs recalibration

The full pipeline (corpus rebuild + 100k-step train) completed cleanly at 2026-09-10 23:53, no
errors. Ran the three checks committed to above against the resulting checkpoint
(`experiments/20260910_235039_rl_pilot_secondary_fold5/policy.d3`, `d3rlpy_logs/CalQL_20260910195348`).

**Loss growth-rate**: reproduces the same spike-then-decelerate shape seen on the old reward --
critic loss accelerates through steps 60k-80k (+186%, +170%), then decelerates sharply to +9%,
+4% by 90k-100k; `conservative_loss` stayed bounded (141-224) the entire run; final critic loss
(5,899) slightly lower than the old-reward run's (7,257). Consistent and repeatable, at least, but
not a clean monotonic decay throughout.

**Q(s,a) sensitivity** (5 states sampled across one BTC episode, final checkpoint): weak and
non-monotonic -- Q spans only ~1% across a +/-20bps sweep and dips to a minimum around +5bps
before ticking back up at +20bps. Better than the old `conservative_weight=5.0` collapse (exactly
flat to 6 decimals) but much weaker than the clean monotonic shape found in the
`conservative_weight=0` diagnostic. Predicted actions across the 5 states were also nearly
identical (bid offset 32-41bps, ask offset 13-14bps) -- limited evidence of real
state-differentiation, though this probe covered only one episode and 5 states, not a rigorous
sweep across market regimes.

**Reward variance re-decomposition** (BTC, 2025-12-11, 5 hour-files, corrected reward, real
data) -- this is the load-bearing measurement: the mix shifted exactly as flagged as a
possibility above, and the shift is large:
- `holding_pnl`: 86.7% -> **67.1%** (dampening worked, shrank its dominance as intended)
- `spread_cost`: 13.3% -> **32.4%** (the dense, action-dependent term nearly tripled its share of
  total reward variance)
- `open_close_reward`: **~0.0%** of variance -- present on 1.6% of ticks but negligible in
  magnitude; implemented correctly but not contributing meaningful signal in practice
- `trading_pnl`, `inventory_cost`, `txn_cost`: each ~0.1-0.2%, unchanged order of magnitude

**Backtest** (2025-12-11): BTC ended the day at **+48 inventory**, ETH at **-26** -- large,
one-directional positions, not the balanced quoting behaviour expected of a market maker.
Consistent with the weak state-conditioning found in the Q-sweep.

**Interpretation**: the action-dependent share of reward variance nearly tripled (13.3% ->
32.4%+), but the policy's Q-sensitivity is still weak. This is the classic signature of
`conservative_weight` now being *too high* for the new reward composition, not too low --
`0.1` was calibrated against a reward where only ~13.5% of variance was action-dependent; a
reward with ~32%+ action-dependent variance likely tolerates, and needs, a *smaller* weight to
let the critic actually use the now-stronger signal. This is exactly the recalibration risk
flagged before this run was launched, now confirmed with real measurement rather than
speculation.

**Verdict**: `[I]` does **not** pass validation on this checkpoint. Before touching `[H]`, re-run
the `conservative_weight` calibration sweep (same method as before: build the corrected-reward
dataset once, sweep `{0.02, 0.05, 0.1, 0.2}` -- shifted down from the old `{0.1, 0.5, 1.0, 2.0}`
range since the signal is now stronger, not weaker -- 15k steps each, check both loss boundedness
and `Q(s,a)` sensitivity/monotonicity at the end) against the corrected reward specifically,
rather than assuming `0.1` and re-running the full 100k-step budget again on a value we now have
direct evidence may be miscalibrated.

## Root-cause correction (2026-09-11): the critic_loss "spike" is convergence, not divergence

Before accepting "conservative_weight is now miscalibrated" as the full explanation, checked
whether the critic_loss spike at steps 60k-80k (present in both the old- and corrected-reward
100k-step runs) is a genuine unbounded divergence or an expected TD-bootstrap transient. Two
checks, from first principles rather than another guess-and-retrain cycle:

1. **Episode termination**: read `src/agents/rl_dataset.py` directly (lines 104-105) --
   `terminal=True` is set correctly at the last tick of every episode (hour boundary), matching
   the documented design decision (2026-08-30) that inventory hard-resets to zero at every hour
   boundary, so there is nothing for CQL to bootstrap through across it. Ruled out: this is not
   an unbounded-horizon bootstrap chain.
2. **Direct Q-magnitude measurement across all 10 saved checkpoints** (corrected-reward run,
   fixed 200-state probe set, each checkpoint's own predicted actions): mean(Q) trajectory is
   10.05 -> 11.16 -> 11.38 -> 15.74 -> 20.36 -> 36.10 -> **263.78** -> 351.49 -> 358.49 -> 356.40
   (steps 10k-100k). The big jump is entirely between 60k and 70k (+227.7); by the last two
   checkpoints the change is +7.0 then **-2.1** -- i.e. Q has stabilized and even ticked down
   slightly. This is convergence, not divergence: the critic starts under-estimating Q (small
   values, an artifact of network initialization), makes one rapid correction to find its true
   large-magnitude fixed point (expected given `gamma=0.999`'s ~1000-tick effective horizon,
   which makes value convergence slow and back-loaded), then plateaus. `critic_loss`'s MSE spike
   over the same steps is exactly this transition -- large prediction error while the target
   itself is rapidly shifting scale, settling once both track the same large magnitude.
   `conservative_loss` stayed flat throughout both runs (141-267), independently confirming the
   CQL/Cal-QL penalty term was never the source of the spike.

**Correction to the prior entry's framing**: "loss exploding to unbounded values" was an
inaccurate characterization of this run -- it converges, and the training dynamics are behaving
as textbook TD-bootstrap theory would predict for this gamma. No fix is needed for the loss
trajectory itself. The earlier finding (reward variance's action-dependent share tripling,
13.3% -> 32.4%) is still real and still worth checking against `conservative_weight`, but the
"weak ~1% Q-sensitivity" measurement that motivated recalibrating downward was read against a Q
magnitude of ~356 without a fair same-scale comparison baseline -- an absolute swing of ~3.6 on
top of a base of 356 is not obviously "too flat" without a proper sweep to compare against, which
is why the sweep (not another guess) is the right next step, now correctly scoped as "verify
calibration given a measured variance-mix shift", not "fix a divergence bug".

**Sweep launched** 2026-09-11 07:47 (tmux `cw_sweep_corrected`, log `/tmp/cw_sweep_corrected.log`),
`conservative_weight in {0.02, 0.05, 0.1, 0.2}`, 15k steps each on the corrected-reward corpus,
checking `Q(s,a)` sensitivity/monotonicity across 5 states per value (not just one, given the
earlier single-state probe understated how flat or non-flat the actor's behavior really is).
Estimated completion ~10:15-10:30 based on the prior sweep's per-config pace (~36 min/config).

## Corrected-reward calibration sweep results (2026-09-11, 07:47-10:17): 0.1 confirmed, not lowered

All 4 values (`{0.02, 0.05, 0.1, 0.2}`, 15k steps each, corrected-reward corpus, 5-state Q(s,a)
sweep per value) completed. Result:

| `conservative_weight` | Q-range across the 5 states | Monotonic direction | Predicted actions |
|---|---|---|---|
| 0.02 | 0.07-0.15 | decreasing (correct sign) | small, state-varying (-5 to +4 bps) |
| 0.05 | 0.04-0.10 | decreasing (correct sign) | small, state-varying (-5 to +3 bps) |
| **0.1 (current)** | 0.06-0.16 | decreasing (correct sign) | small, state-varying (-6 to +3 bps) |
| 0.2 | 0.10-0.37 | **increasing (inverted sign)** | large, erratic (+7 to +23 bps) |

`0.02`, `0.05`, and `0.1` are qualitatively equivalent -- similar Q-sensitivity magnitude, all
correctly decreasing as the swept action widens the quoted spread (matches the reward's explicit
`spread_cost` term, which penalizes wider spreads directly, so Q should fall as spread widens --
the fact all three get this sign right is itself a sanity check that the critic learned the real
incentive, not noise). `0.1` is not measurably worse than the smaller values tested. `0.2` is
where it breaks: Q-sensitivity flips sign (wider quotes now score *higher*, contradicting the
reward's actual structure) and predicted actions balloon and become erratic across states -- the
same qualitative distortion signature as the original `conservative_weight=5.0` collapse, just
now appearing at a much lower threshold given the reward's action-signal is stronger post-fix.

**Conclusion: the concern that `0.1` might now be too high for the corrected reward is NOT
supported by this sweep.** `configs/base.yaml`'s `conservative_weight: 0.1` is retained unchanged
-- no config edit needed. This closes the recalibration question opened by the earlier
variance-decomposition finding: the reward's action-signal share did genuinely triple, but `0.1`
already sits comfortably within the range that uses that signal correctly; `0.2` is now a useful
confirmed upper bound before the same flattening/distortion failure mode reappears.

**Still open, not resolved by this sweep**: the full 100k-step run's backtest showed large
one-directional inventory buildup (BTC +48, ETH -26) despite `conservative_weight=0.1` checking
out here. Since this sweep confirms `0.1` isn't the cause of weak action-sensitivity, the
inventory imbalance is more likely a separate issue -- e.g. insufficient inventory-conditioning
in the actor, or a single-day fold-5 characteristic (a persistent one-day drift a directional
policy could ride) -- worth checking directly (perturb only the inventory feature in the state
and confirm the actor's action responds) before treating `[I]`'s backtest result as final. `[I]`'s
CQL/Cal-QL calibration itself (loss dynamics, conservative_weight) is now validated; the
inventory-management question is the one remaining open item before marking `[I]` fully done.

## Inventory-conditioning root cause found and fixed (2026-09-11): observation-scaler bug, not a CQL issue

Ran the inventory-conditioning check as a pure inference-time diagnostic (no training, no GPU
risk) on the full corrected-reward checkpoint (100k steps, `conservative_weight=0.1`): took a
real state and swept only the inventory feature across the corpus's full observed range
(-2258 to +4697), holding everything else fixed. Result: the actor's predicted action barely
moved (`bid=5.946, ask=5.544` identical to 3 decimals across 5 of 9 sweep points) -- a genuine
inventory-conditioning failure, not an artifact of the earlier probe (which had blindly used
`episode[0]`, later confirmed to have zero inventory variation throughout -- a flawed probe,
caught and replaced with this direct sweep).

**Root cause, found by reading `_robust_bounds` in `src/agents/cql_trainer.py` rather than
guessing**: the observation scaler's per-column bounds are set to `median +/- 3*IQR` (a robust-
outlier convention), with a fallback to true min/max only when IQR is *literally* near-zero
(`iqr < UNDERFLOW_FLOOR`). `inventory` is bimodal, not merely noisy -- confirmed by direct
measurement: 27.8% of ticks sit at exactly 0 (no position), while the remaining ticks sit at
genuinely sustained large values once a position is open (true range -2258 to +4697). Its IQR
(0.30) is small in absolute terms without ever being literally zero, so the existing degenerate
guard never fires, and the resulting `median +/- 3*IQR` window (`[-0.90, +0.90]`) covered only
**60.9%** of real inventory values -- a perfectly ordinary reading like 2987 scaled to **~1658**
instead of `[0,1]`, a massively saturating, out-of-distribution input fed into the network on a
huge share of training data. This is the same failure class already documented and partially
guarded against for `recent_return` (2026-09-07 fix) -- a heavy-tailed feature where the "typical
middle 50%" badly underrepresents the true spread -- recurring here because the existing guard
only checks for a literally-zero IQR, not "the window covers too little of the real
distribution." Checked every other observation column for the same issue: all have >=95%
coverage already, so this is isolated to `inventory` alone, not a systemic scaling bug.

**Fix**: added a `MIN_COVERAGE = 0.95` check to `_robust_bounds` -- if the `median +/- 3*IQR`
window contains less than 95% of the real data for a column, fall back to that column's true
min/max, the same fallback already used for degenerate columns, just triggered by a coverage
test instead of only an IQR-near-zero test. Verified directly: `inventory`'s scaler bound now
spans its full true range (-2258 to +4697, 100% coverage); every other column's bounds are
unchanged (confirmed by direct comparison, all still using their normal robust windows).

**This requires a retrain of `[I]`** -- the observation scaler is fit once at the start of
training and baked into the checkpoint, so this fix cannot be applied retroactively to any
existing checkpoint. Does NOT require a corpus rebuild (the fix is in `cql_trainer.py`'s scaler
logic, not the episode data itself) and does not affect the `conservative_weight=0.1` finding
above (that sweep's actions/Q-values were affected by this same scaling bug too, but the relative
comparison across `{0.02, 0.05, 0.1, 0.2}` should still hold directionally since all four used
the same, now-fixed scaler code -- worth a light re-check after the retrain, not a full re-sweep,
given the bug affected all four sweep runs identically).

**Plan**: retrain `[I]` (secondary agent, fold 5, corrected reward, `conservative_weight=0.1`,
now with the fixed inventory scaler) and re-run both the inventory-sweep diagnostic and the
backtest before marking `[I]` done. Given the compute cost of a full 100k-step run and this
project's history of needing more than one attempt per fix, run a shorter check first (e.g.
30k-40k steps) to confirm the fix actually produces real inventory-skewing behavior before
committing to the full budget again.

**Update**: at Aaran's explicit direction, committed directly to the full 100k-step retrain
rather than the shorter check first. Launched 2026-09-11 11:39 (tmux `rl_i_retrain`, log
`/tmp/rl_i_retrain_20260911.log`) -- secondary agent, fold 5, corrected reward, fixed inventory
scaler, `conservative_weight=0.1`, same hyperparameters as the previous run otherwise. No corpus
rebuild needed (fix is in `cql_trainer.py`'s scaler logic only). Estimated completion ~15:40-16:00
based on the consistent ~24min/10k-step pace measured across every prior run. On completion: rerun
the inventory sweep, the Q(s,a) sensitivity sweep, and the backtest before marking `[I]` done.

## Second retrain's backtest reveals a real reward-formula bug: spread_cost paid a bonus for an inverted quote (2026-09-11)

The scaler-fixed retrain (100k steps, completed 15:36) finally showed genuinely flat, converged
loss (critic_loss unchanged to within 0.3% across steps 70k-100k) and a real (if small) monotonic
inventory response, confirming the scaler fix worked as intended. But its backtest was far worse
than any prior run: BTC equity $1,874,981 with 325,341 fills and 1,442.55 final inventory (vs. the
previous run's 31,659 fills / +48 inventory) -- a 10x fill-rate, 30x-inventory blowup, not an
improvement.

**First diagnostic**: an inventory sweep on the new checkpoint showed predicted actions with BOTH
`bid_offset` and `ask_offset` negative (e.g. bid=-9.7, ask=-30.7bps). Given the sign convention
(`bid_offset=(mid-own_bid)/mid`, `ask_offset=(own_ask-mid)/mid`), negative values mean the policy
is choosing to bid above mid and ask below mid -- a crossed/marketable quote, not a passive one.

**Second finding**: `backtest_policy.py`'s conversion (`max(0.0, action)`) silently substituted a
*more extreme* action than requested -- a negative prediction didn't get rejected, it became a
permanent zero-width quote sitting exactly at mid (guaranteed fill on nearly every tick), which is
not equivalent to what a real -9bps crossing action would produce and is inconsistent with how
that same action value was labeled during training. Fixed: negative predictions now pass through
unchanged (only a genuine NaN, the original reason for the clamp, is replaced with 0.0). Re-ran
the SAME checkpoint's backtest with this fix -- results got WORSE (BTC equity -$221,455, 334,870
fills, 2,662.68 inventory), proving this wasn't a backtest-only artifact: the trained policy
itself has learned a genuinely degenerate, real-money-losing near-permanent-crossing strategy.

**Root cause, found by checking whether crossing states are mislabeled in the training data
rather than assuming the policy is simply bad**: compared reward across negative-offset vs.
normal-offset training ticks (real corpus, fold 5): negative-offset ticks average -0.099 reward
vs. -0.212 for normal ticks; ticks with BOTH sides crossed average **+0.017** (positive). CQL
correctly learned, from real logged data, that these states look attractive -- the labels
themselves are the problem. Traced to the exact mechanism: `quoted_spread = own_ask - own_bid`
uses independently-ffilled raw quotes per side, so a fast mid move can leave a candidate's stale
ask below their stale bid (an inverted own-quote) before their next quote update catches up --
confirmed on **8.7% of all ticks** in a real day, not a rare edge case. `spread_cost =
-spread_penalty * quoted_spread`, left un-clipped, flips sign on these ticks: mean spread_cost
**+0.058** (a reward) when `quoted_spread<0`, vs. a real cost of -0.868 otherwise. The reward
formula was paying a bonus for an economically invalid, degenerate quote state, and the offline
critic learned to chase it -- once the backtest was fixed to simulate that choice faithfully
rather than substituting something even more extreme, the aggregate cost of chasing it at full-day
scale (300k+ fills, from transaction costs alone) shows up as a large real loss.

**Fix**: `episode_construction_full.py`'s `spread_cost` now floors `quoted_spread` at 0 before
applying the penalty -- an inverted quote scores neutrally (same as a zero-width quote), never as
a bonus, matching every other floor/clip convention already used in this reward (holding_pnl's
dampening, inventory_cost's normalization). Verified directly: `spread_cost` is now `<= 0` on
every tick checked, no exploit path remains in the formula.

**This requires a third corpus rebuild + retrain** -- unlike the scaler and backtest-clamp fixes
(config/harness-only, no corpus rebuild needed), `spread_cost` is a reward term baked into the
per-hour episode parquet files, so this one does need the full ~2hr Stage 1 rebuild again before
retraining. Plan: rebuild -> retrain (100k steps, same hyperparameters, conservative_weight=0.1
already validated) -> re-run the full validation suite (loss growth-rate, Q-sensitivity sweep,
inventory-conditioning sweep, backtest) -- specifically checking fill counts and inventory return
to sane magnitudes and equity is economically plausible, not another exploit. Held pending
explicit go-ahead before launching the ~6hr job (standing rule: no tmux launch without approval).

**Launched** 2026-09-11 16:45 (tmux `full_pipeline_v2`, log `/tmp/full_pipeline_v2_20260911.log`)
-- corpus rebuild (spread_cost fix included) then full 100k-step retrain, same hyperparameters as
every `[I]` run this session (`conservative_weight=0.1`, fixed inventory scaler, corrected
dampening/OCR reward). Estimated: Stage 1 done ~18:45, Stage 2 (retrain) done ~22:45-23:00, based
on the consistent pace measured across every prior run this session.

## Third retrain's results (completed 22:39): loss converges cleanly, but the exploit persists -- the floor-at-0 fix was insufficient

Loss trajectory finally shows the cleanest convergence yet: critic_loss flat to within 0.4% across
steps 70k-100k (15,149 -> 15,162 -> 15,126 -> 15,064; +2.3%, +0.1%, -0.2%, -0.4%). Criterion #1 of
the `[I]` sign-off gate (loss growth-rate genuinely decays to flat) passes cleanly for the first
time.

**Backtest still fails the gate, decisively**, against the median-anchored bounds derived from
real historical candidates on the same test day (BTC <=~2, ETH <=~50, SOL <=~700): BTC final
inventory 984.27 (492x target, 5.6x even the old too-generous tail-based ceiling of 174), ETH
4,141.00 (83x target), SOL 54,642.00 (78x target). Fill counts fell from the previous run (BTC
100,659 vs. 334,870) but are still ~3x the very first, pre-scaler-fix run's 31,659 -- the
floor-at-0 `spread_cost` fix reduced the exploit's intensity without removing it.

**Root cause of why flooring wasn't enough, confirmed by direct measurement**: flooring
`quoted_spread` at 0 does remove the outright bonus (both-sides-crossed ticks now average -0.012
reward, not +0.017), but it makes `spread_cost` exactly **0.000000** on every inverted tick
(confirmed directly on real data) vs. a real cost of -0.878 otherwise -- an inverted/crossed quote
became the CHEAPEST possible outcome under this term, cheaper than any valid positive-width quote.
Economically backwards: a crossing quote is a marketable order guaranteeing immediate,
adverse-selection-prone execution, which is worse than a wide passive quote, not better, so it
should never be the free/cheapest option.

**Fix**: `spread_cost` now penalizes `quoted_spread.abs()` instead of flooring it -- a spread of
-50 costs the same as +50. Verified directly: crossing ticks now cost a real, nonzero average of
-0.052 (vs -0.878 for normal ticks) -- still statistically cheaper on average, but no longer free,
and the remaining gap is now economically defensible rather than a bug (most real crossings are
small, lag-induced artifacts with a correspondingly small |quoted_spread|, so a small cost for a
small, incidental mistake is reasonable; a deliberately wide resting quote is a larger, deliberate
choice and costs more).

**Fourth corpus rebuild + retrain required** (spread_cost is baked into the parquet files). At
Aaran's explicit direction, committing directly to the full 100k-step run again rather than a
shorter intermediate check first.

**Launched** 2026-09-11 22:58 (tmux `full_pipeline_v3`, log `/tmp/full_pipeline_v3_20260911.log`).
Estimated: Stage 1 (corpus rebuild) done ~00:58 (2026-09-12), Stage 2 (retrain) done ~04:58
(2026-09-12), based on the consistent pace measured all session. This will be an overnight run.

## Fourth retrain's results (completed 05:00, 2026-09-12): abs()-based spread_cost fix made the exploit WORSE

Loss converged cleanly again (flat within ~1% across steps 70k-100k: 15,984 -> 16,037 -> 16,035 ->
15,932). Backtest was dramatically worse than every previous attempt: BTC 429,403 fills / 4,294.03
final inventory, ETH 271,288 fills / 27,128.80, SOL 132,079 fills / 264,158.00 -- 4-6x worse than
the floor-at-0 attempt across every metric.

**Root cause of why `abs()` backfired, confirmed by inspecting actual predicted actions**: `abs()`
penalizes the NET spread (`ask_offset + bid_offset`, since backtest quotes are `mid -/+ offset`),
which is structurally blind to ONE-SIDED aggression as long as the other side compensates by being
proportionally wider. Confirmed directly on the trained checkpoint: predicted `bid_offset` was
negative (crossed) on half of a 10-state probe while `ask_offset` was generously wide (30-41bps)
at the same time, keeping the NET spread moderate-looking (25-49bps) even though the bid itself
guaranteed frequent fills. Checked whether this specific pattern is reward-mislabeled the way the
original bug was (it is NOT -- "one-sided aggression, wide other side" averaged reward -0.812,
actually *worse* than normal quoting's -0.524) -- ruling out a simple static per-tick mislabeling
and pointing instead to a bootstrapped/trajectory-level effect: CQL values a state by its whole
subsequent trajectory, not just the immediate tick, so a state where inventory has already built
up can make continued aggressive trading look attractive even if any single tick's immediate
reward is unremarkable.

**This redirected the investigation to `inventory_penalty`**, which was flagged as suspiciously
weak several turns earlier and never actually tested. Quantified directly: `inventory_cost`
contributes only ~8% of reward magnitude even at the most extreme real inventory levels in the
data, and correlates ~0 (-0.037) with reward overall -- functionally not discouraging large
positions at all.

**First inventory_penalty sweep (always-on quadratic, scaled up) -- inconclusive, killed early**:
tested `{5x, 10x, 20x}` the current weight (`5e-4`, `1e-3`, `2e-3`) via a cheap reward-rescaling
trick (`inventory_cost` is linear in `inventory_penalty`, so the already-baked value can be
rescaled without a corpus rebuild). Both 5x and 10x came back completely dead: **zero fills, on
every coin, for the entire day** -- the opposite failure mode, a policy that stopped trading
altogether rather than one that traded recklessly. 20x was killed before finishing (already
inferable from the monotonic trend) to avoid wasting the ~25 more minutes it would have cost to
confirm the same result.

**Pivoted to a threshold-gated penalty instead of continuing to scale the always-on quadratic**:
Aaran asked directly why this project doesn't use AMM-ORL's own inventory penalty shape
(`IP_t = -Inv_t^2 if Inv_t > ip_thres else 0`, zero below threshold). This is real, already-
documented project history (see the 2026-09-02/03 entries above) -- AMM-ORL's own penalty IS
threshold-gated, and this project deliberately replaced it with an always-on quadratic specifically
because AMM-ORL's data can't reach extreme values by construction while this project's real data
can, and a threshold-gated penalty is unbounded ABOVE the threshold, which caused a real divergence
under the mean-based Q-function in use at the time. But QR (the quantile-regression critic, added
during that same investigation specifically to bound the gradient regardless of target magnitude)
was never re-tested against a threshold-gated shape once it was in place -- the property that made
"unbounded above threshold" dangerous back then is exactly what QR was adopted to fix. Also matches
the always-on quadratic's newly-observed failure mode plausibly: a smooth penalty costs something
on every normal, healthy inventory swing too, not just extreme accumulation, which likely explains
why 5x/10x killed ALL trading rather than just the runaway case.

**Second sweep launched** 2026-09-12 09:13 (tmux `invthres_sweep`, log `/tmp/invthres_sweep.log`),
testing threshold-gated `(ip_thres, above_threshold_penalty)` pairs: `(3.0, 1e-3)`, `(5.0, 1e-3)`,
`(3.0, 1e-2)` (threshold in units of normalized `|inventory|/inv_scale`, matching this codebase's
existing `ROBUST_K=3.0` convention for "how many typical-scales away counts as unusual"). Same
cheap reward-rescaling method, no corpus rebuild. Estimated completion ~11:15-11:20 (3 candidates,
~40 min each: 15k-step train + 3-coin backtest).

**Threshold-gated sweep result (completed ~11:15)**: all 3 configurations tested (`(3.0, 1e-3)`,
`(5.0, 1e-3)`, `(3.0, 1e-2)`) still failed the gate badly -- final inventory 380x-27,000x the
median-anchored target across all three, large real losses in every case. Configs 2 and 3
produced byte-identical backtest results (same fill counts, same |inventory|) despite different
trained weights and different loss trajectories -- confirmed reproducible in a fresh process (not
a same-process caching artifact), still unexplained, but doesn't change the headline conclusion
since config 1 (genuinely different) failed just as badly. Neither the always-on quadratic (any
strength) nor the threshold-gated shape (3 configs) fixes this -- five consecutive reward-shaping
attempts in total have now failed.

## Structural fix: reservation-price + half-spread action space (2026-09-12)

Five consecutive reward-shaping attempts (spread_cost floor, abs(), inventory_penalty scaled
x5/x10, threshold-gated x3) all failed to stop a degenerate near-permanent-crossing exploit.
Root cause, finally identified as structural rather than a matter of reward weighting: the
action space itself (independently-learned `bid_offset`, `ask_offset`) can represent an
economically invalid, inverted quote (`ask < bid`), and no aggregate "net spread" cost term can
reliably detect or price this correctly -- confirmed directly that a policy can be deeply
aggressive on ONE side while padding the OTHER side wide enough that the net spread looks
unremarkable to any such term.

**Fix**: replaced `(bid_offset, ask_offset)` with `(reservation_offset, half_spread >= 0)`
(Avellaneda-Stoikov / AMM-ORL convention). `bid = reservation - half_spread <= reservation +
half_spread = ask` is now an algebraic identity, not something any reward term has to
discourage -- the entire inverted-quote exploit class becomes unrepresentable rather than merely
costly. `half_spread`'s non-negativity is enforced structurally by the CQL actor's own
tanh-then-rescale action scaler (`cql_trainer.py`'s `_robust_bounds` fits the minimum to 0 given
clean, non-negative training labels), not by a runtime clip -- no new special-casing needed.

**Files changed**:
- `episode_construction_full.py`: computes `reservation_offset`/`half_spread` from real
  `own_bid`/`own_ask`; genuinely inverted real quotes (`own_ask < own_bid`, 8.7% of ticks, the
  async-staleness artifact already characterized) are NaN'd and dropped as invalid decision
  points, matching the existing convention for one-sided-quoting ticks, rather than clipped or
  reward-patched. `spread_cost` simplified to `-spread_penalty * (2*half_spread)` -- no floor/abs
  needed since half_spread is non-negative by construction on every valid tick. In passing, fixed
  a related scale-inconsistency bug: the old formula penalized raw-DOLLAR `quoted_spread` while
  actions were already in bps, applying `spread_penalty` at ~700x different effective scales per
  coin -- the same class of bug the 2026-09-08 bps-action fix addressed elsewhere but missed here.
- `rl_dataset.py`: action columns updated to the new pair; the existing `dropna` convention
  naturally extends to drop the new invalid-quote NaNs too.
- `backtest_policy.py`: action-to-price conversion updated to `bid = mid + reservation_offset -
  half_spread`, `ask = mid + reservation_offset + half_spread`. The old `max(0.0, action)`
  clamp -- and the whole "what does a negative prediction mean" question from the 2026-09-11 fix
  -- is now moot; `half_spread` is only defensively floored against floating-point noise at the
  scaler boundary, not reinterpreting an otherwise-meaningful negative value.
- `cql_trainer.py`, `state_builder.py`: no changes needed (neither hardcodes action column names
  or touches the action space directly).

**Verification before committing to the rebuild**: syntax-checked all three edited files; ran
`episode_construction_full.py --profile-one-hour` on a real hour (2025-12-11 BTC h12) to confirm
the new columns compute correctly and `half_spread` is non-negative on every valid tick before
launching the full ~6hr corpus rebuild + retrain.

**What this does NOT necessarily fix on its own**: a policy could still skew `reservation_offset`
aggressively and accumulate inventory over a trajectory -- economically sane behavior (unlike a
literally-inverted quote), but the `inventory_penalty` calibration question may still matter on
top of this. Testing this change ALONE first (inventory_penalty at its current baseline, 1e-4) to
isolate whether it fixes most of the problem by itself, before layering further tuning on top.

**Launched** 2026-09-12 12:46 (tmux `full_pipeline_v4`, log `/tmp/full_pipeline_v4_20260912.log`),
at Aaran's explicit direction given time pressure. Same hyperparameters as every `[I]` run this
session (`conservative_weight=0.1`, fixed inventory scaler, corrected dampening/OCR reward,
`inventory_penalty` at its original baseline 1e-4 -- testing the action-space fix alone first,
per the plan above). Estimated: Stage 1 (corpus rebuild) done ~14:46, Stage 2 (retrain) done
~18:46, based on the pace measured all session.

## Report 02 updated with the action-space disclosure (2026-09-12, does not wait for [I]'s result)

Design/methodology decisions get written up as they are made, per this project's established
practice (the CQL-deviation saga and the dampening/OCR disclosure were both documented in Report
02 as they happened, not held until final results were in) -- distinct from results/performance
claims, which correctly stay held until `[I]` passes. The action-space reparameterization is a
methodology fact independent of tonight's outcome, so it goes in now.

Added to `reports/tex/02_training-design.tex` Section~4 (State, Action, and Reward Design): a
`Disclosure and correction` paragraph immediately after the original Action-space description,
covering (1) the original independent-offset design's structural flaw and why five reward-shaping
fixes could not close it, including the specific one-sided-aggression failure mode no aggregate
spread-cost term could detect; (2) the defensibility argument -- a crossed quote was never a real,
deliberate passive-market-making strategy, and the 8.7%-of-ticks real-data inversions are a
reconstruction artifact (independently-ffilled bid/ask going briefly stale relative to each
other), not evidence of genuine intent to cross; (3) the new $(\delta^r_t, \delta^s_t \geq 0)$
parameterization and why non-negativity is structural, not a runtime clip; (4) the spread-cost
formula simplification and the related raw-dollar/bps unit-consistency bug fixed in the same pass.
Also added a new item to Section~\ref{sec:limitations}: the agent can no longer represent a
deliberate aggressive/crossing unwind under any circumstance, disclosed as a genuine, real cost of
the correction rather than glossed over, and scoped explicitly against what this project's action
space was ever designed to support (passive quote placement only, no order-type choice).

Recompiled: 19 pages, zero broken references, all new content confirmed present in the extracted
PDF text (matching the same pymupdf verification method used throughout this project).

## Structural fix result (completed 18:34): loss converges cleanly, exploit closed, but excessive turnover/drift remains

Loss trajectory is the cleanest yet: critic_loss flat to within 0.5% across steps 80k-100k
(15,489 -> 15,481 -> 15,405), better than any prior run. Criterion #1 of the `[I]` gate passes
outright.

Backtest still fails the gate: BTC 365,656 fills / -3,656.56 final inventory, ETH 117,371 /
-11,737.10, SOL 38,868 / -77,736.00 -- all far beyond the median-anchored target (BTC <=~2, ETH
<=~50, SOL <=~700), with large real losses on every coin. Improved across the board versus the
`abs()` run's worst-yet numbers (fewer fills, smaller inventory magnitude on all three coins), and
now consistently negative (short) on all three rather than mixed signs -- a different failure
signature than before.

**Interpretation**: the action-space fix did what it was designed to do -- structurally, no
predicted action can represent an inverted quote anymore, so that specific exploit class is
closed. But fill counts remain enormous and inventory still drifts hard in one direction,
independent of the crossing exploit. This points back to `inventory_penalty`, deliberately left
at its original weak baseline (1e-4) in this run specifically to isolate the action-space fix's
effect -- already measured to contribute only ~8% of reward magnitude even at extreme inventory.
With the bigger, structural exploit now closed, this weak penalty is the leading remaining
candidate for the dominant problem. Critically, the earlier threshold-gated inventory-penalty
sweep (all 3 configs failed) was run against the OLD, still-exploitable action space, where a
stronger inventory penalty had to compete against a crossing incentive that no longer exists --
it may behave completely differently against the corrected action space and needs re-testing
before being written off.

**Next step**: re-run the inventory-penalty sweep (same cheap reward-rescaling method, no corpus
rebuild) against the corrected, reparameterized action space specifically, rather than assuming
the prior sweep's negative result still holds now that the competing exploit is gone.

## Inventory-penalty sweep re-run against the corrected action space: same failure pattern reproduces

Same 3 threshold-gated configs as the pre-action-space-fix sweep, now against the reparameterized
`(reservation_offset, half_spread>=0)` action space. Result: the same dead-policy/exploited-policy
split reproduces almost exactly. `(3.0, 1e-3)`: zero fills, zero equity, on every coin -- dead.
`(5.0, 1e-3)` and `(3.0, 1e-2)`: fills and inventory magnitude are **byte-identical** between the
two configs (76,201/44,772/27,321 fills; 762/4,477/54,642 inventory magnitude on BTC/ETH/SOL),
only the sign of inventory flipped -- the same identical-results anomaly seen in the pre-fix
sweep, now confirmed reproducible across a structurally different action space, ruling out an
action-space-specific artifact as the explanation.

**Working explanation**: both non-dead configs are converging to a near-zero `half_spread`
regardless of inventory-penalty strength, because `spread_cost = -spread_penalty * 2 *
half_spread` is monotonically cheapest as `half_spread -> 0` -- an incentive `inventory_penalty`
never touches, since it only prices the resulting position, not the spread choice that generates
fills in the first place. Once the spread is negligibly tight, which real trades "cross" becomes
close to a fixed property of the trade data itself (nearly every tick touches an arbitrarily tight
band), so the fill count comes out nearly identical run to run; only the direction of drift
(whichever sign of `reservation_offset` skew a given training run happens to settle on) differs.

**Conclusion**: `inventory_penalty` tuning, at any strength or shape tested (always-on quadratic,
threshold-gated, now against two different action spaces), does not address the actual driver.
The real remaining problem lives in `spread_cost`'s structural preference for zero-width quoting,
inherited from the original AMM-ORL-style formula and never actually the target of any fix so far
-- every prior attempt targeted either the crossing exploit (action space) or the inventory
outcome (inventory_penalty), never the tight-quoting incentive itself. Candidate fixes to
investigate next: a floor on `half_spread` (preventing arbitrarily tight quotes structurally, the
same kind of fix that worked for the crossing exploit), or restructuring `spread_cost` to reflect
a genuine liquidity-provision trade-off (some real cost to being too tight, e.g. adverse-selection
risk, not just a monotonically-decreasing reward for tightness) rather than the current one-sided
formula. Not yet implemented -- needs to be scoped and presented before another retrain, given the
retrain budget already spent chasing three different hypotheses (spread-cost sign, inventory
penalty shape/strength, and now this) without a passing result yet.

## Fix implemented: half_spread floor at each coin's real 10th-percentile spread (2026-09-12)

`spread_cost = -spread_penalty*2*half_spread` is monotonically cheapest at `half_spread=0`, with
nothing in the reward pricing the adverse-selection risk of quoting too tight (the textbook reason
a real spread exists at all -- Glosten-Milgrom/Kyle-style adverse selection). That downside does
eventually show up in `holding_pnl` once a bad fill's price keeps moving, but diffusely and with a
lag, against a dense, immediate, zero-risk reward for tightness -- the same asymmetry that let two
different inventory-penalty configs converge to a near-zero half_spread regardless of penalty
strength (byte-identical fill counts, differing only in drift direction, confirmed above).

**Fix**: `half_spread` floored per coin at the real 10th percentile of historical half_spread on
the corrected-action-space corpus (measured 2026-09-12, 2025-12-11, all valid two-sided ticks):
BTC 1.1074bps, ETH 0.7708bps, SOL 1.8657bps -- "never quote tighter than the tightest 10% of real
historical market makers ever did," grounded in real data rather than an invented number. Applied
the same way `half_spread`'s own non-negativity is enforced -- clipping the training LABEL so the
CQL actor's action-scaler minimum picks up the floor structurally, not a runtime clip at inference
-- consistent with the one fix that has actually worked all session (the crossing-exploit fix),
and deliberately not another reward-shaping term, given reward shaping alone has not closed a
single one of this reward's degenerate-quote failure modes.

Verified before the rebuild (`--profile-one-hour`, 2025-12-11 BTC): `half_spread` min is exactly
1.1074 (the floor), 0% of ticks below it, 11.24% of ticks clamped up to it -- binds on a real,
meaningful fraction of the data without being so aggressive it swamps normal variation.

**Launched** 2026-09-12 22:06 (tmux `full_pipeline_v5`, log `/tmp/full_pipeline_v5_20260912.log`),
immediately given explicit time pressure. Same hyperparameters as every `[I]` run this session
(`conservative_weight=0.1`, fixed inventory scaler, corrected dampening/OCR reward, reparameterized
action space, `inventory_penalty` at its original baseline 1e-4). Estimated: Stage 1 (corpus
rebuild) done ~00:06 (2026-09-13), Stage 2 (retrain) done ~04:06 (2026-09-13) -- an overnight run.

## half_spread floor result (completed 03:56): major improvement, but this still is not market making

Loss converges cleanest yet (flat to 0.03% over the last two checkpoints, 14,604 -> 14,608).
Backtest improved dramatically versus every prior attempt: BTC 53,470 fills / -534.70 inventory
(was 365,656 / -3,656.56), ETH 1,591 / -159.10 (was 117,371 / -11,737.10), SOL 279 / **-534.00**
(was 38,868 / -77,736.00, now within the median-anchored target of <=~700). Equity losses also
shrank 1-2 orders of magnitude on every coin. Real, substantial progress from the floor fix.

**But Aaran's sharp challenge was correct: this still is not market making.** All three coins
ended the day consistently SHORT (-534.70, -159.10, -534.00) -- the same sign on every
independently-trained coin-agent, which is the signature of a directional bet, not balanced
two-sided liquidity provision (a genuine market maker's inventory should be roughly symmetric and
mean-reverting around zero, not biased the same direction across every market).

**Root cause, checked directly rather than assumed**: the trained actor's predicted
`reservation_offset` is negative on 100% of 300 sampled real states across 30 episodes (mean
-28.6, std only 6.3) -- but the REAL historical training labels for the same quantity are genuinely
balanced (mean -5.27, median 0.000, std 79.6, 49.9%/50.1% negative/positive split). The training
data is not short-biased; the trained policy is. Confirmed by direct weight inspection: the actor's
`mu` head weight row for `reservation_offset` has an L2 norm of 0.056, against `half_spread`'s
2.263 -- a ~40x difference. The `reservation_offset` output is almost entirely determined by its
bias term (0.031) rather than the hidden representation; `half_spread`'s output genuinely uses it.
This is a new instance of the actor-collapse failure family already diagnosed earlier in the
project (dying ReLU, asymmetric weight decay), but isolated to a single output head rather than
the whole network, and it survives both of those earlier fixes (already in place: actor
weight_decay=0, swish activation) -- a distinct mechanism, not a recurrence of either old one.

**Working explanation**: `half_spread` has a direct, dense, every-tick effect on reward via
`spread_cost` -- a clean gradient. `reservation_offset`'s effect on reward is far more indirect,
mediated entirely through the inventory it creates interacting with `holding_pnl`, a term
dominated by exogenous price moves (86.7%+ of reward variance, measured earlier this session)
rather than the agent's own choice -- a much weaker, noisier training signal. Combined with the
actor's dropout (0.2, present in every layer) and CQL's conservative pressure discouraging
deviation from the dataset, the network may have found that ignoring state and defaulting to a
small fixed skew was easier than learning genuine inventory-conditional behaviour within budget.

**Not yet fixed.** Candidate directions, not yet decided or implemented: reduce/remove actor
dropout specifically (a plausible, cheap, low-risk first thing to test given it directly adds
noise to an already-weak gradient signal); increase actor learning rate relative to the critic's;
or accept that a shared-across-candidates policy may need an explicit auxiliary signal to learn
inventory-conditional reservation-price skewing at all, given how weak and delayed its true causal
path to reward is. Needs to be scoped and presented before another retrain, given the retrain
budget already spent this session.

## Further diagnosis before deciding: critic is not flat, but also not inventory-conditional (2026-09-13)

Checked whether the actor-collapse finding above was the same "conservative_weight flattens
weak-signal dimensions" mechanism already found and fixed once (calibrated to 0.1), just recurring
at finer grain now that the action space split a blended pair into a strong-signal
(`half_spread`) and weak-signal (`reservation_offset`) dimension. It is not: a direct Q-sweep on
`reservation_offset` (5 real states) shows a genuine, non-flat, monotonic relationship (~1.3-2.4
point range) -- ruling out "the critic can't differentiate this dimension at all."

But swept against 5 states spanning real inventory from -86 to +757, the critic wants MORE
POSITIVE `reservation_offset` at **every** inventory level tested, with no sign flip. A genuine
Avellaneda-Stoikov mean-reversion relationship should flip direction with inventory (short ->
skew up; long -> skew down); this doesn't. The critic itself has not learned the inventory-
conditional relationship, not merely failed to have the actor follow one that exists.

**Checked whether that relationship exists in the real, pooled training data at all** (per-episode
correlation between inventory and the real candidate's own `reservation_offset`, 192 episodes with
variation): mean correlation **-0.162** (correct, mean-reverting sign), 68.8% of episodes
negative-signed -- the signal is real, not fabricated. But it is weak and noisy: median only
-0.076 (close to zero), only 30.7% of episodes with |corr|>0.3. Real market-making discipline on
inventory, even among Report 00's top-1% candidates, is inconsistent hour-to-hour -- this is a
genuinely hard learning problem (a weak, noisy, correct-on-average signal, pooled across ~150
candidates of varying quality, competing against `half_spread`'s dense, clean, immediate
`spread_cost` gradient), not simply an isolated bug with a one-line fix.

**Decision**: fix the confirmed, cheap, low-risk actor-side issue first (dropout was disprop-
ortionately harming an already-weak gradient) and re-measure, rather than assume a bigger
intervention (training-data filtering by candidate quality, or accepting this as a disclosed
limitation) is needed before checking whether the cheap fix alone helps.

## Fix implemented: actor-only dropout removed (2026-09-13)

`dropout_rate=0.2` was shared between actor and critic. Split into `actor_dropout_rate=0` (was
0.2) and `critic_dropout_rate=0.2` (unchanged) -- the critic is not the network that collapsed, so
its dropout is left alone, matching the same asymmetric-fix pattern already used for
`weight_decay` (the actor's much weaker, indirect gradient than the critic's direct TD-regression
signal makes it more vulnerable to any regularizing force the critic tolerates fine). Implemented
via separate `actor_encoder_factory`/`critic_encoder_factory` in `cql_trainer.py` (previously one
shared factory). Verified: `build_cql_config()` now reports actor dropout 0, critic dropout 0.2.

Launched immediately given explicit direction -- see the launch record below. On completion:
re-check the actor's `mu`-head weight-row norms (previously 0.056 vs 2.263, a ~40x gap) and
whether the critic's/actor's `reservation_offset` behaviour now flips sign with real inventory,
not just whether the backtest number looks better.

**Launched** 2026-09-13 10:12 (tmux `rl_dropout_fix`, log `/tmp/rl_dropout_fix_20260913.log`),
training only -- no corpus rebuild needed (dropout is not baked into the reward/episode data).
Same corpus as the half_spread-floor run (already correct). Estimated completion ~14:20-14:30.

## Dropout fix result (completed 13:54): real, partial mechanism recovery -- sign-flip test still fails

Loss converges cleanly (flat within 0.13% over the last two checkpoints). Backtest is genuinely
mixed: BTC 15,605 fills / -156.05 inventory (71% better than -534.70, still fails the <=~2
target), ETH 374 fills / **-37.20** (now passes the <=~50 target, was -159.10), SOL 1,775 fills /
**+2,014.00** (worse and sign-flipped, was -534.00 and passing).

**Checked the mechanism directly rather than trust the backtest table alone.** Weight-row health
partially recovered: `reservation_offset`'s `mu`-head row L2 norm grew from 0.056 to **0.245**
(4.4x), though still ~13.7x smaller than `half_spread`'s healthy 3.343 (down from a ~40x gap).
Predicted actions now show real state-to-state variation (-37.5 to -11.6 across 5 inventory
levels) rather than being nearly frozen. Real, measurable progress from the dropout fix.

**But the decisive test still fails**: swept across real inventory from -63.2 to +584.4, the
critic wants `reservation_offset` MORE POSITIVE at every single level -- no sign flip, the same
failure as before the fix. This means the critic still has not learned genuine
Avellaneda-Stoikov-style mean-reversion; it has a somewhat more textured version of the same
uniform bias, not a state-conditional one.

**This reframes the backtest improvements**: ETH passing and BTC improving are not evidence of
real market-making -- they are evidence that a slightly-improved-but-still-uniform skew happened
to interact more favourably with those two coins' specific price paths on this test day. SOL's
regression (passing -> failing, sign flip) is consistent with the same uniform-bias mechanism
cutting the other way by chance on a different coin's path, not a sign anything got structurally
worse. Declaring this a pass based on the backtest table alone, without the sign-flip check, would
have been a real mistake -- exactly the kind of thing this project's validation discipline exists
to catch.

**Conclusion and next step**: the actor-side fix (dropout) has now been tried and shown genuine
but incomplete mechanism recovery -- the bottleneck is not fully an actor-optimization problem
anymore. This points back to the other candidate flagged earlier: training-DATA quality. Real
historical labels show the correct mean-reverting sign only weakly and inconsistently (median
correlation -0.076, only 30.7% of episodes with |corr|>0.3, measured earlier), and pooling across
~150 files' worth of candidates (including lower-discipline ones qualifying for Report 00's top-1%
cut but not necessarily practicing clean inventory management every hour) may be diluting an
already-weak signal below what the critic can extract in 100k steps. Next test: restrict training
to a stricter candidate subset (higher MM score) and re-run the sign-flip check specifically,
before considering the weak signal an inherent, disclosable limitation rather than a fixable data
composition issue. Not yet implemented -- needs scoping given the retrain budget already spent.

## Option 1 (data-quality filtering) tested two ways, cheaply, before any retrain: both negative

**First check**: does Report 00's own `mm_score` predict the inventory/`reservation_offset`
correlation strength? No -- quartile breakdown (2,501 episodes) shows Q1 (lowest `mm_score`) has
the STRONGEST mean correlation (-0.223, 40.1% strongly-signed), Q4 (highest) is weaker (-0.185,
28.2%), no monotonic relationship. `mm_score` measures maker ratio/two-sided coverage/quote
uptime -- a genuinely different property from "skews quotes by own inventory," which Report 00
never measured. Ruled out before writing any training code.

**Second check**: a bespoke filter, more surgical than `mm_score` -- computed each (address, coin)
candidate's own inventory/`reservation_offset` correlation, pooling all their real ticks across
fold 5's TRAINING days only (no leakage into the test day). Of 164 candidates with a computable
correlation, only 18.3% show `corr < -0.3` (meaningfully strong, correctly-signed). Trained a
15k-step proxy on ONLY these 30 strongest-signal candidates (63.1M transitions, 216 files). Result:
the sign-flip test still fails completely (Q wants "more positive" at every inventory level from
-5.29 to +7.03), and the Q-range across the full sweep is only 0.07 -- essentially flat, less
differentiated than the unfiltered dataset showed at the same point. Caveat: only a 15k-step short
proxy on a narrower dataset, so this could reflect an undertrained critic rather than a definitive
absence of signal -- but it gives no positive evidence to justify a full 100k-step retrain on this
specific idea.

**Conclusion**: Option 1 (data-quality/composition filtering), tested two distinct ways at the
cheap-check stage, shows no promise. Not spending a full retrain cycle on it without new evidence.
Decision on how to proceed (Option 2: reward restructuring, not recommended given this session's
reward-shaping track record and the defensibility cost of hand-coding the AS answer into the
reward; or Option 3: accept and honestly disclose this as a genuine finding -- the secondary agent
learns dense, immediate reward components well but does not demonstrate clean inventory
mean-reversion, which the real data itself only weakly and inconsistently exhibits even among
high-quality candidates) is with Aaran.

## Reframing: the actual goal is low inventory, not necessarily textbook AS-style price skewing

Aaran's pushback, correctly: the sign-flip test (does reservation_offset skew direction with
inventory) has been used as the diagnostic proxy for "good market making", but the real, disclosed
goal is just low, controlled inventory -- `inventory_cost` and `open_close_reward` exist
specifically to teach this directly, separate from whether genuine AS-style price-skewing is ever
learned. These are not the same requirement, and `inventory_penalty` has never actually been given
a fair test against the fully-fixed setup: every previous test of it was confounded by an exploit
that has since been closed (the 5x/10x quadratic sweep predates the action-space fix, so a
stronger penalty just pushed the policy to stop trading entirely rather than manage inventory,
since crossing was still free; the threshold-gated re-run predates the half_spread floor, so the
race-to-zero-spread exploit was still open). A genuinely untested configuration, not a re-guess.

**Launched** 2026-09-13 16:39 (tmux `invpen_sweep_v2`, log `/tmp/invpen_sweep_v2.log`): always-on
quadratic `inventory_penalty` at `{3x, 10x, 30x}` the baseline (`3e-4, 1e-3, 3e-3`), wider range
than the previous 5x/10x since full-shutdown may no longer be the trivial escape it was when the
action space still allowed free, costless crossing. Same cheap reward-rescaling method (no corpus
rebuild), 15k-step proxy per candidate, checking the REAL backtest (final inventory, fill count)
directly on all 3 coins, not a Q-sweep proxy -- the actual goal is directly measurable this way.
Estimated completion ~18:40-18:45.

## Result (completed 18:43): inventory_penalty is not the right lever, even fully isolated -- third confirmation

`3x` and `10x` produced **byte-identical results** (76,201/44,772/27,321 fills; -762.01/-4,477.2/
-54,642.0 inventory on BTC/ETH/SOL) -- the exact same numbers already seen in two earlier,
differently-confounded sweeps. `30x` killed the policy entirely (0 fills, all coins), the same
dead/exploited split as every prior inventory-penalty test. This is now the fair test (crossing
exploit closed, spread floor in place, actor dropout fixed) and it still shows no useful middle
ground -- the policy's behaviour is essentially insensitive to how strongly inventory itself is
penalised, right up until the penalty is strong enough to stop trading altogether.

**Conclusion, now well-replicated rather than a single result**: `inventory_penalty`, at any
strength or shape tested (always-on quadratic at multiple ranges, threshold-gated, against three
different exploit-closure states), is not the lever that controls this policy's fill-rate/
inventory behaviour. The behaviour is being driven by something the reward's inventory-cost terms
don't reach -- most plausibly the residual, still-imperfect `reservation_offset` bias (Section
above: weight-row partially recovered but the sign-flip test still fails), which the policy
appears to execute through regardless of how expensive the resulting inventory position is made.
Aaran's reframing (the goal is low inventory, not necessarily textbook AS skewing) was the right
question to ask, but this specific lever (inventory_penalty) has now been tested fairly and does
not deliver it. Decision on Option 2 (reward restructuring, not recommended) vs Option 3 (honest
disclosure) remains open, now with stronger evidence behind it.

## New hypothesis: excessive fill rate (half_spread floor too permissive), not inventory_penalty

`inventory_penalty`'s byte-identical results across 3x/10x (confirmed the reward_scaler bounds
DID shift between runs -- -2479 -> -2739 -> -3803 -- ruling out "the scaler silently erases the
change") point to a different mechanism: once a policy quotes tight enough to fill on nearly every
approaching trade, the discrete fill sequence saturates and becomes a fixed property of the real
trade data, insensitive to further reward reweighting -- explaining why nothing changes until the
penalty is strong enough to stop trading altogether. `inventory_penalty` only taxes the RESULT of
excessive trading (accumulated inventory); it cannot fix the CAUSE (quoting too tight in the first
place), which is governed by `half_spread`'s floor, not the inventory-cost term.

The current floor (each coin's real 10th percentile: BTC 1.11bps, ETH 0.77bps, SOL 1.87bps) is
plausibly still too permissive -- even the best run so far (53k/1.6k/279 fills) shows far more
fill activity than typical real candidates. Raising the floor is a structural fix (the same *kind*
of fix that has actually worked all session), not another reward-shaping guess.

**Launched** 2026-09-13 19:08 (tmux `median_floor_check`, log `/tmp/median_floor_check.log`): a
cheap proxy test, NOT a fully faithful rebuild -- re-clips the already-built `half_spread` column
at each coin's real MEDIAN spread (BTC 5.43bps, ETH 6.43bps, SOL 7.04bps, ~4-5x wider than the
current floor) only at training-data-load time, without recomputing `spread_cost`'s reward to
match. Since backtest behaviour is mechanically governed by the action scaler's fitted minimum
(itself derived from the re-clipped labels), this should still give a real directional signal on
whether a higher floor reduces fill count, before committing to a real corpus rebuild + full
retrain. 15k-step proxy, checking the real backtest on all 3 coins. Estimated completion ~19:50.

## Result (completed 19:46): median floor produced the SAME byte-identical result -- a 4th confirmation, and the real breakthrough

The median-floor proxy produced **exactly the same** 76,201/44,772/27,321 fills and -762.01/
-4,477.2/-54,642.0 inventory as `invpen3x`/`invpen10x` and the earlier threshold-gated sweep --
four independently-trained checkpoints, genuinely different weights (confirmed by direct
prediction comparison), converging on byte-identical discrete backtest outcomes. Raising the
floor 4-5x should have reduced fills under the fill-saturation hypothesis; it changed nothing,
which falsified that hypothesis and forced a full mechanical audit of `backtest_policy.py` instead
of another reward/data-side guess.

**Root cause, found by direct instrumentation of `run_policy_backtest` (not the reward, not the
data composition, not `half_spread` at all):**

1. The `MinMaxActionScaler` fitted on the training corpus has a fitted range of
   `reservation_offset ∈ [-2512.4, 2216.7]` bps and `half_spread ∈ [5.4, 4722.8]` bps. The 99th
   percentile of the real corpus is only `±150-760` bps -- the fitted range is stretched 3-15x
   wider than realistic behaviour by an extreme minority of outlier training labels
   (`reservation_offset` as low as -3106bps, `half_spread` as high as 4727bps, present in only
   ~0.001-0.01% of the 360M-row corpus). Any time the actor saturates near its output boundary,
   the inverse-scaled real-dollar action is catastrophic rather than merely suboptimal.
2. The trigger for that saturation is a genuine train/backtest state mismatch: `time_in_episode_s`
   resets from ~3599s to ~1.3s at an hour/day-file boundary (confirmed at trade index 382,904 of
   459,105 on the BTC test day, exactly at the Dec-11→Dec-12 midnight crossing inside the 6am-6am
   trading-day window). That specific combination -- near-zero `time_in_episode_s` alongside the
   other market features present at that point in the real day -- never co-occurred this way in
   training, and the actor responds by snapping `reservation_offset` to exactly the scaler's
   minimum (-2512.4 bps, i.e. -25.1% of mid) and staying pinned there for the rest of the day.
3. With `reservation_offset` at -25.1%, the whole quote band shifts so far below real price that
   `ask` (≈69,296 against a real price of ≈92,482 on this test day) satisfies `px >= ask` on every
   single subsequent tick -- a guaranteed forced sell, not a filled limit order. `76,201` is not a
   coincidental number: it is exactly `459,105 - 382,904`, i.e. every remaining trade of the day
   after the collapse. This is what drains inventory to -762 BTC and equity to -$17.7M.

**This resolves the entire "byte-identical backtest" mystery.** None of `inventory_penalty`,
`half_spread` floor, or the Option-1 data filters were ever being fairly tested -- every backtest
so far has been dominated by this single catastrophic collapse event, which none of those levers
touch (it isn't about inventory cost, spread width, or candidate selection; it's a scaler-range
outlier problem plus an out-of-distribution state discontinuity). This also means the "actor
collapse" / failed sign-flip-test findings from earlier in the day are likely *entangled with*,
not fully independent of, this bug -- once `reservation_offset` output is dominated by a corrupted
few-outlier-driven scaler range, weight-level diagnostics on the `mu` head are harder to interpret
cleanly.

### Fix plan (agreed 2026-09-13, not yet executed)

1. **Winsorize `reservation_offset` and `half_spread` training labels** before the action scaler
   is fit -- clip at a robust percentile (e.g. 0.5th/99.5th, exact cutoffs TBD by inspecting the
   corpus distribution once more precisely) in `episode_construction_full.py`, alongside the
   existing `half_spread` floor clip (not a replacement for it -- the floor sets a *minimum*
   `half_spread`; this separately caps *both* dimensions' extreme tails so the scaler's fitted
   range reflects realistic quoting behaviour instead of a handful of corrupted outlier ticks).
2. **Correction (checked 2026-09-13, before executing):** `time_in_episode_s` resets every
   calendar hour by construction (`hour_start_ts = ticks.floor('h')`,
   `episode_construction_full.py:291`) -- this happens ~24 times/day in both training and the
   backtest and is not itself an out-of-distribution event (the collapse did not fire at any of
   the ~17 earlier hour boundaries that same day). The more likely mechanism: hour=0 UTC is a
   low-liquidity window where the rare extreme outlier labels (the same ones stretching the
   scaler's fitted range, see Step 1) plausibly cluster, so the actor may have specifically learned
   "hour=0 -> extreme quote" from a handful of bad historical labels rather than from a genuine
   state-space gap. Not a separate code fix -- check the hour-of-day distribution of the outlier
   labels as part of Step 1's inspection, but the winsorization fix should remove this regardless
   of the exact mechanism. Checked directly: outliers are non-uniformly distributed by hour
   (hours 1, 15, 19, 21 are ~2-2.5x overrepresented relative to their overall share of the corpus),
   but hour=0 itself is not dramatically overrepresented (4.0% overall vs 4.4% of outliers) -- so
   this is a real but secondary detail, not a clean single-hour explanation. Winsorization remains
   the primary fix regardless.
3. **Full corpus rebuild** (not a cheap proxy this time) with both the label winsorization and the
   existing per-coin `half_spread` floor applied together, since the reward/label distributions are
   changing beneath the scaler fit -- a proxy re-clip at load time (as used for the median-floor
   test) is not valid for a fix operating on the *tails* of the distribution, unlike the floor which
   was a straightforward one-sided clip.
4. **Full retrain** (100k steps, not a 15k proxy) against the rebuilt corpus, matching the standard
   full-run protocol used for `rl_pilot_secondary_fold5`, since this is now a real candidate fix,
   not another diagnostic sweep.
5. **Re-run the full real backtest** on all 3 coins and confirm the catastrophic collapse is gone
   (no state producing a `reservation_offset`/`half_spread` prediction near the old outlier-driven
   scaler bounds) before returning to the sign-flip test and the low-inventory goal check --
   `inventory_penalty` and the `half_spread` floor should only be re-evaluated (Step "re-run
   earlier ruled-out tests") once this confound is confirmed removed, since every conclusion reached
   about them so far was reached against a corrupted scaler range.
6. If the collapse is fixed but the low-inventory / sign-flip behaviour still fails, `inventory_penalty`
   and Option 1 (data filtering) are worth a second look with a trustworthy backtest under them --
   the earlier negative results may have been contaminated by this same collapse event, not genuine
   negative evidence.

## Fix implemented and launched (2026-09-13 21:2x)

Measured per-coin (p0.1, p99.9) winsorization bounds from fold 5's train split (same 150-file
sample used for every other measurement in this file): the pathological outliers turned out to be
concentrated almost entirely in **SOL** (min reservation_offset -3106bps, max half_spread 4727bps
in this sample) -- BTC/ETH's own tails stay under ~700bps, well short of the corrupted scaler
bounds seen earlier ([-2512, 2217] / [5.4, 4723]). `RESV_OFFSET_CAP` (p0.1/p99.9 per coin) and
`HALF_SPREAD_CAP` (p99.9 per coin, upper only -- the lower bound is already `MIN_HALF_SPREAD`)
added to `episode_construction_full.py`, applied as a clip on the label immediately after
`half_spread`'s existing floor clip, same winsorization technique already used for
`trading_pnl`/`holding_pnl`. Verified via a `--profile-one-hour` sanity run (2025-12-15 SOL h18):
output bounds exactly match the configured caps (`resv` in `[-986.432, 661.617]`, `half_spread`
in `[1.8657, 1685.177]`), syntax/logic confirmed correct before committing to the full rebuild.

**Launched** (tmux, `run_full_pipeline.sh`, unchanged -- stage 1 rebuilds the full 19-day x 3-coin
corpus with the new winsorization baked in, stage 2 runs the full 100k-step retrain on fold 5
secondary immediately after): this is the first FULLY faithful test of the fixed setup end to end
(reparameterized action space + half_spread floor + actor-dropout fix + label winsorization all
baked into one real corpus, not a cheap load-time proxy). Once complete, re-run the real backtest
on all 3 coins and confirm the collapse pattern (a prediction pinned near the old outlier-driven
scaler bounds, causing every-remaining-tick forced fills) is gone before revisiting
`inventory_penalty`/floor conclusions or the sign-flip test.

## Result (completed 2026-09-14 03:35): the scaler-collapse catastrophe is fixed -- a real, separate problem remains

Pipeline ran end to end overnight (~2h corpus rebuild, ~4h train, checkpoint
`experiments/20260914_033035_rl_pilot_secondary_fold5`). Backtest on all 3 coins:

| coin | fills   | final inventory | equity        |
|------|---------|------------------|---------------|
| BTC  | 129,759 | -1297.59         | -$2,021,438   |
| ETH  | 55,402  | -5537.00         | -$277,087     |
| SOL  | 21,977  | -14,874.00       | -$73,867      |

Genuinely different numbers from the old byte-identical 76,201/-762 (BTC), 44,772/-4477 (ETH),
27,321/-54,642 (SOL) -- rules out the corrupted-scaler bug as a coincidence, and SOL's magnitude
improved substantially (max |inventory| dropped ~3.7x). Confirmed directly (not just inferred from
the different numbers): the action scaler's fitted range on the new checkpoint is
`reservation_offset ∈ [-986.4, 661.6]`, `half_spread ∈ [0.77, 1685.2]` -- exactly the configured
winsorization caps, not the old corrupted `[-2512.4, 2216.7]` / `[5.4, 4722.8]`. Traced the actual
fill-by-fill BTC backtest: `reservation_offset`/`half_spread` stay in a realistic, sane range
throughout the day (-10 to -51 bps / 10-16 bps) -- **no pinning to a scaler boundary, no
guaranteed-forced-fill mechanism.** The specific catastrophic bug this fix targeted is confirmed
resolved.

**A real, separate, non-bug problem remains**: every traced fill on the BTC test day is a SELL
(none are BUYs), with inventory draining monotonically from 0 to -1297.6 over the day at a steady
rate. This is not the scaler bug -- quotes are realistically priced now -- it is a genuine learned
one-sided bias: the policy consistently prices its ask slightly better than its bid all day,
every day, rather than skewing its quote to mean-revert as inventory builds up. This is the same
underlying issue the sign-flip test and every inventory_penalty test this session were trying to
diagnose, but now observable on a trustworthy foundation for the first time.

**Consequence for every earlier "ruled out" conclusion**: `inventory_penalty` (3x/10x/30x),
the `half_spread` floor (median test), and the Option-1 data-quality filters were ALL tested
against the corrupted scaler and may have been dominated by the collapse bug rather than reflecting
genuine evidence about those levers. None of those verdicts should be treated as final.

### Next plan (agreed 2026-09-14, not yet executed)

1. **Re-run the sign-flip test** on this new checkpoint directly (real states spanning a wide
   range of real inventory values, checking whether the critic's preferred `reservation_offset`
   direction flips sign with inventory) -- cheap, no retrain needed, answers whether the
   one-sided bias is literally direction-blind (never flips) or just weak/rarely triggered.
2. **Re-test `inventory_penalty`** on the now-clean corpus using the same cheap reward-rescaling
   method (rescale the already-baked `inventory_cost` column, no rebuild) at a comparable range to
   before ({3x, 10x, 30x} baseline), since the earlier "byte-identical, no effect" conclusion is no
   longer trustworthy -- this lever may behave completely differently now that it isn't being
   swamped by the collapse bug.
3. **Re-test the `half_spread` floor** (median proxy) similarly, for the same reason -- the earlier
   "no effect from raising the floor" result was also confounded by the collapse bug.
4. Only after 1-3 either show a genuine lever that works, or are genuinely re-confirmed negative on
   a clean foundation, revisit the Option 2 (reward restructuring) vs Option 3 (honest disclosure)
   fork for `[I]`.

## Step 1 result (2026-09-14, ~07:15): sign-flip test re-run on the clean checkpoint -- fails cleanly, no confound left

Ran the same sign-flip test (real states spanning inventory percentiles 1/5/25/50/75/95/99,
checking whether Q's preferred `reservation_offset` direction flips sign with inventory) against
`experiments/20260914_033035_rl_pilot_secondary_fold5`. **It fails completely and unambiguously**:
across every inventory level tested (-279.8 to +344.3, spanning short and long), the critic always
prefers a MORE NEGATIVE `reservation_offset` -- never flips. This matches the real backtest's own
observed behaviour exactly (every traced BTC fill was a sell). Since the scaler-collapse bug is
now confirmed fixed (previous section), this is the cleanest, least-confounded version of this
result all session -- the critic genuinely has no inventory-conditional value structure for
`reservation_offset`, not a weak or noisy one.

Combined with the earlier (pre-fix, but methodologically separate) finding that even the top ~18%
of candidates by their own strongest real historical inventory/reservation_offset correlation
(bespoke correlation filter, `corr < -0.3`) failed to produce sign-flipping behaviour in a direct
retrain, this points increasingly at a genuine property of the real underlying data (weak, noisy
historical inventory-to-quote-skew relationship, mean correlation only -0.162 across candidates)
rather than a fixable bug or reward-shaping gap -- five reward-shaping attempts plus one real
structural bug fix have not moved this. Not fully conclusive yet (inventory_penalty and the floor
still need re-testing on this clean baseline before ruling out a lever entirely), but the odds have
shifted toward Option 3 (honest disclosure of this as a real limitation) over Option 2 (further
reward restructuring).

## Step 2 launched (2026-09-14 07:30): inventory_penalty re-test on the clean, winsorized corpus

tmux `invpen_postwinsorize`, log `/tmp/invpen_postwinsorize.log`: same cheap reward-rescaling
method as the earlier (now-void) test -- rescales the already-baked `inventory_cost` column
directly, no corpus rebuild -- at the same `{3x, 10x, 30x}` multipliers, 15k-step proxy per
candidate, real backtest on all 3 coins after each. Checkpoints named
`..._diagnostic_invpen{multiplier}x_postwinsorize`. This is the first fair test of this lever
against the fixed corpus.

**Success criterion, re-clarified (Aaran, 2026-09-14):** the disclosed goal is a small, bounded
`final_inventory` in the real backtest, not necessarily textbook AS-style sign-flipping. The
sign-flip test remains a useful, cheap diagnostic of *mechanism* (does the critic condition on
inventory at all), but a candidate should be judged primarily on whether it actually keeps
`final_inventory` small across BTC/ETH/SOL, not on whether the sign-flip test technically passes.

## Result (2026-09-14, ~09:30): 15k-step proxy is itself an unreliable methodology, a second confound beyond the scaler bug

`3x`/`10x`/`30x` produced the exact same fill counts as each other (76,201/44,772/27,321,
BTC/ETH/SOL) -- byte-identical yet again, and coincidentally the exact same numbers seen in the
PRE-fix corrupted-scaler runs. Initially alarming (checked directly whether this was the same
scaler-collapse bug recurring): on synthetic random-noise test inputs, the checkpoints did predict
constant, scaler-boundary-saturated actions -- but this was confirmed to be an artifact of testing
with out-of-distribution random inputs (the observation scaler's fitted range has wildly different
per-dimension scales, e.g. one feature's min is -679,046), not a real finding. On REAL states, all
three checkpoints predict similar-but-genuinely-different values (`reservation_offset` -156 to
-165bps, `half_spread` 828-842bps across the three configs) -- not boundary-collapsed.

**Real conclusion**: 15,000 training steps is not a long enough budget for CQL to meaningfully
differentiate its resulting policy based on how strongly `inventory_penalty` is weighted --
early training is dominated by the conservative-loss term regardless of the reward reweighting,
so the actor converges to nearly the same real-world quoting behaviour under 3x/10x/30x, producing
near-identical discrete backtest outcomes despite genuinely different network weights. Last
night's full 100k-step baseline retrain, by contrast, DID show materially different (realistic,
non-degenerate) quoting behaviour from any 15k-step proxy checkpoint tested this session -- 100k
steps is enough, 15k is not.

**This is a second, independent reason every 15k-step "cheap proxy" conclusion this session
(inventory_penalty at any range, the half_spread median-floor test, Option 1 data filtering) is
untrustworthy**, on top of the scaler-outlier confound already found and fixed. Cheap proxies
cannot be used to screen candidate reward configurations for this architecture/setup -- only a
full 100k-step run is a fair test, which is significantly more expensive (~4-6h) than the ~30-40min
15k-step proxies used throughout this debugging arc.

### Launched (2026-09-14 11:37): full 100k-step retrain, inventory_penalty=1e-3 (10x)

tmux `invpen10x_full`, log `/tmp/invpen10x_full.log`, device cuda:1 (cuda:0 is occupied by another
user's unrelated job on this shared machine). Uses the same cheap reward-rescaling trick (rescales
the already-baked `inventory_cost` column, mathematically identical to a genuine rebuild+retrain
since `inventory_cost` is linear in the penalty weight) but now at the FULL 100k-step budget,
against the exact same dataset-sampling protocol (max_files=150, seed=42, 8 episodes/file) as the
standard pipeline. Picked 10x (the middle of the previously-tested range) as a single well-motivated
candidate rather than sweeping 3 full runs (~15-18h). Will compare directly against last night's
baseline (`experiments/20260914_033035_rl_pilot_secondary_fold5`, inventory_penalty=1e-4,
final_inventory -1297.6/-5537.0/-14874.0 on BTC/ETH/SOL) -- judged on whether `final_inventory`
actually shrinks, per the re-clarified success criterion above, not on sign-flip test results.

## Result (completed 2026-09-14 15:33): inventory_penalty at 10x makes inventory WORSE, cleanly, on a fully trustworthy foundation

| coin | baseline (1x) | 10x |
|------|---------------|-----|
| BTC  | final_inv -1297.6, 129,759 fills | final_inv **-3309.6**, 331,572 fills |
| ETH  | final_inv -5537.0, 55,402 fills   | final_inv **-8095.9**, 89,079 fills |
| SOL  | final_inv -14,874.0, 21,977 fills | final_inv **-27,446.0**, 27,407 fills |

Inventory magnitude roughly doubled-to-tripled across all three coins; BTC's fill count jumped
2.5x. This is a genuine, trustworthy negative result (real corpus, full 100k-step training, no
scaler-collapse bug, no 15k-step proxy-budget confound) -- `inventory_penalty` doesn't just fail
to help, it actively makes the runaway-inventory problem worse. Plausible mechanism: making
`inventory_cost` a much larger share of the reward (76% of magnitude at 10x) taxes the *outcome*
of one-sided trading more heavily but doesn't touch the *mechanism* driving it (which side keeps
getting quoted tighter) -- with no other lever available to actually reduce one-sidedness, the
extra reward pressure appears to destabilize training into more aggressive, higher-turnover
quoting rather than more conservative position-holding.

**`inventory_penalty` is now cleanly ruled out** as a fix for `[I]`, not merely "no effect" as
earlier (confounded) tests suggested, but actively counterproductive. Two of the three planned
re-tests are now done on a trustworthy foundation: sign-flip test (fails completely, critic never
conditions on inventory) and inventory_penalty (backfires). Only the `half_spread` floor re-test
remains.

## Take stock (2026-09-14 ~19:00)

**What's confirmed, on a clean foundation, this session:**
1. The scaler-collapse bug (corrupted action-scaler range from outlier training labels) is fixed
   and verified -- quoting is realistically priced now, no more boundary-pinned catastrophic fills.
2. The sign-flip test fails completely and cleanly -- the critic has no inventory-conditional
   value structure for `reservation_offset` at all, not a weak one.
3. `inventory_penalty`, tested fairly for the first time (full 100k-step retrain, clean corpus),
   makes the runaway-inventory problem WORSE, not better, at 10x.
4. The 15k-step "cheap proxy" methodology used for most of this session's diagnostics is
   unreliable for this architecture -- only full 100k-step runs are trustworthy, at ~4-6h each.

**What's not yet tested on a clean foundation:** the `half_spread` floor (Step 3 of the plan) --
its earlier "no effect from raising the floor" result was reached against the corrupted scaler
and the same untrustworthy proxy budget as everything else, so it hasn't had a fair test yet.

**Honest read:** given (2) and (3) are both now clean, strong negative results -- not proxy
artifacts, not bugs -- the balance of evidence has shifted meaningfully toward this being a
genuine property of the underlying real data (weak, noisy historical inventory-to-quote-skew
relationship, confirmed independently via the bespoke correlation filter check) rather than a
fixable training/reward-engineering problem. The `half_spread` floor is the last remaining lever
in the current reward-shaping toolkit; if it also fails cleanly, five reward-shaping attempts
across the full session (spread_cost floor/abs, inventory_penalty at multiple scales and gating,
the reservation/half_spread reparameterization, the label winsorization, and this) would all have
been tried and failed at achieving genuine inventory control through reward design alone -- at
that point Option 3 (honest disclosure of this as a real limitation of offline RL on this dataset,
not a bug) becomes the recommended path over Option 2 (further reward restructuring), and Report
03's `[I]` section should be written up around that finding rather than delayed further chasing a
fix.

### Plan going forward

1. **Launch the `half_spread` floor re-test** (last remaining untested lever) -- full 100k-step
   retrain, not a 15k-step proxy, same reward-rescaling-style trick where feasible or a genuine
   corpus re-clip if not, at the median floor tested before (BTC 5.43bps, ETH 6.43bps, SOL
   7.04bps). Judge on `final_inventory` directly, same criterion as inventory_penalty.
2. **If it also fails or backfires**: write up `[I]` around the honest finding -- the scaler bug
   is fixed and documented as a genuine methodological contribution, the sign-flip/inventory_penalty/
   half_spread-floor results are documented as three independent, clean, well-controlled negative
   results, and the likely explanation (weak real-world inventory-to-quote-skew signal in the
   underlying historical data) is disclosed directly rather than concealed or endlessly chased.
   This is a legitimate, publishable finding in its own right (a documented limitation of offline
   RL trained on real, unlabelled market-maker data), not a failure to hide.
3. **If it succeeds** (final_inventory meaningfully shrinks): that's the fix -- write `[I]` around
   it, re-verify sign-flip behaviour on the winning checkpoint for completeness, and close out
   Report 02's pending line.

### Launched (2026-09-14 19:07): half_spread floor re-test, done properly this time

Raised `MIN_HALF_SPREAD` directly in `episode_construction_full.py` (not a load-time proxy) from
the p10 floor to each coin's real median (BTC 5.4315, ETH 6.4283, SOL 7.0386 bps), applied before
`spread_cost` is computed so the reward stays consistent with the actual clipped action -- fixes
the inconsistency in the earlier (now-void) proxy test, on top of it also being confounded by the
scaler-collapse bug and the 15k-step budget issue. tmux `medianfloor_full`, log
`/tmp/medianfloor_full.log`, `run_full_pipeline.sh` on `cuda:1` (both GPUs are shared with other
users' jobs right now; cuda:1 matches this session's diagnostic convention). Full corpus rebuild
(~2h) + full 100k-step retrain (~4-6h, possibly slower than usual due to GPU compute contention
from other users). Judged on `final_inventory` directly against the 1x-inventory_penalty baseline
(BTC -1297.6, ETH -5537.0, SOL -14,874.0) -- this is the last of the three planned lever re-tests.

## Result (completed 2026-09-15 01:06): the half_spread floor WORKS for ETH and SOL, not BTC -- the first genuinely positive result this session

| coin | baseline (p10 floor) | median floor (this run) |
|------|-----------------------|--------------------------|
| BTC  | final_inv -1297.6, 129,759 fills | final_inv -1323.6, 132,361 fills (no change) |
| ETH  | final_inv -5537.0, 55,402 fills   | final_inv **-423.2**, 4,232 fills (13x smaller) |
| SOL  | final_inv -14,874.0, 21,977 fills | final_inv **+18.0**, 25 fills (essentially solved) |

Genuine, trustworthy result (full corpus rebuild with the floor properly baked into `spread_cost`,
full 100k-step retrain, no proxy/scaler confounds). Raising the floor to each coin's real median
dramatically reduced fill count and inventory drift for ETH and SOL -- SOL in particular went from
a runaway -14,874 short position to a final inventory of +18, essentially flat. **This directly
confirms the fill-saturation hypothesis was correct** for at least 2 of 3 coins: excessive fill
rate (governed by how tight the floor allows quoting), not `inventory_penalty`, was the real lever
controlling runaway inventory.

BTC is essentially unchanged. Checked whether BTC's median floor (5.4315bps) was simply
mis-calibrated relative to its own distribution: BTC's own p75/p90 (15.65/98.97bps) are comparable
to ETH's (20.0/105.4bps), so the floor wasn't set unreasonably low by the same methodology used
for the other two coins. The more likely explanation is that BTC trades far more often in absolute
terms (459,105 trades on the test day, vs SOL's much smaller count) -- a proportionally similar
floor still produces far more raw fill opportunities simply because there are far more ticks to
begin with.

**This is the first genuinely positive, actionable result of the whole `[I]` debugging arc.** It
directly answers "is this fixable" with a qualified yes for 2/3 coins, and narrows the remaining
problem to a specific, well-understood next question (BTC needs a higher floor) rather than an
open-ended one.

### Next step (proposed, not yet launched): raise BTC's floor specifically

Since `MIN_HALF_SPREAD` is already a per-coin dict, raise only BTC's entry to a higher percentile
of its own real distribution (e.g. p75, ~15.65bps -- BTC's own measured value) while leaving
ETH/SOL's medians untouched (they're already working). Requires another full rebuild + 100k-step
retrain (the pipeline processes all 3 coins together, so ETH/SOL's already-working values get
re-affirmed, not degraded, in the same rebuild). Judge success the same way: does BTC's
`final_inventory` shrink meaningfully, without needing to re-verify ETH/SOL (already confirmed).

### Launched (2026-09-15 07:34): BTC floor raised to its own p75

`MIN_HALF_SPREAD['BTC']` raised from 5.4315 (median) to 15.6513 (BTC's own p75), ETH/SOL
unchanged. Sanity-checked via `--profile-one-hour`: floor and `spread_cost` consistent. tmux
`btcfloor_full`, log `/tmp/btcfloor_full.log`, `run_full_pipeline.sh` on `cuda:0` (both GPUs idle
at launch, no contention this time). Full corpus rebuild (~2h) + full 100k-step retrain (~4h).
Judged on BTC's `final_inventory` specifically (baseline -1297.6, median-floor attempt -1323.6 --
looking for meaningful improvement toward SOL's +18.0/ETH's -423.2 magnitude).

## Result (completed 2026-09-15 13:26) and a critical methodology gap: training was never seeded

| coin | median-floor run (BTC 5.4315) | BTC-p75 run (BTC 15.6513, ETH/SOL unchanged) |
|------|-------------------------------|-----------------------------------------------|
| BTC  | final_inv -1323.6, 132,361 fills | final_inv **-650.2**, 88,853 fills (looks better) |
| ETH  | final_inv -423.2, 4,232 fills     | final_inv **-863.9**, 22,279 fills (looks worse) |
| SOL  | final_inv +18.0, 25 fills         | final_inv **+9,892.0**, 6,362 fills (looks much worse) |

BTC's own change (floor 5.4315 -> 15.6513) plausibly explains its improvement. But ETH and SOL's
`MIN_HALF_SPREAD` was **not changed** between these two runs -- verified directly by reading the
rebuilt corpus (`ETH` min half_spread 6.4283, `SOL` min half_spread 7.0386, both exactly as
configured, unchanged). Yet their backtest outcomes swung dramatically with no config difference
at all (SOL alone: +18.0 -> +9,892.0, a ~550x change in magnitude).

**Root cause: training is not seeded.** `grep`-ed `cql_trainer.py`, `train_pilot.py`, and
`run_full_pipeline.sh` for `seed`/`manual_seed` -- only the *dataset episode sampling* is seeded
(numpy, seed=42); network weight initialization, minibatch shuffling, and CUDA's own stochastic
ops are not fixed anywhere. Every "full 100k-step run" this session started from a different
random initialization and different minibatch ordering, even under identical configs.

**This means every full-run conclusion reached today (including the exciting ETH/SOL
half_spread-floor result) must be treated as provisional, not confirmed** -- a single run's
backtest outcome is not a stable measurement of a config's true effect at this level of run-to-run
variance. The ETH/SOL "fix" might be genuine and this run just landed a bad seed, or the ETH/SOL
"fix" might itself have been a lucky seed and the effect isn't real. We cannot currently tell
these apart.

### Plan: fix seeding, then replicate before trusting any conclusion

1. **Add explicit seeding** to the training entrypoint (`train_pilot.py` and/or `cql_trainer.py`):
   `torch.manual_seed`, `torch.cuda.manual_seed_all`, and confirm `d3rlpy` respects a fixed seed
   for network init and minibatch sampling (check for a `d3rlpy.seed()` utility or equivalent).
   This makes "same config -> same result" hold, which is the minimum bar for any of this
   debugging arc's conclusions to be trustworthy going forward.
2. **Re-run the two most consequential configs with a fixed seed, at least twice each** (different
   seeds) to get a real read on variance: (a) the ETH/SOL median floor (to confirm or disconfirm
   the exciting result), (b) BTC's p75 floor. Two replicates won't fully quantify variance but will
   immediately reveal if the effect size is larger or smaller than the run-to-run noise seen here.
3. Given cost (~6h/run), this is a real resource decision -- discuss with Aaran before committing
   to N further full runs.

### Launched (2026-09-15 14:41): combined config (BTC p75 + ETH/SOL median floors), seed fixed

Seeding fix implemented and verified first (`d3rlpy.seed()`, `torch.manual_seed`,
`torch.cuda.manual_seed_all` added to `train_pilot.py`; two identical 1000-step smoke-test runs
confirmed byte-identical results before committing to the full run). tmux `allthree_seeded`, log
`/tmp/allthree_seeded.log`, `run_full_pipeline.sh`, both GPUs idle at launch. Full corpus rebuild
(~2h) + full 100k-step retrain (~4h). This is the first fully trustworthy (seeded, unconfounded by
the scaler bug) test of the combined configuration.

## Result (completed 2026-09-15 21:03): the fix does not hold up -- likely a favourable-seed artifact, not a robust effect

| coin | row 7 (unseeded, BTC-p75) | row 8 (seeded, final) |
|------|---------------------------|------------------------|
| BTC  | final_inv -650.2, 88,853 fills   | final_inv **-1157.6**, 138,484 fills |
| ETH  | final_inv -863.9, 22,279 fills   | final_inv **+4103.0**, 48,108 fills |
| SOL  | final_inv +9,892.0, 6,362 fills  | final_inv **+117,628.0**, 58,814 fills |

Worse than row 7 on every coin, most severely on SOL: +117,628.0 is the single largest inventory
imbalance recorded across this entire investigation, exceeding even the pre-any-fix baseline
(-77,736.0). Since rows 6/7 already demonstrated that an *unchanged* configuration can swing two
orders of magnitude between seeds, and row 8 changes nothing about the configuration itself (only
the seed), the most defensible reading is that row 6's apparent success (ETH/SOL improving sharply
under the coin-median floor) reflected a favourable seed as much as, or more than, a robust effect
of the floor itself. A single additional seeded run cannot distinguish "genuinely works, small
variance" from "genuinely doesn't reliably work, large variance" -- it can only rule out treating
any one run's result as conclusive, which is what this result does.

**What remains standing regardless of this outcome**: the action-scaler winsorization fix
(Section on the scaler-collapse bug) and the seeding fix itself are both independently verified,
structural corrections to this project's pipeline -- genuine contributions, not undermined by this
result. The sign-flip test's clean, repeated failure (Section on the persistent one-sided bias) is
also independent of this seed-variance issue, since it's measured directly from network
weights/Q-values on one checkpoint, not from a noisy single-day backtest outcome -- and this
result makes that finding *more* credible, not less: a policy with genuine, robust inventory-
conditional skewing would not be expected to swing two orders of magnitude in backtest outcome
between random seeds. The magnitude of this seed-sensitivity is itself evidence that no robust,
state-conditional inventory-management behaviour has been learned, consistent with the sign-flip
test's own conclusion.

**Decision point, not yet resolved**: whether *any* reward-shaping lever can reliably reduce
inventory drift once seed-to-seed variance is properly accounted for has not been established, and
establishing it would require multiple seeds per configuration (at ~6h/run each), not the
single-seed comparisons used throughout this investigation so far. Given the professor's
2026-09-16 call and his own suggestion of a hierarchical/restricted action space (see
`papers/Robust Market Making - To Quote or Not To Quote.pdf`) as an alternative mechanism for
inventory control, the recommended next step is to defer further multi-seed validation of the
current reward-shaping approach until after that discussion, rather than pre-committing to more
of the same before getting his input on whether the alternative architecture is worth pursuing
instead.

## Hierarchical/discrete action space: two feasibility checks launched overnight (2026-09-15 22:13/22:27)

Motivated directly by the above: five reward formulations and one seeded confirmatory run have
now failed to show a robust, seed-stable inventory-conditioning effect from a continuous
`reservation_offset`. Hypothesis: a coarser, discrete "quote or don't" decision may be learnable
more robustly from noisy real demonstration data than a fine-grained continuous skew, since it
only has to capture "should I have exposure right now," not "exactly how much to skew." Matches
Carlo's suggested paper (Wang/Ventre/Polukarov, ICAIF '23, `papers/Robust Market Making - To
Quote or Not To Quote.pdf`).

**Check 1 (2-action, tmux `hierarchical_feasibility`, log `/tmp/hierarchical_feasibility.log`)**:
the paper's simplest variant -- quote both sides, or refuse entirely. No corpus rebuild needed:
checked directly that the existing per-hour episode files already have valid, non-null `reward`
for the ~21% of ticks where the real candidate didn't quote both sides (`spread_cost` already
correctly zeroes via `.fillna(0)` in `episode_construction_full.py`; `trading_pnl`/`holding_pnl`/
`inventory_cost` are independent of quote state). Discrete action = `reservation_offset.notna()`.
Trained `DiscreteCQL` for 100k steps (much cheaper per-step than CalQL -- full run took under 10
minutes, not hours). Evaluates: (a) whether Q(quote)-Q(refuse) shows genuine inventory-dependence
(discrete analog of the sign-flip test), (b) a real backtest gating an existing trained continuous
checkpoint's quotes by this discrete decision, vs. that checkpoint's continuous-only backtest.

**Check 2 (4-action, tmux `hierarchical_4action`, log `/tmp/hierarchical_4action.log`)**: the
paper's richer variant -- none / bid-only / ask-only / both. Required adding a `quote_state`
column (0/1/2/3) to `episode_construction_full.py`, since the existing saved data collapses
bid-only/ask-only/none into an indistinguishable NaN on the continuous labels. Purely additive --
verified directly (reward still zero nulls, `quote_state==3` count consistent with
`reservation_offset.notna()` count, differing only by the ~9.6% inverted-quote share which still
counts as "both" since that's a reconstruction-timing artifact). Requires a full corpus rebuild
(~2h, running now) before the 100k-step `DiscreteCQL` training (4-way action) and the same two
evaluations, extended to 4 actions.

Both use the fixed seed (42) from the earlier seeding fix. Results (Q-value inventory-dependence
check + hierarchical backtest final_inventory/fills on all 3 coins) expected by ~02:00-05:00
overnight -- check `/tmp/hierarchical_feasibility.log` and `/tmp/hierarchical_4action.log` for
completion.

## Result (completed 2026-09-15 22:35 / 2026-09-16 00:53): both variants collapse to always-quote -- no engagement, no benefit

Both DiscreteCQL policies trained cleanly (no crash, no NaN, no actor-collapse in the sense of a
degenerate loss curve) and both converged to the exact same failure mode: **the discrete "don't
quote" option is never chosen**, at any inventory level, in either the Q-value check or the real
backtest.

**2-action (quote-both vs. refuse)**: Q(quote) > Q(refuse) at every inventory level tested (-491.4
to +757.8), though the margin does shrink somewhat at the extreme (+2.10 at -491.4, down to +0.57
at +757.8) -- a weak, non-monotonic trend, not a clean signal. Real backtest: refused 0/459,105
(BTC), 0/272,529 (ETH), 0/132,079 (SOL) -- 0.0% on every coin. Final numbers are byte-identical to
the continuous-only baseline (BTC -1323.6, ETH -423.2, SOL +18.0) since the gate never fires.

**4-action (none/bid-only/ask-only/both)**: more extreme. Q(both) dominates every other action by
a huge margin at every inventory level tested (-694.3 to +949.8) -- e.g. at inventory=+949.8,
Q(both)=9.35 vs. Q(none)=-48.46, Q(bid_only)=-71.11, Q(ask_only)=-74.30. No inventory-conditioning
visible at all. Real backtest: 100.0% "both" on every coin, 0.0% for every other action --
identical numbers to the continuous-only baseline again.

**Interpretation**: this is a real, informative negative result, not a bug -- both policies
trained successfully and simply learned "always do the majority real-world behaviour" (real
candidates quoted both sides ~87.8%/~88% of ticks in the 2-action/4-action datasets
respectively). CQL's conservative penalty rewards staying close to the dominant behaviour in the
data; since refusing/one-sided quoting is a minority class, the same conservatism that has been
calibrated and validated throughout this project's continuous-action work here suppresses the
minority action's value estimate fairly uniformly, rather than learning the specific states where
real candidates historically chose it. This is the same underlying failure mode as the continuous
case (an inability to extract a weak, state-conditional signal from noisy real data), now
observed in a coarser action space too -- so the hypothesis that "a coarser decision would be
easier to learn" is not supported by this evidence. It also concretely matches Carlo's own
suggested paper's finding (quoting ratios exceed 95% even for agents given the freedom not to
quote, in their own simulated setting) -- just more extreme here (100%, no exceptions at all).

**What this does NOT rule out**: (a) whether a differently-weighted conservative penalty
(down-weighting the majority action specifically, rather than CQL's default uniform treatment)
would let the minority action's genuine value surface -- untested; (b) whether a supervised
(behavioural-cloning-style) approach to the discrete decision, rather than an RL value-based one,
would recover more of the state-conditional pattern in when real candidates chose not to quote --
untested.

**The cheap data check flagged above was run afterward and is decisive**: computed directly from
the rebuilt corpus (163.7M ticks, fold 5 train), correlation between a real candidate's own
|inventory| and whether they refused to quote both sides is **-0.014** (essentially zero);
correlation between signed inventory and choosing bid-only is **-0.0000064**, and ask-only
**-0.00012** -- both indistinguishable from zero. Mean |inventory| by quote_state (0=none,
1=bid-only, 2=ask-only, 3=both) shows no monotonic or otherwise interpretable pattern either
(0.0000, 1.4653, 0.0109, 72.5496 respectively -- dominated by the fact that `both` is simply the
overwhelming majority state where accumulated inventory has had the most opportunity to grow, not
evidence of conditional behaviour).

**This settles the question this investigation has been circling all along**: it is not that CQL
(continuous or discrete) failed to learn a real pattern -- there is essentially no real,
detectable relationship in this dataset between a real market maker's own inventory and their
own quoting behaviour (price skew, or now confirmed, quoting ratio either). Both the continuous
sign-flip test's repeated failure and tonight's two discrete-action collapses are different
symptoms of the same underlying fact about the data, not independent bugs or algorithm
limitations. Further architecture changes (differently-weighted conservative penalties,
behavioural cloning, richer state) are unlikely to manufacture a signal that is not present in
the underlying real demonstrations. This is the strongest evidence gathered this session for
treating `[I]`'s inventory-management shortfall as a genuine, disclosable limitation of what this
project's real data supports, rather than a bug or algorithm choice still to be found.
