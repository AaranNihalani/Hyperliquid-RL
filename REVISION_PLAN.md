# Post-Review Revision Plan (from supervisor call + Report 02 written review)

Dependency order matters: Report 00's timestamp fix is upstream of Report 01's
intensity/volatility rework, which is upstream of Report 02's episode/ablation design.
Recommended sequence: Report 00 items 4-6 first, then Report 01, then Report 02.

Cross-report links: the 6AM UTC day boundary (R01 #3, R02 #1), the AS benchmark
(R01 #7, R02 #7), and excluding festival days (R01 #6, R02 #5) are the same piece
of work referenced from both reports — do each once, not twice.

---

## Report 00 status: revision complete

All 6 items done and folded into `reports/tex/00_market-maker-identification.tex`
(now 12 pages). Key results, since Report 01 will build on some of these:

- **HDBSCAN cross-check (items 1-2)**: does NOT find a clean 2-cluster split
  (8 clusters + 10.3% noise at the primary parameter setting; 5-14 clusters
  across a sweep). 58.6% of final candidates land in HDBSCAN's noise category
  rather than any dense cluster — read as confirming the population is a
  continuous quality gradient (consistent with the modest 0.238 KMeans
  silhouette already in the report), not a failure of the cross-check.
- **Heuristic completeness (item 3)**: Sunshine paper's maker-fill-concentration
  + directional-symmetry concept is the same idea as existing maker_ratio +
  two_sided_coverage, just measured more coarsely. No 8th heuristic added.
- **Blockchain timestamp fix (items 4-6, the one Report 01 depends on)**:
  confirmed timestamps are quantized to ~83-97ms block boundaries (mean
  271.6 records/timestamp in a busy hour, 54.9 in a quiet hour — block
  interval is constant regardless of load, matching Albers et al.'s stated
  ~100-200ms block time). Fix implemented and validated in
  `scripts/reconstruct_timestamps.py`: exponential-inter-arrival sub-block
  reconstruction (Poisson-process conditional-arrival-time construction),
  100% order-preserving, 100% of records now individually distinguishable,
  boundary-respecting in 37,638/37,639 blocks (the one exception off by 0ns).
  **Report 01's rerun (its item 1) should call
  `reconstruct_subblock_timestamps()` on `ts` before computing intensity or
  the trade-sign ACF.**

## Report 01 status: all 7 items done

Folded into `reports/tex/01_order-flow-regimes.tex` (now 7 pages, new Sections 5-6
on the trading-day universe and day-level terciles, ACF section extended with the
ceiling-correction and high-gamma findings).

Key results Report 02 will consume:

- **Trading-day universe**: 6:00 UTC adopted as the universal boundary (all 3
  coins), 30 fully-covered trading days, 22 after dropping weekends. Dec 24,
  25, and the day covering NYE (labeled 2025-12-30) all land in the bottom
  20-40th percentile of both volume and volatility, consistently across all
  three coins — excluded, leaving **19 trading days**.
- **Day-level volatility terciles** (on the 19-day universe, 7/6/6 split):
  saved in `data/processed/of_day_volatility_terciles.parquet`, ready for
  Report 02's volatility-stratified training ablation.
- **Timestamp-reconstruction impact**: tested directly, found negligible
  (0.079% mean shift in per-minute intensity; ACF unaffected since it depends
  on trade sequence, not timestamp value). No Report 01 numbers needed
  recomputing — the check itself is the finding.
- **High-gamma days**: BTC's daily γ anti-correlates with same-day volatility/
  volume (Spearman ≈ -0.46/-0.49) — quiet weekends give faster-decaying order
  flow, busy weekdays give more persistent flow. ETH and SOL show no such
  relationship; this is a BTC-specific finding.
- **Ceiling-correction (found while investigating high-γ days)**: 7 of 93
  day-coin ACF fits were hitting the artificial 5,000-lag ceiling. Re-fit with
  ceiling=20,000: γ estimates shift only modestly (≤0.09), but persistence-
  minutes maxima shift substantially (BTC 18.2→44.8, ETH 33.8→43.5,
  SOL 60.0→88.2 min). Updated means: BTC 10.4±8.2 min, ETH 13.6±8.9 min,
  SOL 14.2±16.9 min (previously 8.9/12.9/13.3). **Use these corrected numbers,
  not the original Report 01 figures, for Report 02's episode-window design.**

**UPDATE: a real day-boundary bug found and fixed (2026-08-16).** Both
`as_benchmark_pilot.py`/`as_benchmark_full.py` and `episode_construction_full.py`
loaded only a single calendar-date file per trading day. Since the 6:00-UTC
trading day spans two calendar dates, this silently dropped the last ~6h
(25%) of every day -- confirmed empirically (2159/2880 ticks before the fix,
2879/2880 after). Report 01's own trading-day work is unaffected (it
re-buckets already-complete hourly aggregates, not raw per-day reloads).
Both scripts are now fixed; the AS benchmark numbers already written into
Report 02 §8 were computed on the buggy ~75%-day data and need a full rerun.
`episode_construction_full.py` never ran, so needed no rerun, just the fix.
**STATUS: done.** Corrected results above, ready to write into Report 02 §8.

**UPDATE 2: LOB reconstruction pilot done, full-scale bug found and fixed
(2026-08-16).** For Report 02 item 4 (`notebooks/scripts/lob_reconstruction_full.py`),
mechanics were validated on one quiet hour first (zero crossed-book violations
across 20 checkpoints). Scaling to a full day surfaced a second, unrelated
bug: resolving each row's wall-clock time via a per-oid `order_statuses` join
(same pattern as `episode_construction_full.py`) silently freezes for
extended stretches whenever a lookup fails (common enough over 24h, e.g.
orders resting from before day start), letting book mutations pile up
untimed until a resolvable timestamp arrives and dumps a burst of
inconsistent snapshots -- 2,186/2,880 ticks (75.9%) showed a crossed book in
the affected run, always by a negligible residual size, confirming it was a
timing artefact, not book-state corruption. Fixed by dropping the
`order_statuses` join and linearly interpolating time across each hour-file's
own row range instead (each hour-file spans exactly one wall-clock hour by
construction, so this can't freeze).

**UPDATE 3: that fix was incomplete -- a second, more fundamental bug found
and fixed (2026-08-16).** The rerun under the timing fix still showed
2,159/2,879 ticks crossed, barely changed, and one snapshot showed a
*negative* resting size (`bid_sz_0 = -0.00014`), which is impossible in a
correctly-maintained book and proved real accounting corruption, not a
snapshot-alignment artefact. Root cause: orders resting from before
`day_start` are invisible to us (their `new` event falls outside the loaded
window). When such an order later receives an `update` event, the code
fell back to crediting the price level with just the delta against a
fabricated baseline (`old=row.orig_sz`); when that same order is later
`remove`d, the code subtracts its *full* current size. Net effect across
that partial lifecycle: a phantom `-orig_sz` debited from the price level
with no matching credit ever applied. Confirmed directly: 381 `update`
events in just the first 6 hours hit oids never seen via `new`, and 376 of
those are later `remove`d in-window too -- the exact failure pattern,
occurring hundreds of times, not an edge case. Fixed by skipping `update`
entirely for untracked oids (matching what `remove` already correctly does),
in both `lob_reconstruction_full.py` and `lob_reconstruction_pilot.py`.
**STATUS: this corrected rerun is in progress now (handed to the user for
tmux since they're stepping away). Do not treat the LOB reconstruction as
validated until this rerun shows 0 crossed-book violations.**

**Item 7, the Avellaneda-Stoikov benchmark, is done** and written up in
**Report 02** (§8, `reports/tex/02_training-design.tex`), not Report 01 —
it's benchmarking/strategy content, out of scope for Report 01's pure-
characterization charter. Report 01's Limitations bullet points there.

Key results: existing-code search first (per supervisor directive) found
that most open-source AS implementations only replicate the paper's own
synthetic simulation; Hummingbot's production `TradingIntensityIndicator`
was adapted for real-data κ/A calibration. Formulas verified 3 ways (paper,
mdibo's simulation, Hummingbot's production code — all agree). Caught and
fixed a real units bug (Report 01's volatility is relative/log-return;
the AS model needs absolute dollar volatility) via visual inspection of a
diagnostic plot.

**Corrected OOS results (2026-08-16, day-boundary bug fixed), fit on
low/med-vol days and tested on high-vol days:**

| Coin | κ | A | Profitable days | Mean final equity | Mean spread |
|---|---|---|---|---|---|
| BTC | 0.154 | 42,313 | **5/6 (83%)** | **+$71.55** | $51.86 |
| ETH | 2.977 | 1,210,139 | 1/6 (17%) | -$21.59 | $3.14 |
| SOL | 55.33 | 13,391,827 | 0/6 (0%) | -$123.13 | $0.166 |

BTC improved after the fix (was 4/6, +$55.43); **ETH got genuinely worse**
(was 3/6, -$5.92 -- a real narrative change, not noise); SOL stays 0/6 but
with larger losses (was -$72.23). Mechanism for SOL/ETH: adverse selection
eating most of the captured spread (mean capture $0.119 vs mean adverse move
$0.089 in the 60s after each fill on SOL's worst day), since their much
higher fitted κ (fill intensity decays far faster with distance from mid)
forces an unusually tight calibrated spread with little buffer against
short-term adverse price drift -- a real, informative limitation of a model
that only prices diffusive inventory risk, not adverse selection. Scripts:
`notebooks/scripts/as_calibration_pilot.py`, `as_benchmark_pilot.py`,
`as_benchmark_full.py`, `as_sol_diagnosis.py`. Results:
`data/processed/as_benchmark_results.csv`. **This data is final and ready
to write into Report 02 §8.**

## Report 02 — `02_training-design`

| # | Item | Status | Notes |
|---|---|---|---|
| 1 | Episode definition | **Done** | SOL-specific trough cutoff dropped; all three coins sync to 6:00 UTC (Section 2) |
| 2 | Volatility ablation | **Designed, not run** | New Section 6.3: found the test week (Dec 22-29) is low-vol-tercile for all 3 coins, so the test split alone can't validate cross-regime generalization. Proposed extending the RL-train block's internal validation slice to cover all 3 terciles instead. Depends on the full-scale dataset (item 4/5 below), not yet built |
| 3 | Replicate AMM-ORL directly | **Done** | State/action/reward rewritten around AMM-ORL as primary (Section 4: CNN/attention encoder, full 5-component reward); Spooner/Zhong demoted to secondary benchmark. Algorithm choice (Section 5) already AMM-ORL-grounded, needed no changes |
| 4 | LOB reconstruction | **Pilot done; two bugs found and fixed; third profiling rerun in progress** | One-hour pilot validated (0/20 crossed-book violations). Full-day profiling found and fixed a timing bug (UPDATE 2), then a second rerun exposed a deeper accounting bug -- a negative resting size proved real book corruption, not a snapshot-alignment artefact (UPDATE 3). Both fixed; rerun in progress, not yet confirmed clean |
| 5 | Data split to prevent leakage | **Done** | Section 6.2: pretrain (week 1, 5 days) / RL-train (weeks 2-3, 10 days) / test (week 4, 4 days), chronological, festival days already excluded via Report 01 |
| 6 | Resource monitoring | **Done (ongoing practice)** | Every heavy script (episode construction, AS benchmark, LOB reconstruction) profiled one day/hour before scaling; both current full-scale reruns are running in the user's own terminal after a tmux hand-off attempt silently failed (sandbox recycling killed the background server mid-wait) |
| 7 | AS benchmark, testing | **Done; corrected numbers rerunning** | Written up in Report 02 §8. Day-boundary bug (UPDATE above) invalidated the numbers currently in the report; corrected rerun in progress in the user's terminal |
| 8 | Search existing implementations | **Done** | AS: Hummingbot's real-data calibration (not the paper's own synthetic sim). AMM-ORL's encoder: DeepLOB (Zhang, Zohren & Roberts 2019), the closest open reference for the CNN-over-LOB-depth design AMM-ORL builds on |

**What's left before Report 02 is final**: fold in the AS benchmark corrected
results (§8) and the LOB profiling corrected results (new §8 subsection)
once both reruns finish, recompile, then deliver the deferred verification
checklist covering all of Reports 00-02.
