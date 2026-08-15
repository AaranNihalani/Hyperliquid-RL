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
diagnostic plot. OOS results, fit on low/med-vol days and tested on high-vol
days: **BTC profitable 4/6 days** (spread scale matches Report 00's real-MM
observation), **SOL loses on 6/6 days** — traced to adverse selection eating
most of the captured spread (mean capture $0.119 vs mean adverse move $0.089
in the 60s after each fill), since SOL's fast-decaying fill intensity forces
an unusually tight spread with little buffer. Scripts:
`notebooks/scripts/as_calibration_pilot.py`, `as_benchmark_pilot.py`,
`as_benchmark_full.py`, `as_sol_diagnosis.py`. Results:
`data/processed/as_benchmark_results.csv`.

## Report 02 — `02_training-design`

| # | Item | Task |
|---|---|---|
| 1 | Episode definition | Drop the SOL-specific trough cutoff; sync all three coins' episode boundary to 6:00 UTC (matches Report 01 item 3) |
| 2 | Volatility ablation | Generate training samples stratified by Report 01's day-level volatility terciles (item 5); run as an ablation to test whether performance depends on regime |
| 3 | Replicate AMM-ORL directly | Re-scope state/action/reward/algorithm to match Guo, Zhao & Lin (AMM-ORL) as closely as possible — it's the most recent relevant paper. Spooner/Zhong-style handcrafted features become secondary/optional benchmarks, not the primary design |
| 4 | LOB reconstruction | Build full historical limit-order-book reconstruction (not just the current last-trade mid-price proxy) needed to pretrain AMM-ORL's CNN + self-attention order-book feature extractor |
| 5 | Data split to prevent leakage | Redesign the split: week 1 = pretrain the order-book feature extractor, weeks 2-3 = RL training, week 4 = testing; exclude festival/holiday days (matches Report 01 item 6) |
| 6 | Resource monitoring | LOB reconstruction + CNN pretraining are flagged as potentially slow in both preprocessing and training; profile carefully and monitor server resource utilization before committing to full runs |
| 7 | AS benchmark, testing | **Done** — see status note above, written up in Report 02 §8 |
| 8 | Search existing implementations | Done for AS (see above). Still to do for Guo et al./AMM-ORL before building the CNN+attention pretraining pipeline from scratch |
