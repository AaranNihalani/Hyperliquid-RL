# Revision Plan (from supervisor calls + written review)

Dependency order matters: Report 00 is upstream of Report 01, which is upstream of Report 02.
Recommended sequence for the current round: Report 00 first, then Report 02, then Report 03.

---

## Round 1 (previous supervisor call + written review): complete

**Report 00** — all 6 items done and folded into `reports/tex/00_market-maker-identification.tex`
(12 pages). HDBSCAN cross-check does not find a clean 2-cluster split (58.6% of candidates land
in noise, read as a continuous quality gradient, not a cross-check failure -- **now being
revisited with a sharper quantile-based method, see Round 2**). Heuristic completeness checked
against the literature, no 8th heuristic needed. Blockchain block-time quantization confirmed
(~83-97ms blocks) and fixed via Poisson-process sub-block timestamp reconstruction
(`scripts/reconstruct_timestamps.py`).

**Report 01** — all 7 items done and folded into `reports/tex/01_order-flow-regimes.tex`
(7 pages). 6:00 UTC universal trading-day boundary, 19-day clean-weekday universe (festival days
excluded), day-level volatility terciles, high-gamma BTC-specific finding, ACF ceiling-correction
(corrected persistence horizons: BTC 10.4±8.2 min, ETH 13.6±8.9 min, SOL 14.2±16.9 min --
these are the numbers Report 02 uses, not the original pre-correction ones).

**Report 02** — all 8 items done and folded into `reports/tex/02_training-design.tex`
(9 pages): episode definition synced to 6:00 UTC, state/action/reward re-scoped around AMM-ORL
as primary design (Spooner/Zhong demoted to secondary benchmark), pretrain/RL-train/test split
(week 1 / weeks 2-3 / week 4), AS benchmark implemented and validated OOS, existing-code search
done for both AS (Hummingbot) and AMM-ORL's encoder (DeepLOB).

Two significant bugs were found and fixed along the way, both resolved:
- **Day-boundary bug**: `as_benchmark_full.py` and `episode_construction_full.py` only loaded
  one calendar-date file per trading day, silently dropping the last ~6h of every 6:00-UTC
  trading day. Fixed; corrected AS benchmark results are final and in Report 02 §8 (BTC 5/6
  profitable +$71.55 mean, ETH 1/6 -$21.59, SOL 0/6 -$123.13 -- adverse selection eating the
  captured spread on ETH/SOL, diagnosed concretely on SOL's worst day).
- **LOB reconstruction**: five rounds of bugs (oid reuse, untracked-order updates, a timing
  interpolation flaw, an anchor-resolution flaw, a sweep double-subtraction) were found and
  fixed in `notebooks/scripts/lob_reconstruction_full.py`, each traced to hard evidence rather
  than guessed. Final design: book state from `book_diffs` (per-order new/update/remove
  tracking, with explicit handling for oid reuse -- confirmed pervasive, 383k/day for BTC
  alone), corrected via a trade-sweep applied at each 30-second tick boundary using trades' own
  real timestamps (since `book_diffs` occasionally does not report every price level consumed
  when one order sweeps several levels at once -- a rare, confirmed, traced data gap, not a
  general reliability problem). **Full-scale build complete and verified (2026-08-18)**: all 5
  pretrain days (2025-12-01 through 12-05) x 3 coins, 43,185 valid ticks total, only 8 crossed
  (0.019%), zero real negative-size cells -- even cleaner than the one-day stress-test
  validation (99.9% clean) already written into Report 02 §7.3, as expected since the pretrain
  days are calmer than the crash day used for stress-testing. Output:
  `data/processed/lob_snapshots/{2025-12-01..05}_{BTC,ETH,SOL}.parquet`, 15 files.

**Status: Reports 00-02 fully finalized and recompiled as of the previous round.** Full
pre-send verification checklist was delivered and the user completed their own read-through.

---

## Round 2 (supervisor call, 2026-08-20): in progress

Starting with Report 00, per the user's stated priority.

### Report 00

| # | Item | Status |
|---|---|---|
| 1 | Rework HDBSCAN cluster analysis: order candidates by composite MM score, stacked area chart (x = score quantile threshold, e.g. top 100%->top 0.1%; areas = fraction of candidates at that threshold belonging to each HDBSCAN cluster/noise) | Not started |
| 2 | Check whether any HDBSCAN cluster becomes an overwhelming majority at a tight enough top-quantile threshold (test 3%, 1%, 0.5%) | Not started |
| 3 | Justify whichever threshold is used, based on where the cluster-majority pattern stabilizes/diverges (ideal signature: one cluster owns top 0.1%, two clusters own top 1%, etc. -- find the divergence point) | Not started |
| 4 | Frame as "how top candidates are represented across clusters," not just the raw score distribution already in the report | Not started |

### Report 02

| # | Item | Status |
|---|---|---|
| 1 | Fold the full-scale LOB build result (0.019% violations, see Round 1 above) into §7.3 | Not started (report text update deferred per explicit instruction, plan doc only for now) |
| 2 | Revise §6.3's volatility ablation: don't split RL-training data by tercile -- no valid way to test OOS middle/high volatility given the current data (test week is low-vol only for all 3 coins). Train on the full window instead; likely simplifies or replaces the current "extend the validation slice" proposal | Not started |
| 3 | Add volatility explicitly as a state feature -- clarify against the existing discrete volatility-regime label (§4); may want a continuous value instead/in addition | Not started |
| 4 | New AS-benchmark validation: compare AS's quoted spread against Report 00's identified real market makers' actual spread at the same moments in time. Expected finding: real MMs also widen spreads heavily in volatile periods, so they only get filled by large trades exactly when adverse-selection risk is highest | Not started |
| 5 | Revisit risk-aversion coefficient eta scaling: currently scaled by price across coins (§8.3) -- check whether volatility is the correct scaling variable instead; check the literature for the standard convention | Not started |
| 6 | Add adverse-selection-by-spread-regime discussion: narrow spreads get adversely selected by price drifting just outside the spread; wide spreads get adversely selected differently, since noise trades are too small to cross them, so every fill is disproportionately from large, informed, permanent-impact trades | Not started |

### Report 03 (not started)

| # | Item | Status |
|---|---|---|
| 1 | Start CNN/attention encoder pretraining on the now-complete LOB corpus -- exploratory ("see how far we can get"), no fixed target committed upfront | Not started |
| 2 | Frame the paper's central contribution around the data itself: evaluating offline RL against real historical fills, not a simulator -- shapes Report 03's motivation/framing specifically | Not started |
