# Revision Plan — remaining work only

(Completed work has been folded into the reports themselves and removed from this file. This
tracks what's left before Reports 00-02 go to the supervisor, then the plan for Report 03.)

---

## Reports 00, 01, 02 — ready for your read-through

Everything on this round's list is done:

- AS benchmark eta recalibration, done properly: each coin's eta is calibrated independently so
  the model's spread, averaged over a full trading day, matches that coin's own real median
  market-maker spread. Final results: BTC 5/6 profitable (83%, mean equity +$50.17, mean spread
  $73.18), ETH 0/6 (mean equity -$30.84, mean spread $2.71), SOL 0/6 (mean equity -$168.86, mean
  spread $0.139). Full table in `data/processed/as_benchmark_results.csv`.
- Report 02 §8 fully rewritten as one cohesive final section: states the calibration methodology
  once (no changelog/old-vs-new narrative), gives a full mechanistic explanation of the ETH/SOL
  losses (spread width vs. real short-term price drift, and the ~19x difference in fill-arrival
  decay rate kappa between BTC and ETH), and adds an explicit caveat that "X/6 profitable days"
  is a fragile headline with only 6 test days per coin -- the mean equity and fill-level
  adverse-selection statistics carry more evidential weight than the day-count alone.
- The AS-vs-real-spread comparison figure now covers all three coins (previously SOL only), each
  on one of its own high-volatility test days, in one combined figure.
- Repo-specific file paths, script names, and config keys stripped from the prose of all three
  reports (dataset schema field names like `order_statuses`, `book_diffs`, `oid` were kept
  deliberately -- they describe the externally-published dataset, not this project's own repo).
- An independent adversarial audit (fresh-eyes review, not just self-checking the above edits)
  went through all three `.tex` sources looking for exactly the kind of thing that survives a
  self-review: cross-report numerical contradictions, leftover changelog language, wrong section
  cross-references, stale figures, broken LaTeX refs, arithmetic that doesn't quite add up. It
  found 7 real issues (a missed literal config path, a stale AS-benchmark citation in Report 01,
  two remaining changelog-style sentences in §8, a wrong Report 01 section reference, a genuine
  BTC-spread-figure contradiction between two parts of §8, and a weight-sensitivity claim that
  didn't match its own table) plus several smaller prose issues (a duplicated phrase, a rounding
  mismatch, an ambiguous candidate-count juxtaposition). All fixed. A follow-up grammatical-artifact
  scan (double spaces, dangling punctuation, repeated words) came back clean.
- All three reports recompile cleanly with no undefined references or broken figures.

## What's left

1. **Your own full read-through of all three reports.** This is the step everything above was
   in service of -- nothing further should be needed from this end before that happens, but flag
   anything that reads wrong and it gets fixed before sending.
2. **Send Reports 00, 01, 02 to the supervisor**, along with the question list already discussed
   (MM candidate threshold, whether to drop the HDBSCAN noise cluster from the stacked-area plot,
   target conferences/journals and how the AMM-ORL relationship should be framed, and the AS
   benchmark design questions -- whether a stronger adverse-selection-aware baseline is needed,
   whether AS should also be evaluated outside just the high-vol test days).

## Report 03 -- next, after sending

Template exists (`reports/tex/03_training-results.tex`), not yet populated. Section-by-section
plan:

1. **Motivation** -- ties Report 02's design to actual execution; implicit framing around
   real-data, no-simulator evaluation (not stated as an explicit claim).
2. **Order-Book Encoder Pretraining** -- CNN/self-attention encoder (Report 02 §4), trained on
   the completed LOB corpus (Report 02 §7.3: 43,185 ticks, 5 pretrain days x 3 coins,
   2025-12-01 to 12-05). Training curves, convergence, any deviations from the AMM-ORL/DeepLOB
   architecture as designed.
3. **RL Agent Training**
   - 3.1 Primary agent (AMM-ORL design): CQL, full state/action/reward from Report 02 §4,
     trained on the 10-day RL-train block (2025-12-08 to 12-19, Report 02 §6.2), with the last
     day of each constituent week (12-12, 12-19) held out for hyperparameter validation.
   - 3.2 Secondary agent (handcrafted-feature benchmark): same action/reward/algorithm as the
     primary agent, state encoder swapped for handcrafted features -- spread, order-book
     imbalance, recent mid-price move, and a volatility measure, per Spooner et al. (AAMAS
     2018), with Zhong et al.'s (IJCAI 2021) simpler feature set considered but not directly
     copied, since their asset's near-fixed one-tick spread doesn't match this project's
     markets. Isolates whether the learned order-book encoder actually helps.
4. **Held-Out Test-Week Evaluation** -- primary vs. secondary vs. AS benchmark (Report 02 §8),
   on the 4 test days per coin (2025-12-22, 23, 26, 29).
5. **Volatility-Regime Behaviour** -- Report 02 §6.3 could not test cross-regime generalization
   via a held-out split (test week is low-volatility-tercile only for all 3 coins); this section
   examines whatever the trained agent's own behaviour across regimes actually shows instead,
   now that training has happened.
6. **Synthesis** -- connects back to Report 00 (does the trained policy resemble real identified
   market makers' behaviour) and Report 01 (does it exploit the regimes characterized there).
7. **Limitations** -- carried-forward and new limitations, same pattern as Reports 00-02.

Realistic scope before the next call: getting the encoder pretraining and RL training pipeline
actually running and producing a first pass of results is the realistic goal, not a fully
polished Report 03 -- worth setting that expectation with the supervisor directly. The order-book
encoder pretraining specifically can start immediately, independent of anything above: it trains
on the full LOB reconstruction corpus (all `book_diffs`, unfiltered), not on the market-maker
candidate list, so it doesn't depend on the threshold question the supervisor still needs to
weigh in on.
