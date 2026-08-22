# Revision Plan — remaining work only

(Completed work from Reports 00-02's revision rounds has been folded into the reports
themselves and removed from this file. This tracks what's left before the next supervisor call.)

---

## 1. Report 02 — done

AS benchmark eta recalibration is complete: `as_benchmark_full.py` reran with the corrected,
independently-calibrated per-coin etas (BTC 7.742e-06, ETH 1.226e-04, SOL 2.693e-03), and two
downstream scripts that had been left on the old, price-scaled SOL eta were caught and fixed too
(`as_vs_real_mm_spread.py`, `as_sol_diagnosis.py` -- both feed figures/numbers into §8). Results
folded into `reports/tex/02_training-design.tex` §8 (eta paragraph, results table, Fig. 2/3
captions, both narrative paragraphs); recompiled and visually verified. Headline change, reported
plainly rather than softened: BTC profitable days drop from 5/6 (83%) to 3/6 (50%), ETH from 1/6
(17%) to 0/6 (0%); SOL stays 0/6 but the mean loss grows from $-$\$123 to $-$\$313. Report 02 is
now fully done across all six original action items.

## 2. Full inspection checklist for Reports 00 and 02

Deliver once item 1 is done -- this is the last step before the user sends both reports to
their supervisor. Not yet written this round.

## 3. Report 03 -- template exists (`reports/tex/03_training-results.tex`), not yet populated

Section-by-section plan:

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
polished Report 03 -- worth setting that expectation with the supervisor directly.

## 4. Repo structure cleanup -- done

Reorganized so the layout reads as a real research codebase rather than an organically-grown
`notebooks/` dump: the 24 analysis pipeline scripts (market-maker ID, order-flow, LOB
reconstruction, AS benchmark, episode construction) moved from `notebooks/scripts/` into
`src/research/<topic>/`; the shared data-reading library moved from `scripts/` into `src/data/`;
figures moved from `notebooks/figures/` to a top-level `figures/`. All import paths, `FIG_DIR`
constants, and the 4 reports' `\graphicspath` macros updated to match; every moved file
syntax-checked and its `src.*` imports verified to resolve; all 4 reports recompiled and their
figures visually spot-checked. `README.md`'s Structure section rewritten to match. Nothing here
touches report content or any already-computed result.
