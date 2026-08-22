# Revision Plan — remaining work only

(Completed work from Reports 00-02's revision rounds has been folded into the reports
themselves and removed from this file. This tracks what's left before the next supervisor call.)

---

## 1. Report 02 — one item left

AS benchmark eta recalibration (rest of Report 02 is done: LOB build folded in, §6.3 rewritten
to train on the full window instead of a tercile split, volatility added as a direct state
feature, the real-MM-vs-AS spread comparison written up, the narrow/wide-spread adverse-selection
discussion added).

- [ ] `as_benchmark_full.py` rerun with the newly-calibrated, per-coin eta values (BTC 7.74e-06,
      ETH 1.226e-04, SOL 2.693e-03 -- each calibrated independently against that coin's own real
      median MM spread on 2025-12-11, not derived by rescaling BTC's eta by a price ratio; see
      the script's own docstring and `as_eta_calibration.py` for the full derivation). Currently
      running in the user's own terminal.
- [ ] Fold the corrected results (table, Fig. 2, and the surrounding narrative in §8) into
      `reports/tex/02_training-design.tex`
- [ ] Recompile, visually check the updated §8 pages specifically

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

## 4. Papers folder

Two new papers added (Spooner et al. 2018, Zhong et al. 2021) for the secondary agent's feature
design -- already read in full, no further action needed here. Note the Spooner PDF is saved
under a typo'd filename (`Making Making via Reinforcement Learning.pdf`, should be `Market
Making...`) -- cosmetic, rename whenever convenient.
