# Report 03 Plan

## Actionable now

1. **Order-book encoder pretraining.** Trains on the full LOB reconstruction corpus (all
   `book_diffs`, unfiltered) -- not on the market-maker candidate list, so it's independent of
   the threshold decision pending with the professor. Corpus already built and validated (Report
   02 §7.3: 43,185 ticks, 5 pretrain days x 3 coins). This is the actionable next step.
2. **Motivation section.** Ties Report 02's design to actual execution; doesn't depend on any
   results.

`reports/tex/03_training-results.tex` currently contains only these two sections.

## Blocked pending the professor's threshold answer

Episode construction (and therefore everything downstream of it) filters `book_diffs` to the
market-maker candidate list -- exactly what the threshold answer will fix or change. Building
that dataset, training on it, and writing these sections before the threshold is settled risks
retraining from scratch if the candidate set changes. Add these back into Report 03 once
unblocked, not before:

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
