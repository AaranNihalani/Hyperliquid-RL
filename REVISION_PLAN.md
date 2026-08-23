# Report 03 Plan

## Actionable-now items — both done

1. **Order-book encoder pretraining** — done. CNN (Inception-style multi-scale block, following
   Attn-LOB, Guo/Lin/Huang 2023) + 2-layer self-attention, 106,627 params. Self-supervised 3-class
   mid-price-movement task, absolute per-coin data-derived threshold labeling, class-weighted
   loss and balanced-accuracy model selection. Compared directly against Attn-LOB's own published
   results (70.2% recall) -- a real, substantial gap, stated plainly in the report.
   Three fixes were tested empirically rather than assumed: shorter forecast horizon and explicit
   order-flow-imbalance input both produced no improvement (within run-to-run noise) and were
   reverted; expanding the training corpus from 5 to 15 days (the 11 weekend/festival days
   outside the RL-relevant 19-day universe, never allocated to RL-train/test so no leakage risk)
   genuinely helped -- 40.9% to 43.6% best validation balanced accuracy vs. 33.3% chance, a clean
   comparison since the size-normalization scaler and label threshold are both fixed from the
   original 4-day reference regardless of corpus size, isolating data volume as the only variable
   that changes. Even at 128,115 windows the corpus is still ~39x smaller than Attn-LOB's ~5M,
   consistent with the modest size of the gain. Checkpoint:
   `experiments/20260823_142942_lob_encoder_pretrain/encoder_best.pt` (trained on the full 15-day
   corpus). Written up in `reports/tex/03_training-results.tex` Section 2, compiled and verified.
2. **Motivation section** — done, written and compiled.

Nothing else is actionable right now. Everything below is genuinely blocked, not just deferred:
episode construction filters `book_diffs` to the market-maker candidate list, exactly what the
professor's threshold answer will fix or change. Building it, training on it, and writing these
sections before that answer is in risks retraining from scratch if the candidate set changes.

## Blocked pending the professor's threshold answer

3. **RL Agent Training**
   - 3.1 Primary agent (AMM-ORL design): CQL, full state/action/reward from Report 02 §4
     (encoder embeddings now ready to attach), trained on the 10-day RL-train block
     (2025-12-08 to 12-19, Report 02 §6.2), with the last day of each constituent week
     (12-12, 12-19) held out for hyperparameter validation.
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
