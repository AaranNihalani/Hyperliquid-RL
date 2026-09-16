# Project Plan and Status

Research project: offline RL for market making on Hyperliquid perpetual futures, using real
Level 4 order book data (Albers et al. 2026). Supervised by Dr. Carlo Campajola, UCL.

Four sequential reports live in `reports/`:

| Report | Topic | Status |
|---|---|---|
| 00 | Market-maker identification | Finalized |
| 01 | Order-flow regime characterization | Finalized |
| 02 | RL training design (episode/state/action/reward, algorithm choice, splits) | Finalized |
| 03 | Training results (encoder pretraining, secondary-agent investigation) | In progress |

## Current status

**Encoder pretraining** (Report 03 Section 2): done. The order-book encoder (CNN/self-attention,
following Attn-LOB -- Guo, Lin & Huang, IJCNN '23) is pretrained and validated; its public
reference implementation is at
[imTurkey/Market-Making-with-Deep-Reinforcement-Learning-from-Limit-Order-Books](https://github.com/imTurkey/Market-Making-with-Deep-Reinforcement-Learning-from-Limit-Order-Books).

**Secondary agent `[I]`** (handcrafted-feature, Report 03 Section 3): trained and diagnosed
extensively. Two real structural bugs were found and fixed:
- An action-scaler defect: a small minority of outlier training labels (concentrated in SOL)
  stretched the CQL actor's action-scaler range far beyond realistic quoting behaviour, causing
  catastrophic backtest collapses. Fixed by winsorizing the training labels.
- An unseeded-training gap: only dataset sampling was seeded, not network initialization or
  minibatch order, so identical configs could produce wildly different results run to run. Fixed
  by seeding `d3rlpy`/`torch` explicitly in `train_pilot.py`.

With both fixed, the core finding is negative but decisive: **real inventory does not correlate
with real quoting behaviour in this dataset**, in either form tested --
- Continuous price skew (`reservation_offset` vs. inventory): correlation ~-0.16 on average
  across candidates, but weak and inconsistent (only ~31% of episodes show |corr| > 0.3); a
  direct sign-flip test on the trained critic never shows genuine inventory-conditional
  behaviour.
- Discrete quoting ratio (quote-both / one-sided / refuse vs. inventory): correlation
  essentially zero (-0.014, -0.0000064, -0.00012 across 163.7M real ticks). Two `DiscreteCQL`
  policies (2-action and a richer 4-action variant, mirroring Wang/Ventre/Polukarov, ICAIF '23)
  both trained cleanly but collapsed to always choosing the majority real-world behaviour, with
  zero engagement of any alternative action in the real backtest.

Reward-shaping and lever-tuning (`inventory_penalty` at multiple strengths, a `half_spread`
quoting floor at several calibrations) were tested fairly against the fixed pipeline; none
produced a reliably reproducible improvement once seed-to-seed variance was accounted for.

**Primary agent `[H]`** (encoder-based): not yet trained beyond one early pilot run.

The full, chronological debugging history behind these findings (every run, every hypothesis
tested and ruled out) is preserved in git history (see `git log -- REVISION_PLAN.md` before its
removal from the working tree) for anyone who needs the complete record; this document is the
current, distilled state instead.

## Forward plan

Reward-shaping and architecture changes on the continuous/discrete action space have both been
tried without success, and the underlying correlation check suggests there may genuinely be
little inventory-management signal to extract from this candidate pool as currently defined.
Next steps, in order:

1. **Separate genuine market makers from spoofers in the candidate pool.** Some participants may
   be gaming queue priority (spoofing) rather than managing inventory risk; pooling them with
   genuine market makers could wash out a real signal into the near-zero correlation observed.
   Filter candidates by profitability as a proxy for genuine, competent market-making, and
   re-run the inventory-vs-quoting-behaviour correlation check split by group instead of pooled.
2. **Characterize real spread microstructure properly** -- if queue dynamics pin the spread near
   the minimum tick size most of the time, that mechanically limits how much genuine variation
   there is for `half_spread` to encode, independent of any modeling choice. Produce real
   figures for this, not just correlation scalars.
3. **Train the primary agent `[H]`.** Verify Guo et al.'s (AMM-ORL/ORL4MM) publication status
   before citing it further -- no public code repository was found for it (unlike Attn-LOB,
   which is public). Tighten the encoder/state design to match Attn-LOB's parameters and feature
   set as closely as possible. Start with a small data subsample to get a fast sanity check that
   the pipeline and algorithm work at all before committing to full-scale training, given the
   state space's high dimensionality relative to how often any given state recurs.
4. Only scale back up to the full corpus once a small-scale run confirms the approach works.

## Reproducing this project

See `README.md` for the full data pipeline (raw data → market-maker identification → order-flow
analysis → LOB reconstruction → episode construction → encoder pretraining → RL training) and
exact commands for each stage.
