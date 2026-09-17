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

**Breakthrough: the pooled-correlation finding above was an artifact of pooling genuine market
makers with spoofers/noise, not evidence the signal doesn't exist.** A binned diagnostic (mean
`reservation_offset` per real-inventory percentile decile, avoiding Pearson correlation's blind
spot for non-linear/threshold relationships) shows a real, correctly-signed, substantial
inventory-conditional skew **once restricted to genuine, high-quality market makers**: candidates
in the top profitability tercile *and* long median order-lifetime tercile (a spoofing-resistance
proxy) show `reservation_offset` moving from **+2.7 bps when short** to **-14.7 bps when long** --
a genuine sign flip in the theoretically correct direction, a 17.4 bps swing. The all-candidates
pooled baseline only shows a 5.6 bps swing with no sign flip; short-lifetime (spoofer-like)
candidates barely move at all (3.2 bps). This is the clearest evidence yet that the underlying
data does contain a learnable inventory-management signal -- it was being diluted by the
unfiltered candidate pool, not absent. Full binned results:
`/tmp/spoofer_visual.log` (`spoofer_visual_check.py` in scratchpad, not yet moved into `src/`).

**Encoder rebuilt to replicate Attn-LOB exactly** (layer-for-layer, verified against the paper's
own Figure 1 and their public code -- param count matches their reported 176,320 exactly). Result
is honest but not favourable: **60.34% best validation balanced accuracy, vs. 66.43% for the
earlier "inspired by, not exact" design.** Faithfully replicating the reference architecture did
not transfer better to this project's own data. Decision pending: keep the new checkpoint or
revert to the earlier encoder design for the primary agent.

**Primary agent `[H]`** (encoder-based): not yet trained beyond one early pilot run.

The full, chronological debugging history behind these findings (every run, every hypothesis
tested and ruled out) is preserved in git history (see `git log -- REVISION_PLAN.md` before its
removal from the working tree) for anyone who needs the complete record; this document is the
current, distilled state instead.

## Forward plan

The spoofer/profitability finding changes the priority order: there is now real, direct evidence
of a learnable signal, conditional on training-data curation rather than a new algorithm or
architecture. Next steps, in order:

1. **Retrain the secondary agent `[I]` on a curated candidate subset** (top-profitability tercile
   AND long-lifetime tercile -- the ~39-candidate group that showed the real 17.4 bps sign-flip
   swing), rather than the full unfiltered candidate pool. This is the most direct, best-motivated
   test yet of whether a genuine inventory-conditional policy can be learned. Needs: (a) moving
   `spoofer_visual_check.py`'s candidate-filtering logic from scratchpad into `src/`, (b) a
   dataset-construction path that restricts to this candidate subset, (c) a full 100k-step
   seeded retrain, (d) the sign-flip test and a real backtest, same evaluation standard as every
   other configuration this project has tested.
2. **Decide on the encoder**: the Attn-LOB-exact replica underperforms the earlier design on this
   project's own data (60.34% vs. 66.43% val balanced accuracy). Either revert to the earlier
   encoder for the primary agent, or investigate why the exact replica underperforms here before
   committing to one.
3. **Characterize real spread microstructure properly** -- if queue dynamics pin the spread near
   the minimum tick size most of the time, that mechanically limits how much genuine variation
   there is for `half_spread` to encode, independent of any modeling choice. Produce real
   figures for this, not just correlation scalars.
4. **Train the primary agent `[H]`**, informed by (1) and (2) -- ideally also on the curated
   candidate subset, once the secondary-agent retrain confirms it's worth it. Start with a small
   data subsample first, per the standing "confirm it works before scaling up" principle.

## Reproducing this project

See `README.md` for the full data pipeline (raw data → market-maker identification → order-flow
analysis → LOB reconstruction → episode construction → encoder pretraining → RL training) and
exact commands for each stage.
