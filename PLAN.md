# Project Plan and Status

Research project: offline RL for market making on Hyperliquid perpetual futures, using real
Level 4 order book data (Albers et al. 2026). Supervised by Dr. Carlo Campajola, UCL.

Four sequential reports live in `reports/`:

| Report | Topic | Status |
|---|---|---|
| 00 | Market-maker identification | Finalized |
| 01 | Order-flow regime characterization | Finalized |
| 02 | RL training design (episode/state/action/reward, algorithm choice, splits) | Rewritten (encoder section, architecture diagram, stale numbers corrected) -- awaiting sign-off before re-freezing |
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
own Figure 1 and their public code -- param count matches their reported 176,320 exactly). First
result was honest but not favourable: 60.34% best validation balanced accuracy, vs. 66.43% for
the earlier "inspired by, not exact" design. Root-caused and **resolved**: the exact replica was
being fed this project's own fractional-offset/log1p input normalization rather than Attn-LOB's
own z-score-price/max-norm-volume scheme (their Section III-B2). Retraining with the paper's own
normalization scheme, everything else held fixed, reaches **67.20% best validation balanced
accuracy** -- beating both the mismatched-normalization replica *and* the original design.
**Decision made: the exact Attn-LOB replica, trained with Attn-LOB's own normalization, is the
encoder carried forward to the primary agent.**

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
   swing), rather than the full unfiltered candidate pool. **Full 100k-step run complete; result
   is a clean, decisive negative -- not a training-instability bug.**

   The critic-loss climb-then-plateau shape seen during training (163 -> 7,938 over 10 epochs)
   initially looked like divergence, but git history (the `conservative_weight` calibration
   sweeps that validated `0.1` on the corrected reward) already established this exact
   accelerate-then-decelerate shape as expected TD-bootstrap convergence for this reward/CQL
   setup, not a new instability -- re-raising `conservative_weight` to {0.5, 1.0} in a fresh
   4-point sweep (`src/research/rl/train_pilot.py --critic-lr --conservative-weight`) reproduced
   the already-known failure signature (sign inversion, erratic actions above ~0.2) rather than
   revealing anything new; `0.1` remains correctly calibrated.

   The real question -- whether the trained policy actually learned the known-to-exist
   inventory-conditional signal -- needed the proper per-episode-percentile sign-flip test
   (`src/research/rl/sign_flip_check.py`, formalized from this project's own established
   methodology), not the crude final-backtest-inventory number used earlier. Result: **the
   trained policy shows essentially no inventory-conditioning** -- predicted `reservation_offset`
   moves only from -55.6bps (short decile) to -59.2bps (long decile), a 3.6bps swing with no sign
   flip and the wrong direction if anything, against the real data's own 17.4bps swing with a
   correct sign flip for this exact same 39-candidate subset (Section 3.8, Report 03). **The
   curated-subset retrain, as executed, failed to learn the signal that measurably exists in its
   own training data.** This is a genuine negative result on the "curation alone fixes it"
   hypothesis, not a bug to fix and rerun.
2. ~~Decide on the encoder~~ **Done**: root-caused to an input-normalization mismatch, not an
   architectural one. The exact Attn-LOB replica retrained with Attn-LOB's own z-score/max-norm
   scheme reaches 67.20% val balanced accuracy, beating both the mismatched-normalization replica
   (60.34%) and the original design (66.43%). This encoder is now the one carried forward to
   `[H]`.
3. **Characterize real spread microstructure properly**: **done**
   (`src/research/market_makers/spread_microstructure.py`, Report 03 Sec. 2.2). Both the market's
   own best bid/ask spread and, more strongly, real candidates' own quoted spread are dominated
   by a floor value with a long thin tail, not a smooth continuum -- market pinned at its minimum
   ~23-25% of ticks on every coin, candidates pinned at their own floor 47-76% of ticks. This
   mechanically limits how much `half_spread` variation is available to learn from, independent
   of algorithm or architecture. Also surfaced a data-quality caveat: SOL shows a 28.8% crossed-
   book rate (vs. 8.1% ETH, ~0% BTC) worth flagging for any SOL-specific result elsewhere.
4. **Train the primary agent `[H]`**, using the resolved encoder from (2), informed by (1) once
   it completes -- ideally also on the curated candidate subset, once the secondary-agent retrain
   confirms it's worth it. Start with a small data subsample first, per the standing "confirm it
   works before scaling up" principle.

## Reproducing this project

See `README.md` for the full data pipeline (raw data → market-maker identification → order-flow
analysis → LOB reconstruction → episode construction → encoder pretraining → RL training) and
exact commands for each stage.
