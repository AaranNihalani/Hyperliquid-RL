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
   confirms it's worth it. **Full 100k-step run complete; result is equally negative.** Training
   curve plateaued at a bounded critic loss (~15,555), consistent with the same "expected
   TD-bootstrap convergence" shape as `[I]`'s runs. Backtest is catastrophic on all three coins
   (BTC -$9,696,493; ETH -$1,582,255; SOL -$815,603) and the sign-flip diagnostic shows the same
   near-zero inventory-conditioning as `[I]` (52.1-53.0bps across every decile, under 1bps of
   movement). This result, plus everything in item 5 below, is why `[H]` is not yet a candidate
   for a "final" run -- the underlying training pathology needs to be understood first.

5. **Root-caused (2026-09-18): the critic never receives enough effective training passes to
   learn the action-dependent signal, regardless of curation, reward weighting, or CQL
   calibration.** Following item 1's negative sign-flip result, four separate, independently
   tested hypotheses were each ruled out with direct, validated evidence (not loss magnitude
   alone -- every measurement below uses d3rlpy's own public `predict_value()`/`predict()` API,
   after two earlier ad-hoc internal-API probes produced misleading results from bypassing
   d3rlpy's observation/action scalers):
   - **Reward reweighting**: `spread_penalty` swept across a 33x range (0.001 to 0.00003,
     motivated by a measured reward-variance decomposition showing `spread_cost` at 96.4% of
     variance on the curated subset vs. 0.1% on the full pool) produced virtually identical
     policies at every value -- ruled out.
   - **`conservative_weight` recalibration**: swept across a 100x range (0.1 down to 0.001,
     since the last calibration (2026-09-11) predates the reward correction, action-space
     reparameterization, observation-scaler coverage fix, actor/critic dropout split, and
     seeding fix) -- `Q(s,a)` stayed flat to the 4th-5th decimal across a full 1000bps action
     sweep at every value tested. Ruled out.
   - **Discount factor**: `gamma=0.99` (effective horizon ~100 ticks) vs. the configured
     `gamma=0.999` (~1000 ticks) tested head-to-head from a fresh random init, tracking Q growth
     and action-sensitivity at steps {0, 100, 400, 1500, 5000, 8000}. Nearly identical Q
     magnitude and identical relative-sensitivity-decay pattern at every checkpoint despite the
     10x difference in horizon. Ruled out.
   - **Weight decay / activation function**: both already correctly configured (`swish`,
     `actor_weight_decay: 0`) per the original 2026-09 fix; actor/critic weight magnitudes
     confirmed healthy (not collapsed) via direct inspection.
   - **Confirmed mechanism, via direct causal manipulation**: relative action-sensitivity
     (`Q`-range across a full real-action sweep, divided by `Q`'s own magnitude) peaks early in
     training (~3.5% at step 100) and decays steadily as `Q`'s absolute magnitude grows via
     bootstrapping (0.7% at step 5000, 0.25-0.29% by step 8000, on both gamma values alike).
     Training the *same* architecture on an 11x smaller dataset (1 file, 360K transitions, vs.
     10 files, 3.98M) at the *same* step counts shows 7-10x higher relative sensitivity at every
     matching checkpoint (e.g. 27.3% vs. 2.2% at step 400; 2.2% vs. 0.25% at step 8000). Since
     the only variable that produced a large, consistent effect was effective epoch count (steps
     per unit of data), not gamma, reward composition, or calibration, the diagnosis is:
     **the standard 100,000-step training budget represents under two effective passes over a
     full fold's multi-million-row dataset -- nowhere near enough for the network to learn the
     comparatively subtle, secondary action-dependent signal before gradient descent has already
     spent its capacity fitting the larger, easier, state-driven component of the reward.** This
     is consistent with every full-scale CQL/Cal-QL run in this project's entire history (dating
     back well before this session) showing the same flat-actor signature regardless of what
     else was changed -- none of them were ever given enough effective epochs to have a real
     chance at this.
   - **Concrete next step, not yet run**: test whether a much larger effective-epoch count (many
     more gradient steps relative to dataset size -- either substantially more steps on the full
     data, or the same/larger step budget on a deliberately smaller, curated data slice) lets the
     critic actually learn the action-dependent signal, judged via the same validated
     `critic_sensitivity_check.py`/`sign_flip_check.py` methodology, not loss magnitude. This is
     a real GPU-time commitment (likely several hours at minimum) and has not been launched
     without checking in first, given how much compute the four ruled-out hypotheses above
     already consumed tonight.

## Reproducing this project

See `README.md` for the full data pipeline (raw data → market-maker identification → order-flow
analysis → LOB reconstruction → episode construction → encoder pretraining → RL training) and
exact commands for each stage.
