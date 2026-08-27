# Revision Plan — Professor Feedback Tracking

Tracks every item from the professor's latest feedback (verbatim quotes below), the action
required for each, and current status. Updated live as work progresses — this is the single
source of truth for "did we miss anything from the professor."

## Status summary

| # | Item | Status |
|---|------|--------|
| 1 | MM candidate threshold (1%) | **Done** |
| 2 | Noise cluster | **No action needed** (confirmation only) |
| 3 | Conference/journal targets | **No action needed** (informational) |
| 4a | AS spreads / correlation invalidity | **Done** |
| 4b | Quote-vs-market figure (bid/ask vs Fig. 8 style) | **Building now** — LOB data ready, figure script running |
| 4c | Infinite-horizon AS variant (T → ∞) | **Running** — implemented, backtest in progress (`as_benchmark_1pct` tmux) |
| 4d | κ/A fit R² for SOL and ETH | **Done** |
| 5 | Adverse selection scope (flow toxicity out of scope) | **Done** |
| 6 | Report 03 encoder input frequency (high-freq LOB, not 30s) | **Running** — full corpus rebuild in progress (`lob_highfreq_full` tmux, restarted 2026-08-27 after an unexplained early death) |

**2026-08-27 incident**: two background AS-benchmark jobs (finite rerun + infinite variant) were
silently killed when the harness process restarted overnight, with no completion record and no
results written. Separately, `lob_highfreq_full` died within its first minute on 2026-08-26 with
no error in its log (no OOM in dmesg/journalctl found; this is a heavily shared 964-user machine,
load average ~47 at time of writing, so a silent resource-pressure kill is plausible but
unconfirmed) and sat idle for ~21.5 hours before being noticed and restarted. `lob_as_figure`
finished successfully before any of this (all 3 target parquets exist in
`data/processed/lob_snapshots/`). All jobs have been relaunched: the two AS-benchmark scripts via
tmux (`as_benchmark_1pct`, chained so the infinite variant starts automatically after the finite
one finishes) rather than Bash-background, specifically because tmux survived the harness restart
and Bash-background did not.

---

## 1. MM candidate threshold

> "even thresholding at 1% you would still have 169 candidates, 600 million orders and 8.4
> million trades. That's a decent sample size anyways."

**Reading**: confirms the 1% threshold (down from 3%) is the right call.

**Action**: cascade the 1% threshold through candidate selection, clustering cross-check,
quantile-composition sweep, and every downstream reference to candidate counts across Reports
00/01/02.

**Status: Done.**
- `mm_scoring.py` `CANDIDATE_PERCENTILE` 0.97→0.99, rerun: 169 rows (BTC 66/ETH 55/SOL 48), 100
  distinct addresses — matches the professor's cited numbers exactly (169 candidates, 600.5M
  orders, 8.35M trades).
- `mm_floor_justification.py` rerun with new percentile.
- `mm_cluster_recheck.py`: fixed hardcoded "top 3%" label bug in figure legends, rerun —
  containment 50.9%, restored `hdbscan_label` column (had been wiped by the `mm_scoring.py`
  rerun).
- `mm_quantile_composition.py`: threshold markers updated (1% now the adopted line, 3% demoted
  to a "looser reference"), rerun.
- Reports 00/01/02 text, tables, and figure captions swept for every "507"/"338"/"top-3%"
  reference and updated to 169/100/"top-1%"; caught via a follow-up exhaustive grep sweep after
  visual PDF inspection found a stale legend the first text-only pass missed.

## 2. Noise cluster

> "no issue with keeping the noise cluster"

**Reading**: confirms the current HDBSCAN noise-cluster handling in Report 00 is fine as-is.

**Status: No action needed.** Nothing in the pipeline or report changes.

## 3. Conference / journal targets

> "sure. ICAIF and AIFin deadlines have just passed but we can send next year if we get to that;
> CAAW will probably announce in October and deadline should be January. Notably ICAIF has
> workshops whose deadlines will be in September-October, but they don't come with publications
> (we can still submit though). Journals like QF, Annals of Operations Research, and Journal of
> Banking and Finance are also possible targets."

**Reading**: informational — sets the target venues/timeline for once the work is complete.

**Status: No action needed right now.** No report or code change required. Worth remembering
when the paper is closer to submission-ready (ICAIF workshop route in Sept–Oct is the nearest
window if the RL results land in time; CAAW January deadline is the main full-paper target;
QF/AOR/JBF as journal fallbacks).

## 4. AS benchmark implementation

> "for the AS implementation: the spreads you get are not bad compared to others (notice that
> correlations don't tell you anything here because the series are nonstationary), the range of
> values is pretty much consistent although it seems to be a bit narrower. Can you produce the
> same figure but instead of the spread you put the bid and ask quotes vs the best bid/asks from
> the data? Something like figure 8 of report 0. Two other things are that obviously here T is
> arbitrarily set at the volume trough while trading is 24h, so in principle you could change the
> AS to one where T is infinite, and the A and k fit for SOL and ETH might be terrible (I don't
> see the R2 for either, only for BTC)."

Four sub-items:

### 4a. Correlation invalid on nonstationary series

**Action**: remove the correlation statistic from anywhere it implied validity, replace with a
plain description of spread-magnitude agreement, and explain why correlation doesn't apply here.

**Status: Done.** `as_vs_real_mm_spread.py` title no longer shows the correlation number
(computed/logged internally only, not displayed). Report 02 §8 text rewritten to drop the
correlation claim and explain the Granger–Newbold spurious-correlation risk on nonstationary
series instead.

### 4b. Quote-vs-market figure (bid/ask levels, not spread width)

**Action**: build a new figure plotting the AS model's own quoted bid and ask price *levels*
against the real best bid/ask from data — same style as Report 00 Figure 8 (individual quote
lines over time), as a companion to the existing spread-width comparison figure.

**Status: Blocked, running.** `lob_as_figure` tmux session is reconstructing the LOB for the 3
day/coin pairs needed (BTC 2025-12-17, ETH 2025-12-10, SOL 2025-12-09) via
`lob_reconstruction_full.py --pairs`. Currently mid-way through the BTC build (~13/24 hours as
of last check). Once done: write the plotting script, add the figure + a short paragraph to
Report 02 §8, recompile.

### 4c. Infinite-horizon AS variant (T → ∞)

**Action**: the professor's point is that T is arbitrarily anchored to the volume-trough
boundary while trading is actually continuous 24h — so an infinite-horizon formulation is more
principled. Naively substituting T=∞ into the existing finite-horizon spread formula
(`ησ²(T−t) + (2/η)ln(1+η/k)`) doesn't work — it's linear in `T−t` and diverges. Needed the actual
infinite-horizon solution from the literature instead of guessing.

**Status: In progress — verified, not yet implemented.**
- Sourced and read the correct paper: Guéant, Lehalle & Fernandez-Tapia, "Dealing with the
  Inventory Risk" (2013, arXiv:1105.3115) — saved to `papers/Dealing with the Inventory
  Risk.pdf`.
- Verified Theorem 2 (asymptotic quotes as T→∞) and Proposition 3 (practical closed-form
  approximation) directly from the paper text, and independently confirmed the sign convention
  from the model-setup section (`δb* = s − sb*`, `δa* = sa* − s`, at three separate points in the
  paper), so quotes are: bid = mid − δb∞(q), ask = mid + δa∞(q). Closed form (no eigenvalue
  solve needed):
  ```
  δb∞(q) ≈ (1/γ)ln(1+γ/k) + [(2q+1)/2]·sqrt[(σ²γ)/(2kA)·(1+γ/k)^(1+k/γ)]
  δa∞(q) ≈ (1/γ)ln(1+γ/k) − [(2q−1)/2]·sqrt[(σ²γ)/(2kA)·(1+γ/k)^(1+k/γ)]
  ψ∞(q) = δb∞(q)+δa∞(q) ≈ (2/γ)ln(1+γ/k) + sqrt[(σ²γ)/(2kA)·(1+γ/k)^(1+k/γ)]
  ```
  Depends only on current inventory `q`, `σ`, `γ`, `k`, `A` — no `T−t` term at all, which is
  exactly the "no arbitrary trading-day boundary" property the professor is asking for.
- **Next**: implement as a second AS variant alongside the existing finite-horizon one (same
  κ/A/η inputs, different quote formula), backtest it the same way, and add as a comparison
  in Report 02 §8. Not yet started — will proceed now.

### 4d. κ/A fit R² for SOL and ETH

**Action**: report goodness-of-fit for the exponential arrival-intensity calibration (`λ(δ) =
Ae^(−kδ)`) for all three coins, not just BTC, since a bad fit for SOL/ETH would undermine the
whole calibration for those coins.

**Status: Done.** Computed and added to Report 02 §8: R²=0.856 (BTC), 0.968 (ETH), 0.987 (SOL).
BTC is actually the weakest fit of the three, not ETH/SOL as the professor suspected — worth
flagging back to him explicitly since it's the opposite of what he expected.

## 5. Adverse selection scope

> "the only way to explicitly include adverse selection in an order book model is to measure
> flow toxicity and inform the reservation price accordingly, but this is beyond the scope of
> this work. it's fine if AS loses money!"

**Reading**: confirms the AS benchmark's lack of an adverse-selection term is a deliberate scope
decision, not a gap to apologize for — and confirms AS underperforming financially is an
expected, acceptable benchmark outcome.

**Action**: reframe the relevant Report 02 Limitations bullet from an apologetic "TODO: add
adverse selection" tone to a stated scope decision.

**Status: Done.** Report 02 §Limitations bullet rewritten accordingly.

## 6. Report 03 encoder input frequency

> "I think you're using the wrong data input, because the report mentions 30 seconds intervals
> while you actually have the book diff data from which you should be able to reconstruct the
> order book states with arbitrary precision (which is what they use in Guo et al with the
> FastLOB module). That alone might be losing a lot in terms of performance because you're
> running at mid frequency instead of high. Notice that you have a natural timescale which is
> block time (which should be approx 70 milliseconds or 1 second, it depends on the market) so
> everything can run at that frequency."

**Reading**: the encoder pretraining corpus (30-second LOB snapshots) is coarser than it needs
to be — `book_diffs` supports arbitrary-precision reconstruction, and block time (empirically
~83-89ms in Report 00) is the natural resolution, matching Guo et al.'s own FastLOB-based
approach.

**Action**: rebuild the LOB snapshot corpus at (near-)block-time resolution and retrain the
encoder on it.

**Status: Blocked — full rebuild launching now.**
- Built `lob_reconstruction_highfreq.py`: reuses the validated order-book state-machine logic
  from `lob_reconstruction_full.py`, but swaps the book representation to `sortedcontainers.
  SortedDict` (avoids re-sorting the full price ladder on every snapshot, which dominates cost
  at high tick frequency) and adds a `--tick-ms` parameter.
- Profiled via `--profile-one-hour`: ~62 min per day-coin at 1-second resolution. Extrapolating,
  true block-time resolution (~70-100ms) would cost roughly 5 hours per day-coin — about
  9-10 days wall-clock for the full 15-day × 3-coin corpus, infeasible. **1-second resolution**
  is the measured, practical ceiling (still a 30x improvement over the current 30-second
  snapshots).
- Command (launching in `lob_highfreq_full` tmux):
  ```
  tmux new -s lob_highfreq_full
  cd /home/aaran/Hyperliquid-RL && /home/aaran/miniconda3/envs/hyperliquid-rl/bin/python \
    src/research/lob/lob_reconstruction_highfreq.py --tick-ms 1000 \
    2>&1 | tee /tmp/lob_highfreq_full.log
  ```
- **Once it completes**: retrain the encoder (`src/research/encoder/pretrain.py`) on the new
  corpus, rewrite Report 03 §2 with results compared against both the current 30-second baseline
  and Attn-LOB's published numbers.

## 7. Episode construction (unblocked, not from professor feedback directly, but was gated on
   the threshold answer which just arrived)

`episode_construction_full.py` builds the full (state, action, reward) tick table for every
Report 00 candidate — the input every RL training item below depends on. It has never been run
at full scale (only a single-candidate pilot exists), and its own docstring says not to guess
`N_WORKERS` — profile one day's memory footprint first. Now that the 1% threshold is settled,
nothing blocks this.

**Status: Profiling now, full run next.**
```
tmux new -s episode_profile
cd /home/aaran/Hyperliquid-RL && /usr/bin/time -v /home/aaran/miniconda3/envs/hyperliquid-rl/bin/python \
  src/research/episodes/episode_construction_full.py --profile-one-day 2025-12-15 \
  2>&1 | tee /tmp/episode_profile.log
```
Once this finishes, read peak RSS from the `/usr/bin/time -v` output, size `N_WORKERS`
accordingly (machine has 128 cores / ~133GB free), and launch the full month × 3-coin run.

---

## Currently running (tmux)

| Session | Job | Feeds into |
|---|---|---|
| `eta_recal_1pct` | η recalibration on the 169-candidate set | Report 02 §8 AS benchmark rerun |
| `lob_as_figure` | LOB reconstruction, 3 day/coin pairs (BTC 12-17, ETH 12-10, SOL 12-09) | Item 4b quote-vs-market figure |
| `lob_highfreq_full` | Full 15-day × 3-coin LOB rebuild at 1s resolution | Item 6, encoder retrain |
| `episode_profile` | One-day memory/timing profile for episode construction | Item 7, sizes the full run |

---

## Downstream Report 03 todo list (restored — everything below depends on episode construction)

Nothing here is actionable until `episode_construction_full.py`'s full run (item 7 above)
completes — it produces the state/action/reward table every item below trains or evaluates on.

1. **RL Agent Training**
   - 1.1 Primary agent (AMM-ORL design): CQL, full state/action/reward from Report 02 §4
     (encoder embeddings attach here — will use the high-frequency-retrained encoder from item 6
     once that's also done), trained on the RL-train block (Report 02 §6.2 split), with the last
     day of each constituent week held out for hyperparameter validation.
   - 1.2 Secondary agent (handcrafted-feature benchmark): same action/reward/algorithm as the
     primary agent, state encoder swapped for handcrafted features — spread, order-book
     imbalance, recent mid-price move, and a volatility measure, per Spooner et al. (AAMAS 2018).
     Isolates whether the learned order-book encoder actually helps.
2. **Held-Out Test-Week Evaluation** — primary vs. secondary vs. AS benchmark (both finite- and
   infinite-horizon variants, once item 4c is implemented), on the held-out test days per coin.
3. **Volatility-Regime Behaviour** — Report 02 §6.3 could not test cross-regime generalization
   via a held-out split (test week is low-volatility-tercile only for all 3 coins); this section
   examines whatever the trained agent's own behaviour across regimes actually shows instead.
4. **Synthesis** — connects back to Report 00 (does the trained policy resemble real identified
   market makers' behaviour) and Report 01 (does it exploit the regimes characterized there).
5. **Limitations** — carried-forward and new limitations, same pattern as Reports 00-02.
