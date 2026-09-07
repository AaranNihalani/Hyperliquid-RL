# Training issues since the last call with the professor

Context: `[I]` (secondary, handcrafted-feature CQL agent) is the pilot for the RL training
pipeline, run once per fold before scaling to the full 16-fold walk-forward evaluation. The
pipeline runs end-to-end without crashing, but 8 consecutive full training runs have each
uncovered a distinct failure once inspected past the surface-level training log. Listed in the
order found; each fix was real and necessary, but not sufficient on its own.

1. **Raw reward outliers destabilized training.** Real market-maker candidates occasionally hit
   extreme inventory levels; the resulting reward outliers (worst single-tick reward: -122,357)
   dominated the mean-squared-error critic loss. Fixed with a quantile-regression critic
   (bounded gradient) plus per-coin reward normalization/winsorization.

2. **CQL's conservatism weight (alpha) collapsed to ~0** under the library-default Lagrangian
   threshold (tau=10), disabling CQL's core protection against Q-value overestimation partway
   through training.

3. **The "fix" for #2 (tau=0) instead made alpha explode** (1.39 -> 27,271 over one run) — the
   threshold asked for something structurally unreachable given this critic's actual behavior.

4. **Backtest measurement bug**, unrelated to training: the first ~60 seconds of every trading
   day had NaN market features (rolling-window warm-up), silently collapsing every policy's
   backtest to the same degenerate behavior regardless of the actual trained weights. Fixed by
   backward-filling the warm-up gap.

5. **Abandoning the Lagrangian dual entirely (fixed alpha=1.0) produced a clean-looking critic
   loss curve, but the critic had actually collapsed to a near-constant function** of both state
   and action — a documented CQL failure mode (over-conservative fixed weight flattens the
   Q-function) confirmed against two independent papers (Cal-QL, ACL-QL).

6. **Re-reading the CQL paper's own appendix directly** showed the earlier reasoning for
   abandoning the dual was a misreading — the paper's own main continuous-control results use the
   Lagrangian variant with tau=10, and report it outperforming fixed alpha there. Reinstated the
   dual with tau=10 and a slower learning rate.

7. **With the dual reinstated, the actor still produced one constant action regardless of
   state** — ruling out alpha/temp as the cause, since this happened identically under two
   different alpha regimes. Inspecting the saved weights directly found the actor's had decayed
   to near-zero magnitude under weight_decay, while the critic's (same penalty) stayed healthy —
   the actor's gradient is weaker/more indirect, so the same regularization that's fine for the
   critic quietly won against the actor over 100k steps. Removed weight_decay from the actor only.

8. **Even with healthy actor weights, the action was still constant.** Inspecting the network's
   internal output found every hidden unit returning exactly zero for thousands of genuinely
   different real inputs — dying ReLU (a unit whose input is always negative can never recover,
   since ReLU's gradient there is also exactly zero). Switched both networks to a `swish`
   activation, which has a small non-zero gradient everywhere.

**Where this leaves things**: fix #8 has not yet been validated with a full run. If it works, the
next step is a small hyperparameter check (network size, reward-shaping constants) before scaling
to the full 16-fold evaluation for both agents. If it doesn't, this is the 9th distinct issue in a
row and worth discussing whether there's a more fundamental design problem (state representation,
network capacity, or the offline dataset itself) rather than continuing to patch individual
training-dynamics symptoms one at a time.
