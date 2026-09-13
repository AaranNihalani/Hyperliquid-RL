"""
Thin wrapper turning configs/base.yaml's `agent:` section into a d3rlpy CalQLConfig, so both the
primary ([H]) and secondary ([I]) agents train with identical hyperparameters (CreditRL's full
d3rlpy settings, adopted exactly -- see REVISION_PLAN.md, decided 2026-08-31).

Requires LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH" set before the process starts --
this environment's conda-forge libstdc++ (CXXABI up to 1.3.17) is newer than the system's
(CXXABI up to 1.3.13 only), but the dynamic linker finds the system one first without this,
breaking scipy's compiled extensions that d3rlpy imports transitively. Confirmed 2026-08-31.
"""

from pathlib import Path

import numpy as np
import yaml
from d3rlpy.algos import CalQLConfig
from d3rlpy.dataset import MDPDataset
from d3rlpy.models.encoders import VectorEncoderFactory
from d3rlpy.models.q_functions import QRQFunctionFactory
from d3rlpy.optimizers import AdamFactory
from d3rlpy.preprocessing import MinMaxActionScaler, MinMaxObservationScaler, MinMaxRewardScaler

REPO = Path(__file__).resolve().parent.parent.parent
CONFIG = yaml.safe_load(open(REPO / 'configs' / 'base.yaml'))
AGENT_CFG = CONFIG['agent']


ROBUST_K = 3.0  # bound width in "IQRs from the median" -- a standard robust-outlier convention
                # (Tukey's fences use 1.5/3.0 for "outlier"/"far outlier"); not a literature-exact
                # value for this specific problem, revisit if verification still shows drift
UNDERFLOW_FLOOR = 1e-6  # guards a near-zero IQR (e.g. a near-constant column) from blowing up
                        # the scaled range when dividing by it -- see build_cql_config's docstring
MIN_COVERAGE = 0.95  # a median+/-ROBUST_K*IQR window is only a valid stand-in for "the real
                     # range" if it actually contains almost all of the data; below this
                     # coverage fraction, fall back to the true min/max instead (2026-09-11 fix --
                     # `inventory` is bimodal, not merely noisy: 27.8% of ticks sit exactly at 0
                     # (no position) while the rest sit at genuinely sustained large values once a
                     # position is open, so its IQR (0.30) is tiny relative to its true range
                     # (-2258 to +4697) without ever being literally near-zero -- the existing
                     # `degenerate` guard below only catches IQR==0, not "IQR technically nonzero
                     # but the resulting window still misses most of the real distribution", so
                     # this recurrence of the same failure class documented above for
                     # recent_return slipped through undetected. Confirmed by direct measurement:
                     # the naive robust window covered only 60.9% of real inventory values, and a
                     # perfectly ordinary inventory reading (2987) scaled to ~1658 instead of
                     # [0,1] -- a saturating, out-of-distribution input on a huge share of
                     # training data, which is the root cause of the trained actor showing almost
                     # no inventory-conditioning (confirmed via a direct inventory sweep on the
                     # trained checkpoint: action barely moved across the full real inventory
                     # range). Every other observation column was checked and has >=95% coverage
                     # already, so this fix is scoped to the one column that actually needs it.


def _robust_bounds(values: np.ndarray) -> tuple:
    """Per-column scaler bounds centred on the median and scaled by ROBUST_K times the IQR,
    rather than either raw min/max or a fixed percentile clip -- passed to d3rlpy's existing
    MinMax*Scaler classes (so save/load and predict()-time application are handled by d3rlpy's
    own, already-working machinery; only how the bounds are computed changes here).

    Why this replaces the earlier percentile-clip approach (2026-08-31): percentile clipping
    bounds the SCALER's range but not the underlying DATA's dynamic range, and a mean/MSE-based
    critic (also since replaced, see QRQFunctionFactory below) still had to represent target
    values spanning six-plus orders of magnitude -- confirmed insufficient on its own: even after
    that fix and switching to a quantile-regression critic, a full 100,000-step run still
    diverged (critic_loss 99,871 -> 18,513,318 over the run), because the real cause was never
    the scaler alone -- it was inventory itself spanning wildly different natural scales per coin
    (a single real SOL candidate reached an inventory of 34,982 units within one hour) feeding an
    unconditional quadratic reward penalty. That's now fixed at the source (per-coin inventory
    normalization in episode_construction_full.py's inventory_cost term, see REVISION_PLAN.md,
    2026-09-03) -- this robust (median/IQR) scaler is now a smaller, complementary safeguard for
    whatever residual spread remains in observations/actions/rewards generally, not the primary
    fix for the inventory-driven blowup specifically.

    Zero/near-zero IQR (e.g. one-hot calendar columns for an hour/day that never occurs within a
    single fold's 3-day window) is guarded by UNDERFLOW_FLOOR rather than dividing by ~0, the
    same class of bug that crashed the very first real training step with a NaN policy output
    before this was caught.

    A near-zero IQR is guarded, but NOT by flooring it and proceeding with median +- tiny-IQR
    bounds (2026-09-07 fix): that gives a real, heavy-tailed feature like recent_return a
    laughably narrow window (+-3e-6, confirmed directly on a real run) when its middle 50% happens
    to cluster tightly (most per-tick returns are ~0) even though its actual range is ~130x wider
    (+-4e-4) -- any real, entirely typical value then blows up catastrophically once scaled
    through that near-zero denominator, which was the confirmed root cause of the extreme
    activations/action-collapse seen in the first swish-activation run (encoder output up to 1400,
    oscillating between that and total collapse). For a column whose IQR degenerates like this,
    its own observed min/max is the correct bound, not a median-centered window that only captures
    the typical middle 50% -- harmless for a genuinely constant column (a one-hot bin that never
    fires within a fold), whose min equals its max anyway and falls through to the flat-column
    guard below exactly as before."""
    median = np.median(values, axis=0)
    q1, q3 = np.percentile(values, 25, axis=0), np.percentile(values, 75, axis=0)
    iqr = q3 - q1
    degenerate = iqr < UNDERFLOW_FLOOR
    lo = median - ROBUST_K * np.maximum(iqr, UNDERFLOW_FLOOR)
    hi = median + ROBUST_K * np.maximum(iqr, UNDERFLOW_FLOOR)
    obs_min = values.min(axis=0)
    obs_max = values.max(axis=0)
    coverage = np.mean((values >= lo) & (values <= hi), axis=0)
    low_coverage = coverage < MIN_COVERAGE
    degenerate = degenerate | low_coverage
    lo[degenerate] = obs_min[degenerate]
    hi[degenerate] = obs_max[degenerate]
    flat = hi <= lo
    hi = hi.copy()
    hi[flat] = lo[flat] + UNDERFLOW_FLOOR
    return lo.astype(np.float32), hi.astype(np.float32)


def build_cql_config(dataset: MDPDataset = None) -> CalQLConfig:
    """If `dataset` is given, observation/action/reward MinMax scalers are fit here with the
    zero-range guard above, rather than left to d3rlpy's own auto-fit inside
    build_with_dataset()/fit(). Pass the same dataset the model will actually train on.

    Uses d3rlpy's own Cal-QL (Nakamoto et al., 2023), not plain CQL, after 4 separate,
    unsuccessful attempts to fix a persistent critic divergence by tuning alpha alone (tau=0,
    fixed alpha=1.0, tau=10 reinstated, gradient clipping) -- none resolved it, `critic_loss`
    still reaching -2 trillion by the end of a full run. Cal-QL's own stated motivation
    ("conservative offline RL methods... produce Q-value estimates that are dramatically
    underestimated compared to true returns") matched what was observed, and switching to it gave
    a genuine, measured improvement: `actor_loss`, which had oscillated wildly under CQL alone,
    stayed smooth and stable throughout a full run. This benefit held regardless of what turned
    out to actually be driving the critic-level divergence (see below), so it's kept.

    2026-09-09: two further extensions were tried and then reverted after conclusively ruling out
    the mechanism they targeted. First, a custom module (src/agents/full_cal_ql.py, since removed)
    extended Cal-QL's calibration to the log-sum-exp penalty's uniformly-random-action term, which
    d3rlpy's own implementation leaves uncalibrated -- a real gap, correctly diagnosed, but it made
    no measurable difference (critic_loss still reached -918B, versus plain Cal-QL's -988B).
    Second, the same module clipped the calibration floor (`returns_to_go`) to its theoretical
    bound, after finding it was itself wildly unstable over this project's very long episodes
    (measured directly: std 3,561, range -35,886 to +4,456) -- also made no measurable difference
    (-14.9M vs -10.9M at step 10k, -32.8B vs -26.6B at step 30k, essentially identical
    trajectories). Rather than propose a third adjustment to the same mechanism, ran a decisive
    isolating diagnostic instead: `conservative_weight=0` (the penalty fully disabled,
    `conservative_loss` confirmed exactly 0.0 throughout). The critic STILL diverged -- now
    growing unboundedly positive (3M by step 40k) instead of negative, the classic, well-documented
    Q-learning overestimation bias with nothing left to counteract it. This proved the divergence
    was never caused by CQL's conservative penalty or Cal-QL's calibration at all: every
    alpha/conservative_weight configuration tried (0 to 27,271, 0 to 5) diverges, just in whichever
    direction the current penalty strength happens to push it -- the real problem is upstream, in
    the underlying TD-bootstrap process itself. The two extensions were reverted (not left in as
    unearned complexity) once this was confirmed; see REVISION_PLAN.md for the full diagnostic
    chain and the resulting gamma investigation."""
    if dataset is not None:
        all_obs = np.concatenate([ep.observations for ep in dataset.episodes], axis=0)
        all_act = np.concatenate([ep.actions for ep in dataset.episodes], axis=0)
        all_rew = np.concatenate([ep.rewards for ep in dataset.episodes], axis=0)
        obs_min, obs_max = _robust_bounds(all_obs)
        act_min, act_max = _robust_bounds(all_act)
        rew_min, rew_max = _robust_bounds(all_rew.reshape(-1, 1))
        rew_min, rew_max = float(rew_min[0]), float(rew_max[0])
        observation_scaler = MinMaxObservationScaler(minimum=obs_min, maximum=obs_max)
        action_scaler = MinMaxActionScaler(minimum=act_min, maximum=act_max)
        reward_scaler = MinMaxRewardScaler(minimum=rew_min, maximum=rew_max)
    else:
        observation_scaler, action_scaler, reward_scaler = (
            MinMaxObservationScaler(), MinMaxActionScaler(), MinMaxRewardScaler())
    # Separate actor/critic encoder factories (2026-09-13): dropout was previously shared at 0.2
    # for both, but the actor's confirmed weaker, more indirect gradient (see actor_weight_decay's
    # own asymmetric treatment below, and configs/base.yaml's actor_dropout_rate comment) makes it
    # disproportionately vulnerable to dropout's added stochasticity on already-weak, noisy signal
    # dimensions -- the critic isn't the network that collapsed, so its dropout is left unchanged.
    actor_encoder_factory = VectorEncoderFactory(
        hidden_units=AGENT_CFG['hidden_dims'],
        dropout_rate=AGENT_CFG['actor_dropout_rate'],
        activation=AGENT_CFG['activation'],
    )
    critic_encoder_factory = VectorEncoderFactory(
        hidden_units=AGENT_CFG['hidden_dims'],
        dropout_rate=AGENT_CFG['critic_dropout_rate'],
        activation=AGENT_CFG['activation'],
    )
    # CreditRL uses a single learning rate for the critic only (Report 02's own explicit
    # simplification from CreditRL's 4 separate rates: actor/temp/alpha stay at d3rlpy's
    # defaults, 1e-4, since this project's config only ever specified one `learning_rate` value).
    # agent.n_steps (1, CreditRL's "1 TD step") is d3rlpy's default 1-step transition picker --
    # not a CQLConfig kwarg at all, and needs no explicit wiring since 1 IS the default (a
    # multi-step return would need a custom transition_picker passed to MDPDataset instead).
    return CalQLConfig(
        batch_size=AGENT_CFG['batch_size'],
        gamma=AGENT_CFG['gamma'],
        critic_learning_rate=AGENT_CFG['learning_rate'],
        critic_optim_factory=AdamFactory(
            weight_decay=AGENT_CFG['critic_weight_decay'],
            clip_grad_norm=AGENT_CFG['critic_grad_clip_norm'],
        ),
        actor_optim_factory=AdamFactory(weight_decay=AGENT_CFG['actor_weight_decay']),
        actor_encoder_factory=actor_encoder_factory,
        critic_encoder_factory=critic_encoder_factory,
        n_critics=AGENT_CFG['n_critics'],
        conservative_weight=AGENT_CFG['cql_alpha'],
        alpha_threshold=AGENT_CFG['alpha_threshold'],
        alpha_learning_rate=AGENT_CFG['alpha_learning_rate'],
        initial_alpha=AGENT_CFG['initial_alpha'],
        temp_learning_rate=AGENT_CFG['temp_learning_rate'],
        initial_temperature=AGENT_CFG['initial_temperature'],
        n_action_samples=AGENT_CFG['n_action_samples'],
        observation_scaler=observation_scaler,
        action_scaler=action_scaler,
        reward_scaler=reward_scaler,
        # Quantile-regression critic (Dabney et al. 2017, AAAI -- same family as Rainbow DQN)
        # instead of d3rlpy's default mean/MSE critic. MSE's gradient scales with the size of the
        # TD error, so the confirmed real outlier transitions (single-tick rewards to -122,357
        # against a normal tick's ~-0.02) produced gradients thousands of times normal size --
        # the actual mechanism behind the observed divergence (critic_loss 195 -> 1.3e17 over
        # 100k steps). Quantile/pinball loss has a bounded gradient regardless of target
        # magnitude, so no single transition can produce an arbitrarily large update. Requires no
        # change to the reward formula, the episode corpus, or discarding any data -- see
        # REVISION_PLAN.md, 2026-09-02, for the root-cause investigation this responds to.
        q_func_factory=QRQFunctionFactory(),
    )
