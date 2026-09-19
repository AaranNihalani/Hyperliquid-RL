"""
Thin wrapper turning configs/base.yaml's `agent:` section into a d3rlpy CalQLConfig, so both the
primary ([H]) and secondary ([I]) agents train with identical hyperparameters.

Requires LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH" set before the process starts: this
environment's conda-forge libstdc++ is newer than the system's, but the dynamic linker finds the
system one first without this, breaking scipy's compiled extensions that d3rlpy imports
transitively.
"""

from pathlib import Path

import numpy as np
import yaml
from d3rlpy.algos import CalQLConfig
from d3rlpy.dataset import MDPDataset
from d3rlpy.models.encoders import VectorEncoderFactory
from d3rlpy.models.q_functions import QRQFunctionFactory
from d3rlpy.optimizers import AdamFactory
from d3rlpy.preprocessing import (MinMaxActionScaler, MinMaxObservationScaler, MinMaxRewardScaler,
                                  MultiplyRewardScaler, StandardObservationScaler)

REPO = Path(__file__).resolve().parent.parent.parent
CONFIG = yaml.safe_load(open(REPO / 'configs' / 'base.yaml'))
AGENT_CFG = CONFIG['agent']


ROBUST_K = 3.0  # bound width in "IQRs from the median" (Tukey's fences use 1.5/3.0 for
                # "outlier"/"far outlier")
UNDERFLOW_FLOOR = 1e-6  # guards a near-zero IQR from blowing up the scaled range when dividing by it
MIN_COVERAGE = 0.95  # a median +/- ROBUST_K*IQR window is only a valid stand-in for "the real
                     # range" if it actually contains almost all of the data; below this coverage
                     # fraction, fall back to the column's true min/max instead. Needed for
                     # bimodal columns (e.g. inventory: exactly zero most of the time, genuinely
                     # large once a position is open), where the IQR is small relative to the true
                     # range without ever being near-zero.


def _robust_bounds(values: np.ndarray) -> tuple:
    """Per-column scaler bounds centred on the median and scaled by ROBUST_K times the IQR,
    rather than raw min/max or a fixed percentile clip -- passed to d3rlpy's MinMax*Scaler classes,
    so save/load and predict()-time application use d3rlpy's own machinery; only how the bounds
    are computed changes here.

    A median-centred window is used instead of a percentile clip because percentile clipping
    bounds the scaler's range but not the underlying data's dynamic range, which a quantile-
    regression critic (see build_cql_config) still has to represent.

    Falls back to true min/max (rather than the median +/- IQR window) whenever that window's
    coverage of the real data falls below MIN_COVERAGE, or the IQR is degenerate -- a heavy-tailed
    column whose middle 50% clusters tightly can otherwise get a laughably narrow window relative
    to its actual range, so that an entirely typical value blows up once scaled through the
    resulting near-zero denominator."""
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
    binary = np.all((values == 0) | (values == 1), axis=0)
    lo[binary] = 0.0
    hi[binary] = 1.0  # one-hot/indicator columns: fixed [0,1], never a data-fitted range (a level
                      # absent from the training split otherwise gets a ~1e-6-wide range and scales to ~1e6)
    flat = hi <= lo
    hi = hi.copy()
    hi[flat] = lo[flat] + UNDERFLOW_FLOOR
    return lo.astype(np.float32), hi.astype(np.float32)


WINSOR_Q = (0.1, 99.9)   # percentiles used to fit standardisation statistics
ACTION_Q = (0.5, 99.5)   # percentile box for the (fixed) action range


def _winsorized_standardisation(values: np.ndarray) -> tuple:
    """Per-column mean/std of values winsorised at WINSOR_Q percentiles. Indicator columns
    (only 0/1) keep mean 0 / std 1 so they pass through unchanged. Unlike the min/max fallback in
    _robust_bounds, heavy tails cannot compress the bulk of a column into a sliver of the scaled
    range (audit: reservation_offset bulk sat at 0 +/- 0.004 of a [-1,1] box)."""
    lo, hi = np.percentile(values, WINSOR_Q, axis=0)
    w = np.clip(values, lo, hi)
    mean, std = w.mean(axis=0), w.std(axis=0)
    binary = np.all((values == 0) | (values == 1), axis=0)
    mean[binary], std[binary] = 0.0, 1.0
    std = np.where(std < 1e-12, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


def fit_standard_scalers(all_obs: np.ndarray, all_act: np.ndarray, all_rew: np.ndarray):
    """Observation: winsorised standardisation (eps=0 so tiny-scale columns such as returns are
    not swamped by d3rlpy's default eps=1e-3). Action: min/max over the [0.5, 99.5] percentile box
    (data fills the box; the extreme tails scale slightly outside [-1,1]). Reward: SCALE ONLY,
    multiplier = 1/winsorised std, no shift (a min/max shift adds a constant per-step reward, which
    inflated Q by a state-independent ~r0/(1-gamma) and drowned the action signal)."""
    mean, std = _winsorized_standardisation(all_obs)
    a_lo, a_hi = np.percentile(all_act, ACTION_Q, axis=0)
    flat = (a_hi - a_lo) < 1e-9
    a_hi = np.where(flat, a_lo + 1.0, a_hi)
    r = np.asarray(all_rew, dtype=np.float64).ravel()
    rlo, rhi = np.percentile(r, WINSOR_Q)
    rstd = float(np.clip(r, rlo, rhi).std())
    rstd = rstd if rstd > 1e-12 else 1.0
    return (StandardObservationScaler(mean=mean, std=std, eps=0.0),
            MinMaxActionScaler(minimum=a_lo.astype(np.float32), maximum=a_hi.astype(np.float32)),
            MultiplyRewardScaler(multiplier=1.0 / rstd))


def build_cql_config(dataset: MDPDataset = None, critic_learning_rate: float = None,
                      conservative_weight: float = None, scaling: str = 'standard') -> CalQLConfig:
    """If `dataset` is given, observation/action/reward MinMax scalers are fit here with the
    zero-range guard above, rather than left to d3rlpy's own auto-fit inside
    build_with_dataset()/fit(). Pass the same dataset the model will actually train on.

    Uses Cal-QL (Nakamoto et al., 2023) rather than plain CQL: Cal-QL corrects for the
    dramatically underestimated Q-values conservative offline RL methods otherwise produce, which
    gave a measurable stabilizing effect on actor_loss over a full training run.

    critic_learning_rate/conservative_weight: override the project's standard config values
    (AGENT_CFG['learning_rate']/['cql_alpha'], calibrated on the full candidate pool). Used for
    the calibration-sweep methodology (Report 02 Section 6.1) when retraining on a much smaller,
    more concentrated dataset -- e.g. the curated top-profit/long-lifetime candidate subset --
    where the full-pool values are not guaranteed to transfer and produced real instability
    (unbounded critic/actor loss growth) when tried unchanged."""
    if dataset is not None:
        all_obs = np.concatenate([ep.observations for ep in dataset.episodes], axis=0)
        all_act = np.concatenate([ep.actions for ep in dataset.episodes], axis=0)
        all_rew = np.concatenate([ep.rewards for ep in dataset.episodes], axis=0)
        if scaling == 'standard':
            observation_scaler, action_scaler, reward_scaler = fit_standard_scalers(
                all_obs, all_act, all_rew)
        elif scaling == 'legacy':
            obs_min, obs_max = _robust_bounds(all_obs)
            act_min, act_max = _robust_bounds(all_act)
            rew_min, rew_max = _robust_bounds(all_rew.reshape(-1, 1))
            rew_min, rew_max = float(rew_min[0]), float(rew_max[0])
            observation_scaler = MinMaxObservationScaler(minimum=obs_min, maximum=obs_max)
            action_scaler = MinMaxActionScaler(minimum=act_min, maximum=act_max)
            reward_scaler = MinMaxRewardScaler(minimum=rew_min, maximum=rew_max)
        else:
            raise ValueError(f"scaling must be 'standard' or 'legacy', got {scaling!r}")
    else:
        observation_scaler, action_scaler, reward_scaler = (
            MinMaxObservationScaler(), MinMaxActionScaler(), MinMaxRewardScaler())
    # Separate actor/critic encoders: the actor's gradient is weaker and more indirect than the
    # critic's (it maximizes the critic's own value estimate rather than regressing a direct
    # target), making it more vulnerable to dropout's added stochasticity on already-noisy signal
    # dimensions -- so actor and critic dropout are tuned independently.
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
    return CalQLConfig(
        batch_size=AGENT_CFG['batch_size'],
        gamma=AGENT_CFG['gamma'],
        critic_learning_rate=(critic_learning_rate if critic_learning_rate is not None
                               else AGENT_CFG['learning_rate']),
        critic_optim_factory=AdamFactory(
            weight_decay=AGENT_CFG['critic_weight_decay'],
            clip_grad_norm=AGENT_CFG['critic_grad_clip_norm'],
        ),
        actor_optim_factory=AdamFactory(weight_decay=AGENT_CFG['actor_weight_decay']),
        actor_encoder_factory=actor_encoder_factory,
        critic_encoder_factory=critic_encoder_factory,
        n_critics=AGENT_CFG['n_critics'],
        conservative_weight=(conservative_weight if conservative_weight is not None
                              else AGENT_CFG['cql_alpha']),
        alpha_threshold=AGENT_CFG['alpha_threshold'],
        alpha_learning_rate=AGENT_CFG['alpha_learning_rate'],
        initial_alpha=AGENT_CFG['initial_alpha'],
        temp_learning_rate=AGENT_CFG['temp_learning_rate'],
        initial_temperature=AGENT_CFG['initial_temperature'],
        n_action_samples=AGENT_CFG['n_action_samples'],
        observation_scaler=observation_scaler,
        action_scaler=action_scaler,
        reward_scaler=reward_scaler,
        # Quantile-regression critic (Dabney et al. 2017) instead of d3rlpy's default mean/MSE
        # critic: MSE's gradient scales with the size of the TD error, so rare outlier
        # transitions can produce arbitrarily large updates. Pinball loss has a bounded gradient
        # regardless of target magnitude.
        q_func_factory=QRQFunctionFactory(),
    )


def assert_scaled_inputs_sane(policy, obs, min_width: float = 1e-3, max_abs_z: float = 1e3):
    """Fail loudly if evaluation inputs scale to magnitudes no training input could have had.
    Min/max scaler: a degenerate fitted range (width < min_width) with a value outside it (this is
    what produced ~1e6 inputs when a level was absent from the training split, Report 03 Section
    3.14). Standard scaler: any |z| above max_abs_z. Genuinely heavy-tailed columns are not flagged."""
    sc = policy.observation_scaler
    if hasattr(sc, 'minimum'):
        lo, hi = np.asarray(sc.minimum).ravel(), np.asarray(sc.maximum).ravel()
        degenerate = (hi - lo) < min_width
        bad = degenerate & ((obs < lo).any(0) | (obs > hi).any(0))
    else:
        z = np.abs((obs - np.asarray(sc.mean).ravel()) / np.maximum(np.asarray(sc.std).ravel(), 1e-12))
        bad = (z > max_abs_z).any(0)
    if bad.any():
        raise ValueError(f"observation columns {np.where(bad)[0].tolist()} scale to out-of-training "
                         f"magnitudes; refusing to evaluate")
