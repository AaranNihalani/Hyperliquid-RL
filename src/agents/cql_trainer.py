"""
Thin wrapper turning configs/base.yaml's `agent:` section into a d3rlpy CQLConfig, so both the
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
from d3rlpy.algos import CQLConfig
from d3rlpy.dataset import MDPDataset
from d3rlpy.models.encoders import VectorEncoderFactory
from d3rlpy.models.q_functions import QRQFunctionFactory
from d3rlpy.optimizers import AdamFactory
from d3rlpy.preprocessing import MinMaxActionScaler, MinMaxObservationScaler, MinMaxRewardScaler

REPO = Path(__file__).resolve().parent.parent.parent
CONFIG = yaml.safe_load(open(REPO / 'configs' / 'base.yaml'))
AGENT_CFG = CONFIG['agent']


CLIP_PERCENTILES = (0.5, 99.5)  # see _safe_min_max's docstring for why raw min/max is unsafe here


def _safe_min_max(values: np.ndarray) -> tuple:
    """Per-column scaler bounds from the CLIP_PERCENTILES range rather than raw min/max, plus a
    zero-range guard, so d3rlpy's MinMaxScaler doesn't divide by zero and a handful of extreme
    outlier transitions can't single-handedly set the scale for the entire dataset.

    Both problems are real and were found by letting an actual training run diverge and tracing
    why, not guessed in advance:
    - Zero-range: one-hot calendar columns for a `dow`/`hour` value that never occurs within a
      single fold's 3-day training window are always 0 -- min=max=0 there, and d3rlpy's own
      auto-fit divides (x-min)/(max-min) with no guard, producing NaN that silently poisoned the
      whole policy network (confirmed: crashed the very first real training step with a NaN
      Normal-distribution parameter).
    - Outlier domination: a small number of genuinely huge-volume real market-maker candidates
      (one confirmed case: 319,290 units traded in a single day, individual trades up to 727
      units) produce reward/inventory values many orders of magnitude beyond a typical
      candidate's (a single-tick reward of -122,357 against a typical tick's ~-0.02 to -0.17).
      Raw min-max scaling built its entire [0,1] range around these rare extremes, crushing every
      normal transition into a near-identical scaled value near 0.56 -- confirmed as the direct
      cause of a 100,000-step training run where critic_loss grew from 195 to 1.3e17 and the
      auto-tuned conservatism weight from 0.73 to 51,634, monotonically, from the very first
      logged step. Percentile-clipped bounds let the bulk of the (normal) data retain a
      meaningful scaled range; the rare extreme values still exist in the data and land outside
      [0,1] post-scaling rather than being discarded, but no longer set the scale for everyone
      else."""
    lo = np.percentile(values, CLIP_PERCENTILES[0], axis=0)
    hi = np.percentile(values, CLIP_PERCENTILES[1], axis=0)
    flat = hi == lo
    hi = hi.copy()
    hi[flat] = lo[flat] + 1e-6
    return lo.astype(np.float32), hi.astype(np.float32)


def build_cql_config(dataset: MDPDataset = None) -> CQLConfig:
    """If `dataset` is given, observation/action/reward MinMax scalers are fit here with the
    zero-range guard above, rather than left to d3rlpy's own auto-fit inside
    build_with_dataset()/fit(). Pass the same dataset the model will actually train on."""
    if dataset is not None:
        all_obs = np.concatenate([ep.observations for ep in dataset.episodes], axis=0)
        all_act = np.concatenate([ep.actions for ep in dataset.episodes], axis=0)
        all_rew = np.concatenate([ep.rewards for ep in dataset.episodes], axis=0)
        obs_min, obs_max = _safe_min_max(all_obs)
        act_min, act_max = _safe_min_max(all_act)
        rew_min, rew_max = (float(np.percentile(all_rew, CLIP_PERCENTILES[0])),
                             float(np.percentile(all_rew, CLIP_PERCENTILES[1])))
        if rew_max == rew_min:
            rew_max += 1e-6
        observation_scaler = MinMaxObservationScaler(minimum=obs_min, maximum=obs_max)
        action_scaler = MinMaxActionScaler(minimum=act_min, maximum=act_max)
        reward_scaler = MinMaxRewardScaler(minimum=rew_min, maximum=rew_max)
    else:
        observation_scaler, action_scaler, reward_scaler = (
            MinMaxObservationScaler(), MinMaxActionScaler(), MinMaxRewardScaler())
    encoder_factory = VectorEncoderFactory(
        hidden_units=AGENT_CFG['hidden_dims'],
        dropout_rate=AGENT_CFG['dropout_rate'],
    )
    # CreditRL uses a single learning rate for the critic only (Report 02's own explicit
    # simplification from CreditRL's 4 separate rates: actor/temp/alpha stay at d3rlpy's
    # defaults, 1e-4, since this project's config only ever specified one `learning_rate` value).
    # agent.n_steps (1, CreditRL's "1 TD step") is d3rlpy's default 1-step transition picker --
    # not a CQLConfig kwarg at all, and needs no explicit wiring since 1 IS the default (a
    # multi-step return would need a custom transition_picker passed to MDPDataset instead).
    return CQLConfig(
        batch_size=AGENT_CFG['batch_size'],
        gamma=AGENT_CFG['gamma'],
        critic_learning_rate=AGENT_CFG['learning_rate'],
        critic_optim_factory=AdamFactory(weight_decay=AGENT_CFG['weight_decay']),
        actor_optim_factory=AdamFactory(weight_decay=AGENT_CFG['weight_decay']),
        actor_encoder_factory=encoder_factory,
        critic_encoder_factory=encoder_factory,
        n_critics=AGENT_CFG['n_critics'],
        conservative_weight=AGENT_CFG['cql_alpha'],
        alpha_threshold=AGENT_CFG['alpha_threshold'],
        initial_alpha=AGENT_CFG['initial_alpha'],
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
