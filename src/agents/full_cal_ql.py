"""
Extends d3rlpy's built-in Cal-QL (Nakamoto et al., 2023) to also calibrate the uniformly-random
action term inside CQL's conservative penalty, not just the policy-sampled terms.

The penalty combines three components into one log-sum-exp: two policy-sampled terms
(`policy_values_t`, `policy_values_tp1`) and one uniformly-random-action term (`random_values`,
the critic evaluated on actions sampled uniformly across the whole action range). Confirmed
directly by reading d3rlpy's source (cal_ql_impl.py): CalQLImpl only overrides
`_compute_policy_is_values`, flooring the policy-sampled Q-value estimate at the dataset's own
empirical return (`max(Q(s,a), V(s))`, Cal-QL's own formula) -- it never touches
`_compute_random_is_values`, which stays completely uncalibrated.

Confirmed this gap matters empirically (2026-09-09), not just in theory: switching this project's
training from CQL to plain Cal-QL stabilized the actor's own loss (which trains against the now-
calibrated policy terms) but left the critic's own loss diverging almost identically to the
pre-Cal-QL run (-988B by step 80k vs. -772B on the equivalent run before switching). Since the
policy terms were now bounded, the still-uncalibrated random-action term is the remaining, most
likely source of the unbounded downward drift -- the critic apparently extrapolates to
increasingly extreme, unbounded values for at least some of the far-out-of-distribution random
queries, exactly the failure mode Cal-QL's calibration principle exists to prevent, just not wired
up to this particular code path in d3rlpy's own implementation.

This applies the identical calibration (`max(Q, V(s))`, the same formula Cal-QL already uses for
the policy terms) to the random-action term too -- extending an existing, published principle to a
gap in one library's implementation of it, not inventing a new one.

**2026-09-09, second fix**: extending the calibration to the random term (above) did not resolve
the divergence either -- the extended run's critic_loss still reached -918B by step 100k, barely
different from plain Cal-QL. Directly instrumented the real trained model rather than guess again:
data-action Q-values are small and sane (~-1.65), raw random-action Q-values are small and sane
(-59.8 to 0), and the floor correctly clamps values up when it should. The actual problem is the
floor value itself: `returns_to_go`, the Monte-Carlo value estimate Cal-QL's formula uses as V(s),
is wildly unstable in this project's domain -- measured directly (many real transitions, this
model's own fitted reward scaler): mean -269, std 3,561, ranging from -35,886 to +4,456. Cal-QL's
calibration assumes this is a reasonably stable, bounded quantity, true in the short, fixed-length
episodes (hundreds of steps) it was validated on (D4RL/MuJoCo) -- this project's episodes are
hour-long blocks at 70ms resolution, tens of thousands of ticks each, so the discounted sum has
both a far longer horizon to accumulate over and much more opportunity for any single outlier
reward to dominate it. When an occasional return-to-go of, say, +4,456 becomes the floor for a
whole batch of samples, it isn't gently calibrating the conservative penalty any more -- it's
overriding it with something enormous.

Fixed by clipping `returns_to_go` to the maximum a discounted sum of unit-scale (post-reward-
scaling) rewards can theoretically reach: `1 / (1 - gamma)`, e.g. 1000 for this project's
`gamma=0.999` -- not an arbitrary number, the actual mathematical bound on the geometric series
`sum(gamma^t)` for a reward already scaled to roughly [-1, 1]. Any return-to-go beyond that bound
reflects the long-episode Monte-Carlo estimate's own instability, not a genuinely larger value
than the reward scale permits.
"""

import torch

from d3rlpy.algos.qlearning.cal_ql import CalQL, CalQLConfig
from d3rlpy.algos.qlearning.torch.cal_ql_impl import CalQLImpl
from d3rlpy.base import register_learnable


class FullyCalibratedQLImpl(CalQLImpl):
    def _compute_conservative_loss(self, obs_t, act_t, obs_tp1, returns_to_go):
        # Clip the calibration floor to the maximum a discounted sum of unit-scale rewards can
        # theoretically reach (1/(1-gamma)) -- see module docstring's second fix. Without this,
        # long-episode Monte-Carlo return-to-go estimates (measured directly: std 3,561, range
        # -35,886 to +4,456) occasionally override the conservative penalty with an enormous,
        # unstable value instead of gently calibrating it.
        return_bound = 1.0 / (1.0 - self._gamma)
        returns_to_go = returns_to_go.clamp(min=-return_bound, max=return_bound)

        policy_values_t, log_probs_t = self._compute_policy_is_values(
            policy_obs=obs_t, value_obs=obs_t, returns_to_go=returns_to_go)
        policy_values_tp1, log_probs_tp1 = self._compute_policy_is_values(
            policy_obs=obs_tp1, value_obs=obs_t, returns_to_go=returns_to_go)
        random_values, random_log_probs = self._compute_random_is_values(obs_t)
        # The one addition versus CalQLImpl: floor the random-action term at the same
        # dataset-derived value estimate already used for the policy terms above (identical
        # broadcasting -- returns_to_go is (batch, 1), random_values is (n_critics, batch,
        # n_action_samples), left-padded to (1, batch, 1) by torch.maximum the same way it
        # already broadcasts against the policy terms in CalQLImpl).
        random_values = torch.maximum(random_values, returns_to_go)

        target_values = torch.cat([
            policy_values_t - log_probs_t,
            policy_values_tp1 - log_probs_tp1,
            random_values - random_log_probs,
        ], dim=2)
        logsumexp = torch.logsumexp(target_values, dim=2, keepdim=True)

        data_values = self._q_func_forwarder.compute_expected_q(obs_t, act_t, "none")
        loss = (logsumexp - data_values).mean(dim=[1, 2])
        return self._conservative_weight * (loss - self._alpha_threshold)


class FullyCalibratedQLConfig(CalQLConfig):
    def create(self, device=False, enable_ddp=False):
        return FullyCalibratedQL(self, device, enable_ddp)

    @staticmethod
    def get_type():
        return "fully_calibrated_ql"


class FullyCalibratedQL(CalQL):
    def inner_create_impl(self, observation_shape, action_size):
        # Reuse CalQL's own construction (twin critics, target critics, policy, temperature/alpha
        # parameters, optimizers) entirely rather than duplicating it, then reassign the built
        # impl's class in place -- safe here since FullyCalibratedQLImpl adds no new __init__-time
        # state, only the one overridden method above.
        super().inner_create_impl(observation_shape, action_size)
        self._impl.__class__ = FullyCalibratedQLImpl


register_learnable(FullyCalibratedQLConfig)
