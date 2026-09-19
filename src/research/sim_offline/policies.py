"""Behaviour policies (vectorised over episodes) and evaluation baselines.  Each policy: f(obs, ctx) -> (B,2) in [0,1]."""
import numpy as np
from scipy.stats import norm

FAMILIES = ['uniform_k1', 'uniform_k5', 'uniform_k20', 'ou', 'const_grid', 'as_heuristic', 'real_mm']
DEFAULT_MIX = {'uniform_k1': .10, 'uniform_k5': .10, 'uniform_k20': .10, 'ou': .25, 'const_grid': .15, 'as_heuristic': .30}
# 'real_mm' (mapped real-market-maker actions) skipped: data/processed/episodes_v2 does not exist yet.


class BehaviourMix:
    """Each episode draws one family (by `mix` shares) and its own parameters."""

    def __init__(self, B, rng, mix=None):
        mix = mix or DEFAULT_MIX
        names = list(mix); p = np.array([mix[n] for n in names], float); p /= p.sum()
        self.rng = rng
        self.fam = rng.choice(len(names), B, p=p)
        self.names = names
        self.B = B
        self.k = np.array([{'uniform_k1': 1, 'uniform_k5': 5, 'uniform_k20': 20}.get(names[f], 1) for f in self.fam])
        self.cur = rng.random((B, 2))
        self.x = rng.standard_normal((B, 2))
        self.theta = np.exp(rng.uniform(np.log(0.01), np.log(0.3), B))       # OU mean reversion per tick
        grid = np.linspace(0, 1, 11)
        self.const = np.column_stack([rng.choice(grid, B), rng.choice(grid, B)])
        self.g = np.exp(rng.uniform(np.log(0.05), np.log(5.0), B))           # AS risk aversion
        self.kappa = np.exp(rng.uniform(np.log(0.05), np.log(2.0), B))
        self.noise = np.where(rng.random(B) < 0.5, rng.uniform(0, 0.1, B), 0.0)
        self.fam_names = np.array(names)[self.fam]

    def share(self):
        return {n: float(np.mean(self.fam_names == n)) for n in self.names}

    def __call__(self, obs, ctx):
        j = ctx['j']; B = self.B; rng = self.rng
        a = np.zeros((B, 2))
        # uniform resampled every k ticks
        if j == 0:
            pass
        resample = (j % self.k) == 0
        self.cur = np.where(resample[:, None], rng.random((B, 2)), self.cur)
        # OU in latent normal space, action = Phi(x) (uniform marginal)
        self.x = self.x + self.theta[:, None] * (0 - self.x) + np.sqrt(2 * self.theta)[:, None] * rng.standard_normal((B, 2))
        ou = norm.cdf(self.x)
        # Avellaneda-Stoikov-like in bps: delta = g*|q|*sig^2*tau, spread = g*sig^2*tau + (2/g) ln(1+g/kappa)
        sig = np.maximum(ctx['rv5'], 0.05) / np.sqrt(300.0)          # bps per sqrt(sec), from causal 5m RV
        tau = (ctx['T'] - j)
        delta = self.g * np.abs(ctx['inv']) * sig ** 2 * tau
        spread = self.g * sig ** 2 * tau + (2 / self.g) * np.log1p(self.g / self.kappa)
        asa = np.column_stack([delta / ctx['max_bias'], spread / ctx['max_spread']])
        fn = self.fam_names
        for n in self.names:
            m = fn == n
            if not m.any():
                continue
            if n.startswith('uniform'): a[m] = self.cur[m]
            elif n == 'ou': a[m] = ou[m]
            elif n == 'const_grid': a[m] = self.const[m]
            elif n == 'as_heuristic': a[m] = asa[m]
        a = a + self.noise[:, None] * rng.standard_normal((B, 2))
        return np.clip(a, 0, 1)


def const_policy(a1, a2):
    def f(obs, ctx):
        return np.tile(np.array([a1, a2], float), (len(obs), 1))
    return f


def skew_policy(a2, c):
    """Hand-designed: constant spread a2; skew A1 = min(1, c*|inv|/omega)."""
    def f(obs, ctx):
        a1 = np.minimum(1.0, c * np.abs(ctx['inv']) / 10.0)
        return np.column_stack([a1, np.full(len(obs), a2)])
    return f


def as_policy(g, kappa):
    def f(obs, ctx):
        sig = np.maximum(ctx['rv5'], 0.05) / np.sqrt(300.0); tau = ctx['T'] - ctx['j']
        d = g * np.abs(ctx['inv']) * sig ** 2 * tau
        s = g * sig ** 2 * tau + (2 / g) * np.log1p(g / kappa)
        return np.clip(np.column_stack([d / ctx['max_bias'], s / ctx['max_spread']]), 0, 1)
    return f


def random_policy(rng):
    def f(obs, ctx):
        return rng.random((len(obs), 2))
    return f
