"""Evaluation baselines for the replay backtest.  Each policy: f(obs, ctx) -> (B,2) in [0,1] (A1 bias, A2 spread)."""
import numpy as np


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


def const_bps(delta_bps, spread_bps):
    """Constant quote in bps (skew opposing inventory, full spread): independent of the action-scale choice."""
    def f(obs, ctx):
        a1 = np.full(len(obs), delta_bps / ctx['max_bias']); a2 = np.full(len(obs), spread_bps / ctx['max_spread'])
        return np.clip(np.column_stack([a1, a2]), 0, 1)
    return f
