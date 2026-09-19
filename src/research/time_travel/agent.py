"""Tabular epsilon-greedy Q-learning market maker (paper Sec. 4.2, Eq. 6)."""
import numpy as np
from .env import MMEnv, N_ACT

BETA, GAMMA, EPS0, EPS_DECAY = 0.001, 0.97, 0.2, 0.9999


def init_Q(seed, n_states=MMEnv.n_states, scale=1.0):
    return np.random.default_rng(seed).normal(0.0, scale, (n_states, N_ACT))


def run_episode(day, Q, mode, n_updates, seed, eps=EPS0, latency_s=1.0, learn=True,
                ckpt_every=500, start=0, max_inv=10.0, dsig_ticks=0.3):
    """Runs the agent for up to n_updates agent updates.  Q is modified in place (the paper keeps
    learning and exploring during testing).  Returns (stats, eps_end)."""
    rng = np.random.default_rng(seed)
    env = MMEnv(day, latency_s, mode, max_inv=max_inv, dsig_ticks=dsig_ticks, rng=rng)
    env.reset(start)
    s = env.state()
    act_counts = np.zeros((3, N_ACT), np.int64)          # by inventory sign (-,0,+)
    tot = 0.0; tot2 = 0.0; n = 0
    ck = []
    a = int(rng.integers(N_ACT)) if rng.random() < eps else int(np.argmax(Q[s]))
    while n < n_updates:
        act_counts[env.jsign() + 1, a] += 1
        r, done = env.step(a)
        s2 = env.state()
        if learn:
            Q[s, a] += BETA * (r + GAMMA * Q[s2].max() - Q[s, a])
        tot += r; tot2 += r * r; n += 1
        if n % ckpt_every == 0:
            ck.append(tot / n)
        eps *= EPS_DECAY
        s = s2
        if done:
            break
        a = int(rng.integers(N_ACT)) if rng.random() < eps else int(np.argmax(Q[s]))
    stats = dict(n=n, mean=tot / max(n, 1), var=tot2 / max(n, 1) - (tot / max(n, 1)) ** 2,
                 ckpt=ck, act_counts=act_counts.tolist(), n_jumps=env.n_jumps, n_nojump=env.n_nojump,
                 J_end=env.J)
    return stats, eps
