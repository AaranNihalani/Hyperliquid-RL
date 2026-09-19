"""Generate the offline dataset by simulating the behaviour mixture.  One npz per (coin, day) in --out."""
import argparse, json, time, sys
from pathlib import Path
import numpy as np
from src.research.sim_offline.market import MarketDay, COINS
from src.research.sim_offline.sim import SimCfg, rollout, MAX_BPS
from src.research.sim_offline.policies import BehaviourMix


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--days', nargs='+', required=True)
    p.add_argument('--episodes', type=int, default=5555, help='per (coin, day)')
    p.add_argument('--out', required=True)
    p.add_argument('--chunk', type=int, default=1500)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--p-inv0', type=float, default=0.8, help='share of episodes starting with uniform random inventory in [-omega, omega] lots')
    p.add_argument('--emb', action='store_true', help='append the 64-d frozen encoder embedding to the observation')
    p.add_argument('--wait', action='store_true')
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cfg = SimCfg(); meta = dict(args=vars(a), max_bps=MAX_BPS, cfg=cfg.__dict__ | {'max_bps': None}, files={})
    for di, day in enumerate(a.days):
        for ci, coin in enumerate(COINS):
            t0 = time.time()
            md = MarketDay(coin, day, wait=a.wait)
            if a.emb: md.load_emb()
            rng = np.random.default_rng([a.seed, di, ci])
            parts = []; shares = {}
            for c0 in range(0, a.episodes, a.chunk):
                n = min(a.chunk, a.episodes - c0)
                starts = md.episode_starts(n, rng)
                pol = BehaviourMix(n, rng)
                inv0 = np.where(rng.random(n) < a.p_inv0, rng.integers(-cfg.omega, cfg.omega + 1, n), 0).astype(float)
                o = rollout(md, starts, pol, cfg, inv0=inv0, emb=a.emb)
                fam = np.repeat(pol.fam.astype(np.int8)[:, None], cfg.T, 1)
                o['inv0'] = np.repeat(o['inv0'][:, None], cfg.T, 1).astype(np.float32); o['fam'] = fam; o['start'] = np.repeat(starts[:, None], cfg.T, 1).astype(np.int32)
                parts.append(o)
                for k, v in pol.share().items(): shares[k] = shares.get(k, 0) + v * n / a.episodes
            d = {'obs': np.concatenate([q['obs'].reshape(-1, q['obs'].shape[-1]) for q in parts])}
            for k in parts[0]:
                if k != 'obs': d[k] = np.concatenate([q[k].reshape(-1) for q in parts])
            d['fam_names'] = np.array(pol.names)
            np.savez(out / f'{day}_{coin}.npz', **d)
            meta['files'][f'{day}_{coin}'] = dict(n=int(len(d['rew'])), shares=shares, fill_rate=float((d['nfill'] > 0).mean()),
                                                  rew_mean=float(d['rew'].mean()), rew_std=float(d['rew'].std()))
            print(f'[{time.time()-t0:.0f}s] {day} {coin}: {len(d["rew"]):,} transitions fill_rate={(d["nfill"]>0).mean():.4f} '
                  f'nfill_per_tick={d["nfill"].mean():.4f} rew mean/std {d["rew"].mean():.3f}/{d["rew"].std():.3f}', flush=True)
            json.dump(meta, open(out / 'meta.json', 'w'), indent=1, default=str)


if __name__ == '__main__':
    main()
