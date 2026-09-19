"""Cal-QL on the FIXED simulated dataset (no online interaction).  Config = src.agents.cql_trainer.build_cql_config
(winsorised standardisation of obs, scale-only reward), with action scaler fixed to [0,1]^2 and gamma 0.99.
Every 300-tick chunk is an independent episode ending in terminal=1 (positions are closed at the end)."""
import argparse, glob, json, time
from pathlib import Path
import numpy as np
import d3rlpy, torch
from d3rlpy.dataset import MDPDataset
from d3rlpy.constants import ActionSpace
from d3rlpy.preprocessing import MinMaxActionScaler
from d3rlpy.logging import FileAdapterFactory
from src.agents.cql_trainer import build_cql_config, assert_scaled_inputs_sane


def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def load(dirs, max_n=None, seed=0):
    files = sorted(sum([glob.glob(f'{d}/*_*.npz') for d in dirs], []))
    O, A, R, T = [], [], [], []
    for f in files:
        z = np.load(f)
        O.append(z['obs']); A.append(np.column_stack([z['a1'], z['a2']])); R.append(z['rew']); T.append(z['term'])
    return np.concatenate(O), np.concatenate(A).astype(np.float32), np.concatenate(R), np.concatenate(T), files


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', nargs='+', default=['experiments/sim_offline/data/train'])
    p.add_argument('--out', required=True)
    p.add_argument('--n-steps', type=int, default=200000)
    p.add_argument('--steps-per-epoch', type=int, default=5000)
    p.add_argument('--gamma', type=float, default=0.99)
    p.add_argument('--critic-lr', type=float, default=None)
    p.add_argument('--conservative-weight', type=float, default=None)
    p.add_argument('--temperature', type=float, default=None)
    p.add_argument('--max-episodes', type=int, default=None, help='smoke: keep only the first N episodes of every file')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='cuda:0')
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    d3rlpy.seed(a.seed); torch.manual_seed(a.seed)
    obs, act, rew, term, files = load(a.data)
    if a.max_episodes:
        keep = np.zeros(len(rew), bool)
        for s in range(0, len(rew), 1):
            break
        ep_id = np.arange(len(rew)) // 300
        # first max_episodes per file: files are concatenated; rebuild per-file offsets
        off = 0; keep[:] = False
        for f in files:
            n = int(np.load(f)['rew'].shape[0]); keep[off: off + a.max_episodes * 300] = True; off += n
        obs, act, rew, term = obs[keep], act[keep], rew[keep], term[keep]
    log(f'{len(rew):,} transitions from {len(files)} files; reward mean/std {rew.mean():.3f}/{rew.std():.3f}; term frac {term.mean():.5f}')
    ds = MDPDataset(observations=obs, actions=act, rewards=rew, terminals=term, timeouts=np.zeros_like(term),
                    action_space=ActionSpace.CONTINUOUS, action_size=2)
    cfg = build_cql_config(dataset=ds, critic_learning_rate=a.critic_lr, conservative_weight=a.conservative_weight)
    cfg.gamma = a.gamma
    if a.temperature is not None: cfg.initial_temperature = a.temperature
    cfg.action_scaler = MinMaxActionScaler(minimum=np.zeros(2, np.float32), maximum=np.ones(2, np.float32))
    algo = cfg.create(device=a.device); algo.build_with_dataset(ds)
    rmult = cfg.reward_scaler.multiplier
    log(f'reward scaler multiplier {rmult:.4g} (scaled r std ~1); gamma {a.gamma}; init temp {cfg.initial_temperature}; '
        f'conservative_weight {cfg.conservative_weight}; batch {cfg.batch_size}')
    rng = np.random.default_rng(0); probe = obs[rng.choice(len(obs), 20000, replace=False)]
    assert_scaled_inputs_sane(algo, probe)
    meta = dict(args=vars(a), n=int(len(rew)), reward_multiplier=float(rmult), files=files)
    json.dump(meta, open(out / 'meta.json', 'w'), indent=1)

    def cb(algo, epoch, step):
        A = np.clip(algo.predict(probe), 0, 1)
        V = algo.predict_value(probe, A)
        Vd = algo.predict_value(probe, np.clip(A + rng.normal(0, .3, A.shape), 0, 1))
        log(f'step {step}: A1 mean/std {A[:,0].mean():.3f}/{A[:,0].std():.3f}  A2 {A[:,1].mean():.3f}/{A[:,1].std():.3f}  '
            f'Q(s,pi) mean {V.mean():.2f} std {V.std():.2f}  Q(pi)-Q(noisy) {np.mean(V-Vd):.3f}  '
            f'[Q bound ~ rmax_scaled/(1-g)]')
    t0 = time.time()
    algo.fit(ds, n_steps=a.n_steps, n_steps_per_epoch=a.steps_per_epoch, save_interval=max(1, a.n_steps // a.steps_per_epoch // 4),
             logger_adapter=FileAdapterFactory(root_dir=str(out / 'd3rlpy_logs')), experiment_name='calql', with_timestamp=False,
             show_progress=False, epoch_callback=cb)
    algo.save(str(out / 'policy_final.d3'))
    log(f'done in {time.time()-t0:.0f}s')


if __name__ == '__main__':
    main()
