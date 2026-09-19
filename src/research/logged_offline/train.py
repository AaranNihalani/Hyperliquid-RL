"""Cal-QL on the LOGGED (real-MM) dataset.  Identical to sim_offline.train (standard scalers, fixed [0,1]^2 action scaler,
gamma .99, 200k steps) except the data loader: truncations are d3rlpy timeouts (extra observation-only next-state rows),
no terminals."""
import argparse, json, time
from pathlib import Path
import numpy as np, d3rlpy, torch
from d3rlpy.dataset import MDPDataset
from d3rlpy.constants import ActionSpace
from d3rlpy.preprocessing import MinMaxActionScaler
from d3rlpy.logging import FileAdapterFactory
from src.agents.cql_trainer import build_cql_config, assert_scaled_inputs_sane
from src.research.sim_offline.train import log


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True); p.add_argument('--out', required=True)
    p.add_argument('--n-steps', type=int, default=200000); p.add_argument('--steps-per-epoch', type=int, default=5000)
    p.add_argument('--gamma', type=float, default=0.99); p.add_argument('--temperature', type=float, default=None)
    p.add_argument('--critic-lr', type=float, default=None); p.add_argument('--conservative-weight', type=float, default=None)
    p.add_argument('--seed', type=int, default=42); p.add_argument('--device', default='cuda:0')
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    d3rlpy.seed(a.seed); torch.manual_seed(a.seed)
    z = np.load(a.data)
    obs, act, rew, term, tmo, real = (z[k] for k in ('obs', 'act', 'rew', 'terminals', 'timeouts', 'real'))
    log(f'{int(real.sum()):,} decisions (+{int((1-real).sum()):,} next-state rows), {int(tmo.sum()):,} truncated chunks; reward mean/std {rew[real>0].mean():.3f}/{rew[real>0].std():.3f}')
    ds = MDPDataset(observations=obs, actions=act, rewards=rew, terminals=term, timeouts=tmo, action_space=ActionSpace.CONTINUOUS, action_size=2)
    log(f'd3rlpy: {len(ds.episodes):,} episodes, {ds.transition_count:,} transitions')
    cfg = build_cql_config(dataset=ds, critic_learning_rate=a.critic_lr, conservative_weight=a.conservative_weight)
    cfg.gamma = a.gamma
    if a.temperature is not None: cfg.initial_temperature = a.temperature
    cfg.action_scaler = MinMaxActionScaler(minimum=np.zeros(2, np.float32), maximum=np.ones(2, np.float32))
    algo = cfg.create(device=a.device); algo.build_with_dataset(ds)
    log(f'reward scaler multiplier {cfg.reward_scaler.multiplier:.4g}; gamma {a.gamma}; init temp {cfg.initial_temperature}; cw {cfg.conservative_weight}; batch {cfg.batch_size}')
    rng = np.random.default_rng(0); ridx = np.flatnonzero(real > 0); probe = obs[rng.choice(ridx, 20000, replace=False)]
    assert_scaled_inputs_sane(algo, probe)
    json.dump(dict(args=vars(a), n=int(real.sum()), reward_multiplier=float(cfg.reward_scaler.multiplier)), open(out / 'meta.json', 'w'), indent=1)

    def cb(algo, epoch, step):
        A = np.clip(algo.predict(probe), 0, 1); V = algo.predict_value(probe, A)
        Vd = algo.predict_value(probe, np.clip(A + rng.normal(0, .3, A.shape), 0, 1))
        log(f'step {step}: A1 mean/std {A[:,0].mean():.3f}/{A[:,0].std():.3f}  A2 {A[:,1].mean():.3f}/{A[:,1].std():.3f}  '
            f'Q(s,pi) mean {V.mean():.2f} std {V.std():.2f}  Q(pi)-Q(noisy) {np.mean(V-Vd):.3f}')
    t0 = time.time()
    algo.fit(ds, n_steps=a.n_steps, n_steps_per_epoch=a.steps_per_epoch, save_interval=max(1, a.n_steps // a.steps_per_epoch // 4),
             logger_adapter=FileAdapterFactory(root_dir=str(out / 'd3rlpy_logs')), experiment_name='calql', with_timestamp=False,
             show_progress=False, epoch_callback=cb)
    algo.save(str(out / 'policy_final.d3')); log(f'done in {time.time()-t0:.0f}s')


if __name__ == '__main__':
    main()
