"""Cal-QL on the REAL logged dataset (Guo design).  Standard scalers (src.agents.cql_trainer.build_cql_config), FIXED action scaler [0,1]^2,
truncations as d3rlpy timeouts.  Action scales / fee scenario / embedding state are load-time options (data.py)."""
import argparse, json, time
from pathlib import Path
import numpy as np, d3rlpy, torch
from d3rlpy.dataset import MDPDataset
from d3rlpy.constants import ActionSpace
from d3rlpy.preprocessing import MinMaxActionScaler
from d3rlpy.logging import FileAdapterFactory
from src.agents.cql_trainer import build_cql_config, assert_scaled_inputs_sane
from src.research.logged_offline import data as Dd
from src.research.logged_offline.scales import load_scales


def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True); p.add_argument('--out', required=True)
    p.add_argument('--scales', required=True, help='e.g. curated_p95'); p.add_argument('--emb', action='store_true')
    p.add_argument('--fee-bps', type=float, default=0.0, help='training-reward fee (negative = rebate)')
    p.add_argument('--n-steps', type=int, default=200000); p.add_argument('--steps-per-epoch', type=int, default=5000)
    p.add_argument('--gamma', type=float, default=0.99); p.add_argument('--temperature', type=float, default=None)
    p.add_argument('--conservative-weight', type=float, default=None); p.add_argument('--critic-lr', type=float, default=None)
    p.add_argument('--balance', type=float, default=None, help='max share of a coin\'s decisions from one address (drops whole chunks)')
    p.add_argument('--seed', type=int, default=42); p.add_argument('--device', default='cuda:0')
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    d3rlpy.seed(a.seed); torch.manual_seed(a.seed)
    D = Dd.load(a.data, load_scales(a.scales), emb=a.emb, fee_bps=a.fee_bps, balance=a.balance)
    real = D['real'] > 0
    log(f'{int(real.sum()):,} decisions, {int(D["timeouts"].sum()):,} truncated chunks, obs dim {D["obs"].shape[1]}; reward mean/std {D["rew"][real].mean():.3f}/{D["rew"][real].std():.3f}; '
        f'clip {D["clip_info"]}; var shares {Dd.variance_shares(D["rew"], D["comp"], D["real"])}')
    ds = MDPDataset(observations=D['obs'], actions=D['act'], rewards=D['rew'], terminals=D['terminals'], timeouts=D['timeouts'],
                    action_space=ActionSpace.CONTINUOUS, action_size=2)
    log(f'd3rlpy: {len(ds.episodes):,} episodes, {ds.transition_count:,} transitions')
    cfg = build_cql_config(dataset=ds, critic_learning_rate=a.critic_lr, conservative_weight=a.conservative_weight)
    cfg.gamma = a.gamma
    if a.temperature is not None: cfg.initial_temperature = a.temperature
    cfg.action_scaler = MinMaxActionScaler(minimum=np.zeros(2, np.float32), maximum=np.ones(2, np.float32))
    algo = cfg.create(device=a.device); algo.build_with_dataset(ds)
    log(f'reward scaler multiplier {cfg.reward_scaler.multiplier:.4g}; gamma {a.gamma}; temp {cfg.initial_temperature}; cw {cfg.conservative_weight}')
    rng = np.random.default_rng(0); probe = D['obs'][rng.choice(np.flatnonzero(real), 20000, replace=False)]
    assert_scaled_inputs_sane(algo, probe)
    json.dump(dict(args=vars(a), n=int(real.sum()), reward_multiplier=float(cfg.reward_scaler.multiplier), clip_info=D['clip_info']), open(out / 'meta.json', 'w'), indent=1)

    def cb(algo, epoch, step):
        A = np.clip(algo.predict(probe), 0, 1); V = algo.predict_value(probe, A)
        Vd = algo.predict_value(probe, np.clip(A + rng.normal(0, .3, A.shape), 0, 1))
        log(f'step {step}: A1 mean/std {A[:,0].mean():.3f}/{A[:,0].std():.3f}  A2 {A[:,1].mean():.3f}/{A[:,1].std():.3f}  '
            f'Q(s,pi) mean {V.mean():.2f} std {V.std():.2f}  Q(pi)-Q(noisy) {np.mean(V-Vd):.3f}')
    t0 = time.time()
    algo.fit(ds, n_steps=a.n_steps, n_steps_per_epoch=a.steps_per_epoch, save_interval=a.n_steps // a.steps_per_epoch,
             logger_adapter=FileAdapterFactory(root_dir=str(out / 'd3rlpy_logs')), experiment_name='calql', with_timestamp=False,
             show_progress=False, epoch_callback=cb)
    algo.save(str(out / 'policy_final.d3')); log(f'done in {time.time()-t0:.0f}s')


if __name__ == '__main__':
    main()
