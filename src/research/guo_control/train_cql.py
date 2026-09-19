"""
Train d3rlpy Cal-QL (config exactly as src/agents/cql_trainer.build_cql_config) on the Guo-design
offline dataset (guo_dataset.py).  Differences from the standard config, all deliberate:
  * action scaler FIXED to [0,1]^2 (Guo's A1,A2), not data-fitted;
  * gamma default 0.99 (300-step episodes) instead of the config's 0.999 (--gamma);
  * observation / reward scalers are the config's robust-bounds MinMax scalers, fit on this dataset.
Usage (from repo root):
  LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH" CUDA_VISIBLE_DEVICES=1 python3 \
      src/research/guo_control/train_cql.py --out experiments/guo_control/offline_run1
"""
import argparse, json, sys, time
from pathlib import Path
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
import numpy as np
import d3rlpy, torch
from d3rlpy.preprocessing import MinMaxActionScaler
from d3rlpy.logging import FileAdapterFactory
from src.agents.cql_trainer import build_cql_config
from src.research.guo_control import guo_dataset as g


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def build(fold, mode, split, args, maxima=None):
    raws = g.load_raw(fold, split, mode=mode, max_files=args.max_files, max_cand_per_file=args.max_cand_per_file,
                      seed=args.seed)
    clip = None
    if maxima is None:
        maxima, clip = g.fit_maxima(raws, args.bias_q, args.spread_q)
    rows = g.build_rows(raws, maxima, chunk_end=args.chunk_end)
    return raws, maxima, clip, rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--fold', type=int, default=5)
    p.add_argument('--mode', choices=['curated', 'full'], default='curated')
    p.add_argument('--max-files', type=int, default=None)
    p.add_argument('--max-cand-per-file', type=int, default=8, help="only used with --mode full")
    p.add_argument('--bias-q', type=float, default=95.0)
    p.add_argument('--spread-q', type=float, default=95.0)
    p.add_argument('--chunk-end', choices=['terminal', 'timeout'], default='terminal')
    p.add_argument('--reward-clip-q', type=float, default=0.1, help="per-coin winsorisation percentile + std scaling of R; 0 disables")
    p.add_argument('--gamma', type=float, default=0.99)
    p.add_argument('--n-steps', type=int, default=200000)
    p.add_argument('--steps-per-epoch', type=int, default=5000)
    p.add_argument('--save-interval', type=int, default=2, help="epochs between checkpoints")
    p.add_argument('--critic-lr', type=float, default=None)
    p.add_argument('--conservative-weight', type=float, default=None)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='cuda:0', help="index is relative to CUDA_VISIBLE_DEVICES")
    p.add_argument('--out', required=True)
    args = p.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    d3rlpy.seed(args.seed); torch.manual_seed(args.seed)

    t0 = time.time()
    raws, maxima, clip, rows = build(args.fold, args.mode, 'train', args)
    vd = g.variance_decomposition(rows)              # on the raw Guo reward
    rnorm = None
    if args.reward_clip_q > 0:
        rnorm = g.fit_reward_norm(rows, args.reward_clip_q)
        g.apply_reward_norm(rows, rnorm)
        log(f"reward winsorise+scale per coin (lo,hi,scale): {rnorm}")
    ds = g.to_mdp(rows)
    meta = dict(args=vars(args), maxima_bps=maxima, reward_norm=rnorm, clip_fractions=clip, build_stats={k: int(v) for k, v in rows['stats'].items()},
                n_rows=int(len(rows['obs'])), n_transitions=int(ds.transition_count), n_episodes=len(ds.episodes),
                variance_decomposition=vd, reward_mean_std_after_norm=[float(rows['rew'].mean()), float(rows['rew'].std())])
    json.dump(meta, open(out / 'meta.json', 'w'), indent=1)
    log(f"dataset built in {time.time()-t0:.0f}s: {meta['n_transitions']:,} transitions, {meta['n_episodes']} episodes")
    log(f"maxima (bias_bps, spread_bps): {maxima}")
    log(f"clip fractions: {json.dumps(clip)}")
    log(f"build stats: {meta['build_stats']}")
    log(f"reward variance decomposition: {vd}")

    cfg = build_cql_config(dataset=ds, critic_learning_rate=args.critic_lr, conservative_weight=args.conservative_weight)
    cfg.gamma = args.gamma
    cfg.action_scaler = MinMaxActionScaler(minimum=np.zeros(2, np.float32), maximum=np.ones(2, np.float32))
    algo = cfg.create(device=args.device)
    algo.build_with_dataset(ds)
    sc = algo.observation_scaler
    log(f"obs scaler width min={float((np.asarray(sc.maximum)-np.asarray(sc.minimum)).min()):.3g}; gamma={cfg.gamma}; "
        f"action scaler [0,1]; training {args.n_steps} steps")
    t1 = time.time()
    algo.fit(ds, n_steps=args.n_steps, n_steps_per_epoch=args.steps_per_epoch, save_interval=args.save_interval,
             logger_adapter=FileAdapterFactory(root_dir=str(out / 'd3rlpy_logs')), experiment_name='calql', with_timestamp=False,
             show_progress=False)
    algo.save(str(out / 'policy_final.d3'))
    log(f"training done in {time.time()-t1:.0f}s; saved {out/'policy_final.d3'}")


if __name__ == '__main__':
    main()
