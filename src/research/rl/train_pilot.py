"""
Single-fold pilot for the [I] (secondary, handcrafted) or [H] (primary, encoder) RL agent: train
CalQL (CQL + Nakamoto et al. 2023's calibration fix, see cql_trainer.py's docstring) on one fold's
train split, backtest on that same fold's test day(s), print results. Defaults to a small
--n-steps rather than the config's full 100,000; check system load before committing to the full
budget on this shared machine.

Usage (run from repo root, LD_LIBRARY_PATH required -- see cql_trainer.py's docstring):
    LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH" python3 src/research/rl/train_pilot.py \\
        --agent secondary --fold 5 --n-steps 3000

    LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH" python3 src/research/rl/train_pilot.py \\
        --agent primary --fold 5 --n-steps 3000
"""

import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(REPO))

import d3rlpy
import pandas as pd
import torch
import yaml

from src.agents.rl_dataset import build_mdp_dataset
from src.agents.cql_trainer import build_cql_config
from src.research.rl.backtest_policy import run_policy_backtest

MANIFEST = REPO / 'data' / 'processed' / 'rolling_fold_manifest.parquet'
CHECKPOINT_DIR = REPO / 'experiments'

# Same source of truth and CUDA-availability fallback as encoder/pretrain.py's DEVICE. A CLI
# default is still exposed (not just relying on the config) so a specific run can force CPU
# without editing the config.
_CFG = yaml.safe_load(open(REPO / 'configs' / 'base.yaml'))
DEFAULT_DEVICE = _CFG['experiment']['device'] if torch.cuda.is_available() else 'cpu'


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--agent', choices=['primary', 'secondary'], required=True)
    p.add_argument('--fold', type=int, required=True, help='fold_id, e.g. 5 (first HP-validation fold)')
    p.add_argument('--n-steps', type=int, default=3000, help='CQL gradient steps (default: small, pilot-only)')
    p.add_argument('--max-files', type=int, default=40, help='cap on (coin,date,hour) files loaded per split')
    p.add_argument('--max-trades', type=int, default=None,
                    help='cap on trades processed per backtest day (pilot/sanity-check use -- '
                         'each trade is a full policy forward pass, ~500K trades/day otherwise)')
    p.add_argument('--device', default=DEFAULT_DEVICE)
    p.add_argument('--seed', type=int, default=42,
                    help='fixes network init, minibatch order, and CUDA ops -- without this, '
                         'identical configs can produce very different backtest outcomes from '
                         'run-to-run training variance alone.')
    p.add_argument('--candidate-filter', choices=['none', 'top_profit_long_lifetime'], default='none',
                    help="'top_profit_long_lifetime' restricts training to the curated subgroup "
                         "found in spoofer_profitability_check.py to show a real inventory-skew "
                         "signal (top profitability tercile AND long median-order-lifetime tercile "
                         "-- reads data/processed/market_maker_candidate_labels.csv).")
    p.add_argument('--critic-lr', type=float, default=None,
                    help="override AGENT_CFG['learning_rate'] -- for the calibration-sweep "
                         "methodology (Report 02 Sec. 6.1) on datasets much smaller than the "
                         "full candidate pool the default was calibrated on.")
    p.add_argument('--conservative-weight', type=float, default=None,
                    help="override AGENT_CFG['cql_alpha'] -- same calibration-sweep use case.")
    p.add_argument('--skip-backtest', action='store_true',
                    help='skip the post-training backtest -- for a calibration sweep judged on '
                         'training-loss stability alone, where the backtest cost is pure overhead.')
    p.add_argument('--spread-penalty', type=float, default=None,
                    help="override configs/base.yaml's env.spread_penalty (default 1.0e-3), "
                         "rescaled post-hoc from the stored spread_cost component (linear in "
                         "this weight) rather than requiring a full episode-corpus rebuild. "
                         "Motivated by a measured reward-variance decomposition on the curated "
                         "top-profit/long-lifetime subset: spread_cost is 96.4%% of reward "
                         "variance there (vs. 0.1%% on the full pool), leaving almost no reward "
                         "signal for reservation_offset's inventory-conditioning to be learned "
                         "from -- this is a disclosed calibration test of that specific "
                         "hypothesis, not a search for a value that produces a desired result.")
    args = p.parse_args()

    d3rlpy.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    encoder, get_size_scaler = None, None
    if args.agent == 'primary':
        from src.agents.encoder_bridge import load_encoder, get_size_scaler as gss
        # Report 03 Sec. 2.1: the exact Attn-LOB replica trained with the paper's own
        # z-score/max-norm input scheme (67.20% val balanced accuracy) is the encoder decided on
        # for the primary agent, superseding the original design's earlier checkpoint.
        ckpt = (REPO / 'experiments' / '20260919_103324_lob_encoder_pretrain_paper_zscore_p999norm'
                / 'encoder_best.pt')
        encoder = load_encoder(ckpt, device=args.device)
        get_size_scaler = gss
        log(f"encoder loaded from {ckpt}")

    candidate_keys = None
    if args.candidate_filter == 'top_profit_long_lifetime':
        labels_path = REPO / 'data' / 'processed' / 'market_maker_candidate_labels.csv'
        labels = pd.read_csv(labels_path)
        curated = labels[(labels['profit_tercile'] == 'top') & (labels['lifetime_tercile'] == 'long')]
        candidate_keys = set(zip(curated['address'], curated['coin']))
        log(f"candidate filter 'top_profit_long_lifetime': {len(candidate_keys)} candidates "
            f"(from {labels_path})")

    log(f"building train dataset (fold {args.fold}, {args.agent}, max_files={args.max_files}, "
        f"candidate_filter={args.candidate_filter}, "
        f"spread_penalty={args.spread_penalty if args.spread_penalty is not None else 'default'})")
    train_ds = build_mdp_dataset(args.fold, 'train', args.agent, max_files=args.max_files,
                                  encoder=encoder, get_size_scaler=get_size_scaler, device=args.device,
                                  candidate_keys=candidate_keys,
                                  spread_penalty_override=args.spread_penalty)
    log(f"train dataset: {train_ds.transition_count:,} transitions across "
        f"{len(train_ds.episodes)} episodes, obs dim {train_ds.episodes[0].observations.shape[1]}")

    cql = build_cql_config(dataset=train_ds, critic_learning_rate=args.critic_lr,
                            conservative_weight=args.conservative_weight
                            ).create(device=(args.device if args.device != 'cpu' else False))
    cql.build_with_dataset(train_ds)
    log(f"training CalQL for {args.n_steps} steps "
        f"(critic_lr={args.critic_lr if args.critic_lr is not None else 'default'}, "
        f"conservative_weight={args.conservative_weight if args.conservative_weight is not None else 'default'})")
    t0 = time.time()
    cql.fit(train_ds, n_steps=args.n_steps, n_steps_per_epoch=max(args.n_steps // 10, 1),
            show_progress=False)
    log(f"training done in {time.time() - t0:.1f}s")

    out_dir = CHECKPOINT_DIR / f"{time.strftime('%Y%m%d_%H%M%S')}_rl_pilot_{args.agent}_fold{args.fold}"
    out_dir.mkdir(parents=True, exist_ok=True)
    cql.save(str(out_dir / 'policy.d3'))
    log(f"checkpoint saved to {out_dir / 'policy.d3'}")

    if args.skip_backtest:
        log("--skip-backtest set, done.")
        return

    manifest = pd.read_parquet(MANIFEST)
    test_rows = manifest[(manifest['fold_id'] == args.fold) & (manifest['split'] == 'test')]
    test_days = sorted(test_rows[['coin', 'date']].drop_duplicates().itertuples(index=False))

    for coin, date in test_days:
        kwargs = dict(encoder=encoder, size_mean=None, size_std=None, size_max=None, device=args.device,
                       max_trades=args.max_trades)
        if args.agent == 'primary':
            size_mean, size_std, size_max = get_size_scaler(coin)
            kwargs.update(size_mean=size_mean, size_std=size_std, size_max=size_max)
        result = run_policy_backtest(cql, date, coin, args.agent, **kwargs)
        log(f"  backtest {coin} {date}: equity=${result['final_equity']:.2f}, "
            f"fills={result['n_fills']}, final_inv={result['final_inventory']:.4f}")


if __name__ == '__main__':
    main()
