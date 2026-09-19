"""
Order-book encoder pretraining (Report 02 Section 4, Report 03 Section 2).

Self-supervised task: predict short-horizon mid-price movement direction (down/flat/up) from
the current LOB window, no manual labels needed -- the same task Attn-LOB (Guo, Lin & Huang,
arXiv:2305.15821, AMM-ORL's own cited source for its encoder) pretrains on. Labels use an
absolute threshold on forward return (src/research/encoder/pretrain.py:threshold_labels),
following Attn-LOB's approach rather than a forced quantile split -- but with the threshold
itself derived from each coin's own training data (k standard deviations), not Attn-LOB's literal
alpha=1e-5, which is specific to their asset's price scale. The encoder itself
(src/agents/encoder.py) is what gets reused downstream once episode construction runs; the
classification head built here exists only to force the network to learn genuinely useful
book-microstructure features and is discarded afterward.

Data: 5 pretrain-week days x 3 coins, already reconstructed as 10-level LOB snapshots
(src/research/lob/lob_reconstruction_full.py, 43,200 raw ticks total). Split chronologically,
not randomly: the last day (2025-12-05) is held out as validation, the first four are trained
on -- the same principle used for every other split in this project.

Run from repo root, in tmux (a full pretraining run takes long enough to warrant it).
"""

import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(REPO))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.agents.encoder import LOBEncoder, LOBEncoderWithHead
from src.utils.experiment import setup_experiment, set_seed, MetricsLogger

CONFIG = yaml.safe_load(open(REPO / 'configs' / 'base.yaml'))
ENC_CFG = CONFIG['encoder']
COINS = CONFIG['data']['coins']
SNAP_DIR = REPO / ENC_CFG['lob_snapshots_dir']
FIG_DIR = REPO / 'figures' / 'training_results'
DEVICE = torch.device(CONFIG['experiment']['device'] if torch.cuda.is_available() else 'cpu')

N_LEVELS = 10
WINDOW = ENC_CFG['window_ticks']
HORIZON = ENC_CFG['horizon_ticks']
TICK_MS = ENC_CFG['lob_snapshot_tick_ms']


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_day_coin(date: str, coin: str) -> pd.DataFrame:
    df = pd.read_parquet(SNAP_DIR / f'{date}_{coin}_{TICK_MS}ms.parquet')
    # Drop every leading tick before the book has fully populated to N_LEVELS depth on both
    # sides, not just a fixed first row: at the original 30s resolution one tick was always
    # enough, but at 1s resolution BTC's book fills within one tick while ETH/SOL sometimes take
    # two (measured directly: ETH/SOL had a NaN size cell surviving in row 1 on several of the
    # encoder's reference days, which silently poisoned size_scaler_stats's mean/std to NaN for
    # the whole training run -- caught via train_loss coming back nan from epoch 1). Trimming by
    # the actual first fully-populated row, instead of assuming a fixed row count, is robust to
    # this per-coin, per-day variation in how fast the book fills up.
    sz_cols = [c for c in df.columns if '_sz_' in c]
    first_full = df[sz_cols].notna().all(axis=1).idxmax()
    df = df.iloc[first_full:].reset_index(drop=True)
    return df


SIZE_IDX = list(range(1, 4 * N_LEVELS, 2))  # odd positions in the interleaved [px, sz, ...] layout
PRICE_IDX = list(range(0, 4 * N_LEVELS, 2))  # even positions

# Which input normalization to use, selectable via pretrain.py's --norm-scheme flag:
#  'fractional_log1p' (default/original): price as fractional offset from the tick's own mid,
#    size as log1p, then size z-scored -- this project's original design.
#  'paper_zscore_maxnorm': matches Attn-LOB's own Section III-B2 exactly -- price z-scored,
#    size max-normalized -- to test whether the exact-replica encoder's underperformance
#    (Report 03 Sec. 2.1, 60.34% vs. 66.43% val balanced accuracy) traces to this mismatch
#    rather than the architecture itself. The fractional-offset-from-mid transform is kept even
#    in this scheme before z-scoring (not raw price levels) since BTC/ETH/SOL trade at wildly
#    different absolute price scales that a single fitted mean/std could not otherwise generalize
#    across; z-scoring is applied on top of that, taking the place of size's z-score in the
#    original scheme.
# Default is 'paper_zscore_maxnorm': Report 03 Sec. 2.1 found this closes the exact-replica's
# underperformance gap and exceeds the original design (67.20% vs. 66.43%/60.34% val balanced
# accuracy) -- it is the encoder decided on for the primary agent, not an experimental variant.
# Set ENCODER_NORM_SCHEME=fractional_log1p to reproduce the original (pre-fix) comparison point.
NORM_SCHEME = os.environ.get('ENCODER_NORM_SCHEME', 'paper_zscore_p999norm')
assert NORM_SCHEME in ('fractional_log1p', 'paper_zscore_maxnorm', 'paper_zscore_p999norm'), NORM_SCHEME
# 'paper_zscore_p999norm': Guo's z-score price / max-norm volume, but the volume 'max' is the 99.9th
# percentile of level sizes rather than the absolute maximum. On the corrected book (always a one-tick
# spread, so price features carry little information) the absolute max (BTC 464, dominated by one
# outlier level) squashed typical sizes to ~0.005, leaving the encoder almost no input variance.


def raw_arrays(df: pd.DataFrame):
    """Returns (mid: (T,), features: (T, 4*N_LEVELS)) -- price and size interleaved per level,
    ordered [bid_px_0, bid_sz_0, ..., bid_px_9, bid_sz_9, ask_px_0, ask_sz_0, ..., ask_px_9,
    ask_sz_9] (matching this project's own raw snapshot column order, and the adjacent
    (price, size) pairing structure the encoder's first conv layer expects -- see
    src/agents/encoder.py's module docstring). Price is a fractional offset from that tick's own
    mid; size is log1p'd under NORM_SCHEME='fractional_log1p', left raw (for max-norm scaling
    downstream) under 'paper_zscore_maxnorm'. (An order-flow-imbalance feature was tried in an
    earlier encoder version and measured no improvement -- see Report 03 Section 2 -- so kept at
    its simplest form.)"""
    bid_px = df[[f'bid_px_{i}' for i in range(N_LEVELS)]].to_numpy(dtype=np.float64)
    bid_sz = df[[f'bid_sz_{i}' for i in range(N_LEVELS)]].to_numpy(dtype=np.float64)
    ask_px = df[[f'ask_px_{i}' for i in range(N_LEVELS)]].to_numpy(dtype=np.float64)
    ask_sz = df[[f'ask_sz_{i}' for i in range(N_LEVELS)]].to_numpy(dtype=np.float64)
    mid = (bid_px[:, 0] + ask_px[:, 0]) / 2.0

    bid_px_norm = (bid_px - mid[:, None]) / mid[:, None]
    ask_px_norm = (ask_px - mid[:, None]) / mid[:, None]
    if NORM_SCHEME == 'fractional_log1p':
        bid_sz_out = np.log1p(bid_sz)
        ask_sz_out = np.log1p(ask_sz)
    else:
        bid_sz_out = bid_sz
        ask_sz_out = ask_sz

    T = len(df)
    bid_interleaved = np.empty((T, 2 * N_LEVELS), dtype=np.float64)
    bid_interleaved[:, 0::2] = bid_px_norm
    bid_interleaved[:, 1::2] = bid_sz_out
    ask_interleaved = np.empty((T, 2 * N_LEVELS), dtype=np.float64)
    ask_interleaved[:, 0::2] = ask_px_norm
    ask_interleaved[:, 1::2] = ask_sz_out

    features = np.concatenate([bid_interleaved, ask_interleaved], axis=1)  # (T, 4*N_LEVELS)
    return mid, features


def size_scaler_stats(all_train_features: list):
    """Fit stats for the size features (odd indices in the interleaved layout), fit on train
    days only. Uses nanmean/nanstd/nanmax defensively -- a single NaN cell anywhere would
    otherwise silently poison the whole statistic to NaN (a single row of an incompletely-
    populated order book did exactly this for ETH/SOL before load_day_coin's leading-row trim
    was fixed to handle it directly).

    Under NORM_SCHEME='fractional_log1p' returns (mean, std) of log1p(size), z-scored downstream.
    Under 'paper_zscore_maxnorm' returns (price_mean, price_std) for z-scoring price AND
    (size_max,) is folded into the same tuple as a third element for max-norming size, so the
    call site's signature doesn't need to branch on scheme."""
    cat = np.concatenate(all_train_features, axis=0)  # (sum_T, 4*N_LEVELS)
    if NORM_SCHEME == 'fractional_log1p':
        mean = np.nanmean(cat[:, SIZE_IDX])
        std = np.nanstd(cat[:, SIZE_IDX])
        return mean, std, None
    price_mean = np.nanmean(cat[:, PRICE_IDX])
    price_std = np.nanstd(cat[:, PRICE_IDX])
    size_max = (np.nanpercentile(cat[:, SIZE_IDX], 99.9) if NORM_SCHEME == 'paper_zscore_p999norm'
                else np.nanmax(cat[:, SIZE_IDX]))
    return price_mean, price_std, size_max


def apply_size_scaling(features: np.ndarray, mean: float, std: float, size_max: float = None) -> np.ndarray:
    features = features.copy()
    if NORM_SCHEME == 'fractional_log1p':
        features[:, SIZE_IDX] = (features[:, SIZE_IDX] - mean) / std
        return features
    # paper_zscore_maxnorm: mean/std here are PRICE stats (see size_scaler_stats), size_max scales volume.
    features[:, PRICE_IDX] = (features[:, PRICE_IDX] - mean) / std
    features[:, SIZE_IDX] = features[:, SIZE_IDX] / size_max
    return features


def make_windows(mid: np.ndarray, features: np.ndarray):
    """Sliding windows of length WINDOW, each labeled by the forward mid-price return over
    HORIZON ticks after the window's last tick. Returns (X: (N,WINDOW,4*N_LEVELS), fwd_ret: (N,))."""
    T = len(mid)
    n_windows = T - WINDOW - HORIZON + 1
    if n_windows <= 0:
        return np.empty((0, WINDOW, 4 * N_LEVELS)), np.empty((0,))
    X = np.stack([features[i:i + WINDOW] for i in range(n_windows)])
    last_tick = np.arange(WINDOW - 1, WINDOW - 1 + n_windows)
    fwd_ret = (mid[last_tick + HORIZON] - mid[last_tick]) / mid[last_tick]
    return X, fwd_ret


def threshold_labels(fwd_ret_train: np.ndarray, fwd_ret: np.ndarray, k: float = 0.5):
    """3-class labels (0=down,1=flat,2=up) via an absolute threshold, following Attn-LOB's
    approach (Guo, Lin & Huang, arXiv:2305.15821) rather than a forced quantile split: a move
    only counts as "up"/"down" if it exceeds a real magnitude, leaving a genuine "nothing much
    happened" class rather than one manufactured by construction. Attn-LOB's own threshold
    (alpha=1e-5) is specific to their asset's price scale and doesn't transfer -- the threshold
    here is instead derived from each coin's OWN training forward-return distribution (k standard
    deviations, fit on train only, applied to whichever array is passed), so BTC and SOL each get
    a threshold that means the same thing relative to their own normal volatility rather than one
    absolute number borrowed from a different market entirely."""
    alpha = k * fwd_ret_train.std()
    labels = np.where(fwd_ret < -alpha, 0, np.where(fwd_ret > alpha, 2, 1))
    return labels, alpha


class WindowDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.as_tensor(X, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def build_dataset(days: list, coin: str, size_mean=None, size_std=None, size_max=None, train_fwd_ret=None):
    """Loads all days for one coin, windows each day independently (never across a day
    boundary), pools across days for this coin. If size_mean/std are None, fits them here
    (train split); if train_fwd_ret is None, this call IS the train split for labeling too.
    size_max is only used under NORM_SCHEME='paper_zscore_maxnorm' (see size_scaler_stats)."""
    all_features, all_mid = [], []
    day_windows = []
    for date in days:
        df = load_day_coin(date, coin)
        mid, features = raw_arrays(df)
        all_features.append(features)
        all_mid.append(mid)

    if size_mean is None:
        size_mean, size_std, size_max = size_scaler_stats(all_features)

    X_list, ret_list = [], []
    for mid, features in zip(all_mid, all_features):
        features = apply_size_scaling(features, size_mean, size_std, size_max)
        X, fwd_ret = make_windows(mid, features)
        X_list.append(X)
        ret_list.append(fwd_ret)
    X = np.concatenate(X_list, axis=0)
    fwd_ret = np.concatenate(ret_list, axis=0)

    if train_fwd_ret is None:
        train_fwd_ret = fwd_ret
    y, alpha = threshold_labels(train_fwd_ret, fwd_ret)
    return X, y, size_mean, size_std, size_max, fwd_ret, alpha


def run():
    set_seed(CONFIG['experiment']['seed'])
    exp_name = 'lob_encoder_pretrain' if NORM_SCHEME == 'fractional_log1p' else f'lob_encoder_pretrain_{NORM_SCHEME}'
    run_dir = setup_experiment({
        'experiment': {'name': exp_name},
        'output': CONFIG['output'],
    })
    metrics = MetricsLogger(run_dir)
    log(f"run dir: {run_dir}, device: {DEVICE}")

    train_days, val_days = ENC_CFG['pretrain_days'], ENC_CFG['val_days']
    ref_days = ENC_CFG['threshold_reference_days']

    train_X, train_y, val_X, val_y = [], [], [], []
    for coin in COINS:
        # fixed reference (always the original 4 days) sets the size scaler and label threshold;
        # both the actual (possibly larger) train set and val reuse these same fixed values, so
        # growing train_days changes only how much data the model sees, not what the task is
        _, _, size_mean, size_std, size_max, fwd_ret_ref, alpha = build_dataset(ref_days, coin)
        Xtr, ytr, _, _, _, _, _ = build_dataset(train_days, coin, size_mean, size_std, size_max, fwd_ret_ref)
        Xva, yva, _, _, _, _, _ = build_dataset(val_days, coin, size_mean, size_std, size_max, fwd_ret_ref)
        log(f"{coin}: {len(ytr)} train windows, {len(yva)} val windows "
            f"(norm_scheme={NORM_SCHEME}, scaler stats mean={size_mean:.3f} std={size_std:.3f} "
            f"max={size_max}, label threshold alpha={alpha:.2e}, "
            f"both fixed from the {len(ref_days)}-day reference)")
        train_X.append(Xtr); train_y.append(ytr)
        val_X.append(Xva); val_y.append(yva)

    train_X, train_y = np.concatenate(train_X), np.concatenate(train_y)
    val_X, val_y = np.concatenate(val_X), np.concatenate(val_y)
    log(f"pooled: {len(train_y)} train windows, {len(val_y)} val windows across all 3 coins")
    log(f"train class balance: {np.bincount(train_y) / len(train_y)}")
    log(f"val class balance:   {np.bincount(val_y) / len(val_y)}")

    train_loader = DataLoader(WindowDataset(train_X, train_y), batch_size=ENC_CFG['batch_size'],
                               shuffle=True, drop_last=True)
    val_loader = DataLoader(WindowDataset(val_X, val_y), batch_size=ENC_CFG['batch_size'],
                             shuffle=False)

    encoder = LOBEncoder(n_levels=N_LEVELS, d_model=ENC_CFG['d_model'],
                          n_heads=ENC_CFG['n_heads'], key_dim=ENC_CFG['key_dim'],
                          dropout=ENC_CFG['dropout'])
    model = LOBEncoderWithHead(encoder, n_classes=3).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=ENC_CFG['learning_rate'])

    # threshold_labels' "flat" class dominates by construction whenever a window covers a
    # genuinely quiet stretch (58% of validation here) -- unweighted cross-entropy just learns
    # to always predict it, which the class-imbalance-blind accuracy metric alone would hide (see
    # the majority-class-baseline check below). Inverse-frequency class weights, fit on TRAIN
    # only, counteract this directly rather than forcing balance back into the labels themselves,
    # which would undo the whole point of using a real economic threshold instead of a quantile
    # split.
    class_counts = np.bincount(train_y, minlength=3)
    class_weights = torch.tensor(len(train_y) / (3 * class_counts), dtype=torch.float32, device=DEVICE)
    log(f"class weights (inverse train frequency): down={class_weights[0]:.3f} "
        f"flat={class_weights[1]:.3f} up={class_weights[2]:.3f}")
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)

    best_bal_acc, best_epoch, epochs_no_improve, best_val_preds = 0.0, -1, 0, None
    history = []
    n_epochs = ENC_CFG['n_epochs']

    for epoch in range(n_epochs):
        model.train()
        train_loss, train_correct, train_n = 0.0, 0, 0
        pbar = tqdm(train_loader, desc=f"epoch {epoch+1}/{n_epochs} [train]",
                    mininterval=5.0, leave=False)
        for xb, yb in pbar:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
            train_loss += loss.item() * len(yb)
            train_correct += (logits.argmax(-1) == yb).sum().item()
            train_n += len(yb)
            # refresh=False: set_postfix defaults to forcing a redraw every call, which bypasses
            # mininterval entirely and spams a non-TTY log (piped through tee) with one line per
            # batch; letting the bar's own periodic refresh (which does respect mininterval)
            # pick up the postfix values instead keeps a redirected log file readable
            pbar.set_postfix(loss=train_loss / train_n, acc=train_correct / train_n, refresh=False)

        model.eval()
        val_loss, val_correct, val_n = 0.0, 0, 0
        val_preds_epoch = []
        with torch.no_grad():
            for xb, yb in tqdm(val_loader, desc=f"epoch {epoch+1}/{n_epochs} [val]",
                                mininterval=5.0, leave=False):
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                logits = model(xb)
                loss = loss_fn(logits, yb)
                val_loss += loss.item() * len(yb)
                preds = logits.argmax(-1)
                val_correct += (preds == yb).sum().item()
                val_n += len(yb)
                val_preds_epoch.append(preds.cpu().numpy())

        train_loss, train_acc = train_loss / train_n, train_correct / train_n
        val_loss, val_acc = val_loss / val_n, val_correct / val_n
        val_preds = np.concatenate(val_preds_epoch)
        # balanced accuracy (macro-average of per-class recall), not raw accuracy, is what
        # actually reflects whether the model discriminates between classes -- raw accuracy
        # alone would reward a model that just always predicts the majority "flat" class
        recalls = [(val_preds[val_y == c] == c).mean() if (val_y == c).any() else 0.0 for c in range(3)]
        bal_acc = float(np.mean(recalls))
        history.append(dict(epoch=epoch, train_loss=train_loss, train_acc=train_acc,
                             val_loss=val_loss, val_acc=val_acc, bal_acc=bal_acc))
        metrics.log(epoch, history[-1])
        log(f"epoch {epoch+1}/{n_epochs}: train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_bal_acc={bal_acc:.4f}")

        if bal_acc > best_bal_acc:
            best_bal_acc, best_epoch, epochs_no_improve = bal_acc, epoch, 0
            torch.save(encoder.state_dict(), run_dir / 'encoder_best.pt')
            best_val_preds = val_preds
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= ENC_CFG['early_stop_patience']:
                log(f"early stopping: no val balanced-accuracy improvement in {epochs_no_improve} epochs")
                break

    # plain accuracy is misleading once labels aren't forced-balanced (threshold_labels' "flat"
    # class dominates whenever a window covers a genuinely quiet stretch): report per-class
    # recall and the majority-class baseline alongside it, so a model that just learned to
    # always predict "flat" doesn't get mistaken for one that learned something real
    majority_class = np.bincount(val_y).argmax()
    majority_baseline = (val_y == majority_class).mean()
    per_class_recall = {}
    for c in range(3):
        mask = val_y == c
        per_class_recall[c] = (best_val_preds[mask] == c).mean() if mask.any() else float('nan')
    log(f"best val_bal_acc={best_bal_acc:.4f} at epoch {best_epoch+1} "
        f"(chance-level balanced accuracy=0.3333 regardless of class imbalance; "
        f"majority-class-only baseline on raw accuracy would be {majority_baseline:.4f})")
    log(f"per-class recall at best epoch -- down: {per_class_recall[0]:.3f}, "
        f"flat: {per_class_recall[1]:.3f}, up: {per_class_recall[2]:.3f}")
    log(f"encoder checkpoint saved to {run_dir / 'encoder_best.pt'}")

    hist_df = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(hist_df['epoch'], hist_df['train_loss'], label='train')
    axes[0].plot(hist_df['epoch'], hist_df['val_loss'], label='val')
    axes[0].set_xlabel('epoch'); axes[0].set_ylabel('loss'); axes[0].legend()
    axes[0].set_title('Encoder pretraining loss')
    axes[1].plot(hist_df['epoch'], hist_df['val_acc'], label='val raw accuracy')
    axes[1].plot(hist_df['epoch'], hist_df['bal_acc'], label='val balanced accuracy')
    axes[1].axhline(1/3, color='gray', linestyle='--', linewidth=0.8, label='chance level')
    axes[1].set_xlabel('epoch'); axes[1].set_ylabel('accuracy'); axes[1].legend()
    axes[1].set_title('Encoder pretraining accuracy (raw vs. balanced)')
    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig_name = '01_encoder_pretrain_curves.png' if NORM_SCHEME == 'fractional_log1p' \
        else f'01_encoder_pretrain_curves_{NORM_SCHEME}.png'
    fig.savefig(FIG_DIR / fig_name, dpi=150, bbox_inches='tight')
    log(f"saved {FIG_DIR / fig_name}")


if __name__ == '__main__':
    run()
