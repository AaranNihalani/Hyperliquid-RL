"""
Encoder/RL resolution bridge (Report 03 Section 2's open design question, now implemented).
RL episodes tick every 70ms; the encoder was trained on 1-second-spaced LOB windows. Directly
querying the encoder at 70ms would feed it out-of-distribution input; downsampling the RL
environment to 1s would discard the fine-grained detail the 70ms episode build exists to capture.

Resolution: compute one encoder embedding per second (from that second's own 28-tick lookback
window, at the encoder's native 1s resolution) and hold it fixed across the ~14 intervening 70ms
RL ticks -- justified by the encoder calibration's own ACF finding (genuine order-book signal
does not meaningfully change within a second at this market's scale) and considerably cheaper
than running the attention-based encoder 14x more often than necessary.

Requires a 1-second LOB snapshot file (src/research/lob/lob_reconstruction_highfreq.py's output)
to exist for the requested (date, coin) -- NOT available for every day in the 19-day clean RL
universe. Checked directly: 8 of 19 days have no 1-second LOB data at all (2025-12-08, 09, 10,
11, 12, 15, 16, 29) -- exactly the hyperparameter-validation folds' territory (Report 02 Section
6.2, folds 5-9) plus fold 15's boundary day. This is a real, unresolved gap, not something this
module works around silently: attempting to bridge for one of those days raises FileNotFoundError
rather than guessing or falling back to something silently different.

Run this file directly to sanity-check the bridge end-to-end on a real day.
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))

import numpy as np
import pandas as pd
import torch

from src.agents.encoder import LOBEncoder
from src.research.encoder.pretrain import (
    ENC_CFG, SNAP_DIR, TICK_MS, WINDOW, HORIZON, N_LEVELS,
    load_day_coin, raw_arrays, apply_size_scaling, build_dataset,
)

# Days confirmed to have 1-second LOB data (encoder's own 16 pretrain/val days, plus the 6 days
# built for item [P]). Any other day in the 19-day RL universe will raise FileNotFoundError.
DAYS_WITH_1S_LOB = {
    '2025-12-01', '2025-12-02', '2025-12-03', '2025-12-04', '2025-12-05', '2025-12-06',
    '2025-12-07', '2025-12-13', '2025-12-14', '2025-12-20', '2025-12-21', '2025-12-24',
    '2025-12-25', '2025-12-27', '2025-12-28', '2025-12-30',
    '2025-12-17', '2025-12-18', '2025-12-19', '2025-12-22', '2025-12-23', '2025-12-26',
}


def load_encoder(checkpoint_path, device='cpu'):
    encoder = LOBEncoder(n_levels=N_LEVELS, d_model=ENC_CFG['d_model'], n_heads=ENC_CFG['n_heads'],
                          n_attn_layers=ENC_CFG['n_attn_layers'], dropout=ENC_CFG['dropout'])
    encoder.load_state_dict(torch.load(checkpoint_path, map_location=device))
    encoder.eval()
    return encoder.to(device)


def get_size_scaler(coin):
    """Recomputes the exact size-normalization scaler used at training time, deterministically,
    from the fixed threshold_reference_days -- not saved alongside the checkpoint, so this must
    be recomputed identically rather than guessed or re-fit on new data."""
    ref_days = ENC_CFG['threshold_reference_days']
    _, _, size_mean, size_std, _, _ = build_dataset(ref_days, coin)
    return size_mean, size_std


def per_second_embeddings(encoder, date, coin, size_mean, size_std, device='cpu', batch_size=512):
    """Returns a pandas Series indexed by the 1-second tick_time each window ends on, valued at
    that window's 64-dim encoder embedding (as a length-64 float32 numpy array per entry).
    Raises FileNotFoundError if `date` has no 1-second LOB snapshot for `coin`."""
    if date not in DAYS_WITH_1S_LOB:
        raise FileNotFoundError(
            f"No 1-second LOB snapshot exists for {coin} {date} -- see this module's docstring "
            f"for the 8 RL clean-universe days this affects (hyperparameter-validation folds).")
    df = load_day_coin(date, coin)
    mid, features = raw_arrays(df)
    features = apply_size_scaling(features, size_mean, size_std)

    n_windows = len(mid) - WINDOW - HORIZON + 1
    if n_windows <= 0:
        return pd.Series(dtype=object)
    tick_times = df['tick_time'].to_numpy()[WINDOW - 1: WINDOW - 1 + n_windows]

    embeddings = np.empty((n_windows, encoder.d_model), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, n_windows, batch_size):
            end = min(start + batch_size, n_windows)
            batch = np.stack([features[i:i + WINDOW] for i in range(start, end)])
            batch_t = torch.as_tensor(batch, dtype=torch.float32, device=device)
            embeddings[start:end] = encoder(batch_t).cpu().numpy()

    return pd.Series(list(embeddings), index=pd.to_datetime(tick_times))


def broadcast_to_rl_ticks(second_embeddings: pd.Series, rl_tick_times: pd.DatetimeIndex) -> np.ndarray:
    """Holds each 1-second embedding fixed across the ~14 intervening 70ms RL ticks: forward-fills
    the per-second embedding series onto the RL episode's own finer tick grid. Ticks before the
    first available embedding (the encoder's own WINDOW-1 warm-up ticks) get the first available
    embedding rather than NaN, since an RL episode needs a defined state at every tick."""
    reindexed = second_embeddings.reindex(rl_tick_times, method='ffill')
    reindexed = reindexed.bfill()  # covers ticks before the first embedding (warm-up window)
    return np.stack(reindexed.to_numpy())


if __name__ == '__main__':
    import time
    t0 = time.time()
    ckpt = REPO / 'experiments/20260829_141510_lob_encoder_pretrain/encoder_best.pt'
    encoder = load_encoder(ckpt)
    print(f"encoder loaded, {time.time()-t0:.1f}s")

    size_mean, size_std = get_size_scaler('BTC')
    print(f"BTC size scaler: mean={size_mean:.3f} std={size_std:.3f}, {time.time()-t0:.1f}s")

    embs = per_second_embeddings(encoder, '2025-12-01', 'BTC', size_mean, size_std)
    print(f"per-second embeddings: {len(embs)} seconds, {time.time()-t0:.1f}s")
    print(f"first timestamp: {embs.index[0]}, last: {embs.index[-1]}")
    print(f"embedding shape per tick: {embs.iloc[0].shape}")

    rl_ticks = pd.date_range(embs.index[0], embs.index[0] + pd.Timedelta(seconds=3),
                              freq=f'{ENC_CFG.get("episode_tick_ms", 70)}ms', inclusive='left')
    broadcasted = broadcast_to_rl_ticks(embs, rl_ticks)
    print(f"broadcast to {len(rl_ticks)} RL ticks, shape {broadcasted.shape}")
    print(f"confirms holding pattern: embedding identical across ~14 ticks within one second: "
          f"{np.allclose(broadcasted[0], broadcasted[13])}, "
          f"changes at the next second boundary: {not np.allclose(broadcasted[13], broadcasted[15])}")

    try:
        per_second_embeddings(encoder, '2025-12-10', 'BTC', size_mean, size_std)
    except FileNotFoundError as e:
        print(f"\nConfirmed gap raises clearly rather than silently: {e}")
