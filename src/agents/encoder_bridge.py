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
to exist for the requested (date, coin) -- not guaranteed for every day in the 19-day clean RL
universe. `has_1s_lob(date, coin)` checks disk directly rather than consulting a hand-maintained day list,
since a hardcoded "confirmed available" set silently goes stale the moment a background LOB-
reconstruction job is still running or partially complete. Attempting to bridge a day/coin with
no snapshot file raises FileNotFoundError rather than guessing or silently falling back to
something else.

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

def has_1s_lob(date, coin):
    """True iff a 1-second LOB snapshot file actually exists on disk for this (date, coin)."""
    return (SNAP_DIR / f'{date}_{coin}_{TICK_MS}ms.parquet').exists()


class DaysWithLOB:
    """Supports `date in DAYS_WITH_1S_LOB` as a quick per-date check (true if any of the three
    coins has a snapshot for that date); per_second_embeddings below always re-checks the
    specific (date, coin) pair it actually needs regardless of this coarser membership test."""

    def __contains__(self, date):
        return has_1s_lob(date, 'BTC') or has_1s_lob(date, 'ETH') or has_1s_lob(date, 'SOL')


DAYS_WITH_1S_LOB = DaysWithLOB()


def load_encoder(checkpoint_path, device='cpu'):
    encoder = LOBEncoder(n_levels=N_LEVELS, d_model=ENC_CFG['d_model'], n_heads=ENC_CFG['n_heads'],
                          key_dim=ENC_CFG['key_dim'], dropout=ENC_CFG['dropout'])
    encoder.load_state_dict(torch.load(checkpoint_path, map_location=device))
    encoder.eval()
    return encoder.to(device)


def get_size_scaler(coin):
    """Recomputes the exact input-normalization scaler used at training time, deterministically,
    from the fixed threshold_reference_days -- not saved alongside the checkpoint, so this must
    be recomputed identically rather than guessed or re-fit on new data. Returns a 3-tuple
    (mean, std, size_max) matching pretrain.py's NORM_SCHEME-dependent size_scaler_stats: under
    the default 'paper_zscore_maxnorm' scheme mean/std are PRICE stats and size_max scales
    volume; under 'fractional_log1p' size_max is None and mean/std are the size z-score stats.
    Whichever scheme produced the checkpoint being loaded must be the active NORM_SCHEME here
    too (module-level, set via ENCODER_NORM_SCHEME) -- a mismatch would silently feed the encoder
    out-of-distribution input at inference time relative to what it was trained on."""
    ref_days = ENC_CFG['threshold_reference_days']
    _, _, mean, std, size_max, _, _ = build_dataset(ref_days, coin)
    return mean, std, size_max


def per_second_embeddings(encoder, date, coin, size_mean, size_std, size_max=None, device='cpu', batch_size=512):
    """Returns a pandas Series indexed by the 1-second tick_time each window ends on, valued at
    that window's 64-dim encoder embedding (as a length-64 float32 numpy array per entry).
    Raises FileNotFoundError if `date` has no 1-second LOB snapshot for `coin`."""
    if not has_1s_lob(date, coin):
        raise FileNotFoundError(
            f"No 1-second LOB snapshot exists for {coin} {date} -- see this module's docstring "
            f"for background on which RL clean-universe days this can affect.")
    df = load_day_coin(date, coin)
    mid, features = raw_arrays(df)
    features = apply_size_scaling(features, size_mean, size_std, size_max)

    # RL inference needs no forward horizon (HORIZON only defines the pretraining label), so every
    # window that ends inside the day gets an embedding; subtracting HORIZON left the last ticks stale.
    n_windows = len(mid) - WINDOW + 1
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
    # Warm-up ticks (first WINDOW-1 s of the trading day, <0.04% of ticks) take the first embedding,
    # i.e. a window ending up to WINDOW-1 s later. Accepted, bounded, and confined to day starts.
    reindexed = reindexed.bfill()
    return np.stack(reindexed.to_numpy())


if __name__ == '__main__':
    import time
    t0 = time.time()
    ckpt = REPO / 'experiments/20260919_103324_lob_encoder_pretrain_paper_zscore_p999norm/encoder_best.pt'
    encoder = load_encoder(ckpt)
    print(f"encoder loaded, {time.time()-t0:.1f}s")

    size_mean, size_std, size_max = get_size_scaler('BTC')
    print(f"BTC scaler: mean={size_mean:.3f} std={size_std:.3f} size_max={size_max}, {time.time()-t0:.1f}s")

    embs = per_second_embeddings(encoder, '2025-12-01', 'BTC', size_mean, size_std, size_max=size_max)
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

    missing_day = next((d for d in ['2025-12-12', '2025-12-15', '2025-12-16', '2025-12-29']
                         if not has_1s_lob(d, 'BTC')), None)
    if missing_day:
        try:
            per_second_embeddings(encoder, missing_day, 'BTC', size_mean, size_std, size_max=size_max)
        except FileNotFoundError as e:
            print(f"\nConfirmed missing-day case raises clearly rather than silently: {e}")
    else:
        print("\nAll checked days currently have 1s LOB data -- no missing-day case to demonstrate.")
