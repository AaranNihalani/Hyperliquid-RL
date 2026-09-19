"""
Encoder-as-standalone-benchmark (Report 02 §8.6, dependency graph node [P]): does the encoder's
own directional signal have standalone economic value, independent of wrapping it in a full RL
policy? Skews the existing finite-horizon AS model's reservation price by a term proportional to
the encoder's predicted direction, backtested identically to the other AS variants (finite,
infinite-horizon) on the same test days, reusing the same calibrated A/k/eta -- isolates one
variable (the added signal term) rather than building a new model from scratch.

Two things had to be resolved to make this possible, neither obvious in advance:
1. The encoder's pretraining corpus only exists at 1-second resolution for 16 specific days
   (its own pretrain/val days) plus, once built, the 6 days this script evaluates on -- NOT the
   whole month. Evaluating on genuinely unseen days (not the encoder's own training days) means
   a fresh 1-second LOB build was needed first (src/research/lob/lob_reconstruction_highfreq.py
   --dates, run for the real final-evaluation fold days 2025-12-18/19/22/23/26/29 -- verified
   against data/processed/rolling_fold_manifest.parquet, not hand-derived).
2. The saved encoder checkpoint is backbone-only (the classification head was discarded after
   pretraining, by design -- the RL agent only ever needs embeddings, not predictions). Getting
   an actual directional signal out of the frozen embeddings needs a small linear probe fit on
   top of them, not the raw 64-dim embedding vector itself.

Unlike the RL episode's own 70ms ticks, this backtest is event-driven (matching every other AS
variant in this project): the quote is recomputed after every real trade, using whichever 1-second
embedding/signal was most recently available at that trade's timestamp (a simple as-of lookup,
not the RL-specific resolution-bridge broadcast in src/agents/encoder_bridge.py, which is a
different problem for a different, fixed-tick-rate consumer).

Run from repo root once the 6 new LOB days exist.
"""

import sys
import time
import warnings
warnings.filterwarnings('ignore')
from pathlib import Path

REPO   = Path(__file__).resolve().parent.parent.parent.parent
TRADES = REPO / 'data' / 'trades'
PROC   = REPO / 'data' / 'processed'
FIG_DIR = REPO / 'figures' / 'order_flow'

sys.path.insert(0, str(REPO))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from src.data.read_data import read_trades
from src.agents.encoder_bridge import load_encoder, get_size_scaler, per_second_embeddings, DAYS_WITH_1S_LOB
from src.research.encoder.pretrain import ENC_CFG, build_dataset, threshold_labels

# Same fitted A/k and calibrated eta as the finite/infinite AS variants (as_benchmark_results.csv,
# as_benchmark_infinite_full.py) -- reused unchanged so this isolates the added signal term only.
COIN_PARAMS = {
    'BTC': dict(A=42312.70912372557, K=0.1540479806920967, ETA=2.666280e-05, LOT_SIZE=0.01),
    'ETH': dict(A=1210138.8880018585, K=2.976649268511238, ETA=3.281289e-04, LOT_SIZE=0.1),
    'SOL': dict(A=13391826.552866379, K=55.330966799868904, ETA=9.761214e-03, LOT_SIZE=2.0),
}
# Final-evaluation fold test days (Report 02 Section 6.2, folds 10-15, verified against the real
# rolling_fold_manifest.parquet -- an earlier draft of this list was off by one fold position and
# has been corrected). Same 6 days for every coin, matching how the finite/infinite AS variants
# already evaluate (Report 02 Section 8), not one day per coin.
EVAL_DAYS = ['2025-12-18', '2025-12-19', '2025-12-22', '2025-12-23', '2025-12-26', '2025-12-29']
# Report 03 Sec. 2.1: superseded by the exact Attn-LOB replica trained with the paper's own
# normalization scheme (67.20% val balanced accuracy) -- the encoder decided on going forward.
CHECKPOINT = REPO / 'experiments/20260919_103324_lob_encoder_pretrain_paper_zscore_p999norm/encoder_best.pt'
KAPPA_SWEEP = [0.0, 0.5, 1.0, 2.0]  # signal-strength scaling: 0.0 reproduces the finite AS model
                                    # exactly (sanity check), the rest test whether the signal helps


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def fit_signal_probe(encoder, coin, device='cpu'):
    """Fits a small logistic-regression probe on top of the frozen encoder's own embeddings,
    using the exact same training days and labels pretraining used (Report 03 Section 2) --
    the embeddings' own training distribution, not new data. Returns a probe mapping a 64-dim
    embedding to a signal in [-1, 1] (P(up) - P(down), collapsing "flat" out of the decision)."""
    from src.research.encoder.pretrain import load_day_coin, raw_arrays, apply_size_scaling, WINDOW, HORIZON
    size_mean, size_std, size_max = get_size_scaler(coin)
    train_days = ENC_CFG['pretrain_days']

    batch_size = 512  # a full day's ~86,400 windows in one forward pass OOM'd on a shared GPU
                      # already under load from other users -- batch like per_second_embeddings does
    all_emb, all_y = [], []
    for date in train_days:
        df = load_day_coin(date, coin)
        mid, features = raw_arrays(df)
        features = apply_size_scaling(features, size_mean, size_std, size_max)
        n_windows = len(mid) - WINDOW - HORIZON + 1
        if n_windows <= 0:
            continue
        last_tick = np.arange(WINDOW - 1, WINDOW - 1 + n_windows)
        fwd_ret = (mid[last_tick + HORIZON] - mid[last_tick]) / mid[last_tick]
        day_emb = np.empty((n_windows, encoder.d_model), dtype=np.float32)
        with torch.no_grad():
            for start in range(0, n_windows, batch_size):
                end = min(start + batch_size, n_windows)
                batch = np.stack([features[i:i + WINDOW] for i in range(start, end)])
                batch_t = torch.as_tensor(batch, dtype=torch.float32, device=device)
                day_emb[start:end] = encoder(batch_t).cpu().numpy()
        all_emb.append(day_emb)
        all_y.append(fwd_ret)
    embeddings = np.concatenate(all_emb, axis=0)
    fwd_ret = np.concatenate(all_y, axis=0)
    labels, alpha = threshold_labels(fwd_ret, fwd_ret, k=0.5)  # same threshold rule as pretraining

    # collapse to a binary up-vs-down probe (drop "flat" rows) for a simple, interpretable signal
    mask = labels != 1
    probe = LogisticRegression(max_iter=1000, class_weight='balanced')
    probe.fit(embeddings[mask], (labels[mask] == 2).astype(int))
    log(f"  {coin} probe: {mask.sum():,} non-flat training rows, "
        f"train accuracy {probe.score(embeddings[mask], (labels[mask]==2).astype(int)):.3f}")
    return probe


def run_backtest_with_signal(date, coin, A, K, ETA, lot_size, signal_series, kappa):
    """Event-driven backtest, identical structure to as_benchmark_pilot.py's run_as_backtest,
    with the reservation price additionally skewed by kappa * signal * (spread/2) at each trade
    -- scaled to the model's own spread so kappa stays an interpretable, bounded fraction of a
    half-spread rather than a raw multiple of day-level volatility."""
    next_date = (pd.Timestamp(date) + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
    frames = [read_trades(str(TRADES), date=date, coins=[coin])]
    try:
        frames.append(read_trades(str(TRADES), date=next_date, coins=[coin]))
    except ValueError:
        pass
    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values('time', kind='mergesort').reset_index(drop=True)
    day_start = pd.Timestamp(date) + pd.Timedelta(hours=6)
    day_end = day_start + pd.Timedelta(days=1)
    df = df[(df['time'] >= day_start) & (df['time'] < day_end)].reset_index(drop=True)

    day_agg = pd.read_parquet(PROC / 'of_trading_days.parquet')
    day_sigma_rel = day_agg[(day_agg['trading_day'] == pd.Timestamp(date)) & (day_agg['coin'] == coin)]['realized_vol'].iloc[0]
    ref_price = df['px'].median()
    day_sigma = day_sigma_rel * ref_price

    q, cash, mid = 0.0, 0.0, df['px'].iloc[0]
    n_buy = n_sell = 0
    for row in df.itertuples(index=False):
        t, px = row.time, row.px
        time_left_frac = max((day_end - t).total_seconds(), 0) / 86400.0
        signal = signal_series.asof(t)
        signal = 0.0 if pd.isna(signal) else signal
        spread = ETA * (day_sigma ** 2) * time_left_frac + (2 / ETA) * np.log(1 + ETA / K)
        # Skew scaled by the model's own spread, not raw day_sigma: the inventory term above is
        # scaled by ETA (calibrated so the model's spread matches real market-maker spreads),
        # which keeps it sane despite day_sigma being a large absolute-dollar number (~$2,758 for
        # BTC). kappa*signal*day_sigma skipped that scaling entirely, making the skew ~37,500x
        # (~1/ETA) too large relative to the spread it was being added to -- confirmed by the
        # first real run producing -$2.6M-$11.9M equity and 400k+ fills/day from a reservation
        # price knocked completely outside any realistic range. kappa is now interpretable as
        # "fraction of a half-spread to skew for a maximum-confidence signal" (kappa=1 -> full
        # half-spread skew), bounded to the same scale as the model's own quotes.
        r = mid - q * ETA * (day_sigma ** 2) * time_left_frac + kappa * signal * (spread / 2)
        bid, ask = r - spread / 2, r + spread / 2
        if px <= bid:
            q += lot_size; cash -= bid * lot_size; n_buy += 1
        elif px >= ask:
            q -= lot_size; cash += ask * lot_size; n_sell += 1
        mid = px
    return dict(final_equity=cash + q * mid, n_fills=n_buy + n_sell, final_inventory=q)


if __name__ == '__main__':
    # This GPU is shared with other users' jobs (an earlier run OOM'd against ~21GB already in
    # use elsewhere); this workload is a 106K-parameter encoder doing inference, not training, so
    # CPU is fast enough (confirmed: ~11s per day-coin in encoder_bridge.py's own benchmark) and
    # doesn't contend with anyone else's GPU memory on a shared box.
    device = 'cpu'
    encoder = load_encoder(CHECKPOINT, device=device)
    log(f"encoder loaded on {device}")

    results = []
    for coin, p in COIN_PARAMS.items():
        probe = fit_signal_probe(encoder, coin, device=device)
        size_mean, size_std, size_max = get_size_scaler(coin)
        for date in EVAL_DAYS:
            if date not in DAYS_WITH_1S_LOB:
                log(f"SKIP {coin} {date}: no 1-second LOB data yet (run lob_reconstruction_highfreq.py "
                    f"--dates for this day first)")
                continue
            embs = per_second_embeddings(encoder, date, coin, size_mean, size_std,
                                          size_max=size_max, device=device)
            signal_vals = 2 * probe.predict_proba(np.stack(embs.to_numpy()))[:, 1] - 1  # -> [-1, 1]
            signal_series = pd.Series(signal_vals, index=embs.index).sort_index()
            # per_second_embeddings' index comes from pd.to_datetime on the LOB snapshot file's
            # own tick_time column, which this pandas version resolves to datetime64[us]; trades'
            # own 'time' column (read_trades) is datetime64[ns]. Series.asof() below refuses to
            # compare across these two units ("Cannot losslessly convert units") rather than
            # silently coercing -- normalize once here rather than at every asof() call.
            signal_series.index = signal_series.index.as_unit('ns')

            for kappa in KAPPA_SWEEP:
                bt = run_backtest_with_signal(date, coin, p['A'], p['K'], p['ETA'], p['LOT_SIZE'],
                                               signal_series, kappa)
                results.append(dict(coin=coin, date=date, kappa=kappa, **bt))
                log(f"  {coin} {date} kappa={kappa}: equity=${bt['final_equity']:.2f}, "
                    f"fills={bt['n_fills']}, final_inv={bt['final_inventory']:.4f}")

    if results:
        pd.DataFrame(results).to_csv(PROC / 'as_encoder_signal_results.csv', index=False)
        log(f"Saved as_encoder_signal_results.csv ({len(results)} rows)")
