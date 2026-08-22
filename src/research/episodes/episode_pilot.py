"""
Report 02 pilot: constructs actual (state, action, reward) tuples at 30s ticks for one
Report 00 candidate, one day, to validate the state/action/reward design before scaling to
the full candidate set. Candidate and day chosen to reuse already-validated cached data from
Report 00 (mm_footprint_quotes_BTC_2025-12-15.parquet) and Report 01 (of_minute_intensity,
BTC tercile cuts).

Candidate: 0x4e614a1dc65a06d55203e55ac33b295a068d4684 (Report 00's top BTC candidate #1),
BTC, 2025-12-15.

State:  recent volatility (trailing ~9min, BTC's Report 01 persistence horizon), recent
        message intensity (trailing ~9min), recent mid-price return, inventory, time-in-episode,
        hour-of-day, day-of-week, volatility regime (Report 01 tercile cuts).
Action: bid_offset = mid - own_best_bid, ask_offset = own_best_ask - mid (AS-inspired,
        AMM-ORL's action space), from the address's own resting quotes.
Reward: trading PnL + holding PnL - inventory_penalty*inv^2 - spread_penalty*quoted_spread
        - transaction_cost_bps*traded_notional (configs/base.yaml's three named coefficients,
        quadratic inventory term and linear spread term matching AMM-ORL's IP/SP structure).

Run from repo root.
"""

import sys
import time
import warnings
warnings.filterwarnings('ignore')
from pathlib import Path

REPO   = Path(__file__).resolve().parent.parent.parent.parent
DATA   = REPO / 'data'
TRADES = DATA / 'trades'
ORDERS = DATA / 'order_statuses'
MAPDIR = DATA / 'mapdir'
PROC   = DATA / 'processed'

sys.path.insert(0, str(REPO))

import yaml
import numpy as np
import pandas as pd
from src.data.read_data import read_trades, read_orders

CONFIG = yaml.safe_load(open(REPO / 'configs' / 'base.yaml'))
ENV = CONFIG['env']

ADDR = '0x4e614a1dc65a06d55203e55ac33b295a068d4684'
COIN = 'BTC'
DATE = '2025-12-15'
TICK_S = ENV['tick_freq_s']
VOL_WINDOW_MIN = 9   # BTC's Report 01 persistence horizon (mean 8.9 min)
VOL_LOW_CUT, VOL_HIGH_CUT = 0.00266, 0.00428  # Report 01 BTC tercile cuts


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


log(f"Loading trades for {COIN} {DATE}...")
trades = read_trades(str(TRADES), date=DATE, coins=[COIN], flatten_side_info=True)
trades = trades.sort_values('time', kind='mergesort').reset_index(drop=True)

log("Loading order statuses (isAsk) to resolve maker/taker for this address's fills...")
orders = read_orders(str(ORDERS), str(MAPDIR), date=DATE, coin=COIN.lower(),
                      columns=['oid', 'isAsk'], apply_labels=False)
isask_map = orders.drop_duplicates('oid').set_index('oid')['isAsk']

is_side0 = trades['side0_user'] == ADDR
is_side1 = trades['side1_user'] == ADDR
own = trades[is_side0 | is_side1].copy()
own['own_oid'] = np.where(is_side0[is_side0 | is_side1], own['side0_oid'], own['side1_oid'])
own['own_isask'] = own['own_oid'].map(isask_map)
own = own.dropna(subset=['own_isask'])
own['signed_sz'] = np.where(own['own_isask'], -own['sz'], own['sz'])  # ask=sell=-, bid=buy=+
log(f"  {len(own)} fills involving {ADDR[:10]}... on {COIN} {DATE}")

log("Loading resting-quote placements (cached from Report 00)...")
quotes = pd.read_parquet(PROC / f'mm_footprint_quotes_{COIN}_{DATE}.parquet')
quotes = quotes[quotes['user'] == ADDR].sort_values('ts')
bids = quotes[quotes['side'] == 'B'][['ts', 'px']].rename(columns={'px': 'own_bid'})
asks = quotes[quotes['side'] == 'A'][['ts', 'px']].rename(columns={'px': 'own_ask'})

log("Loading Report 01's per-minute message intensity...")
intensity = pd.read_parquet(PROC / 'of_minute_intensity.parquet')
intensity = intensity[(intensity['coin'] == COIN) & (intensity['date'] == DATE)]
intensity = intensity.set_index('minute')['event_count'].sort_index()

# ---------------------------------------------------------------------------
# Build the 30s tick grid for the full UTC day
# ---------------------------------------------------------------------------
day_start = pd.Timestamp(DATE)
day_end = day_start + pd.Timedelta(days=1)
ticks = pd.date_range(day_start, day_end, freq=f'{TICK_S}s', inclusive='left')
log(f"{len(ticks)} ticks at {TICK_S}s frequency")

px_1s = trades.set_index('time')['px'].resample('1s').last().ffill()
mid = px_1s.reindex(ticks, method='ffill')

logret_1m = np.log(trades.set_index('time')['px'].resample('1min').last().ffill()).diff().dropna()
recent_vol = logret_1m.rolling(f'{VOL_WINDOW_MIN}min').apply(lambda x: np.sqrt((x**2).sum()), raw=True)
recent_vol = recent_vol.reindex(ticks, method='ffill')

recent_intensity = intensity.rolling(f'{VOL_WINDOW_MIN}min').mean().reindex(ticks, method='ffill')

own_bid_series = bids.groupby('ts')['own_bid'].last().reindex(ticks, method='ffill')
own_ask_series = asks.groupby('ts')['own_ask'].last().reindex(ticks, method='ffill')

own_indexed = own.set_index('time').sort_index()
tick_fills = pd.DataFrame(index=ticks)
tick_fills['signed_notional'] = own_indexed['signed_sz'].mul(own_indexed['px']).resample(f'{TICK_S}s',
                                  origin=day_start).sum().reindex(ticks, fill_value=0.0)
tick_fills['trading_pnl_raw'] = (own_indexed['signed_sz'] * (
    mid.reindex(own_indexed.index, method='ffill') - own_indexed['px']
)).resample(f'{TICK_S}s', origin=day_start).sum().reindex(ticks, fill_value=0.0)
tick_fills['traded_notional'] = (own_indexed['sz'] * own_indexed['px']).resample(
    f'{TICK_S}s', origin=day_start).sum().reindex(ticks, fill_value=0.0)

inventory = tick_fills['signed_notional'].div(mid).cumsum()  # base units, approx via notional/mid

# ---------------------------------------------------------------------------
# Assemble state / action / reward
# ---------------------------------------------------------------------------
df = pd.DataFrame(index=ticks)
df['mid'] = mid
df['recent_vol'] = recent_vol
df['recent_intensity'] = recent_intensity
df['recent_return'] = np.log(mid).diff()
df['inventory'] = inventory
df['time_in_episode_s'] = (ticks - day_start).total_seconds()
df['hour'] = ticks.hour
df['dow'] = ticks.dayofweek
df['vol_regime'] = pd.cut(df['recent_vol'], [-np.inf, VOL_LOW_CUT, VOL_HIGH_CUT, np.inf],
                           labels=[0, 1, 2]).astype(float)

df['own_bid'] = own_bid_series
df['own_ask'] = own_ask_series
df['bid_offset'] = df['mid'] - df['own_bid']
df['ask_offset'] = df['own_ask'] - df['mid']
df['quoted_spread'] = df['own_ask'] - df['own_bid']

df['trading_pnl'] = tick_fills['trading_pnl_raw'].values
df['holding_pnl'] = df['inventory'].shift(1).fillna(0) * df['mid'].diff().fillna(0)
df['traded_notional'] = tick_fills['traded_notional'].values
df['inventory_cost'] = -ENV['inventory_penalty'] * df['inventory'] ** 2
df['spread_cost'] = -ENV['spread_penalty'] * df['quoted_spread'].fillna(0)
df['txn_cost'] = -(ENV['transaction_cost_bps'] / 1e4) * df['traded_notional']
df['reward'] = (df['trading_pnl'] + df['holding_pnl'] + df['inventory_cost']
                + df['spread_cost'] + df['txn_cost'])

log("")
log("=" * 70)
log("SANITY CHECKS")
log("=" * 70)
log(f"Ticks: {len(df)}, ticks with a live own quote (either side): "
    f"{df[['own_bid','own_ask']].notna().any(axis=1).sum()} "
    f"({df[['own_bid','own_ask']].notna().any(axis=1).mean():.1%})")
log(f"mid price range: {df['mid'].min():.0f} - {df['mid'].max():.0f}")
log(f"bid_offset: mean={df['bid_offset'].mean():.2f}, median={df['bid_offset'].median():.2f}, "
    f"std={df['bid_offset'].std():.2f} (USD)")
log(f"ask_offset: mean={df['ask_offset'].mean():.2f}, median={df['ask_offset'].median():.2f}, "
    f"std={df['ask_offset'].std():.2f} (USD)")
log(f"quoted_spread: mean={df['quoted_spread'].mean():.2f}, median={df['quoted_spread'].median():.2f}")
log(f"inventory: min={df['inventory'].min():.4f}, max={df['inventory'].max():.4f}, "
    f"mean|inv|={df['inventory'].abs().mean():.4f} (BTC units)")
log(f"reward: sum={df['reward'].sum():.2f}, mean={df['reward'].mean():.5f}, "
    f"std={df['reward'].std():.5f}")
log(f"reward components (sum over day): trading_pnl={df['trading_pnl'].sum():.2f}, "
    f"holding_pnl={df['holding_pnl'].sum():.2f}, inventory_cost={df['inventory_cost'].sum():.4f}, "
    f"spread_cost={df['spread_cost'].sum():.2f}, txn_cost={df['txn_cost'].sum():.2f}")
log(f"vol_regime distribution: {df['vol_regime'].value_counts(normalize=True).sort_index().to_dict()}")

OUT = PROC / f'episode_pilot_{ADDR[:10]}_{COIN}_{DATE}.parquet'
df.to_parquet(OUT)
log(f"Saved {OUT}")
