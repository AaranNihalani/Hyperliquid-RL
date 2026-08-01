"""
Market maker identification — full scope: all 3 coins, full month (configs/base.yaml's
data.date_start/date_end), parallelized across days.

Reuses the maker/taker join (incl. TWAP-leg recovery) and interval-based book-diff coverage
logic validated in market_makers.py's BTC/2025-12-15 pilot. Each day is processed independently
in a worker process (order statuses -> per-order attributes -> trade maker/taker join -> book
diff two-sided coverage), returning raw per-(address, coin, date) counts/sums. The main process
concatenates all days and aggregates: sums/means combine exactly across days; only the
month-level "median" order lifetime is an approximation (order-count-weighted average of daily
per-address medians — noted in the report's methodology).

Run from repo root.
"""

import sys
import time
import warnings
warnings.filterwarnings('ignore')
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

REPO      = Path(__file__).resolve().parent.parent.parent
DATA      = REPO / 'data'
ORDERS    = DATA / 'order_statuses'
BOOKDIFFS = DATA / 'book_diffs'
TRADES    = DATA / 'trades'
MAPDIR    = DATA / 'mapdir'
FIG_DIR   = REPO / 'notebooks' / 'figures' / 'market_makers'
OUT_DIR   = REPO / 'data' / 'processed'
FIG_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REPO / 'scripts'))

import yaml
import numpy as np
import pandas as pd
from read_data import read_orders, read_trades, read_book_diffs, load_user_map

CONFIG     = yaml.safe_load(open(REPO / 'configs' / 'base.yaml'))
COINS      = CONFIG['data']['coins']
DATE_START = CONFIG['data']['date_start']
DATE_END   = CONFIG['data']['date_end']
DATES      = [d.strftime('%Y-%m-%d') for d in pd.date_range(DATE_START, DATE_END)]

N_WORKERS  = 4    # measured peak RSS ~52.8GB/day-worker (all 3 coins) -- 4 workers is
                  # ~211GB worst case on this 251GB box, leaving margin for other users

USER_MAP = load_user_map(MAPDIR)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def merge_intervals(starts_ends):
    """Coalesce overlapping (start,end) pairs into a non-overlapping union."""
    arr = sorted(starts_ends)
    merged = []
    for s, e in arr:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def intersect_duration(a, b):
    """Total overlap duration (ns) between two lists of non-overlapping (start,end) intervals."""
    i = j = 0
    total = 0
    while i < len(a) and j < len(b):
        lo = max(a[i][0], b[j][0])
        hi = min(a[i][1], b[j][1])
        if lo < hi:
            total += hi - lo
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


def process_day(date):
    """Process one day, all coins. Returns (order_df, trade_df, book_df) of raw per-(address,
    coin) daily counts/sums for `date` — no ratios computed here, aggregation happens centrally
    so combining across days is exact (sums), not an average-of-averages."""
    t0 = time.time()
    order_attrs_all = []

    # userId (int) is kept instead of the mapped address string throughout the heavy per-row
    # processing -- mapping every one of ~90M+ raw rows to an address string is wasted work when
    # only the tiny post-aggregation table (one row per userId/coin/day) needs the address at all.
    # apply_labels=False + comparing against the raw statusId/orderTypeId/tifId codes (see
    # data/SCHEMA.md) avoids materializing repeated-but-unshared label strings on the raw table.
    ALO_TIF_ID, LIMIT_TYPE_ID, CANCELED_STATUS_ID, FILLED_STATUS_ID = 0, 0, 2, 5

    for coin in COINS:
        orders = read_orders(
            ORDERS, MAPDIR, date=date, coin=coin.lower(),
            columns=['ts', 'userId', 'statusId', 'isAsk', 'oid', 'timestampDiff',
                     'orderTypeId', 'tifId'],
            apply_labels=False,
        )
        orders_sorted = orders.sort_values('ts', kind='mergesort')
        first = orders_sorted.groupby('oid').first()
        last  = orders_sorted.groupby('oid').last()

        oa = first[['userId', 'isAsk', 'tifId', 'orderTypeId']].copy()
        oa['open_ts']     = first['ts'].astype('int64')
        oa['terminal_ts'] = last['ts'].astype('int64')
        oa['statusId']    = last['statusId']
        oa['lifetime_ms'] = np.where(
            last['statusId'].isin([CANCELED_STATUS_ID, FILLED_STATUS_ID]),
            last['timestampDiff'], np.nan,
        )
        oa['coin'] = coin
        order_attrs_all.append(oa)

    order_attrs = pd.concat(order_attrs_all)  # oid is globally unique -> index stays unique

    order_day = order_attrs.reset_index().groupby(['userId', 'coin']).agg(
        order_count=('oid', 'count'),
        alo_count=('tifId', lambda s: (s == ALO_TIF_ID).sum()),
        limit_count=('orderTypeId', lambda s: (s == LIMIT_TYPE_ID).sum()),
        cancel_count=('statusId', lambda s: (s == CANCELED_STATUS_ID).sum()),
        lifetime_median_ms=('lifetime_ms', 'median'),
    ).reset_index()
    order_day['date'] = date
    order_day['address'] = order_day['userId'].map(USER_MAP)  # small table -> cheap to map here

    # ── Trades: maker/taker join (incl. TWAP-leg recovery), all coins in one read ──
    trades = read_trades(TRADES, date=date, coins=COINS, flatten_side_info=True)

    isask_lookup = order_attrs['isAsk']
    trades['side0_isAsk'] = trades['side0_oid'].map(isask_lookup)
    trades['side1_isAsk'] = trades['side1_oid'].map(isask_lookup)
    resolved   = trades['side0_isAsk'].notna() & trades['side1_isAsk'].notna()
    consistent = resolved & (trades['side0_isAsk'] != trades['side1_isAsk'])

    maker_isAsk_expected = np.where(trades['side'] == 'A', False, True)
    trades['side0_is_maker'] = consistent & (trades['side0_isAsk'] == maker_isAsk_expected)
    trades['side1_is_maker'] = consistent & (trades['side1_isAsk'] == maker_isAsk_expected)

    side0_only = trades['side0_isAsk'].notna() & trades['side1_isAsk'].isna() & trades['side1_twap_id'].notna()
    side1_only = trades['side1_isAsk'].notna() & trades['side0_isAsk'].isna() & trades['side0_twap_id'].notna()
    trades.loc[side0_only, 'side0_is_maker'] = True
    trades.loc[side0_only, 'side1_is_maker'] = False
    trades.loc[side1_only, 'side1_is_maker'] = True
    trades.loc[side1_only, 'side0_is_maker'] = False
    consistent = consistent | side0_only | side1_only

    trades['notional'] = trades['px'] * trades['sz']

    legs = []
    for leg in (0, 1):
        sub = trades[consistent][[f'side{leg}_user', f'side{leg}_is_maker',
                                   f'side{leg}_start_pos', 'notional', 'coin']].copy()
        sub.columns = ['address', 'is_maker', 'start_pos', 'notional', 'coin']
        legs.append(sub)
    legs = pd.concat(legs, ignore_index=True)
    legs['start_pos'] = pd.to_numeric(legs['start_pos'], errors='coerce')

    trade_day = legs.groupby(['address', 'coin']).agg(
        trade_count=('is_maker', 'count'),
        maker_count=('is_maker', 'sum'),
        sum_abs_start_pos=('start_pos', lambda s: s.abs().sum()),
        sum_notional=('notional', 'sum'),
    ).reset_index()
    trade_day['date'] = date
    # Per-coin median price for inventory_turnover_ratio normalization -- BTC/ETH/SOL prices
    # differ by orders of magnitude, so this must not be pooled across coins.
    coin_median_px = trades.groupby('coin')['px'].median()
    trade_day['median_px'] = trade_day['coin'].map(coin_median_px)

    # ── Book diffs: two-sided coverage / uptime intervals, full day, all coins ──
    bd = read_book_diffs(BOOKDIFFS, date=date, coins=COINS)
    # 'user'/'coin'/'diff_type' come from per-line json.loads, so repeated values are NOT the
    # same Python string object the way order_statuses' dict-mapped address column is (which
    # reuses one object per distinct value) -- at ~100M+ rows/day across 3 coins this is tens of
    # GB of avoidable duplication. Categorical dtype dedupes it immediately.
    bd = bd.astype({'user': 'category', 'coin': 'category', 'diff_type': 'category'})
    open_ts_lookup     = order_attrs['open_ts']
    terminal_ts_lookup = order_attrs['terminal_ts']

    mask = bd['diff_type'].isin(['new', 'remove'])
    bd = bd[mask].copy()
    bd['ts'] = np.where(bd['diff_type'] == 'new',
                         bd['oid'].map(open_ts_lookup),
                         bd['oid'].map(terminal_ts_lookup))
    bd = bd.dropna(subset=['ts'])
    bd['ts'] = bd['ts'].astype('int64')

    window_start_ns = pd.Timestamp(date).value
    window_end_ns   = (pd.Timestamp(date) + pd.Timedelta(days=1)).value
    bd['ts'] = bd['ts'].clip(window_start_ns, window_end_ns)

    starts = bd[bd['diff_type'] == 'new'][['user', 'coin', 'side', 'oid', 'ts']].rename(columns={'ts': 'start'})
    ends   = bd[bd['diff_type'] == 'remove'][['user', 'coin', 'side', 'oid', 'ts']].rename(columns={'ts': 'end'})
    intervals = starts.merge(ends, on=['user', 'coin', 'side', 'oid'], how='outer')
    intervals['start'] = intervals['start'].fillna(window_start_ns).astype('int64')
    intervals['end']   = intervals['end'].fillna(window_end_ns).astype('int64')
    intervals = intervals[intervals['end'] > intervals['start']]

    presence_rows = []
    for (address, coin), g in intervals.groupby(['user', 'coin'], observed=True):
        bid = merge_intervals(list(zip(g.loc[g['side'] == 'B', 'start'], g.loc[g['side'] == 'B', 'end'])))
        ask = merge_intervals(list(zip(g.loc[g['side'] == 'A', 'start'], g.loc[g['side'] == 'A', 'end'])))
        both_ns = intersect_duration(bid, ask)
        any_union = merge_intervals(bid + ask)
        any_ns = sum(e - s for s, e in any_union)
        presence_rows.append((address, coin, both_ns, any_ns))
    book_day = pd.DataFrame(presence_rows, columns=['address', 'coin', 'both_ns', 'any_ns'])
    book_day['date'] = date
    book_day['window_ns'] = window_end_ns - window_start_ns

    elapsed = time.time() - t0
    log(f"  [{date}] done in {elapsed/60:.1f} min "
        f"({len(order_day):,} order rows, {len(trade_day):,} trade rows, {len(book_day):,} book rows)")
    return order_day, trade_day, book_day


def main():
    log("=" * 60)
    log(f"Market maker feature extraction — {len(DATES)} days x {len(COINS)} coins")
    log(f"Dates: {DATES[0]} .. {DATES[-1]}, coins: {COINS}, workers: {N_WORKERS}")
    log("=" * 60)

    order_frames, trade_frames, book_frames = [], [], []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        futures = {ex.submit(process_day, d): d for d in DATES}
        for i, fut in enumerate(as_completed(futures), 1):
            date = futures[fut]
            try:
                o, t, b = fut.result()
                order_frames.append(o)
                trade_frames.append(t)
                book_frames.append(b)
            except Exception as e:
                log(f"  [{date}] FAILED: {e}")
            log(f"  progress: {i}/{len(DATES)} days complete "
                f"({(time.time()-t0)/60:.1f} min elapsed)")

    log("")
    log("Aggregating across all days...")
    order_all = pd.concat(order_frames, ignore_index=True)
    trade_all = pd.concat(trade_frames, ignore_index=True)
    book_all  = pd.concat(book_frames, ignore_index=True)

    order_all.to_parquet(OUT_DIR / 'mm_daily_order.parquet')
    trade_all.to_parquet(OUT_DIR / 'mm_daily_trade.parquet')
    book_all.to_parquet(OUT_DIR / 'mm_daily_book.parquet')
    log(f"  saved raw daily tables -> {OUT_DIR}")

    # ── Final aggregation: exact sums across days, one documented approximation (median) ──
    order_agg = order_all.groupby(['address', 'coin']).apply(
        lambda g: pd.Series({
            'order_count':  g['order_count'].sum(),
            'active_days':  g['date'].nunique(),
            'alo_frac':     g['alo_count'].sum() / g['order_count'].sum(),
            'limit_frac':   g['limit_count'].sum() / g['order_count'].sum(),
            'cancel_frac':  g['cancel_count'].sum() / g['order_count'].sum(),
            # order-count-weighted average of daily medians -- an approximation to the true
            # month-level median, documented as such in the report.
            'median_lifetime_ms': np.average(g['lifetime_median_ms'].fillna(0), weights=g['order_count']),
        })
    ).reset_index()

    trade_agg = trade_all.groupby(['address', 'coin']).apply(
        lambda g: pd.Series({
            'trade_count': g['trade_count'].sum(),
            'maker_ratio': g['maker_count'].sum() / g['trade_count'].sum(),
            'avg_abs_start_pos': g['sum_abs_start_pos'].sum() / g['trade_count'].sum(),
            'avg_notional': g['sum_notional'].sum() / g['trade_count'].sum(),
            'median_px': g['median_px'].median(),
        })
    ).reset_index()
    trade_agg['inventory_turnover_ratio'] = (
        trade_agg['avg_abs_start_pos'] / (trade_agg['avg_notional'] / trade_agg['median_px'])
    )

    book_agg = book_all.groupby(['address', 'coin']).apply(
        lambda g: pd.Series({
            'two_sided_coverage': g['both_ns'].sum() / g['window_ns'].sum(),
            'quote_uptime':       g['any_ns'].sum() / g['window_ns'].sum(),
        })
    ).reset_index()

    features = (
        order_agg.merge(trade_agg, on=['address', 'coin'], how='outer')
                 .merge(book_agg, on=['address', 'coin'], how='outer')
    )
    out_path = OUT_DIR / 'market_maker_features.parquet'
    features.to_parquet(out_path)
    log(f"  saved merged feature table -> {out_path}  ({len(features):,} address-coin rows)")
    log("")
    log("=" * 60)
    log("FULL-SCALE EXTRACTION COMPLETE")
    log("=" * 60)


if __name__ == '__main__':
    main()
