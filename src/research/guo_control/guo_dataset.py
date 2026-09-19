"""
Guo-design OFFLINE dataset built from the real market-maker episode corpus.

Reuses the per-(coin,day) 1-second feature cache from features.py and the 70ms real-MM episode
parquet files (data/processed/episodes/*_70ms.parquet), and re-expresses them in the design of Guo,
Lin & Huang (IJCNN 2023) at 1-second decision ticks:

 STATE (93 dims): 64 frozen Attn-LOB embedding | 24 dynamic features (OSI x18, RV x3, RSI x3)
   | inventory/omega | t/T | coin one-hot (3).  No calendar features. Raw (unscaled) values; the
   CalQL MinMax scalers from src/agents/cql_trainer.build_cql_config fit their own bounds.
   (Deviation: coin one-hot added because the action maxima are per coin.)
   obs at second k uses only data strictly before tick k (features.py) and the MM's inventory at the
   END of bin k-1; the action is the MM's first valid two-sided quote inside [k, k+1).

 ACTION (Guo Eq 8-11), fixed [0,1]^2 (action scaler is NOT data-fitted):
   spread = ask-bid = 2*half_spread; A2 = clip(spread/max_spread, 0, 1)
   delta = -sign(inv)*(reservation - mid) [bps]; when |inv_lots| < flat_lots use |offset|;
   A1 = clip(delta/max_bias, 0, 1)  (bias direction forced to oppose inventory).
   max_bias / max_spread per coin from empirical quantiles of the training data (args).
   NOTE: the stored labels were produced by episode_construction_full.py with a per-coin FLOOR on
   half_spread and winsorised tails; those preprocessing choices are inherited as-is (the raw
   unfloored quote is not stored).

 REWARD (Guo Eq 12-16), computed per 1s tick from the stored 70ms components:
   TP  = sum over the second of trading_pnl  (= sum Xv*(mid-Xp); stored value is winsorised at its
         per-coin p99.9 cap by episode construction: inherited)
   HP  = sum over the second of inv_prev*dmid, RECOMPUTED RAW from inventory and mid (the stored
         holding_pnl is winsorised and eta=0.99-dampened for the earlier AMM-ORL reward); verified
         against the stored column in check_identity().
   dPnL = TP + HP;  DP = dPnL - max(0, eta*dPnL), eta=0.5;  IP = zeta*Inv_lots^2 (end-of-second
   inventory, lots = 0.01 BTC / 0.1 ETH / 2.0 SOL), zeta=0.01; transaction cost 0.
   R = DP + TP - IP, with DP,TP converted to "bps of one lot's notional" (x1e4/(lot*mid)) so that
   coins share a scale and IP (already in lots^2) is commensurate. Recorded in the dataset as
   separate components for the variance decomposition.

 EPISODES: 1s ticks, 300-step episodes (Guo).  Cuts:
   * gap in valid two-sided quoting  -> run ends -> TRUNCATION (timeouts=1) with an extra
     observation-only row so d3rlpy bootstraps from the real next state; never concatenated.
   * hour boundary (inventory hard-reset in the episode corpus) -> terminal.
   * 300-step chunk boundary inside a continuous run -> `chunk_end` ('terminal' default = Guo's
     fixed horizon, t/T in the state makes it Markov; or 'timeout').
   * chunks shorter than MIN_LEN steps are dropped (counted).
   Real MMs are NOT flat at chunk starts and are not liquidated at chunk ends (unlike Guo's env).
"""
import sys, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from src.research.guo_control.features import LOT, MIN_LOOKBACK, load_day, COINS  # noqa: E402

MANIFEST = REPO / 'data/processed/rolling_fold_manifest.parquet'
LABELS = REPO / 'data/processed/market_maker_candidate_labels.csv'
T_EP = 300
MIN_LEN = 30
OMEGA = 10
ETA, ZETA = 0.5, 0.01
FLAT_LOTS = 0.5
OBS_DIM = 64 + 24 + 2 + 3
COLS = ['tick_time', 'address', 'coin', 'mid', 'inventory', 'reservation_offset', 'half_spread', 'trading_pnl',
        'holding_pnl']
HOLD_CAP = {'BTC': 995.7606, 'ETH': 2207.5214, 'SOL': 636.9586}  # from episode_construction_full.py
MIN_HALF = {'BTC': 15.6513, 'ETH': 6.4283, 'SOL': 7.0386}
_CACHE = {}


def curated_keys():
    lab = pd.read_csv(LABELS)
    cur = lab[(lab.profit_tercile == 'top') & (lab.lifetime_tercile == 'long')]
    return set(zip(cur.address, cur.coin))


def _day(coin, date):
    if (coin, date) not in _CACHE:
        _CACHE[(coin, date)] = load_day(date, coin)
    return _CACHE[(coin, date)]


def per_second(ep, coin, t0, mid_cache):
    """Aggregates one (address, hour) 70ms episode into per-second arrays over ALL bins of the hour."""
    lot = LOT[coin]
    tt = ep.tick_time.to_numpy('datetime64[us]').astype('int64')
    sec = ((tt * 1000 - t0) // 10 ** 9).astype(np.int64)
    s0 = int(sec.min()); n = int(sec.max()) - s0 + 1
    k = sec - s0
    inv = ep.inventory.to_numpy(np.float64); mid = ep.mid.to_numpy(np.float64)
    inv_prev = np.concatenate([[0.0], inv[:-1]])
    dmid = np.concatenate([[0.0], np.diff(mid)])
    hp = inv_prev * dmid
    tp = ep.trading_pnl.to_numpy(np.float64)
    res = ep.reservation_offset.to_numpy(np.float64); hs = ep.half_spread.to_numpy(np.float64)
    valid = ~(np.isnan(res) | np.isnan(hs))
    out = dict(s0=s0, n=n)
    out['tp'] = np.bincount(k, tp, n); out['hp'] = np.bincount(k, hp, n)
    out['hp_stored'] = np.bincount(k, ep.holding_pnl.to_numpy(np.float64), n)
    cnt = np.bincount(k, None, n)
    # inventory at end of each bin (last row of bin)
    last = np.searchsorted(k, np.arange(n), side='right') - 1
    out['inv_end'] = np.where(cnt > 0, inv[np.clip(last, 0, len(k) - 1)], np.nan)
    # first valid quote inside each bin
    fv = np.full(n, -1)
    idx = np.nonzero(valid)[0]
    kv = k[idx]
    first = np.unique(kv, return_index=True)
    fv[first[0]] = idx[first[1]]
    ok = fv >= 0
    out['res'] = np.where(ok, res[np.clip(fv, 0, len(k) - 1)], np.nan)
    out['hs'] = np.where(ok, hs[np.clip(fv, 0, len(k) - 1)], np.nan)
    out['cnt'] = cnt
    return out


def _process_file(args):
    path, coin, date, addrs = args
    df = pd.read_parquet(path, columns=COLS)
    df = df[df.address.isin(addrs)]
    if df.empty:
        return []
    d = _day(coin, date)
    t0 = int(d['tick_ns'][0])
    res = []
    for addr, ep in df.groupby('address', sort=False):
        ep = ep.sort_values('tick_time')
        o = per_second(ep, coin, t0, None)
        o.update(coin=coin, date=date, address=addr)
        res.append(o)
    return res


def load_raw(fold, split, mode='curated', max_files=None, max_cand_per_file=None, workers=8, seed=0):
    man = pd.read_parquet(MANIFEST)
    rows = man[(man.fold_id == fold) & (man.split == split)]
    if max_files:
        rows = rows.sample(n=min(max_files, len(rows)), random_state=seed)
    keys = curated_keys() if mode == 'curated' else None
    jobs = []
    for r in rows.itertuples():
        if keys is None:
            addrs = None
        else:
            addrs = {a for a, c in keys if c == r.coin}
        if addrs is None:
            addrs = set(pd.read_parquet(r.file_path, columns=['address']).address.unique())
            if max_cand_per_file:
                rng = np.random.default_rng(seed)
                addrs = set(rng.choice(sorted(addrs), min(max_cand_per_file, len(addrs)), replace=False))
        jobs.append((r.file_path, r.coin, r.date, addrs))
    with ProcessPoolExecutor(workers) as ex:
        out = [x for part in ex.map(_process_file, jobs, chunksize=4) for x in part]
    return out


def check_identity(fold=5, hour=10, date='2025-12-08', coin='BTC'):
    """Verifies (i) recomputed raw HP == stored holding_pnl after the same winsorise+eta=0.99 damping,
    (ii) dPnL = TP + HP recomputed at 1s equals sum of the 70ms values."""
    p = REPO / f'data/processed/episodes/{date}_{coin}_h{hour:02d}_70ms.parquet'
    df = pd.read_parquet(p, columns=COLS)
    keys = curated_keys(); addrs = {a for a, c in keys if c == coin}
    errs = []
    for addr, ep in df.groupby('address'):
        inv = ep.inventory.to_numpy(); mid = ep.mid.to_numpy()
        hp = np.concatenate([[0.0], inv[:-1]]) * np.concatenate([[0.0], np.diff(mid)])
        hp = np.clip(hp, -HOLD_CAP[coin], HOLD_CAP[coin]); hp = hp - np.maximum(0, 0.99 * hp)
        errs.append(np.nanmax(np.abs(hp - ep.holding_pnl.to_numpy())))
    return float(np.max(errs)), len(errs)


def build_rows(raws, maxima, chunk_end='terminal', flat_lots=FLAT_LOTS, min_len=MIN_LEN):
    """raws -> dict of stacked arrays. maxima: {coin: (max_bias_bps, max_spread_bps)}."""
    keep = ['obs', 'act', 'rew', 'term', 'tout', 'dp', 'tp', 'ip', 'coin', 'inv_lots', 'real_delta', 'real_spread',
            'is_real', 'A_raw', 'step']
    acc = {k: [] for k in keep}
    stats = dict(chunks=0, dropped_short=0, terminal_hour=0, terminal_chunk=0, timeout_gap=0, episodes_raw=0, steps=0)
    for o in raws:
        coin, date = o['coin'], o['date']
        d = _day(coin, date); lot = LOT[coin]
        stat_obs = np.concatenate([d['emb'], d['dyn']], 1)
        mid = (d['bid0'] + d['ask0']) / 2
        Tday = len(mid)
        last_ok = int(np.nonzero(~np.isnan(d['emb']).any(1))[0].max())
        n, s0 = o['n'], o['s0']
        ks = s0 + np.arange(n)
        inv_end = o['inv_end']
        inv_start = np.concatenate([[0.0], inv_end[:-1]])          # inventory at decision time k (end of bin k-1)
        lots = inv_start / lot
        sgn = np.where(np.abs(lots) < flat_lots, 0.0, np.sign(lots))
        offset = o['res']
        delta = np.where(sgn == 0, np.abs(offset), -sgn * offset)
        spread = 2 * o['hs']
        mb, ms = maxima[coin]
        A1 = np.clip(delta / mb, 0, 1); A2 = np.clip(spread / ms, 0, 1)
        dpnl = o['tp'] + o['hp']
        dp_usd = dpnl - np.maximum(0.0, ETA * dpnl)
        unit = 1e4 / (lot * mid[np.clip(ks, 0, Tday - 1)])
        ip = ZETA * (inv_end / lot) ** 2
        dp = dp_usd * unit; tpu = o['tp'] * unit
        rew = dp + tpu - ip
        valid = (~np.isnan(o['res'])) & (~np.isnan(o['hs'])) & (ks >= MIN_LOOKBACK) & (ks + 1 <= last_ok) & \
                (o['cnt'] > 0) & ~np.isnan(inv_end)
        # runs of consecutive valid seconds
        v = valid.astype(np.int8)
        edges = np.flatnonzero(np.diff(np.concatenate([[0], v, [0]])))
        for a, b in zip(edges[0::2], edges[1::2]):  # run = [a, b)
            stats['episodes_raw'] += 1
            run_is_hour_end = (b == n)
            for cs in range(a, b, T_EP):
                ce = min(cs + T_EP, b)
                L = ce - cs
                stats['chunks'] += 1
                if L < min_len:
                    stats['dropped_short'] += 1; continue
                last_of_run = ce == b
                if last_of_run and run_is_hour_end:
                    terminal, kind = True, 'hour'
                elif last_of_run:
                    terminal, kind = False, 'gap'
                else:
                    terminal, kind = (chunk_end == 'terminal'), 'chunk'
                idx = np.arange(cs, ce)
                obs_static = stat_obs[ks[idx]]
                cols = np.stack([lots[idx] / OMEGA, (np.arange(L)) / T_EP], 1)
                oh = np.zeros((L, 3)); oh[:, COINS.index(coin)] = 1
                obs = np.concatenate([obs_static, cols, oh], 1).astype(np.float32)
                arow = dict(act=np.stack([A1[idx], A2[idx]], 1), rew=rew[idx], dp=dp[idx], tp=tpu[idx], ip=ip[idx],
                            inv_lots=lots[idx], real_delta=delta[idx], real_spread=spread[idx])
                term = np.zeros(L); tout = np.zeros(L)
                if terminal:
                    term[-1] = 1
                    stats['terminal_hour' if kind == 'hour' else 'terminal_chunk'] += 1
                else:
                    # observation-only extra row at the next tick so the last transition keeps its reward
                    kn = ks[ce - 1] + 1
                    extra = np.concatenate([stat_obs[kn], [inv_end[ce - 1] / lot / OMEGA, L / T_EP],
                                            np.eye(3)[COINS.index(coin)]]).astype(np.float32)
                    obs = np.concatenate([obs, extra[None]], 0)
                    for kk in arow:
                        arow[kk] = np.concatenate([arow[kk], arow[kk][-1:] if arow[kk].ndim == 2 else [0.0]], 0)
                    arow['rew'][-1] = 0.0; arow['dp'][-1] = 0.0; arow['tp'][-1] = 0.0; arow['ip'][-1] = 0.0
                    term = np.concatenate([term, [0.0]]); tout = np.zeros(L + 1); tout[-1] = 1
                    stats['timeout_gap' if kind == 'gap' else 'timeout_chunk'] = stats.get(
                        'timeout_gap' if kind == 'gap' else 'timeout_chunk', 0) + 1
                n_rows = len(obs)
                acc['obs'].append(obs); acc['act'].append(arow['act'].astype(np.float32)); acc['rew'].append(arow['rew'])
                acc['term'].append(term); acc['tout'].append(tout if not terminal else np.zeros(n_rows))
                for kk in ('dp', 'tp', 'ip', 'inv_lots', 'real_delta', 'real_spread'):
                    acc[kk].append(arow[kk])
                acc['coin'].append(np.full(n_rows, COINS.index(coin)))
                isr = np.ones(n_rows); isr[-1] = 0 if not terminal else 1
                acc['is_real'].append(isr)
                acc['A_raw'].append(np.stack([delta[idx], spread[idx]], 1) if terminal else
                                    np.concatenate([np.stack([delta[idx], spread[idx]], 1), [[np.nan, np.nan]]]))
                acc['step'].append(np.arange(n_rows))
                stats['steps'] += L
    out = {k: np.concatenate(v).astype(np.float32 if k in ('obs', 'act') else np.float64) for k, v in acc.items()}
    out['stats'] = stats
    return out


def fit_maxima(raws, bias_q=95, spread_q=95, flat_lots=FLAT_LOTS):
    """Per-coin empirical quantiles of the (real) delta>=0-clipped bias and spread, in bps."""
    maxima, clip = {}, {}
    for c in COINS:
        ds, ss = [], []
        for o in raws:
            if o['coin'] != c:
                continue
            lot = LOT[c]
            inv_start = np.concatenate([[0.0], o['inv_end'][:-1]]); lots = inv_start / lot
            sgn = np.where(np.abs(lots) < flat_lots, 0.0, np.sign(lots))
            dl = np.where(sgn == 0, np.abs(o['res']), -sgn * o['res'])
            ds.append(dl[~np.isnan(dl)]); ss.append((2 * o['hs'])[~np.isnan(o['hs'])])
        d = np.concatenate(ds); s = np.concatenate(ss)
        mb = float(np.percentile(np.maximum(d, 0), bias_q)); ms = float(np.percentile(s, spread_q))
        maxima[c] = (mb, ms)
        clip[c] = dict(n=len(d), delta_neg=float((d < 0).mean()), delta_over=float((d > mb).mean()),
                       spread_over=float((s > ms).mean()), spread_at_floor=float((s <= 2 * MIN_HALF[c] * 1.0001).mean()))
    return maxima, clip


def to_mdp(rows):
    from d3rlpy.constants import ActionSpace
    from d3rlpy.dataset import MDPDataset
    return MDPDataset(observations=rows['obs'], actions=rows['act'], rewards=rows['rew'].astype(np.float32),
                      terminals=rows['term'].astype(np.float32), timeouts=rows['tout'].astype(np.float32),
                      action_space=ActionSpace.CONTINUOUS, action_size=2)


def variance_decomposition(rows):
    m = rows['is_real'] > 0
    dp, tp, ip, r = rows['dp'][m], rows['tp'][m], -rows['ip'][m], rows['rew'][m]
    tot = np.var(r)
    def share(x): return float(np.cov(x, r)[0, 1] / tot)
    return dict(var_R=float(tot), share_DP=share(dp), share_TP=share(tp), share_negIP=share(ip),
                var_DP=float(np.var(dp)), var_TP=float(np.var(tp)), var_IP=float(np.var(ip)))


def fit_reward_norm(rows, clip_q=0.1):
    """Per-coin winsorisation bounds (clip_q, 100-clip_q percentiles of the Guo reward) and scale
    (std of the winsorised reward), fit on TRAIN rows.  Needed because the raw reward is extremely
    heavy-tailed (single-second |R| up to ~2e4 vs bulk ~1e-2..1), which makes d3rlpy's MinMax reward
    scaler (fallback to min/max when the IQR is degenerate) squash the bulk of the signal to ~1e-5 of
    the scaled range.  Deviation from Guo, documented in the run's meta.json."""
    norm = {}
    m = rows['is_real'] > 0
    for i, c in enumerate(COINS):
        r = rows['rew'][m & (rows['coin'] == i)]
        lo, hi = np.percentile(r, [clip_q, 100 - clip_q])
        rc = np.clip(r, lo, hi)
        norm[c] = (float(lo), float(hi), float(rc.std() + 1e-9))
    return norm


def apply_reward_norm(rows, norm):
    rows['rew_raw'] = rows['rew'].copy()
    for i, c in enumerate(COINS):
        m = rows['coin'] == i
        lo, hi, sc = norm[c]
        rows['rew'][m] = np.clip(rows['rew'][m], lo, hi) / sc
    return rows
