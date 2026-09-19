"""Per-coin action scales (max_bias, max_spread) in bps from PERCENTILES of real TRAIN-day quotes (see derive_scales in build_dataset)."""
import json
from pathlib import Path
SCALE_DIR = Path(__file__).resolve().parents[3] / 'experiments/logged_offline/scales'


def load_scales(name):
    """name e.g. 'curated_p95' -> {coin: (max_bias, max_spread)}."""
    j = json.load(open(SCALE_DIR / f'{name}.json'))['max_bps']
    return {c: (v['max_bias'], v['max_spread']) for c, v in j.items()}


def to_actions(delta_bps, spread_bps, coin_id, scales, coins=('BTC', 'ETH', 'SOL')):
    """Guo mapping.  delta_bps: opposite-to-inventory reservation shift (may be <0 -> clipped to 0); spread_bps = 2*half_spread."""
    import numpy as np
    mb = np.array([scales[c][0] for c in coins])[coin_id]; ms = np.array([scales[c][1] for c in coins])[coin_id]
    return np.clip(np.column_stack([delta_bps / mb, spread_bps / ms]), 0, 1).astype(np.float32), delta_bps / mb, spread_bps / ms
