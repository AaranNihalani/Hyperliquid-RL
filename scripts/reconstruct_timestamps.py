"""
Sub-block timestamp reconstruction: Hyperliquid's recorded event timestamps are quantized to
block boundaries (~83-97ms apart, confirmed empirically -- see notebooks/scripts/
mm_timestamp_diagnosis.py), with every event in the same block sharing an identical `ts` value
regardless of true within-block order. This distorts anything relying on fine-grained timing
(message intensity, trade-sign autocorrelation).

Reconstructs plausible sub-block timestamps: given N events tied to one block timestamp and a
known span to the next distinct block timestamp, draws N unnormalized Exponential(1) inter-arrival
gaps, rescales them to sum exactly to the true span, and cumulative-sums to produce N strictly
increasing synthetic timestamps. This is the standard construction for the conditional
distribution of Poisson-process arrival times given a known count in a known interval (equivalent
to N i.i.d. Uniform(0, span) order statistics), so it does not assume anything not already implied
by treating order arrivals as a Poisson process. It only touches *within-block* timing: the
original event order (as given in the raw data) is preserved exactly, never reshuffled.

The last block in a file has no known next-block span; those events keep their original
(tied) timestamp rather than extrapolating one.
"""

import numpy as np
import pandas as pd


def reconstruct_subblock_timestamps(ts: np.ndarray, rng: np.random.Generator = None) -> np.ndarray:
    """
    ts: int64 array of nanosecond timestamps, in original (already-correct-order) row order.
    Returns a new int64 array, same length and same order, with within-block ties broken by
    synthetic sub-block timestamps. Rows already at a unique timestamp are returned unchanged.
    """
    if rng is None:
        rng = np.random.default_rng()

    n = len(ts)
    out = ts.copy()

    # Group boundaries: since ts is assumed sorted (or will be sorted by caller), find runs of
    # equal values and the span to the *next distinct* value.
    order = np.argsort(ts, kind='mergesort')
    ts_sorted = ts[order]

    unique_ts, first_idx, counts = np.unique(ts_sorted, return_index=True, return_counts=True)
    n_blocks = len(unique_ts)

    # Nanosecond epoch timestamps (~1.7e18) exceed float64's ~15-16 significant-digit precision,
    # so `unique_ts[b] + small_float_offset` silently rounds the offset away. Offsets (bounded by
    # the block span, at most ~1e8 ns) are computed in float64, rounded, then added as int64.
    synthetic_sorted = ts_sorted.copy()
    for b in range(n_blocks - 1):  # last block has no known next span; left untouched
        i0 = first_idx[b]
        cnt = counts[b]
        if cnt == 1:
            continue
        span = int(unique_ts[b + 1] - unique_ts[b])
        gaps = rng.exponential(scale=1.0, size=cnt)
        gaps = gaps / gaps.sum() * span
        offsets = np.cumsum(gaps) - gaps  # first event gets offset 0, strictly increasing after
        synthetic_sorted[i0:i0 + cnt] = unique_ts[b] + np.round(offsets).astype(np.int64)

    out[order] = synthetic_sorted
    return out
