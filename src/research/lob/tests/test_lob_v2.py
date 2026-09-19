import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from src.research.time_travel.data_builder import Book, SZ_SCALE
from src.research.lob.lob_reconstruction_v2 import run_stream, N_LEVELS

S = int(SZ_SCALE)
def go(rows, n=3, tick_ns=10, start=10):
    return run_stream([rows], Book(1.0), 1.0, tick_ns, start, n)

def test_basic_levels_and_aggregation():
    rows = [(1, 1, 'B', 100, 0, 2 * S), (2, 2, 'B', 100, 0, 3 * S), (3, 3, 'A', 102, 0, S)]
    o = go(rows, n=1)
    assert o[0, 0] == 100 and o[0, 1] == 5 and o[0, 20] == 102 and o[0, 21] == 1
    assert np.isnan(o[0, 2])

def test_update_remove_and_oid_reuse():
    rows = [(1, 1, 'B', 100, 0, 2 * S), (2, 1, 'B', 100, 1, S), (3, 1, 'B', 100, 2, 0),
            (4, 5, 'B', 99, 0, S), (5, 5, 'B', 98, 0, 4 * S)]  # oid 5 reused: old 99 entry dropped
    o = go(rows, n=1, tick_ns=100)
    assert o[0, 0] == 98 and o[0, 1] == 4 and np.isnan(o[0, 2])

def test_uncross_removes_stale():
    rows = [(1, 1, 'A', 100, 0, S), (2, 2, 'B', 101, 0, S)]  # bid at 101 crosses stale ask 100
    o = go(rows, n=1, tick_ns=100)
    assert o[0, 0] == 101 and np.isnan(o[0, 20])

def test_no_lookahead():
    rows = [(5, 1, 'B', 100, 0, S), (25, 2, 'B', 101, 0, S)]
    o = go(rows, n=3, tick_ns=10, start=10)   # ticks at 10, 20, 30
    assert o[0, 0] == 100 and o[1, 0] == 100 and o[2, 0] == 101
    o = go([(10, 1, 'B', 100, 0, S)], n=1, tick_ns=10, start=10)   # row at exactly T is included
    assert o[0, 0] == 100

def test_ten_levels_cap_and_order():
    rows = [(1, i, 'B', 100 - i, 0, S) for i in range(15)] + [(1, 100 + i, 'A', 200 + i, 0, S) for i in range(15)]
    o = go(rows, n=1, tick_ns=100)
    assert list(o[0, 0:2 * N_LEVELS:2]) == [100 - i for i in range(10)]
    assert list(o[0, 2 * N_LEVELS::2]) == [200 + i for i in range(10)]
