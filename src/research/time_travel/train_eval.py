"""Train N agents per (train dynamics, train day) and test each on every test day under both
dynamics -> the 4 train/test combinations of the paper's Table 1.

Days are loaded once in the parent and shared copy-on-write with forked workers.
One json per (train_mode, train_day, agent) under <out>/tasks/ (resumable, partial results
are directly aggregable).
"""
import argparse, json, os, sys, time
from pathlib import Path
import multiprocessing as mp
import numpy as np

from .timeindex import Day
from .agent import init_Q, run_episode, EPS0
from .data_builder import EVENT_DIR, LOT, TICK

REPO = Path(__file__).resolve().parents[3]
DAYS = {}
CFG = {}


def task_path(out, mode, day, agent):
    return Path(out) / 'tasks' / f'{mode}_{day}_{agent:03d}.json'


def run_task(task):
    mode, day, agent, day_idx = task
    c = CFG
    out = task_path(c['out'], mode, day, agent)
    if out.exists():
        return str(out), 0.0
    t0 = time.time()
    Q = init_Q(1000 * day_idx + agent)
    seed = 7919 * day_idx + agent
    tr, eps = run_episode(DAYS[day], Q, mode, c['train_updates'], seed, latency_s=c['latency'])
    Q_train = Q.copy()
    res = dict(train_mode=mode, train_day=day, agent=agent, train=tr, Q=Q_train.tolist(), eps_end=eps, tests=[])
    for td in c['test_days']:
        for tmode in ('jump', 'seq'):
            Qt = Q_train.copy()
            n_test = c['test_updates'] or int(86400 / c['latency'])
            st, _ = run_episode(DAYS[td], Qt, tmode, n_test, seed + 104729, eps=eps, latency_s=c['latency'])
            st['test_day'] = td; st['test_mode'] = tmode
            res['tests'].append(st)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix('.tmp')
    tmp.write_text(json.dumps(res))
    os.replace(tmp, out)
    return str(out), time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--coin', default='BTC')
    ap.add_argument('--train-days', default='2025-12-08,2025-12-09,2025-12-10')
    ap.add_argument('--test-days', default='2025-12-08,2025-12-09,2025-12-10,2025-12-11')
    ap.add_argument('--n-agents', type=int, default=48)
    ap.add_argument('--train-updates', type=int, default=15000)
    ap.add_argument('--test-updates', type=int, default=0, help='0 = whole day')
    ap.add_argument('--latency', type=float, default=1.0, help='agent latency l in seconds')
    ap.add_argument('--modes', default='jump,seq')
    ap.add_argument('--workers', type=int, default=24)
    ap.add_argument('--out', required=True)
    ap.add_argument('--events-tag', default='')
    ap.add_argument('--max-tasks', type=int, default=0)
    a = ap.parse_args()
    train_days = a.train_days.split(','); test_days = a.test_days.split(',')
    Path(a.out).mkdir(parents=True, exist_ok=True)
    CFG.update(out=a.out, train_updates=a.train_updates, test_updates=a.test_updates,
               latency=a.latency, test_days=test_days)
    (Path(a.out) / 'config.json').write_text(json.dumps(vars(a), indent=1))
    t0 = time.time()
    for d in sorted(set(train_days) | set(test_days)):
        DAYS[d] = Day.load(EVENT_DIR / f'{d}_{a.coin}{a.events_tag}.npz', lot=LOT[a.coin], l_max_s=max(5.0, 3 * a.latency))
        print(f'[{time.strftime("%H:%M:%S")}] loaded {d}: {DAYS[d].N:,} events '
              f'(dropped {DAYS[d].n_dropped:,} invalid), groups={len(DAYS[d].groups)}, {time.time()-t0:.0f}s', flush=True)
    tasks = [(m, d, ag, train_days.index(d)) for ag in range(a.n_agents) for d in train_days for m in a.modes.split(',')]
    if a.max_tasks:
        tasks = tasks[:a.max_tasks]
    todo = [t for t in tasks if not task_path(a.out, t[0], t[1], t[2]).exists()]
    print(f'{len(tasks)} tasks, {len(todo)} to do, {a.workers} workers', flush=True)
    t1 = time.time(); done = 0; busy = 0.0
    with mp.get_context('fork').Pool(a.workers) as pool:
        for p, dt in pool.imap_unordered(run_task, todo):
            done += 1; busy += dt
            el = time.time() - t1
            print(f'[{time.strftime("%H:%M:%S")}] {done}/{len(todo)} done ({Path(p).name}, {dt:.0f}s) '
                  f'elapsed {el/60:.1f}m ETA {(len(todo)-done)*el/done/60:.1f}m', flush=True)
    print('ALL DONE', flush=True)


if __name__ == '__main__':
    main()
