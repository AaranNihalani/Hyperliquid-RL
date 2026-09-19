"""
Builds the tight-quoter datasets for one rolling fold (Report 02 Section 8): selection on the fold's TRAIN days only, then train and test
datasets and action scales.  python -m src.research.logged_offline.build_fold <fold> ...
  selection : tight_shares(train days) restricted to the Report 00 candidates; TIGHT25 keeps share >= 0.25, TIGHT10 share >= 0.10
  outputs   : selection/tight{25,10}_f<fold>.csv, data/v3/tight{25,10}_f<fold>_{train,test}_c300.npz, scales/tight{25,10}_f<fold>_p95.json
"""
import os, subprocess, sys
from pathlib import Path
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from src.research.logged_offline.selection import tight_shares, select_tight

D = REPO / 'experiments/logged_offline'
PY = sys.executable


def main():
    m = pd.read_parquet(REPO / 'data/processed/rolling_fold_manifest_v2.parquet')
    lab = pd.read_csv(REPO / 'data/processed/market_maker_candidate_labels.csv'); cand = set(zip(lab.address, lab.coin))
    for fold in map(int, sys.argv[1:]):
        g = m[m.fold_id == fold]; tr = sorted(g[g.split == 'train'].date.unique()); te = sorted(g[g.split != 'train'].date.unique())
        sh = tight_shares(tr); sh = sh[[k in cand for k in zip(sh.address, sh.coin)]]
        for name, thr in (('tight25', .25), ('tight10', .10)):
            sel = select_tight(tr, thr, shares=sh); tag = f'{name}_f{fold}'; sp = D / f'selection/{tag}.csv'; sel.to_csv(sp, index=False)
            print(fold, name, len(sel), sel.groupby('coin').size().to_dict(), flush=True)
            env = dict(os.environ, LO_SELECTION=str(sp))
            for split, days in (('train', tr), ('test', te)):
                out = D / f'data/v3/{tag}_{split}_c300.npz'
                subprocess.run([PY, '-m', 'src.research.logged_offline.build_dataset', '--variant', name, '--chunk-len', '300', '--days', *days, '--out', str(out)],
                               env=env, check=True, cwd=REPO, stdout=open(D / f'logs/build_{tag}_{split}.log', 'w'), stderr=subprocess.STDOUT)
            subprocess.run([PY, '-m', 'src.research.logged_offline.make_scales', str(D / f'data/v3/{tag}_train_c300.npz'), tag, '95'],
                           check=True, cwd=REPO, stdout=open(D / f'logs/scales_{tag}.log', 'w'), stderr=subprocess.STDOUT)


if __name__ == '__main__':
    main()
