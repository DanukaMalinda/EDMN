"""
Tables from results/<method>/rep<r>/<dataset>.csv written by the methods.

For every dataset: mean MAE (and NKLD) over all configurations and repetitions, one column per estimator
(<method>:<label>), plus the mean over datasets and the number of datasets where each column is best.
Only datasets present for ALL selected columns enter the mean and the win count.

  python evaluate.py                       # all methods found under results/
  python evaluate.py --methods edmn_ldm features --metric nkld
"""
import argparse
import glob
import os

import pandas as pd

import sampling

ap = argparse.ArgumentParser()
ap.add_argument('--results', default=os.path.join(sampling.ROOT, 'results'))
ap.add_argument('--methods', nargs='+', default=None, help='folders under results/ (default: all)')
ap.add_argument('--metric', choices=['mae', 'nkld'], default='mae')
ap.add_argument('--out', default=None, help='optional CSV path; by default the table is only printed')
a = ap.parse_args()

cols = {}
for method in sorted(os.listdir(a.results)):
    if not os.path.isdir(os.path.join(a.results, method)) or (a.methods and method not in a.methods):
        continue
    for f in glob.glob(f'{a.results}/{method}/rep*/*.csv'):
        ds = os.path.splitext(os.path.basename(f))[0]
        d = pd.read_csv(f)
        for c in d.columns:
            if c.startswith(a.metric + '_'):
                v = pd.to_numeric(d[c], errors='coerce').dropna()
                if len(v):
                    cols.setdefault(f'{method}:{c[len(a.metric) + 1:]}', {}).setdefault(ds, []).extend(v.tolist())
if not cols:
    raise SystemExit(f'no result files found under {a.results}')
t = pd.DataFrame({c: {ds: sum(v) / len(v) for ds, v in per.items()} for c, per in cols.items()}).sort_index()
full = t.dropna()
t.loc['MEAN (common datasets)'] = full.mean()
t.loc['#datasets best'] = full.idxmin(axis=1).value_counts().reindex(t.columns).fillna(0).astype(int)
t.loc['#datasets'] = full.shape[0]
print(t.round(4).to_string())
if a.out:
    t.round(4).to_csv(a.out)
    print(f'\n-> {a.out}')
