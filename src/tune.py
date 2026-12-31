"""
tune.py -- selection of the temperature T, label smoothing eps and (early-stopping) histogram bins of EDMN.

Leakage-free: for a few configurations spread over the whole experimental grid, the configuration's TRAINING part
is split fit/val (stratified); the network is trained on fit and scored by the EDM MAE on samples drawn from val at
the dataset's test prevalences. Test data (labels or inputs) is never used; L_DM sees the unlabelled val inputs.
The (T, eps, bins) with the lowest mean val MAE is written to results/tuned/tuned_<dataset>.json and is read by
`python -m methods.edmn ... --tuned <file>` (and methods.posterior_baselines).

  python tune.py --dataset yeast
  python tune.py --dataset yeast --temps 1 2 3 --epsilons 0 0.025 --bins_list 20 30 --network ldm
"""
import argparse
import itertools
import json
import os
import time

import numpy as np
import torch

import sampling
import edmn_tuned as ET
from methods.common import standardise

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--dataset', required=True)
ap.add_argument('--network', choices=['ldm', 'noldm'], default='ldm', help='tune the network used later: CE+L_DM or CE only')
ap.add_argument('--dm', default='JD', help='distance of the early-stopping EDM and of L_DM')
ap.add_argument('--temps', type=float, nargs='+', default=[1.0, 1.5, 2.0, 3.0])
ap.add_argument('--epsilons', type=float, nargs='+', default=[0.0, 0.01, 0.025, 0.05])
ap.add_argument('--bins_list', type=int, nargs='+', default=[30])
ap.add_argument('--n_tune_configs', type=int, default=6, help='configurations used for tuning, spread over the grid')
ap.add_argument('--rep', type=int, default=0)
ap.add_argument('--val_frac', type=float, default=0.2)
ap.add_argument('--epochs', type=int, default=150)
ap.add_argument('--warmup', type=int, default=20)
ap.add_argument('--patience', type=int, default=30)
ap.add_argument('--lr', type=float, default=1e-3)
ap.add_argument('--batch_size', type=int, default=256)
ap.add_argument('--out', default=None, help='output JSON (default results/tuned/tuned_<dataset>.json)')
args = ap.parse_args()
device = 'cuda' if torch.cuda.is_available() else 'cpu'


def main():
    X, y, K = sampling.load_dataset(args.dataset)
    configs = list(sampling.iter_splits(y, K, args.rep))
    pick = np.unique(np.linspace(0, len(configs) - 1, args.n_tune_configs).round().astype(int))
    tune = [configs[i] for i in pick]
    print(f'{args.dataset} K={K} device={device} | tuning on configurations {[int(c["cid"]) for c in tune]} | '
          f'grid T={args.temps} eps={args.epsilons} bins={args.bins_list}', flush=True)

    prepared = []                                           # same fit/val split for every grid point
    for c in tune:
        tr = c['train_idx']
        f_i, v_i = sampling.stratified_split(y[tr], args.val_frac, seed=int(c['cid']))
        Xs = standardise(X, tr[f_i])                        # fit-set statistics only
        samples = ET.make_val_samples(y[tr][v_i], sampling.test_prev[K], seed=int(c['cid']))
        prepared.append((int(c['cid']), Xs[tr[f_i]], y[tr][f_i], Xs[tr[v_i]], y[tr][v_i], samples))

    results, t0 = {}, time.time()
    combos = list(itertools.product(args.temps, args.epsilons))
    for k, (T, eps) in enumerate(combos, 1):
        for cid, Xf, yf, Xv, yv, samples in prepared:
            best, _ = ET.train_edmn_tuned(
                args.dataset, Xf, yf, Xv, yv, Xv, K, temperature=T, epsilon=eps, bins_list=args.bins_list,
                dm=args.dm, device=device, epochs=args.epochs, warmup=args.warmup, patience=args.patience,
                lr=args.lr, batch_size=args.batch_size, seed=cid, val_samples=samples,
                use_edm_loss=(args.network == 'ldm'))
            for b in args.bins_list:
                results.setdefault((T, eps, b), []).append(best[b][0])
        print(f'[{k}/{len(combos)}] T={T} eps={eps}: ' +
              '  '.join(f'b{b}={np.mean(results[(T, eps, b)]):.4f}' for b in args.bins_list) +
              f'  ({(time.time() - t0) / 60:.1f} min)', flush=True)

    grid = sorted((float(np.mean(v)), T, e, b) for (T, e, b), v in results.items())
    m, T, e, b = grid[0]
    out = {'dataset': args.dataset, 'K': K, 'network': args.network, 'dm': args.dm,
           'best': {'temperature': T, 'epsilon': e, 'bins': b, 'val_edm_mae': m},
           'tuned_on_configs': [c[0] for c in prepared],
           'protocol': 'fit/val split of each configuration training part; test data never used',
           'settings': vars(args),
           'grid': [{'temperature': T_, 'epsilon': e_, 'bins': b_, 'val_edm_mae': m_} for m_, T_, e_, b_ in grid]}
    path = args.out or os.path.join(sampling.ROOT, 'results', 'tuned', f'tuned_{args.dataset}.json')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(out, open(path, 'w'), indent=2)
    print(f'\nBEST: T={T} eps={e} bins={b} val EDM MAE={m:.4f}\nSaved {path}', flush=True)


if __name__ == '__main__':
    main()
