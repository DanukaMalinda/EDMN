"""
Baselines on the INPUT FEATURES (no network): ED, ReadMe, PWK, QT.
They use train_idx / test_idx of the shared configurations (sampling.iter_splits); features are standardised with training statistics.

  python -m methods.feature_baselines --dataset yeast --rep 0 --methods qt pwk
"""
import numpy as np
from sklearn.preprocessing import StandardScaler

from methods import common
import feature_quantifiers as FQ


def main():
    ap = common.base_parser(__doc__)
    ap.add_argument('--methods', nargs='+', default=list(FQ.METHODS), choices=list(FQ.METHODS))
    a = ap.parse_args()

    def per_config(ds, X, y, K, split):
        tr, te = split['train_idx'], split['test_idx']
        sc = StandardScaler().fit(X[tr])
        rng_seed = int(split['seed']) + a.seed
        out = {}
        for m in a.methods:
            try:
                out[m] = FQ.METHODS[m](sc.transform(X[tr]), y[tr], sc.transform(X[te]), K, np.random.default_rng(rng_seed))
            except Exception as e:
                print(f'  {m} failed: {e}', flush=True)
        return out

    common.run_method('features', a, a.methods, per_config)


if __name__ == '__main__':
    main()
