"""
Baselines that only need a classifier's posteriors: CC, ACC, PACC, HDy, DyS, EMQ (QuaPy).
The network (CE only by default) is trained like EDMN's, so the comparison is on the same footing: T / eps come from
configs/datasets.json or --tuned, and the context is cross-fitted (--context crossfit).

  python -m methods.posterior_baselines --dataset yeast --rep 0
"""
import numpy as np

from methods import common
import quapy_baselines as QB


def main():
    ap = common.base_parser(__doc__)
    common.add_network_args(ap)
    ap.add_argument('--methods', nargs='+', default=QB.QUAPY_METHODS, choices=QB.QUAPY_METHODS)
    a = ap.parse_args()
    net = a.network or 'noldm'
    labels = [f'{m}_{net}' for m in a.methods]

    def per_config(ds, X, y, K, split):
        b = common.resolve(a, ds)
        b.network = net                                     # baselines default to the CE-only network
        P_c, y_c, P_t = common.train_posteriors(ds, X, y, K, split, b, net == 'ldm')
        est = QB.run_quapy_methods(P_c, y_c, P_t, K, methods=a.methods, train_prior=np.ones(K) / K)
        return {f'{m}_{net}': v for m, v in est.items()}

    common.run_method(f'posterior_{net}', a, labels, per_config)


if __name__ == '__main__':
    main()
