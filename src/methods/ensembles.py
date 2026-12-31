"""
SCMQ: single-classifier multi-quantifier ensemble (Donyavi et al., MC-SQ / MC-MQ). One network, the same architecture and
training as EDMN and the other baselines, is trained so that the comparison is like for like (the multi-classifier MC-MQ is
not used); EMQ, GAC, GPAC and FM are fitted on its posteriors and their estimates are merged with the median.
The members are reported next to the ensemble (`scmq`).

  python -m methods.ensembles --dataset yeast --rep 0
  python -m methods.ensembles --dataset yeast --network ldm --merge mean
"""
import numpy as np

from methods import common
import ensemble_quantifiers as EQ


def main():
    ap = common.base_parser(__doc__)
    common.add_network_args(ap)
    ap.add_argument('--members', nargs='+', default=EQ.MEMBERS, choices=EQ.MEMBERS)
    ap.add_argument('--merge', choices=['median', 'mean'], default='median')
    a = ap.parse_args()
    net = a.network or 'noldm'
    labels = [f'{m}_{net}' for m in ['scmq'] + a.members]

    def per_config(ds, X, y, K, split):
        b = common.resolve(a, ds)
        b.network = net
        P_c, y_c, P_t = common.train_posteriors(ds, X, y, K, split, b, net == 'ldm')
        est = EQ.scmq(P_c, y_c, P_t, K, a.members, a.merge)
        return {f'{m}_{net}': v for m, v in est.items()}

    common.run_method(f'ensemble_{net}', a, labels, per_config)


if __name__ == '__main__':
    main()
