"""
EDMN: quantification-aware network (CE + L_DM) followed by enhanced distribution matching.

For the 58 benchmark datasets the settings come from configs/datasets.json (network, T, eps, estimator bins /
distance / conditional joint histogram), chosen on training data only. For any other dataset a generic setting is
used; run tune.py first and pass --tuned for T / eps. Any setting can be overridden on the command line.

Estimators (--search; several may be given and are evaluated on the same trained networks):
  gradient      (default) joint-histogram EDM over the class posteriors, minimised by Adam on a softmax-parametrised
                mixture (bench_estimators.jedm_grad; scales with the number of classes; dm SE or HD)
  slsqp         same objective solved with scipy SLSQP (bench_estimators.jedm)
  neighborhood  original discrete neighbourhood search on the T_ij histograms (edm.py; any --dm)
Without --search the gradient search is used and reported as column `edmn`.

  python -m methods.edmn --dataset conc --rep 0
  python -m methods.edmn --dataset yeast --search slsqp gradient neighborhood
"""
import numpy as np

from methods import common
import edm
import edmn_tuned as ET
import bench_estimators


def hist_search(y_c, P_c, P_t, K, bins, dm):
    """Neighbourhood search: per-predicted-class EDM on the T_ij histograms built from the context set."""
    pred_c, mp_c = P_c.argmax(1), P_c.max(1)
    pred_t, mp_t = P_t.argmax(1), P_t.max(1)
    tr_hist, _ = edm.get_train_distributions(y_c, pred_c, mp_c, K, bins)
    te_hist, _ = edm.get_test_distributions(pred_t, mp_t, K, bins)
    norm_cm = edm.get_coeficient_matrix(y_c, pred_c, K)
    nb = ET.neighborhood_steps_for(K)
    best, bd = None, np.inf
    for ini in edm.get_init_solution(norm_cm, pred_t, K):   # two initial solutions, keep the better one
        est, d = edm.get_estimation(tr_hist, te_hist, K, nb, ini, dm)
        if d < bd:
            best, bd = est, d
    return np.sum(best, axis=0) / len(P_t)


def main():
    ap = common.base_parser(__doc__)
    common.add_network_args(ap)
    ap.add_argument('--search', nargs='+', choices=['gradient', 'neighborhood', 'slsqp'], default=None)
    ap.add_argument('--bins', type=int, default=None, help='slsqp / gradient: bins of the joint histogram')
    ap.add_argument('--hist_bins', type=int, default=None, help='neighborhood: bins of the T_ij histograms')
    ap.add_argument('--dm', default=None, help='distance: SE or HD for slsqp / gradient, any for neighborhood')
    ap.add_argument('--cond', action=common.argparse.BooleanOptionalAction, default=None,
                    help='slsqp / gradient: class-conditional joint histogram')
    ap.add_argument('--steps', type=int, default=300, help='gradient: Adam steps')
    ap.add_argument('--lr', type=float, default=0.1, help='gradient: Adam learning rate')
    a = ap.parse_args()
    labels = [f'edmn_{s}' for s in a.search] if a.search else ['edmn']

    def per_config(ds, X, y, K, split):
        b = common.resolve(a, ds)
        P_c, y_c, P_t = common.train_posteriors(ds, X, y, K, split, b, b.network == 'ldm')
        out = {}
        for s in (a.search or [b.search]):
            key = f'edmn_{s}' if a.search else 'edmn'
            if s == 'slsqp':
                out[key] = bench_estimators.jedm(y_c, P_c, P_t, K, b.bins, b.cond, True, b.dm)
            elif s == 'gradient':
                out[key] = bench_estimators.jedm_grad(y_c, P_c, P_t, K, b.bins, b.cond, True, b.dm, a.steps, a.lr)
            else:
                out[key] = hist_search(y_c, P_c, P_t, K, b.hist_bins, b.dm)
        return out

    common.run_method('edmn', a, labels, per_config)


if __name__ == '__main__':
    main()
