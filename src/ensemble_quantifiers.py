"""
Aggregative quantifiers used as members of the multi-quantifier ensembles of Donyavi et al. (MC-SQ / MC-MQ), and the
SCMQ ensemble itself (one classifier, several quantifiers, median merge).

  gac   generalized adjusted count: hard confusion matrix, least-squares fit on the simplex
  gpac  generalized probabilistic adjusted count: soft confusion matrix, least-squares fit on the simplex
  fm    Friedman's method: indicator (score > class prior) confusion matrix, least-squares fit on the simplex
  emq   expectation maximisation (QuaPy)

All take the posteriors / labels of the context set and the posteriors of the test set and return a prevalence vector.
"""
import numpy as np

from feature_quantifiers import _simplex_min


def _fit(A, b, K):
    return _simplex_min(lambda p: float(np.sum((A @ p - b) ** 2)), K)


def _col_norm(M):
    s = M.sum(0, keepdims=True)
    return M / np.where(s > 0, s, 1.0)


def gac(P_c, y_c, P_t, K):
    cm = np.zeros((K, K))
    np.add.at(cm, (P_c.argmax(1), y_c), 1)                  # cm[pred, true]
    q = np.bincount(P_t.argmax(1), minlength=K) / len(P_t)
    return _fit(_col_norm(cm), q, K)


def gpac(P_c, y_c, P_t, K):
    cm = np.zeros((K, K))
    for i in range(K):
        if (y_c == i).any():
            cm[:, i] = P_c[y_c == i].sum(0)
    q = P_t.sum(0)
    return _fit(_col_norm(cm), q / q.sum(), K)


def fm(P_c, y_c, P_t, K):
    cts = np.maximum(np.bincount(y_c, minlength=K), 1)
    prior = np.bincount(y_c, minlength=K) / len(y_c)
    cm = np.zeros((K, K))
    for i in range(K):
        cm[:, i] = (P_c[y_c == i] > prior).sum(0) / cts[i]
    q = (P_t > prior).sum(0) / len(P_t)
    return _fit(cm, q, K)


MEMBERS = ['emq', 'gac', 'gpac', 'fm']


def scmq(P_c, y_c, P_t, K, members=MEMBERS, merge='median', train_prior=None):
    """-> dict with every member's estimate and the merged SCMQ estimate."""
    import quapy_baselines as QB
    est = {}
    if 'emq' in members:
        est['emq'] = QB.run_quapy_methods(P_c, y_c, P_t, K, methods=['emq'],
                                          train_prior=np.ones(K) / K if train_prior is None else train_prior)['emq']
    for m, f in (('gac', gac), ('gpac', gpac), ('fm', fm)):
        if m in members:
            est[m] = f(P_c, y_c, P_t, K)
    E = np.array([np.asarray(v, float) for v in est.values() if v is not None])
    p = np.median(E, 0) if merge == 'median' else E.mean(0)
    est['scmq'] = p / p.sum() if p.sum() > 0 else np.ones(K) / K
    return est
