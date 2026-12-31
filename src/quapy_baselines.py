"""
QuaPy aggregative baselines (CC, ACC, PACC, HDy, DyS, EMQ) on top of an
already-trained network.

The methods receive exactly what the network gives them -- no extra
calibration, no retraining, no held-out split:
  * calibration side : posteriors + true labels on the training set
                       (the same data EDM uses for its CM / histograms)
  * test side        : posteriors on the test set

HDy and DyS are binary in QuaPy; for K > 2 they are applied one-vs-all
(class c vs rest, positive prevalence kept, then L1-normalised), which is
what QuaPy's OneVsAllAggregative does.
"""
import os
import sys

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

QUAPY_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'QuaPy')
if QUAPY_DIR not in sys.path:
    sys.path.insert(0, QUAPY_DIR)

# QuaPy imports `abstention` only for EMQ re-calibration (BCTS/VS/...), which we
# never use (calib=None). If it is not installed, register a stub so the import works.
try:
    import abstention.calibration  # noqa: F401
except ImportError:
    import types
    _stub = types.ModuleType('abstention.calibration')
    for _n in ('NoBiasVectorScaling', 'TempScaling', 'VectorScaling'):
        setattr(_stub, _n, type(_n, (), {'__init__': lambda self, *a, **k: (_ for _ in ()).throw(
            ImportError("'abstention' not installed: EMQ calibration unavailable"))}))
    sys.modules['abstention'] = types.ModuleType('abstention')
    sys.modules['abstention.calibration'] = _stub

from quapy.method.aggregative import CC, ACC, PACC, EMQ, HDy, DyS  # noqa: E402

QUAPY_METHODS = ['cc', 'acc', 'pacc', 'hdy', 'dys', 'emq']


class PrefitClassifier(ClassifierMixin, BaseEstimator):
    """Stand-in for an already-trained sklearn classifier.

    QuaPy only needs `classes_` (and a fitted check) when we call
    aggregation_fit / aggregate directly with pre-computed predictions.
    """

    def __init__(self, n_classes=2):
        self.n_classes = n_classes
        self.classes_ = np.arange(n_classes)

    def fit(self, X, y):  # never called (fit_classifier=False)
        return self

    def predict(self, X):
        raise RuntimeError('PrefitClassifier: predictions must be passed in')

    def predict_proba(self, X):
        raise RuntimeError('PrefitClassifier: predictions must be passed in')

    def __sklearn_is_fitted__(self):
        return True


def _binary_post(P, c):
    """K-class posteriors -> 2-column [P(not c), P(c)]."""
    p = np.clip(P[:, c], 0.0, 1.0)
    return np.stack([1.0 - p, p], axis=1)


def _one_vs_all(make_quantifier, P_cal, y_cal, P_test, K):
    if K == 2:
        q = make_quantifier(PrefitClassifier(2))
        q.aggregation_fit(P_cal, y_cal)
        return np.asarray(q.aggregate(P_test), dtype=float)

    prevs = np.zeros(K)
    for c in range(K):
        yb = (y_cal == c).astype(int)
        if yb.min() == yb.max():  # class absent (or only class) in calibration set
            prevs[c] = float(np.mean(np.argmax(P_test, axis=1) == c))
            continue
        q = make_quantifier(PrefitClassifier(2))
        q.aggregation_fit(_binary_post(P_cal, c), yb)
        prevs[c] = q.aggregate(_binary_post(P_test, c))[1]
    s = prevs.sum()
    return prevs / s if s > 0 else np.full(K, 1.0 / K)


def run_quapy_methods(P_cal, y_cal, P_test, K, methods=QUAPY_METHODS, train_prior=None):
    """Return {method: estimated prevalence vector (sums to 1)}.

    P_cal  : (n_cal, K) posteriors on the calibration (training) set
    y_cal  : (n_cal,)   true labels of the calibration set
    P_test : (n_test, K) posteriors on the test set
    train_prior : class prior the network's posteriors reflect (EMQ's starting
                  point). Default: class proportions of y_cal. For a network
                  trained with a class-balanced sampler pass the uniform prior.
    A method that raises returns None instead of stopping the pipeline.
    """
    P_cal = np.asarray(P_cal, dtype=float)
    P_test = np.asarray(P_test, dtype=float)
    y_cal = np.asarray(y_cal, dtype=int)
    yhat_cal = P_cal.argmax(axis=1)
    yhat_test = P_test.argmax(axis=1)

    out = {}
    for m in methods:
        try:
            if m == 'cc':
                q = CC(PrefitClassifier(K), fit_classifier=False)
                est = q.aggregate(yhat_test)
            elif m == 'acc':
                q = ACC(PrefitClassifier(K), fit_classifier=False, val_split=None)
                q.aggregation_fit(yhat_cal, y_cal)
                est = q.aggregate(yhat_test)
            elif m == 'pacc':
                q = PACC(PrefitClassifier(K), fit_classifier=False, val_split=None)
                q.aggregation_fit(P_cal, y_cal)
                est = q.aggregate(P_test)
            elif m == 'emq':
                q = EMQ(PrefitClassifier(K), fit_classifier=False, val_split=None)  # calib=None
                q.train_prevalence = (np.asarray(train_prior, dtype=float) if train_prior is not None
                                      else np.bincount(y_cal, minlength=K) / len(y_cal))
                q.aggregation_fit(P_cal, y_cal)
                est = q.aggregate(P_test)
            elif m == 'hdy':
                est = _one_vs_all(lambda clf: HDy(clf, fit_classifier=False, val_split=None),
                                  P_cal, y_cal, P_test, K)
            elif m == 'dys':
                est = _one_vs_all(lambda clf: DyS(clf, fit_classifier=False, val_split=None),
                                  P_cal, y_cal, P_test, K)
            else:
                raise ValueError(f'unknown method {m}')
            out[m] = np.asarray(est, dtype=float)
        except Exception as e:  # keep the ablation running
            print(f'[quapy_baselines] {m} failed: {e}')
            out[m] = None
    return out
