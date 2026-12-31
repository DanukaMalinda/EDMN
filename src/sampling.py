"""
sampling.py -- the ONLY place where train / test data are drawn.

`iter_splits(y, K, rep)` enumerates the experimental configurations (train/test ratio x train prevalence x
test prevalence), draws them with `synthetic_draw` (seed 11 + rep) and splits each training part 80/20 into
fit / ctx. Nothing is written to disk: the draw is deterministic, so every method that calls it with the same
dataset and rep sees exactly the same data.
"""
import math
import os

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

MULTICLASS = ('beans bike blog conc contra diam drugs ener fifa gasd gest hars news nurse optd pend rice thrm '
              'turk vgame wine yeast').split()
BINARY = ('boone dota_b blog_b diam_b adult news_b avila cond_b ener_b magic occup bike_b fifa_b nurse_b phish '
          'grid_b mush yeast_b musk wine_b vgame_b thrm_b turk_b spam_b craft_b ads drugs_b cars_b contra_b '
          'flare_b alco music conc_b study_b bc_cont cappl').split()

# ------------------------------------------------------------------ prevalence tables
train_prev = {
    2: [[0.1, 0.9], [0.3, 0.7], [0.5, 0.5], [0.7, 0.3], [0.9, 0.1]],
    3: [[0.2, 0.5, 0.3], [0.05, 0.8, 0.15], [0.35, 0.3, 0.35]],
    4: [[0.5, 0.3, 0.1, 0.1], [0.7, 0.1, 0.1, 0.1], [0.25, 0.25, 0.25, 0.25]],
    5: [[0.2, 0.15, 0.35, 0.1, 0.2], [0.35, 0.25, 0.15, 0.15, 0.1], [0.2, 0.2, 0.2, 0.2, 0.2]],
    6: [[0.1, 0.2, 0.1, 0.1, 0.25, 0.25], [0.05, 0.1, 0.3, 0.4, 0.1, 0.05], [0.17, 0.17, 0.16, 0.17, 0.17, 0.16]],
    7: [[0.2, 0.3, 0.2, 0.15, 0.05, 0.05, 0.05], [0.05, 0.1, 0.05, 0.05, 0.25, 0.3, 0.2],
        [0.15, 0.14, 0.14, 0.15, 0.14, 0.14, 0.14]],
    10: [[0.05, 0.2, 0.05, 0.1, 0.05, 0.25, 0.05, 0.05, 0.1, 0.1],
         [0.15, 0.05, 0.2, 0.05, 0.1, 0.05, 0.2, 0.1, 0.05, 0.05],
         [0.1] * 10]}
test_prev = {
    2: [[0.1, 0.9], [0.2, 0.8], [0.3, 0.7], [0.4, 0.6], [0.5, 0.5], [0.6, 0.4], [0.7, 0.3], [0.8, 0.2], [0.9, 0.1]],
    3: [[0.1, 0.7, 0.2], [0.55, 0.1, 0.35], [0.35, 0.55, 0.1], [0.4, 0.25, 0.35], [0.0, 0.05, 0.95]],
    4: [[0.65, 0.25, 0.05, 0.05], [0.2, 0.25, 0.3, 0.25], [0.45, 0.15, 0.2, 0.2], [0.2, 0.0, 0.0, 0.8],
        [0.3, 0.25, 0.35, 0.1]],
    5: [[0.15, 0.1, 0.65, 0.1, 0], [0.45, 0.1, 0.3, 0.05, 0.1], [0.2, 0.25, 0.25, 0.1, 0.2],
        [0.35, 0.05, 0.05, 0.05, 0.5], [0.05, 0.25, 0.15, 0.15, 0.4]],
    6: [[0.15, 0.1, 0.55, 0.1, 0.0, 0.1], [0.4, 0.1, 0.25, 0.05, 0.1, 0.1], [0.2, 0.2, 0.2, 0.1, 0.2, 0.1],
        [0.35, 0.05, 0.05, 0.05, 0.05, 0.45], [0.05, 0.25, 0.15, 0.15, 0.1, 0.3]],
    7: [[0.1, 0.1, 0.1, 0.5, 0.1, 0.0, 0.1], [0.4, 0.1, 0.2, 0.05, 0.1, 0.1, 0.05],
        [0.15, 0.2, 0.15, 0.1, 0.2, 0.1, 0.1], [0.3, 0.05, 0.05, 0.05, 0.05, 0.05, 0.45],
        [0.05, 0.25, 0.1, 0.15, 0.1, 0.3, 0.05]],
    10: [[0.1, 0.2, 0.1, 0.1, 0.2, 0.1, 0, 0.1, 0.05, 0.05],
         [0.2, 0.05, 0.15, 0.05, 0.1, 0.15, 0.05, 0.05, 0.1, 0.1],
         [0, 0.1, 0.05, 0.1, 0.05, 0.1, 0.1, 0.15, 0.15, 0.2],
         [0.05, 0.05, 0.05, 0.35, 0.15, 0.05, 0, 0.1, 0.1, 0.1],
         [0.05, 0.1, 0.1, 0.15, 0.1, 0.15, 0.05, 0.1, 0.1, 0.1]]}
train_test_ratios = [np.array(d) for d in [[0.9, 0.1], [0.3, 0.7], [0.5, 0.5], [0.7, 0.3]]]


# ------------------------------------------------------------------ drawing
def get_draw_size(y_cts, dt, train_distr, test_distr, C):
    constraints = [C] + [y_cts[i] / (dt[0] * train_distr[i] + dt[1] * test_distr[i]) for i in range(len(y_cts))]
    return np.floor(min(constraints))


def synthetic_draw(n_y, n_classes, y_cts, y_idx, dt, train_distr, test_distr, seed):
    for d in (dt, train_distr, test_distr):
        if not math.isclose(np.sum(d), 1.0):
            raise ValueError('proportions do not sum to 1')
    n = get_draw_size(y_cts, dt, train_distr, test_distr, n_y)
    train_cts = (n * dt[0] * train_distr).astype(int)
    if min(train_cts) == 0:
        raise ValueError('a class would be missing in training')
    test_cts = (n * dt[1] * test_distr).astype(int)
    np.random.seed(seed)
    train_list = [np.random.choice(y_idx[i], size=train_cts[i], replace=False) for i in range(n_classes)]
    rem = [np.setdiff1d(y_idx[i], train_list[i]) for i in range(n_classes)]
    test_list = [np.random.choice(rem[i], size=test_cts[i], replace=False) if len(rem[i]) > 0 else []
                 for i in range(n_classes)]
    return np.concatenate(train_list), np.concatenate(test_list).astype(int)


def stratified_split(y, val_frac=0.2, seed=0):
    """-> (fit, val) indices into y, stratified by class."""
    rng = np.random.RandomState(seed)
    fit_idx, val_idx = [], []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n_val = int(round(len(idx) * val_frac))
        n_val = min(max(n_val, 1), len(idx) - 1) if len(idx) > 1 else 0
        val_idx.append(idx[:n_val])
        fit_idx.append(idx[n_val:])
    return np.concatenate(fit_idx), np.concatenate(val_idx)


# ------------------------------------------------------------------ dataset + splits (in memory)
def load_dataset(dataset):
    """-> X (float32), y (int, relabelled 0..K-1), K."""
    import io, contextlib
    import data_loader
    with contextlib.redirect_stdout(io.StringIO()):
        X, y = data_loader.load_data(dataset)
    labels = np.unique(y)
    return np.asarray(X, dtype=np.float32), np.searchsorted(labels, y).astype(int), len(labels)


def iter_splits(y, K, rep=0, val_frac=0.2, skip=(), only=None):
    """Yield one dict per experimental configuration, drawn on the fly (nothing is written to disk).

    cid, dt, train_prev, test_prev, seed
    train_idx, test_idx   indices into the dataset
    fit_idx, ctx_idx      stratified 80/20 split of train_idx (fit: network training; ctx: early stopping
                          and context of the quantifiers)
    Deterministic: seed 11 + rep for the draw, cid + 1000*rep for the fit/ctx split, so every method that
    calls this with the same (y, rep) receives exactly the same data. Configurations in `skip`, or not in
    `only`, are not drawn but still counted, so ids are stable.
    """
    if K not in train_prev:
        raise ValueError(f'no prevalence table for K={K}')
    y_idx = [np.where(y == c)[0] for c in range(K)]
    y_cts = np.array([len(i) for i in y_idx])
    cid = 0
    for dt in train_test_ratios:
        for tr in np.array(train_prev[K]):
            for te in np.array(test_prev[K]):
                cid += 1
                if cid in skip or (only and cid not in only):
                    continue
                try:
                    tr_idx, te_idx = synthetic_draw(len(y), K, y_cts, y_idx, dt, tr, te, 11 + rep)
                except Exception:
                    continue
                seed = cid + 1000 * rep
                f_i, c_i = stratified_split(y[tr_idx], val_frac, seed=seed)
                yield dict(cid=cid, dt=dt, train_prev=tr, test_prev=te, seed=seed, train_idx=tr_idx,
                           test_idx=te_idx, fit_idx=tr_idx[f_i], ctx_idx=tr_idx[c_i])
