"""Feature-based (classifier-free or own-classifier) quantifiers used in Schumacher et al. (2021) / paper Tables 6-7:
ED (Kawakubo et al. 2016, energy distance on features = EDX), ReadMe (Hopkins & King 2010),
PWK (Barranquero et al. 2013, proportion-weighted kNN + AC), QT (Milli et al. 2013, quantification forest).

Ports (numpy/scipy only, no cvxpy/quadprog needed):
  * ED     : quantificationlib.multiclass.energy.EDX (same objective, solved on the simplex with SLSQP).
             Average distances are estimated on random subsamples (<= ED_CAP points per class / test bag);
             these are unbiased estimates of the same mean distances, needed for the 100k-sample datasets.
  * ReadMe : quapy 0.2.3 ReadMe(prob_model='full', bagging_range=15, bagging_trials=300). Features binarised at the
             training median (ReadMe needs binary features). Point estimate only, so the bootstrap loop (used solely
             for confidence regions) is dropped. lsq_linear restricted to observed patterns (identical solution:
             all-zero rows do not change the least-squares problem).
  * PWK    : quantificationlib.multiclass.knn.PWKQuantifier: kNN (k=10) with class weights 1 - n_c/N, AC correction
             with an L1 fit on the simplex. The training confusion matrix uses leave-one-out neighbours (the library
             predicts the training points with themselves as a neighbour, which biases the matrix towards identity).
  * QT     : forest of quantification trees (Milli et al. 2013), multiclass criterion. A split is scored by
             (sum_c |FP_c - FN_c|) * (FP + FN) of the majority-labelled children (quantification error x
             classification error). Bagging + sqrt(d) features per split, min_samples_leaf=5. Prevalence = CC on
             the forest's majority vote.
All take standardised features (scaler fit on the training set) and return a prevalence vector of length K.
"""
import numpy as np
from scipy.optimize import lsq_linear, linprog, minimize
from sklearn.neighbors import NearestNeighbors

ED_CAP = 3000


def _simplex_min(f, K, x0=None):
    x0 = np.ones(K) / K if x0 is None else x0
    r = minimize(f, x0, method='SLSQP', bounds=[(0, 1)] * K,
                 constraints=({'type': 'eq', 'fun': lambda p: p.sum() - 1},), options={'ftol': 1e-10, 'maxiter': 500})
    p = np.clip(r.x, 0, None)
    return p / p.sum() if p.sum() > 0 else np.ones(K) / K


# ------------------------------------------------------------------ ED
def _mean_dist(A, B, chunk=2048):
    s = 0.0
    bb = (B ** 2).sum(1)
    for i in range(0, len(A), chunk):
        a = A[i:i + chunk]
        d2 = (a ** 2).sum(1)[:, None] + bb[None, :] - 2 * a @ B.T
        s += np.sqrt(np.clip(d2, 0, None)).sum()
    return s / (len(A) * len(B))


def ed(Xtr, ytr, Xte, K, rng):
    cls = [Xtr[ytr == c] for c in range(K)]
    cls = [c[rng.choice(len(c), ED_CAP, replace=False)] if len(c) > ED_CAP else c for c in cls]
    T = Xte[rng.choice(len(Xte), ED_CAP, replace=False)] if len(Xte) > ED_CAP else Xte
    present = [c for c in range(K) if len(cls[c])]
    Kd = np.zeros((K, K))
    for i in present:
        for j in present:
            if j >= i:
                Kd[i, j] = Kd[j, i] = _mean_dist(cls[i], cls[j])
    a = np.array([_mean_dist(T, cls[c]) if len(cls[c]) else 0.0 for c in range(K)])
    m = len(present)
    Kp, ap = Kd[np.ix_(present, present)], a[present]
    p = _simplex_min(lambda q: 2 * q @ ap - q @ Kp @ q, m)  # energy distance between test and mixture (+const)
    out = np.zeros(K); out[present] = p
    return out


# ------------------------------------------------------------------ ReadMe
def readme(Xtr, ytr, Xte, K, rng, bagging_trials=300, bagging_range=15):
    med = np.median(Xtr, axis=0)
    Btr, Bte = (Xtr > med).astype(np.int64), (Xte > med).astype(np.int64)
    keep = np.where(Btr.std(0) > 0)[0]  # constant binarised features carry no information
    if len(keep) == 0:
        return np.bincount(ytr, minlength=K) / len(ytr)
    Btr, Bte = Btr[:, keep], Bte[:, keep]
    nf = Btr.shape[1]; r = min(bagging_range, nf)
    trials = bagging_trials if nf > r else 1
    present = [c for c in range(K) if (ytr == c).any()]
    ests = []
    for _ in range(trials):
        f = rng.choice(nf, r, replace=False)
        w = (1 << np.arange(r)).astype(np.int64)
        ctr, cte = Btr[:, f] @ w, Bte[:, f] @ w
        pats, inv = np.unique(np.concatenate([ctr, cte]), return_inverse=True)
        itr, ite = inv[:len(ctr)], inv[len(ctr):]
        A = np.stack([np.bincount(itr[ytr == c], minlength=len(pats)) / (ytr == c).sum() for c in present], 1)
        b = np.bincount(ite, minlength=len(pats)) / len(ite)
        q = np.maximum(lsq_linear(A, b, bounds=(0, 1)).x, 0)
        ests.append(q / q.sum() if q.sum() > 0 else np.ones(len(present)) / len(present))
    out = np.zeros(K); out[present] = np.mean(ests, 0)
    return out


# ------------------------------------------------------------------ PWK
def _solve_l1(CM, q, K):
    """min ||CM^T p - q||_1 s.t. p in simplex  (LP with slack t)."""
    c = np.concatenate([np.zeros(K), np.ones(K)])
    A = CM.T
    A_ub = np.block([[A, -np.eye(K)], [-A, -np.eye(K)]])
    b_ub = np.concatenate([q, -q])
    A_eq = np.concatenate([np.ones(K), np.zeros(K)])[None]
    r = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=[1], bounds=[(0, 1)] * K + [(0, None)] * K, method='highs')
    return r.x[:K] if r.success else q


def pwk(Xtr, ytr, Xte, K, rng, k=10):
    n = len(ytr)
    wcls = 1 - np.bincount(ytr, minlength=K) / n
    kk = min(k, n - 1)
    nn = NearestNeighbors(n_neighbors=kk + 1).fit(Xtr)

    def vote(idx):
        lab = ytr[idx]; S = np.zeros((len(idx), K))
        for c in range(K):
            S[:, c] = ((lab == c) * wcls[c]).sum(1)
        return S.argmax(1)

    _, itr = nn.kneighbors(Xtr, kk + 1)
    # leave-one-out: drop the point itself (or, with duplicates, the first neighbour)
    self_pos = (itr == np.arange(n)[:, None])
    drop = np.where(self_pos.any(1), self_pos.argmax(1), 0)
    mask = np.ones_like(itr, bool); mask[np.arange(n), drop] = False
    pr_tr = vote(itr[mask].reshape(n, kk))
    _, ite = nn.kneighbors(Xte, kk)
    pr_te = vote(ite)
    CM = np.zeros((K, K))
    for c in range(K):
        if (ytr == c).any():
            CM[c] = np.bincount(pr_tr[ytr == c], minlength=K) / (ytr == c).sum()
        else:
            CM[c, c] = 1.0
    q = np.bincount(pr_te, minlength=K) / len(pr_te)
    return _solve_l1(CM, q, K)


# ------------------------------------------------------------------ QT
class _QTree:
    def __init__(self, K, rng, min_leaf=5, max_depth=30, max_features='sqrt'):
        self.K, self.rng, self.min_leaf, self.max_depth, self.mf = K, rng, min_leaf, max_depth, max_features

    def _best_split(self, X, y):
        n, d = X.shape; K = self.K
        m = max(1, int(np.sqrt(d))) if self.mf == 'sqrt' else d
        tot = np.bincount(y, minlength=K)
        best = (np.inf, None, None)
        for f in self.rng.choice(d, m, replace=False):
            o = np.argsort(X[:, f], kind='stable'); xs = X[o, f]
            ok = np.where(xs[:-1] < xs[1:])[0]  # split between i and i+1
            ok = ok[(ok + 1 >= self.min_leaf) & (n - ok - 1 >= self.min_leaf)]
            if len(ok) == 0:
                continue
            L = np.cumsum(np.eye(K, dtype=np.int64)[y[o]], 0)[ok]; R = tot - L
            nL, nR = L.sum(1), R.sum(1)
            cL, cR = L.argmax(1), R.argmax(1)
            pred = np.zeros_like(L); ar = np.arange(len(ok))
            pred[ar, cL] += nL; pred[ar, cR] += nR
            qerr = np.abs(pred - tot).sum(1)                     # sum_c |FP_c - FN_c|
            cerr = n - L[ar, cL] - R[ar, cR]                     # FP + FN
            crit = qerr * cerr + 1e-9 * cerr                     # tie-break on classification error
            i = crit.argmin()
            if crit[i] < best[0]:
                best = (crit[i], f, 0.5 * (xs[ok[i]] + xs[ok[i] + 1]))
        return best

    def fit(self, X, y):
        self.nodes = []  # (feat, thr, left, right, label)
        stack = [(np.arange(len(y)), 0, None)]
        while stack:
            idx, depth, parent = stack.pop()
            yi = y[idx]; cts = np.bincount(yi, minlength=self.K)
            nid = len(self.nodes); self.nodes.append([-1, 0.0, -1, -1, int(cts.argmax())])
            if parent is not None:
                p, side = parent; self.nodes[p][2 + side] = nid
            if depth >= self.max_depth or len(idx) < 2 * self.min_leaf or (cts > 0).sum() == 1:
                continue
            crit, f, thr = self._best_split(X[idx], yi)
            if f is None:
                continue
            self.nodes[nid][0], self.nodes[nid][1] = f, thr
            go = X[idx, f] <= thr
            stack.append((idx[~go], depth + 1, (nid, 1))); stack.append((idx[go], depth + 1, (nid, 0)))
        self.nodes = np.array(self.nodes, dtype=object)
        return self

    def predict(self, X):
        out = np.empty(len(X), dtype=np.int64)
        cur = np.zeros(len(X), dtype=np.int64); act = np.arange(len(X))
        feat = np.array([n[0] for n in self.nodes]); thr = np.array([n[1] for n in self.nodes], float)
        lft = np.array([n[2] for n in self.nodes]); rgt = np.array([n[3] for n in self.nodes])
        lab = np.array([n[4] for n in self.nodes])
        while len(act):
            leaf = feat[cur[act]] < 0
            out[act[leaf]] = lab[cur[act[leaf]]]; act = act[~leaf]
            if not len(act):
                break
            nd = cur[act]
            cur[act] = np.where(X[act, feat[nd]] <= thr[nd], lft[nd], rgt[nd])
        return out


def qt(Xtr, ytr, Xte, K, rng, n_trees=50):
    votes = np.zeros((len(Xte), K))
    n = len(ytr)
    for _ in range(n_trees):
        b = rng.integers(0, n, n)
        t = _QTree(K, rng).fit(Xtr[b], ytr[b])
        votes[np.arange(len(Xte)), t.predict(Xte)] += 1
    return np.bincount(votes.argmax(1), minlength=K) / len(Xte)


METHODS = {'qt': qt, 'pwk': pwk, 'readme': readme, 'ed': ed}
