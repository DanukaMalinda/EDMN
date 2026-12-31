"""Offline estimator bench on cached posteriors (from explore_edm.py --cache_dir).
All evaluation samples come from the held-out eval part of each config's TRAINING split."""
import glob, os, sys
import numpy as np
from scipy.optimize import minimize
sys.path.insert(0, os.path.dirname(__file__))
import edm
from quapy_baselines import run_quapy_methods


def soft_hist(v, b):
    """Linear-interpolation binning onto b centres in [0,1] (b=2 -> [1-mean, mean])."""
    pos = np.clip(v, 0, 1) * (b - 1)
    lo = np.floor(pos).astype(int); hi = np.minimum(lo + 1, b - 1); w = pos - lo
    h = np.zeros(b)
    np.add.at(h, lo, 1 - w); np.add.at(h, hi, w)
    return h


def feats(P, idx, K, b, cond, soft):
    P = P[idx]; pred = P.argmax(1)
    H = soft_hist if soft else (lambda v, b: np.histogram(v, bins=b, range=(0, 1))[0].astype(float))
    groups = [pred == p for p in range(K)] if cond else [np.ones(len(P), bool)]
    v = np.concatenate([H(P[g][:, c], b) for g in groups for c in range(K)])
    return v / max(len(idx), 1)


def jedm(y_c, P_c, P_t, K, b, cond=True, soft=True, dm='SE'):
    D = np.stack([feats(P_c, np.where(y_c == a)[0], K, b, cond, soft) for a in range(K)])
    t = feats(P_t, np.arange(len(P_t)), K, b, cond, soft)
    if dm == 'SE':
        f = lambda w: np.sum((w @ D - t) ** 2)
    else:
        f = lambda w: edm.get_distance(np.clip(w, 0, None) @ D + 1e-12, t + 1e-12, dm)
    best, bv = None, np.inf
    for w0 in (np.ones(K) / K, np.bincount(P_t.argmax(1), minlength=K) / len(P_t) + 1e-3):
        w0 = w0 / w0.sum()
        r = minimize(f, w0, method='SLSQP', bounds=[(0, 1)] * K,
                     constraints=[{'type': 'eq', 'fun': lambda w: w.sum() - 1}],
                     options={'maxiter': 300, 'ftol': 1e-14})
        if r.fun < bv:
            bv, best = r.fun, np.clip(r.x, 0, None)
    return best / best.sum()


def run(cache):
    res = {}
    for fn in sorted(glob.glob(os.path.join(cache, '*.npz'))):
        d = np.load(fn, allow_pickle=True)
        K = d['P_c'].shape[1]
        for idx in d['samples']:
            idx = np.asarray(idx, dtype=int)
            Pt = d['P_e'][idx]
            true = np.bincount(d['y_e'][idx], minlength=K) / len(idx)
            est = {}
            q = run_quapy_methods(d['P_c'], d['y_c'], Pt, K, methods=['cc', 'acc', 'pacc', 'hdy', 'dys', 'emq'],
                                  train_prior=np.ones(K) / K)
            est.update({f'{m}_ctx': v for m, v in q.items() if v is not None})
            for b in (2, 3, 4, 6, 8, 12):
                for dm in ('SE', 'HD'):
                    est[f'sjedm_c_b{b}_{dm}'] = jedm(d['y_c'], d['P_c'], Pt, K, b, True, True, dm)
                est[f'sjedm_nc_b{b}_SE'] = jedm(d['y_c'], d['P_c'], Pt, K, b, False, True, 'SE')
            for k, v in est.items():
                res.setdefault(k, []).append(np.mean(np.abs(true - v)))
    return res


if __name__ == '__main__':
    import json
    cache, out = sys.argv[1], sys.argv[2]
    res = run(cache)
    json.dump({k: [float(x) for x in v] for k, v in res.items()}, open(out, 'w'))
    for k, v in sorted(res.items(), key=lambda kv: np.mean(kv[1]))[:10]:
        print(f'  {k:<20} {np.mean(v):.4f} (n={len(v)})')


def jedm_grad(y_c, P_c, P_t, K, b, cond=True, soft=True, dm='SE', steps=300, lr=0.1):
    """Same objective as jedm, minimised by Adam on a softmax-parametrised weight vector (no SLSQP)."""
    import torch
    D = torch.tensor(np.stack([feats(P_c, np.where(y_c == a)[0], K, b, cond, soft) for a in range(K)]), dtype=torch.float64)
    t = torch.tensor(feats(P_t, np.arange(len(P_t)), K, b, cond, soft), dtype=torch.float64)
    if dm == 'SE':
        f = lambda w: ((w @ D - t) ** 2).sum()
    else:  # HD
        f = lambda w: torch.sqrt(((torch.sqrt(w @ D + 1e-12) - torch.sqrt(t + 1e-12)) ** 2).sum()) / 2 ** 0.5
    best, bv = None, np.inf
    for w0 in (np.ones(K) / K, np.bincount(P_t.argmax(1), minlength=K) / len(P_t) + 1e-3):
        z = torch.log(torch.tensor(w0 / w0.sum())).requires_grad_(True)
        opt = torch.optim.Adam([z], lr=lr)
        for _ in range(steps):
            opt.zero_grad(); l = f(torch.softmax(z, 0)); l.backward(); opt.step()
        w = torch.softmax(z, 0).detach()
        if float(f(w)) < bv:
            bv, best = float(f(w)), w.numpy()
    return best / best.sum()
