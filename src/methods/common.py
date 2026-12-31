"""Shared plumbing for the methods: CLI, loop over the configurations, resumable CSV output, scoring, network training."""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import sampling  # noqa: E402
import edm  # noqa: E402

RESULTS = os.path.join(sampling.ROOT, 'results')


def base_parser(description):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument('--dataset', nargs='+', default=[])
    ap.add_argument('--all', choices=['mc', 'bin', 'both'], help='every multiclass / binary / all datasets')
    ap.add_argument('--rep', type=int, default=0)
    ap.add_argument('--out_dir', default=RESULTS)
    ap.add_argument('--only_cfgs', type=int, nargs='+', default=None, help='run only these configuration ids')
    ap.add_argument('--max_configs', type=int, default=None, help='stop after this many configurations (smoke test)')
    ap.add_argument('--seed', type=int, default=0, help='added to the per-configuration seed of the split file')
    return ap


def dataset_list(a):
    return (list(a.dataset) + (sampling.MULTICLASS if a.all in ('mc', 'both') else [])
            + (sampling.BINARY if a.all in ('bin', 'both') else []))


def scores(act_counts, est_prev, K):
    """-> (MAE, NKLD, normalised estimate); MAE = mean |true - estimated| over the K classes."""
    est = np.clip(np.asarray(est_prev, dtype=float), 0, None)
    est = est / est.sum() if est.sum() > 0 else np.ones(K) / K
    n = act_counts.sum()
    return float(np.mean(np.abs(act_counts / n - est))), float(edm.NKLD(act_counts, est * n, K)), est


def run_method(method, args, labels, per_config):
    """Loop over the configurations of every dataset (drawn in memory by sampling.iter_splits).

    per_config(ds, X, y, K, split) -> {label: estimated prevalence vector}  (labels declared up front).
    Writes <out_dir>/<method>/rep<r>/<dataset>.csv, one row per configuration; reruns skip finished rows.
    """
    for ds in dataset_list(args):
        X, y, K = sampling.load_dataset(ds)
        out = os.path.join(args.out_dir, method, f'rep{args.rep}')
        os.makedirs(out, exist_ok=True)
        path = os.path.join(out, f'{ds}.csv')
        cols = (['config', 'dt', 'train_prev', 'test_prev', 'n_train', 'n_test', 'act'] +
                [f'{c}_{m}' for m in labels for c in ('mae', 'nkld', 'est')])
        done, new = set(), not os.path.exists(path)
        if not new:                                        # resume: keep the file's columns, never mix schemas
            with open(path) as f:
                rd = csv.DictReader(f)
                header = rd.fieldnames
                done = {int(r['config']) for r in rd}
            missing = [c for c in cols if c not in header]
            if missing:
                raise SystemExit(f'{path} was written with other estimators (missing {missing[:3]}...). '
                                 f'Use another --out_dir or delete the file.')
        else:
            header = cols
        fh = open(path, 'a', newline='')
        w = csv.DictWriter(fh, fieldnames=header)
        if new:
            w.writeheader(); fh.flush()
        t0, n_run = time.time(), 0
        for split in sampling.iter_splits(y, K, args.rep, skip=done, only=args.only_cfgs):
            cid = int(split['cid'])
            if args.max_configs is not None and n_run >= args.max_configs:
                break
            act = np.bincount(y[split['test_idx']], minlength=K).astype(float)
            try:
                est = per_config(ds, X, y, K, split)
            except Exception as e:                          # one failing configuration must not stop the run
                print(f'[{ds}] config {cid} failed: {type(e).__name__}: {e}', flush=True)
                continue
            row = dict(config=cid, dt=[float(v) for v in split['dt']], train_prev=[float(v) for v in split['train_prev']],
                       test_prev=[float(v) for v in split['test_prev']], n_train=len(split['train_idx']),
                       n_test=len(split['test_idx']), act=act.astype(int).tolist())
            msg = []
            for m in labels:
                if m in est and est[m] is not None:
                    mae, nkld, e = scores(act, est[m], K)
                    row.update({f'mae_{m}': mae, f'nkld_{m}': nkld, f'est_{m}': np.round(e, 6).tolist()})
                    msg.append(f'{m}={mae:.4f}')
            w.writerow(row); fh.flush(); n_run += 1
            print(f'[{ds}] cfg {cid} ' + ' '.join(msg) + f' ({(time.time() - t0) / 60:.1f} min)', flush=True)
        fh.close()
        print(f'[{ds}] DONE ({n_run} configurations run)', flush=True)


# ------------------------------------------------------------------ network
def add_network_args(ap):
    g = ap.add_argument_group('network training')
    g.add_argument('--network', choices=['ldm', 'noldm'], default=None,
                   help='ldm = CE + L_DM (EDMN); noldm = CE only (default: per-dataset setting in configs/datasets.json)')
    g.add_argument('--T', type=float, default=None, help='softmax temperature (training and inference)')
    g.add_argument('--eps', type=float, default=None, help='label smoothing')
    g.add_argument('--selection', choices=['edm', 'ce'], default='edm',
                   help='checkpoint selection on ctx: EDM MAE (neighbourhood search) or cross-entropy')
    g.add_argument('--es_bins', type=int, default=None, help='histogram bins of the early-stopping EDM')
    g.add_argument('--epochs', type=int, default=150)
    g.add_argument('--patience', type=int, default=30)
    g.add_argument('--warmup', type=int, default=20)
    g.add_argument('--context', choices=['crossfit', 'ctx'], default='crossfit',
                   help='where the quantifier context (T_ij, confusion matrix) comes from: crossfit = held-out '
                        'posteriors of ALL training samples from --folds fold models; ctx = the single 20%% '
                        'held-out part of the split (small, noisy T_ij)')
    g.add_argument('--folds', type=int, default=5, help='crossfit folds (capped by the smallest training class)')
    g.add_argument('--tuned', default=None, help='JSON written by tune.py; sets T / eps / es_bins unless given explicitly')
    g.add_argument('--scale', choices=['fit', 'none'], default='fit',
                   help='feature scaling: fit = standardise with fit-set statistics; none = use features as the loader returns them')
    g.add_argument('--no_defaults', action='store_true', help='ignore configs/datasets.json (use the generic fallback)')
    return ap


DEFAULTS_FILE = os.path.join(sampling.ROOT, 'configs', 'datasets.json')
FALLBACK = dict(network='ldm', T=1.0, eps=0.01, es_bins=30, search='gradient', bins=20, hist_bins=20, dm='HD', cond=True)


def resolve(a, ds):
    """Settings for one dataset. Precedence: explicit command-line flag > --tuned file > configs/datasets.json
    (frozen per-dataset settings) > generic fallback. Returns a copy of the namespace with every setting filled."""
    b = argparse.Namespace(**vars(a))
    table = {}
    if os.path.exists(DEFAULTS_FILE) and not getattr(a, 'no_defaults', False):
        table = json.load(open(DEFAULTS_FILE))
    row = table.get(ds, {})
    if getattr(a, 'tuned', None):
        t = json.load(open(a.tuned)).get('best', {})
        row = dict(row, T=t.get('temperature', row.get('T')), eps=t.get('epsilon', row.get('eps')),
                   es_bins=t.get('bins', row.get('es_bins')))
    for k, fb in FALLBACK.items():
        if getattr(b, k, None) is None:
            setattr(b, k, row.get(k, fb))
    return b


def standardise(X, fit_idx, scale='fit'):
    """Standardise all rows with the mean / std of the fit set only (no test or context statistics)."""
    if scale == 'none':
        return X.astype(np.float32)
    mu, sd = X[fit_idx].mean(0), X[fit_idx].std(0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return ((X - mu) / sd).astype(np.float32)


def train_posteriors(ds, X, y, K, split, a, use_ldm):
    """Dispatch on --context: 'crossfit' (all training samples out-of-fold) or 'ctx' (single 20% part).
    Returns (P_context, y_context, P_test); with crossfit P_test pools the test posteriors of the fold models."""
    return (crossfit_posteriors if a.context == 'crossfit' else single_split_posteriors)(ds, X, y, K, split, a, use_ldm)


def single_split_posteriors(ds, X, y, K, split, a, use_ldm):
    """Train on fit_idx, early-stop on ctx_idx, return (P_ctx, y_ctx, P_test).
    Features are standardised with fit-set statistics (whatever scaling the dataset loader applied)."""
    import torch
    import edmn_tuned as ET
    X = standardise(X, split['fit_idx'], getattr(a, 'scale', 'fit'))
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    seed = int(split['seed']) + a.seed
    fit, ctx, te = split['fit_idx'], split['ctx_idx'], split['test_idx']
    best, _ = ET.train_edmn_tuned(
        ds, X[fit], y[fit], X[ctx], y[ctx], X[te], K, temperature=a.T, epsilon=a.eps, bins_list=[a.es_bins],
        dm='JD', device=device, use_edm_loss=use_ldm, seed=seed,
        test_prevs=sampling.test_prev[K], epochs=a.epochs, patience=a.patience, warmup=a.warmup,
        select=a.selection)
    model = ET.load_state(ds, K, X.shape[1], best[a.es_bins][2], use_ldm, device)

    def post(Xs):
        model.eval(); out = []
        with torch.no_grad():
            for i in range(0, len(Xs), 2048):
                _, p = model(torch.tensor(Xs[i:i + 2048], dtype=torch.float32, device=device), a.T)
                out.append(p.cpu().numpy())
        return np.concatenate(out)

    return post(X[ctx]), y[ctx], post(X[te])


def crossfit_posteriors(ds, X, y, K, split, a, use_ldm):
    """nf-fold stratified cross-fitting on the training part. Fold model k trains on the other folds and uses its
    held-out fold for early stopping and as the posteriors it contributes to the context, so the context is
    made of out-of-fold posteriors of ALL training samples (no sample is scored by a model that trained on it).
    The test posteriors of the nf models are pooled (both sides are equal-weight mixtures of the same models).
    Features are standardised per fold with the statistics of that fold model's training samples."""
    import torch
    import edmn_tuned as ET
    from sklearn.model_selection import StratifiedKFold
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tr, te = split['train_idx'], split['test_idx']
    ytr = y[tr]
    nf = int(min(a.folds, np.bincount(ytr, minlength=K).min()))
    if nf < 2:
        raise ValueError('a training class has fewer than 2 samples: cannot cross-fit')
    seed = int(split['seed']) + a.seed
    P_c, P_t = np.zeros((len(tr), K), dtype=np.float32), []
    for k, (in_i, ho_i) in enumerate(StratifiedKFold(nf, shuffle=True, random_state=seed).split(tr, ytr)):
        Xs = standardise(X, tr[in_i], getattr(a, 'scale', 'fit'))
        best, _ = ET.train_edmn_tuned(
            ds, Xs[tr[in_i]], y[tr[in_i]], Xs[tr[ho_i]], y[tr[ho_i]], Xs[te], K, temperature=a.T, epsilon=a.eps,
            bins_list=[a.es_bins], dm='JD', device=device, use_edm_loss=use_ldm, seed=seed + 7919 * k,
            test_prevs=sampling.test_prev[K], epochs=a.epochs, patience=a.patience, warmup=a.warmup,
            select=a.selection)
        model = ET.load_state(ds, K, X.shape[1], best[a.es_bins][2], use_ldm, device)
        model.eval()
        with torch.no_grad():
            def post(Z):
                return np.concatenate([model(torch.tensor(Z[i:i + 2048], dtype=torch.float32, device=device), a.T)[1].cpu().numpy()
                                       for i in range(0, len(Z), 2048)])
            P_c[ho_i] = post(Xs[tr[ho_i]])
            P_t.append(post(Xs[te]))
    return P_c, ytr, np.concatenate(P_t)
