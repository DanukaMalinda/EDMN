"""
edmn_tuned.py -- leakage-free tuned EDMN training, shared by
tune_edmn_ablation.py (hyper-parameter search) and run_ablation.py (final run).

Protocol (per ablation config):
  * the config's TRAINING split is divided into fit (80%) / val (20%), stratified
  * the network is trained on fit only, with
      - class-balanced WeightedRandomSampler + class-weighted CE
      - label smoothing eps and training temperature T
      - CE + L_DM with learned (Kendall & Gal) weighting, as in Full EDMN
  * after a warm-up, every epoch the EDM MAE is measured on synthetic samples
    drawn from val at the dataset's test prevalences (EDM context = fit-set
    predictions, i.e. exactly how EDM is used at test time); the best epoch is
    kept (early stopping with patience)
  * test labels are never used. L_DM uses UNLABELLED inputs of the deployment
    set: the val pool during tuning, the test inputs in the final run
    (transductive, as in the original Full EDMN).

L_DM is recomputed once per epoch (not per mini-batch): it is a constant w.r.t.
the network weights and only drives the learned loss weights, so this is the
same objective at a fraction of the cost.
"""
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader, WeightedRandomSampler

import edm
import enn
import multiclass_models


class LossWeightLearner(nn.Module):
    def __init__(self, init_val=0.5, clamp_range=(-10, 10)):
        super().__init__()
        self.log_sigma1 = nn.Parameter(torch.tensor([init_val], dtype=torch.float))
        self.log_sigma2 = nn.Parameter(torch.tensor([init_val], dtype=torch.float))
        self.clamp_range = clamp_range

    def forward(self, loss1, loss2):
        s1 = torch.clamp(self.log_sigma1, *self.clamp_range)
        s2 = torch.clamp(self.log_sigma2, *self.clamp_range)
        return (torch.exp(-s1) * loss1 + s1) + (torch.exp(-s2) * loss2 + s2)


class TunedModel(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.mlp = base_model
        self.loss_weights = LossWeightLearner()

    def forward(self, x, temperature=1.0):
        return self.mlp(x, temperature)


def neighborhood_steps_for(K):
    steps = np.array(list(edm.get_steps(K)))
    for i in range(K):
        steps = np.vstack([steps, edm.get_additional_neighbors(K, step=(i + 2))])
    return steps


def stratified_split(y, val_frac=0.2, seed=0):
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


def _loader(X, y, bs=512):
    return DataLoader(TensorDataset(torch.tensor(X, dtype=torch.float32),
                                    torch.tensor(y, dtype=torch.long)), batch_size=bs)


def _predict(model, X, device, T=1.0):
    """Return (pred_labels, max_probs) at inference temperature T."""
    model.eval()
    preds, mps = [], []
    with torch.no_grad():
        for i in range(0, len(X), 1024):
            xb = torch.tensor(X[i:i + 1024], dtype=torch.float32, device=device)
            _, probs = model(xb, T)
            mp, pr = torch.max(probs, dim=1)
            preds.append(pr.cpu().numpy())
            mps.append(mp.cpu().numpy())
    return np.concatenate(preds), np.concatenate(mps)


def make_val_samples(y_val, test_prevs, n_repeats=2, seed=0):
    """Index sets drawn from the val pool at each test prevalence (with replacement)."""
    rng = np.random.RandomState(seed)
    K = len(test_prevs[0])
    by_c = [np.where(y_val == c)[0] for c in range(K)]
    n = max(50, len(y_val) // 2)
    samples = []
    for prev in test_prevs:
        prev = np.asarray(prev, dtype=float)
        cts = np.floor(n * prev).astype(int)
        if any(cts[c] > 0 and len(by_c[c]) == 0 for c in range(K)):
            continue
        for _ in range(n_repeats):
            idx = np.concatenate([rng.choice(by_c[c], cts[c], replace=True)
                                  for c in range(K) if cts[c] > 0])
            samples.append(idx)
    return samples


def val_edm_mae(model, X_fit, y_fit, X_val, y_val, samples, K, bins_list, dm, nb_steps, device, T=1.0):
    """Mean EDM MAE over val samples, for each bins value. Returns {bins: mae}."""
    fit_pred, fit_mp = _predict(model, X_fit, device, T)
    val_pred, val_mp = _predict(model, X_val, device, T)
    norm_cm = edm.get_coeficient_matrix(y_fit, fit_pred, K)
    out = {}
    for b in bins_list:
        tr_hist, _ = edm.get_train_distributions(y_fit, fit_pred, fit_mp, K, b)
        maes = []
        for idx in samples:
            try:
                te_hist, _ = edm.get_test_distributions(val_pred[idx], val_mp[idx], K, b)
                ini, ini_pred = edm.get_init_solution(norm_cm, val_pred[idx], K)
                best, bd = None, np.inf
                for sol in (ini, ini_pred):
                    est, dist = edm.get_estimation(tr_hist, te_hist, K, nb_steps, sol, dm)
                    if dist < bd:
                        best, bd = est, dist
                act = np.bincount(y_val[idx], minlength=K).astype(float)
                maes.append(edm.AE(act, np.sum(best, axis=0), K))
            except Exception:
                continue
        out[b] = float(np.mean(maes)) if maes else np.inf
    return out


def train_edmn_tuned(dataset, X_fit, y_fit, X_val, y_val, X_unlab, K, *,
                     temperature, epsilon, bins_list, dm, device,
                     epochs=150, warmup=20, patience=30, lr=1e-3, batch_size=256,
                     use_edm_loss=True, seed=0, val_samples=None, test_prevs=None,
                     select='edm'):
    """Train on fit, early-stop on val EDM MAE.

    bins_list: EDM bins values tracked during early stopping (each gets its own
               best epoch). L_DM in training uses bins_list[0].
    X_unlab  : unlabelled inputs of the deployment set for L_DM.
    Returns ({bins: (best_val_mae, best_epoch, state_dict)}, history).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    nb_steps = neighborhood_steps_for(K)
    if val_samples is None:
        val_samples = make_val_samples(y_val, test_prevs, seed=seed)

    counts = np.bincount(y_fit, minlength=K).astype(float)
    w = 1.0 / np.maximum(counts[y_fit], 1)
    sampler = WeightedRandomSampler(torch.tensor(w, dtype=torch.double), len(y_fit), replacement=True)
    fit_loader = DataLoader(TensorDataset(torch.tensor(X_fit, dtype=torch.float32),
                                          torch.tensor(y_fit, dtype=torch.long)),
                            batch_size=batch_size, sampler=sampler,
                            drop_last=len(y_fit) > batch_size)
    cls_w = torch.tensor(counts.mean() / np.maximum(counts, 1), dtype=torch.float32, device=device)

    base = multiclass_models.getModel(dataset, X_fit.shape[1], K)
    model = (TunedModel(base) if use_edm_loss else base).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss(weight=cls_w, label_smoothing=epsilon)

    ldm_fit_loader = _loader(X_fit, y_fit)
    ldm_unlab_loader = _loader(X_unlab, np.zeros(len(X_unlab), dtype=int))

    best = {b: (np.inf, -1, None) for b in bins_list}
    bad = 0
    history = []
    for ep in range(epochs):
        ldm = None
        if use_edm_loss:
            ldm = float(enn.train_edm(ldm_fit_loader, ldm_unlab_loader, model, device,
                                      K, bins_list[0], dm, temperature))
        model.train()
        for xb, yb in fit_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits, _ = model(xb, temperature)
            ce = criterion(logits / temperature, yb)  # Eq. 13: CE on softmax(z/T)
            if use_edm_loss:
                loss = model.loss_weights(ce, torch.tensor(ldm, device=device, dtype=ce.dtype))
            else:
                loss = ce
            loss.backward()
            optimizer.step()

        if ep + 1 < warmup:
            continue
        if select == 'ce':
            # checkpoint selection by validation CE (same loss as training), no EDM / L_DM involved
            model.eval()
            with torch.no_grad():
                Xv = torch.tensor(X_val, dtype=torch.float32, device=device)
                yv = torch.tensor(y_val, dtype=torch.long, device=device)
                lv, _ = model(Xv, temperature)
                v = float(criterion(lv / temperature, yv))
            maes = {b: v for b in bins_list}
        else:
            maes = val_edm_mae(model, X_fit, y_fit, X_val, y_val, val_samples,
                               K, bins_list, dm, nb_steps, device, temperature)
        history.append((ep, maes, ldm))
        improved = False
        for b, m in maes.items():
            if m < best[b][0]:
                best[b] = (m, ep, copy.deepcopy(model.state_dict()))
                improved = True
        bad = 0 if improved else bad + 1
        if bad >= patience:
            break
    return best, history


def load_state(dataset, K, input_dim, state, use_edm_loss, device):
    base = multiclass_models.getModel(dataset, input_dim, K)
    model = (TunedModel(base) if use_edm_loss else base).to(device)
    model.load_state_dict(state)
    model.eval()
    return model
