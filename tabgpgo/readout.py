"""
Per-dataset linear (ridge) readout over a fixed set of symbolic features.

Used by `evolution_readout.ReadoutSLIM` as the fitness inner loop (one ridge
fit per synthetic dataset in the active mini-batch) and by the readout
evaluation in `main/main_tabgpgo_dims_readout.py` (one ridge fit per real
train split). Keeping both on this one implementation means evolution-time
fitness and deployment-time predictions are computed identically.

Features are standardized per dataset with train-row statistics (raw tree
semantics can span many orders of magnitude), constant columns are zeroed,
and the target's train mean is the intercept. The ridge penalty is
`lam * n_train` on the standardized columns.
"""
import torch

from .tree_pool import BOUND


def _solve_device(device):
    # MPS has neither float64 nor linalg.solve; the systems are tiny
    # (K <= ~133), so solve on CPU there and move the predictions back
    return torch.device("cpu") if device.type == "mps" else device


def _prep(F, device):
    F = torch.nan_to_num(F.float(), nan=0.0, posinf=BOUND, neginf=-BOUND)
    return torch.clamp(F, -BOUND, BOUND).to(device).double()


def ridge_readout(F_tr, y_tr, F_te, lam=1e-2):
    """Batched ridge fit + predict.

    F_tr (B, n_tr, K), y_tr (B, n_tr), F_te (B, n_te, K) -> (pred_tr (B, n_tr),
    pred_te (B, n_te)). Unbatched 2-D/1-D inputs are accepted too and return
    unbatched outputs. Solved in float64 (on CPU when the inputs are on MPS); outputs are
    float32 on the input device.
    """
    squeeze = F_tr.dim() == 2
    if squeeze:
        F_tr, y_tr, F_te = F_tr.unsqueeze(0), y_tr.unsqueeze(0), F_te.unsqueeze(0)
    out_device = F_tr.device
    dev = _solve_device(out_device)
    F_tr, F_te = _prep(F_tr, dev), _prep(F_te, dev)
    y_tr = y_tr.to(dev).double()
    n_tr, K = F_tr.shape[1], F_tr.shape[2]

    mu = F_tr.mean(dim=1, keepdim=True)
    sd = F_tr.std(dim=1, keepdim=True, unbiased=False)
    ok = sd > 1e-8
    sd = torch.where(ok, sd, torch.ones_like(sd))
    Z_tr = torch.where(ok, (F_tr - mu) / sd, torch.zeros_like(F_tr))
    Z_te = torch.where(ok, (F_te - mu) / sd, torch.zeros_like(F_te))
    Z_te = torch.clamp(Z_te, -1e3, 1e3)   # guard extrapolation of heavy-tailed features

    y_mu = y_tr.mean(dim=1, keepdim=True)
    yc = y_tr - y_mu
    eye = torch.eye(K, dtype=Z_tr.dtype, device=Z_tr.device)
    A = Z_tr.transpose(1, 2) @ Z_tr + lam * n_tr * eye
    b = Z_tr.transpose(1, 2) @ yc.unsqueeze(-1)
    w = torch.linalg.solve(A, b)                       # (B, K, 1)
    pred_tr = (Z_tr @ w).squeeze(-1) + y_mu
    pred_te = (Z_te @ w).squeeze(-1) + y_mu
    pred_tr, pred_te = pred_tr.float().to(out_device), pred_te.float().to(out_device)
    if squeeze:
        return pred_tr[0], pred_te[0]
    return pred_tr, pred_te


LAM_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)


def select_lam_cv(F_tr, y_tr, grid=LAM_GRID, folds=5, seed=0):
    """Ridge strength chosen by k-fold CV on the training rows only (unbatched
    F_tr (n, K), y_tr (n,)). Each fold standardizes on its own fit rows, as
    ridge_readout does. Ties go to the larger lam. Returns (lam, cv_mse)."""
    n = F_tr.shape[0]
    folds = max(2, min(folds, n // 2))
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).to(F_tr.device)
    parts = torch.tensor_split(perm, folds)
    err = torch.zeros(len(grid), dtype=torch.float64)
    for va in parts:
        keep = torch.ones(n, dtype=torch.bool, device=F_tr.device)
        keep[va] = False
        tr = keep.nonzero().squeeze(1)
        for i, lam in enumerate(grid):
            p = ridge_readout(F_tr[tr], y_tr[tr], F_tr[va], lam)[1]
            err[i] += float(((p.double() - y_tr[va].double()) ** 2).sum())
    err = err / n
    best = min(range(len(grid)), key=lambda i: (float(err[i]), -grid[i]))
    return grid[best], float(err[best])


def ridge_readout_cv(F_tr, y_tr, F_te, grid=LAM_GRID, folds=5, seed=0):
    """ridge_readout with lam picked by select_lam_cv. Unbatched only.
    Returns (pred_tr, pred_te, lam)."""
    lam, _ = select_lam_cv(F_tr, y_tr, grid, folds, seed)
    pred_tr, pred_te = ridge_readout(F_tr, y_tr, F_te, lam)
    return pred_tr, pred_te, lam


def relevance_order(X_tr, y_tr, method="mi", seed=0):
    """Column permutation that sorts features by relevance to the target,
    most relevant first, computed on training rows only. Applying the same
    permutation to a dataset's train and test rows makes z0 mean "the most
    relevant column" in every dataset, so a fixed basis over z0..z{k-1}
    means the same thing across datasets whose relevant columns differ.

    method: "mi"    -- sklearn mutual_info_regression (kNN estimate; picks up
                       nonlinear and interaction-driven effects partially)
            "ridge" -- |coefficient| of a ridge fit on standardized columns
                       (linear effects only)
    Returns a LongTensor permutation of range(X_tr.shape[1]).
    """
    X = X_tr.detach().float().cpu()
    y = y_tr.detach().float().cpu()
    if X.shape[1] == 1:
        return torch.zeros(1, dtype=torch.long)
    if method == "mi":
        from sklearn.feature_selection import mutual_info_regression
        score = torch.as_tensor(mutual_info_regression(X.numpy(), y.numpy(), random_state=seed))
    elif method == "ridge":
        Z = (X - X.mean(0)) / X.std(0).clamp_min(1e-8)
        yc = y - y.mean()
        A = Z.T @ Z + 1e-2 * Z.shape[0] * torch.eye(Z.shape[1])
        score = torch.linalg.solve(A, Z.T @ yc).abs()
    else:
        raise ValueError(f"unknown relevance method: {method}")
    # stable tie-break by original index
    return torch.as_tensor(sorted(range(X.shape[1]), key=lambda i: (-float(score[i]), i)))
