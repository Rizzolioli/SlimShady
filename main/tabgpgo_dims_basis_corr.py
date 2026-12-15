"""
Can the synthetic prior tell good feature bases from bad ones?

For many random 32-term bases (the same `random_basis` construction as the
readout eval), score each one twice with the identical ridge readout
(raw inputs + basis terms):
  synth  -- median per-dataset held-out R^2 on fresh synthetic datasets with
            n features (--synth-backend: TabPFN-v1 prior by default) (fit on 400 rows, score on 100), i.e. what the
            readout evolution's fitness/monitor measure;
  pmlb   -- median over the dim's 5 PMLB test sets of the median R^2 over the
            same 5 80/20 splits as main_tabgpgo_dims*.py.
Then report how well synth ranks bases by pmlb (Spearman), and what picking
the best bases by synth would have bought on pmlb. Evolved elites found under
--runs-glob are scored too and shown alongside.

If synth and pmlb are uncorrelated at a dim, selection on the prior cannot
steer the basis toward what the real sets need there: change the prior, not
the evolution.

  python main/tabgpgo_dims_basis_corr.py --dims 5 25 --n-bases 200
Writes main/log/<tag>.csv (one row per basis/elite) and prints the summary.
"""
import argparse
import glob
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from main_tabgpgo_dims import _score
from main_tabgpgo_dims_readout import (CONSTANT_SET_NAME, FUNCTION_SET_NAME, _design,
                                       _random_basis, _random_basis_terms)
from main_tabgpgo_funcset import CONSTANT_SETS, FUNCTION_SETS, function_constant_set
from tabgpgo.config import REPO_ROOT
from tabgpgo.inference import block_raw_terms
from tabgpgo.pmlb_sets import get_test_sets, standardize
from tabgpgo.preprocessing import zscore
from tabgpgo.prior import generate_datasets
from tabgpgo.readout import relevance_order, ridge_readout
from tabgpgo.tree_pool import make_terminals
from utils.utils import train_test_split


def synth_sets(n, n_ds, n_rows, seed, backend, reorder, n_fit):
    xs, ys = [], []
    for X, y in generate_datasets(n_ds, n_rows, n, n, seed=seed, backend=backend):
        X, y = zscore(X)[0].float(), zscore(y.reshape(-1, 1))[0].flatten().float()
        if reorder != "none":   # relevance from the inner-train rows only
            X = X[:, relevance_order(X[:n_fit], y[:n_fit], reorder)]
        xs.append(X)
        ys.append(y)
    return torch.stack(xs), torch.stack(ys)          # (D, R, n), (D, R)


def pmlb_splits(n, n_splits, reorder):
    out = []
    for name, s in get_test_sets(n, k=5).items():
        for split in range(n_splits):
            Xtr, Xte, ytr, yte = train_test_split(s["X_raw"], s["y_raw"], p_test=0.2, seed=split)
            Xtr_z, ytr_z, xst, yst = standardize(Xtr, ytr)
            Xte_z, _, _, _ = standardize(Xte, yte, xst, yst)
            if reorder != "none":   # relevance from the train split only
                perm = relevance_order(Xtr_z, ytr_z, reorder)
                Xtr_z, Xte_z = Xtr_z[:, perm], Xte_z[:, perm]
            out.append((name, Xtr_z, ytr_z, Xte_z, yte, yst))
    return out


def score_terms(terms_fn, SX, SY, splits, lam, n_fit):
    """terms_fn(X) -> (head, [terms]). Returns (synth median R^2, pmlb score,
    per-set pmlb medians)."""
    D, R, n = SX.shape
    flat = SX.reshape(D * R, n)
    F = _design(flat, *terms_fn(flat), True).reshape(D, R, -1)
    _, p = ridge_readout(F[:, :n_fit], SY[:, :n_fit], F[:, n_fit:], lam)
    y = SY[:, n_fit:]
    r2 = 1 - ((p - y) ** 2).sum(1) / ((y - y.mean(1, keepdim=True)) ** 2).sum(1).clamp_min(1e-12)
    per = {}
    for name, Xtr, ytr, Xte, yte, yst in splits:
        ftr, fte = _design(Xtr, *terms_fn(Xtr), True), _design(Xte, *terms_fn(Xte), True)
        per.setdefault(name, []).append(_score(yte, ridge_readout(ftr, ytr, fte, lam)[1], yst)[1])
    per = {k: float(np.median(v)) for k, v in per.items()}
    return float(r2.median()), float(np.median(list(per.values()))), per


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dims", type=int, nargs="+", default=[5, 25])
    ap.add_argument("--n-bases", type=int, default=200)
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--n-synth", type=int, default=128)
    ap.add_argument("--n-rows", type=int, default=500)
    ap.add_argument("--synth-seed", type=int, default=4242, help="differs from the training pool's 42")
    ap.add_argument("--synth-backend", default="tabpfn_v1",
                    help="tabgpgo.prior backend for the synthetic score: tabpfn_v1 | sparse_nl | "
                         "mix_sparse | simple_scm")
    ap.add_argument("--reorder", default="none", choices=["none", "mi", "ridge"],
                    help="sort each dataset's columns by relevance (train rows only) before "
                         "scoring, so z0 = most relevant column everywhere (tabgpgo.readout."
                         "relevance_order); evolved elites were trained without it")
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--lam", type=float, default=1e-2)
    ap.add_argument("--runs-glob", default="main/log/tabgpgo_dims_readout*_runs/*_dim{n}_seed*/elite.pkl")
    ap.add_argument("--tag", default="tabgpgo_dims_basis_corr")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    p_c, constants = CONSTANT_SETS[CONSTANT_SET_NAME]
    n_fit = int(round(0.8 * args.n_rows))
    rows = []
    with function_constant_set(FUNCTION_SETS[FUNCTION_SET_NAME], constants):
        for n in args.dims:
            terminals = make_terminals(n)
            SX, SY = synth_sets(n, args.n_synth, args.n_rows, args.synth_seed, args.synth_backend,
                                args.reorder, n_fit)
            splits = pmlb_splits(n, args.splits, args.reorder)
            for b in range(args.n_bases):
                basis = _random_basis(args.k, terminals, p_c, 50_000 + b)
                s, p, per = score_terms(lambda X: _random_basis_terms(basis, X, terminals),
                                        SX, SY, splits, args.lam, n_fit)
                rows.append({"dim": n, "kind": "random", "id": b, "synth_r2": s, "pmlb_r2": p, **per})
                if (b + 1) % 25 == 0:
                    print(f"dim {n}: {b + 1}/{args.n_bases} random bases scored")
            for f in sorted(glob.glob(os.path.join(REPO_ROOT, args.runs_glob.format(n=n)))):
                with open(f, "rb") as fh:
                    el = pickle.load(fh)
                s, p, per = score_terms(
                    lambda X: block_raw_terms(el["pi"], X, el["registry"], terminals),
                    SX, SY, splits, el.get("lam", args.lam), n_fit)
                run = os.path.basename(os.path.dirname(f))
                rows.append({"dim": n, "kind": "evolved", "id": run, "synth_r2": s, "pmlb_r2": p, **per})
    df = pd.DataFrame(rows)
    out = os.path.join(REPO_ROOT, "main", "log", f"{args.tag}.csv")
    df.to_csv(out, index=False)

    for n in args.dims:
        d = df[df.dim == n]
        r = d[d.kind == "random"]
        rho, pval = spearmanr(r.synth_r2, r.pmlb_r2)
        top = r.nlargest(max(1, len(r) // 10), "synth_r2")
        print(f"\n=== dim {n}: {len(r)} random bases, synthetic backend {args.synth_backend}, reorder {args.reorder} ===")
        print(f"Spearman(synth, pmlb) = {rho:.3f} (p={pval:.2g})")
        print(f"synth R2: median {r.synth_r2.median():.3f} [{r.synth_r2.min():.3f}, {r.synth_r2.max():.3f}]")
        print(f"pmlb  R2: median {r.pmlb_r2.median():.3f} [{r.pmlb_r2.min():.3f}, {r.pmlb_r2.max():.3f}]")
        print(f"pmlb R2 of the top-10% by synth: median {top.pmlb_r2.median():.3f} "
              f"(all: {r.pmlb_r2.median():.3f}, top-10% by pmlb itself: "
              f"{r.nlargest(len(top), 'pmlb_r2').pmlb_r2.median():.3f})")
        sets = [c for c in d.columns if c not in ("dim", "kind", "id", "synth_r2", "pmlb_r2")
                and d[c].notna().any()]
        per_set = {c: spearmanr(r.synth_r2, r[c])[0] for c in sets}
        print("per-set Spearman(synth, set R2): " + ", ".join(f"{k}={v:.2f}" for k, v in per_set.items()))
        e = d[d.kind == "evolved"]
        if len(e):
            e = e.assign(setting=e.id.str.extract(r"^(.*?)_(?:k\d|READOUT)", expand=False).fillna(e.id))
            print("evolved elites (median over seeds):")
            print(e.groupby("setting")[["synth_r2", "pmlb_r2"]].median().round(3).to_string())
            print(f"  -> random-basis percentile of each elite's synth_r2 / pmlb_r2: "
                  + "; ".join(f"{row.setting}/{row.id.rsplit('_', 1)[-1]}: {(r.synth_r2 < row.synth_r2).mean():.0%}/"
                              f"{(r.pmlb_r2 < row.pmlb_r2).mean():.0%}" for row in e.itertuples()))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
