"""
PMLB test sets of a fixed dimensionality for the encoder-free TabGPGO study.

`get_test_sets(n)` returns `k` PMLB regression datasets with exactly `n`
features. PMLB has no 1-feature regression sets and only a handful with 3 or
100 features, so the shortfall is topped up deterministically:

  native   -- exactly n continuous features (used first)
  reduced  -- a larger dataset cut down to its n most important columns
              (random-forest importance, `reduce_features(method="rf")`)
  padded   -- a smaller dataset zero-padded to n columns (the same convention
              as `standardize_scale_pad`; only needed when there are not
              enough native + reduced sets, i.e. n=100)

Every set records its `kind`, so results can always be split by it.
Selection is a pure function of (n, k, seed): same inputs, same sets.
"""
import os
import random

import numpy as np
import pandas as pd
import pmlb
import torch

from .preprocessing import reduce_features, zscore

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = os.path.join(REPO_ROOT, "main", "log", "pmlb_cache")

MIN_ROWS = 100       # smaller sets give meaningless 80/20 splits
MAX_ROWS = 10000     # bounds random-forest reduction cost
MAX_RAW_FEATURES = 200


def _summary():
    path = os.path.join(os.path.dirname(pmlb.__file__), "all_summary_stats.tsv")
    d = pd.read_csv(path, sep="\t")
    d = d[(d.task == "regression") & (d.n_binary_features + d.n_categorical_features == 0)]
    return d[(d.n_instances >= MIN_ROWS) & (d.n_instances <= MAX_ROWS)]


def candidates(n, seed=0):
    """Ordered candidate list of (dataset_name, kind): all native sets first,
    then reduced and padded ones in a seeded shuffle. get_test_sets walks it
    and skips any dataset that cannot be downloaded."""
    d = _summary()
    rng = random.Random(1000 * seed + n)
    out = [(name, "native") for name in sorted(d[d.n_features == n].dataset)]
    bigger = sorted(d[(d.n_features > n) & (d.n_features <= MAX_RAW_FEATURES)].dataset)
    rng.shuffle(bigger)
    out += [(name, "reduced") for name in bigger]
    # padding fallback: the widest sets below n columns (at least n/2 wide)
    smaller = sorted(d[(d.n_features < n) & (d.n_features * 2 >= n)].dataset)
    rng.shuffle(smaller)
    out += [(name, "padded") for name in smaller]
    return out


def select_names(n, k=5, seed=0):
    """First k candidates (before any download failure is skipped)."""
    return candidates(n, seed)[:k]


def _fetch(name):
    os.makedirs(CACHE_DIR, exist_ok=True)
    X, y = pmlb.fetch_data(name, return_X_y=True, local_cache_dir=CACHE_DIR)
    X = torch.as_tensor(np.asarray(X, dtype=np.float32))
    y = torch.as_tensor(np.asarray(y, dtype=np.float32))
    keep = torch.isfinite(X).all(dim=1) & torch.isfinite(y)
    return X[keep], y[keep]


def to_n_features(X, y, n, kind, seed=0):
    """Apply the kind-specific adjustment so X has exactly n columns."""
    if kind == "reduced":
        X, _ = reduce_features(X, y, "rf", n=n, seed=seed)
    elif kind == "padded":
        X = torch.cat([X, torch.zeros(X.shape[0], n - X.shape[1])], dim=1)
    assert X.shape[1] == n, (kind, X.shape, n)
    return X.float()


def standardize(X, y, x_stats=None, y_stats=None):
    """z-score X and y; pass the stats back in to apply them to another split.
    Returns (X_z, y_z, x_stats, y_stats)."""
    Xz, xm, xs = zscore(X, *(x_stats or (None, None)))
    yz, ym, ys = zscore(y.reshape(-1, 1), *(y_stats or (None, None)))
    return Xz.float(), yz.flatten().float(), (xm, xs), (ym, ys)


def get_test_sets(n, k=5, seed=0):
    """-> {name: {"X_raw","y_raw","X","y","x_stats","y_stats","kind","raw_features"}}

    X_raw/y_raw are the n-column data before z-scoring (the eval stage
    re-standardizes them per train split); X/y are z-scored on the whole set
    (used only for the per-generation tracking during evolution, exactly like
    the earlier unsplit validation protocol)."""
    out = {}
    for name, kind in candidates(n, seed):
        if len(out) == k:
            break
        try:
            X, y = _fetch(name)
        except ValueError as exc:   # listed in the catalog but not downloadable
            print(f"[pmlb] skipping {name}: {exc}")
            continue
        raw_features = X.shape[1]
        # the shipped catalog can disagree with the downloaded file: trust the data
        ok = {"native": raw_features == n, "reduced": raw_features > n,
              "padded": raw_features < n}[kind]
        if not ok:
            print(f"[pmlb] skipping {name}: catalog says {kind} for n={n} "
                  f"but the file has {raw_features} features")
            continue
        X = to_n_features(X, y, n, kind, seed)
        Xz, yz, xst, yst = standardize(X, y)
        out[name] = {"X_raw": X, "y_raw": y, "X": Xz, "y": yz,
                     "x_stats": xst, "y_stats": yst,
                     "kind": kind, "raw_features": raw_features}
    if len(out) < k:
        raise RuntimeError(f"only {len(out)} PMLB test sets available for n={n}")
    return out


EXTRA_MAX_ROWS = 200_000    # larger sets are subsampled to MAX_ROWS rows
# Friedman generators, BNG resamples and the other artificial generators
SYNTHETIC_MARKERS = ("_fri_", "fried", "BNG", "2dplanes", "pwLinear", "344_mv")


def is_friedman(name):
    return "_fri_" in name or "fried" in name


def extra_candidates(n, seed=0, pad_ratio=3):
    """Non-Friedman, non-BNG PMLB regression sets for an n-feature test, in
    the same native -> reduced -> padded order as candidates(). Unlike the
    standard list this one also takes sets with binary/categorical features
    (used as numeric codes), sets above MAX_ROWS rows (subsampled), and pads
    sets down to n/pad_ratio columns wide: there are only ~35 continuous
    non-Friedman sets, too few at n >= 25."""
    path = os.path.join(os.path.dirname(pmlb.__file__), "all_summary_stats.tsv")
    d = pd.read_csv(path, sep="\t")
    d = d[(d.task == "regression") & (d.n_instances >= MIN_ROWS)
          & (d.n_instances <= EXTRA_MAX_ROWS)]
    d = d[~d.dataset.apply(lambda s: any(m in s for m in SYNTHETIC_MARKERS))]
    rng = random.Random(1000 * seed + n + 7)
    out = [(name, "native") for name in sorted(d[d.n_features == n].dataset)]
    bigger = sorted(d[(d.n_features > n) & (d.n_features <= MAX_RAW_FEATURES)].dataset)
    rng.shuffle(bigger)
    out += [(name, "reduced") for name in bigger]
    smaller = sorted(d[(d.n_features < n) & (d.n_features * pad_ratio >= n)].dataset)
    rng.shuffle(smaller)
    out += [(name, "padded") for name in smaller]
    return out


def get_extra_sets(n, k=10, seed=0, exclude=()):
    """Up to k non-Friedman test sets with n features (fewer if PMLB has
    fewer; no error), skipping the names in `exclude`. Same output format as
    get_test_sets, plus "rows_total" (rows before subsampling)."""
    out = {}
    for name, kind in extra_candidates(n, seed):
        if len(out) == k:
            break
        if name in exclude:
            continue
        try:
            X, y = _fetch(name)
        except ValueError as exc:
            print(f"[pmlb] skipping {name}: {exc}")
            continue
        raw_features = X.shape[1]
        ok = {"native": raw_features == n, "reduced": raw_features > n,
              "padded": raw_features < n}[kind]
        if not ok or y.std() == 0:
            print(f"[pmlb] skipping {name}: {raw_features} features for {kind} n={n}")
            continue
        rows_total = X.shape[0]
        if rows_total > MAX_ROWS:
            keep = torch.randperm(rows_total, generator=torch.Generator().manual_seed(seed))[:MAX_ROWS]
            X, y = X[keep], y[keep]
        X = to_n_features(X, y, n, kind, seed)
        Xz, yz, xst, yst = standardize(X, y)
        out[name] = {"X_raw": X, "y_raw": y, "X": Xz, "y": yz,
                     "x_stats": xst, "y_stats": yst, "kind": kind,
                     "raw_features": raw_features, "rows_total": rows_total}
    if len(out) < k:
        print(f"[pmlb] only {len(out)} non-Friedman extra sets available for n={n}")
    return out


def testset_table(sets_by_dim):
    """-> DataFrame (dim, dataset, kind, rows, raw_features) for the log."""
    rows = []
    for n, sets in sets_by_dim.items():
        for name, s in sets.items():
            rows.append({"dim": n, "dataset": name, "kind": s["kind"],
                         "rows": int(s["X"].shape[0]), "raw_features": s["raw_features"]})
    return pd.DataFrame(rows)
