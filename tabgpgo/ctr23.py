"""
OpenML-CTR23 (study 353): 35 curated regression datasets, the final held-out
benchmark for the readout TabGPGO. Nothing in the method was designed on it.

load(did) downloads the dataset's parquet file once (cached in
main/log/ctr23_cache/), drops OpenML's ignore attributes, and returns the raw
feature DataFrame, the target, and the categorical column names.

prepare_split(...) makes one 80/20 split with every preprocessing step fitted
on the training rows only:
  - training rows capped at max_train (a seeded subsample; the test split is
    never subsampled), same rows for every method
  - categorical columns -> integer codes (train categories in sorted order;
    missing / unseen -> one extra code)
  - numeric missing values -> training-split median
Width = number of feature columns after dropping ignore attributes.

Three datasets duplicate PMLB sets used during development (OVERLAP); report
them separately from the 32 unseen ones.
"""
import json
import os
import urllib.request

import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = os.path.join(REPO_ROOT, "main", "log", "ctr23_cache")
API = "https://www.openml.org/api/v1/json/data/{}"

CTR23_IDS = [41021, 44956, 44957, 44958, 44959, 44960, 44962, 44963, 44964, 44965, 44966,
             44967, 44969, 44970, 44971, 44972, 44973, 44974, 44975, 44976, 44977, 44978,
             44979, 44980, 44981, 44983, 44984, 44987, 44989, 44990, 44992, 44993, 44994,
             45012, 45402]

# CTR23 name -> the PMLB set seen during development
OVERLAP = {"california_housing": "537_houses",
           "cpu_activity": "197_cpu_act / 573_cpu_act",
           "geographical_origin_of_music": "4544_GeographicalOriginalofMusic"}


def _get(url, path):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".part"
        urllib.request.urlretrieve(url, tmp)
        os.replace(tmp, path)
    return path


def describe(did):
    path = _get(API.format(did), os.path.join(CACHE_DIR, f"{did}.json"))
    with open(path) as fh:
        return json.load(fh)["data_set_description"]


def _as_list(v):
    if v is None:
        return []
    return [v] if isinstance(v, str) else list(v)


def load(did):
    """-> (name, X DataFrame, y float64 array, categorical column names)."""
    d = describe(did)
    df = pd.read_parquet(_get(d["parquet_url"], os.path.join(CACHE_DIR, f"{did}.pq")))
    target = d["default_target_attribute"]
    drop = set()
    for ign in _as_list(d.get("ignore_attribute")) + _as_list(d.get("row_id_attribute")):
        if ign in df.columns:
            drop.add(ign)
        else:   # OpenML truncates long ignore lists: treat a non-column entry as a prefix
            drop |= {c for c in df.columns if c.startswith(ign) and c != target}
    y = pd.to_numeric(df[target], errors="coerce").to_numpy(dtype=np.float64)
    X = df.drop(columns=sorted(drop | {target}))
    keep = np.isfinite(y)
    X, y = X.loc[keep].reset_index(drop=True), y[keep]
    cats = [c for c in X.columns
            if not (pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c]))]
    return d["name"], X, y, cats


def split_indices(n, split, p_test=0.2, max_train=10_000):
    """Seeded 80/20 split; the train part is capped at max_train rows."""
    perm = np.random.RandomState(split).permutation(n)
    n_te = int(round(p_test * n))
    te, tr = perm[:n_te], perm[n_te:]
    return np.sort(tr[:max_train]), np.sort(te)


def prepare_split(X, y, cats, split, max_train=10_000):
    """-> dict(Xtr, Xte float32, ytr, yte float64, cat_idx list, n_train_full)."""
    tr, te = split_indices(len(y), split, max_train=max_train)
    Xtr, Xte = X.iloc[tr], X.iloc[te]
    out_tr, out_te = [], []
    for c in X.columns:
        if c in cats:
            levels = sorted(Xtr[c].dropna().astype(str).unique())
            code = {v: i for i, v in enumerate(levels)}
            other = len(levels)
            f = lambda s: s.astype(object).map(lambda v: code.get(str(v), other)
                                               if pd.notna(v) else other).to_numpy(np.float64)
            out_tr.append(f(Xtr[c]))
            out_te.append(f(Xte[c]))
        else:
            a_tr = pd.to_numeric(Xtr[c], errors="coerce").to_numpy(np.float64)
            a_te = pd.to_numeric(Xte[c], errors="coerce").to_numpy(np.float64)
            med = np.nanmedian(a_tr) if np.isfinite(a_tr).any() else 0.0
            out_tr.append(np.where(np.isfinite(a_tr), a_tr, med))
            out_te.append(np.where(np.isfinite(a_te), a_te, med))
    return {"Xtr": np.stack(out_tr, 1).astype(np.float32), "Xte": np.stack(out_te, 1).astype(np.float32),
            "ytr": y[tr], "yte": y[te],
            "cat_idx": [i for i, c in enumerate(X.columns) if c in cats],
            "n_train_full": len(y) - len(te)}


def table():
    """-> DataFrame of all CTR23 sets: did, name, width, rows, n_cat, overlap."""
    rows = []
    for did in CTR23_IDS:
        name, X, y, cats = load(did)
        rows.append({"did": did, "name": name, "width": X.shape[1], "rows": len(y),
                     "n_cat": len(cats), "missing": int(X.isna().sum().sum()),
                     "overlap": OVERLAP.get(name, "")})
    return pd.DataFrame(rows).sort_values(["width", "name"]).reset_index(drop=True)
