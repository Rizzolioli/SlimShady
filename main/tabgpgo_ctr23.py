"""
Final held-out benchmark: readout TabGPGO on OpenML-CTR23 (tabgpgo/ctr23.py).

The method is frozen as `sparse_mi` from main_tabgpgo_dims_readout_ablate.py
(sparse nonlinear prior, MI column reordering, 32 fixed blocks, 128 synthetic
datasets per chunk, 500 generations, ridge lam 0.01, raw columns in the
readout). Training uses synthetic data only: no real set is tracked.

Stages
  evolve   one model per CTR23 width (19 widths, --seeds seeds) and the grid
           widths 3 5 25 50 100 (--grid-seeds seeds). Runs already present in
           --reuse-runs-from tags with the identical config are reused.
  eval     every method on every dataset x split, one CSV cache per method
           group (and --part), resumed per (dataset, split):
             tabgpgo      tabgpgo (native width), tabgpgo_g<D> for each grid
                          width D (narrower data zero-padded; wider data: basis
                          on the top-D MI columns, linear part on all columns),
                          random32 (same-size random basis, native width),
                          ridge (raw columns)
             tabpfn       TabPFN v3 (categorical columns flagged)
             slim6        the 6 SLIM-GSGP variants (+/* x 2SIG/1SIG/ABS, 500 iters,
                          pop 100), each fit on the full train split, plus
                          SLIM_best: per split, the variant with the lowest RMSE
                          on a 20% holdout of the train split (every variant
                          also fit on the other 80%); --workers processes
             trees        XGBoost, LightGBM, CatBoost, random forest: defaults
             trees_tuned  the same, random search (--n-tune configs incl. the
                          defaults) on a 20% holdout of the train split, early
                          stopping for the boosters, refit on the full train
  summary  merges the caches; median / mean R^2, mean rank and Wilcoxon tests
           on the 32 unseen sets (the 3 PMLB duplicates separately), results
           by width bucket, fit / predict time, TabGPGO training cost.

Protocol (identical for every method): 5 seeded 80/20 splits per dataset,
training rows capped at --max-train (seeded subsample; test split complete),
categorical -> integer codes, numeric NaN -> train median, all fitted on the
train split only. R^2 / RMSE on the original target scale.

  python main/tabgpgo_ctr23.py evolve                       # GPU
  python main/tabgpgo_ctr23.py evolve --widths 5 6 7 8 9    # split across processes
  python main/tabgpgo_ctr23.py eval --groups tabgpgo tabpfn
  python main/tabgpgo_ctr23.py eval --groups slim6 --workers 16
  python main/tabgpgo_ctr23.py eval --groups trees trees_tuned --part 1/2
  python main/tabgpgo_ctr23.py eval --groups trees trees_tuned --part 2/2
  python main/tabgpgo_ctr23.py summary
Outputs (main/log/): <tag>_cache_<group>[_p<i>of<k>].csv, <tag>_datasets.csv,
<tag>_eval_results.csv, <tag>_eval_per_dataset.csv, <tag>_manifest.csv, and
the evolution log <tag>_results.csv, <tag>_runs/.
"""
import argparse
import csv
import glob
import os
import pickle
import sys
import time
import uuid
import warnings

# LightGBM >= 4.6 records generic feature names even for numpy input, so
# sklearn warns at every predict; predictions are positional and unaffected
warnings.filterwarnings("ignore", message="X does not have valid feature names")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import torch

import main_tabgpgo_dims_readout_ablate as ablate
from main_tabgpgo_dims import Paths, _slim_baseline
from main_tabgpgo_dims_readout import (CONSTANT_SET_NAME, FUNCTION_SET_NAME, _design,
                                       _random_basis, _random_basis_terms, prepare_dim)
from main_tabgpgo_funcset import CONSTANT_SETS, FUNCTION_SETS, function_constant_set
from tabgpgo import ctr23
from tabgpgo.config import TabGPGOConfig
from tabgpgo.inference import block_raw_terms
from tabgpgo.readout import relevance_order, ridge_readout
from tabgpgo.tree_pool import make_terminals
from tabgpgo_dims_crossdim import adapt

LOG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "main", "log")
GROUPS = ["tabgpgo", "tabpfn", "slim6", "trees", "trees_tuned"]
SLIM6 = [   # (name, sig, two_trees, operator), the SLIM-GSGP paper's six variants
    ("SLIM+2SIG", True, True, "sum"), ("SLIM*2SIG", True, True, "mul"),
    ("SLIM+1SIG", True, False, "sum"), ("SLIM*1SIG", True, False, "mul"),
    ("SLIM+ABS", False, False, "sum"), ("SLIM*ABS", False, False, "mul")]
TREES = ["xgboost", "lightgbm", "catboost", "rf"]
COLS = ["did", "name", "width", "overlap", "split", "method", "seed", "rmse", "r2",
        "fit_s", "pred_s", "n_train", "info"]


# --------------------------------------------------------------------------- shared

def ablate_args(args):
    """The frozen sparse_mi setting, as the ablation script's args."""
    old = sys.argv
    sys.argv = ["ablate", "evolve", "--settings", "sparse_mi", "--gens", str(args.gens),
                "--pop", str(args.pop), "--max-blocks", "32", "--lam", "0.01",
                "--tag", args.tag, "--pool-tag", args.pool_tag]
    try:
        a = ablate.parse()
    finally:
        sys.argv = old
    return ablate.setting_args(a, "sparse_mi")


_TABLE = None


def datasets():
    global _TABLE
    if _TABLE is None:
        _TABLE = ctr23.table()
    return _TABLE


def run_dir(args, a, n, seed):
    """Run dir holding elite.pkl for (width, seed): own tag first, then reuse tags."""
    for tag in [args.tag, *args.reuse_runs_from]:
        d = os.path.join(Paths(tag).runs, ablate.run_tag(a, n, seed))
        if os.path.isfile(os.path.join(d, "elite.pkl")):
            return d
    return None


def width_jobs(args):
    """width -> number of seeds needed."""
    jobs = {}
    for w in sorted(set(datasets().width)):
        jobs[w] = max(jobs.get(w, 0), args.seeds)
    for w in args.grid:
        jobs[w] = max(jobs.get(w, 0), args.grid_seeds)
    if args.widths:
        jobs = {w: k for w, k in jobs.items() if w in args.widths}
    return dict(sorted(jobs.items()))


# --------------------------------------------------------------------------- evolve

def stage_evolve(args):
    a = ablate_args(args)
    paths = Paths(args.tag)
    paths.artifacts = Paths(args.pool_tag).artifacts
    p_c, constants = CONSTANT_SETS[CONSTANT_SET_NAME]
    device = TabGPGOConfig().get_device()
    run_id = uuid.uuid1()
    manifest = os.path.join(LOG, f"{args.tag}_manifest.csv")
    with function_constant_set(FUNCTION_SETS[FUNCTION_SET_NAME], constants):
        for w, k in width_jobs(args).items():
            todo = [s for s in range(k) if run_dir(args, a, w, s) is None]
            print(f"width {w}: {k - len(todo)}/{k} seeds already trained")
            if not todo:
                continue
            ctx = prepare_dim(a, paths, w, device, verbose=True, pool_fn=ablate.build_pool_setting,
                              sets_fn=lambda n, k: {})          # synthetic data only
            for s in todo:
                row = ablate._run_seed(a, paths, ctx, w, s, run_id, p_c)
                if row:
                    new = not os.path.exists(manifest)
                    with open(manifest, "a", newline="") as fh:
                        wr = csv.DictWriter(fh, fieldnames=list(row.keys()))
                        if new:
                            wr.writeheader()
                        wr.writerow(row)
            del ctx


# --------------------------------------------------------------------------- eval helpers

def metrics(y, pred):
    pred = np.nan_to_num(np.asarray(pred, dtype=np.float64), nan=float(np.mean(y)),
                         posinf=1e300, neginf=-1e300)
    sse = float(np.sum((y - pred) ** 2))
    sst = float(np.sum((y - y.mean()) ** 2))
    return float(np.sqrt(sse / len(y))), 1.0 - sse / sst if sst > 0 else float("nan")


def zviews(d):
    Xtr, Xte = torch.from_numpy(d["Xtr"]).float(), torch.from_numpy(d["Xte"]).float()
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd = torch.where(sd < 1e-8, torch.ones_like(sd), sd)
    ym, ys = float(d["ytr"].mean()), float(d["ytr"].std()) or 1.0
    ytr = torch.from_numpy((d["ytr"] - ym) / ys).float()
    return (Xtr - mu) / sd, (Xte - mu) / sd, ytr, ym, ys


class Cache:
    """One CSV of result rows per method group (and part); a (did, split) is
    done once its rows are written (all methods of the group at once)."""

    def __init__(self, path):
        self.path = path
        self.done = set()
        if os.path.exists(path):
            d = pd.read_csv(path, usecols=["did", "split"])
            self.done = set(zip(d.did.astype(int), d.split.astype(int)))

    def write(self, rows):
        new = not os.path.exists(self.path)
        with open(self.path, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=COLS)
            if new:
                w.writeheader()
            for r in rows:
                w.writerow({c: r.get(c, "") for c in COLS})
        if rows:
            self.done.add((int(rows[0]["did"]), int(rows[0]["split"])))


# ----------------------------------------------------------------------- method groups

class TabGPGOEval:
    def __init__(self, args):
        self.args = args
        self.a = ablate_args(args)
        self.p_c = CONSTANT_SETS[CONSTANT_SET_NAME][0]
        self.elites = {}
        self.terms = {}

    def models(self, D, n_seeds):
        if D not in self.elites:
            out = []
            for s in range(n_seeds):
                d = run_dir(self.args, self.a, D, s)
                if d is None:
                    print(f"  [tabgpgo] no trained model for width {D} seed {s}")
                    continue
                with open(os.path.join(d, "elite.pkl"), "rb") as fh:
                    out.append(pickle.load(fh))
            self.elites[D] = out
            self.terms[D] = make_terminals(D)
        return self.elites[D]

    def run(self, d, width):
        Xtr, Xte, ytr, ym, ys = zviews(d)
        t0 = time.perf_counter()
        mi = relevance_order(Xtr, ytr, "mi") if width > 1 else torch.zeros(1, dtype=torch.long)
        mi_s = time.perf_counter() - t0
        out = []

        def readout(method, seed, D, basis_fn, lam, info):
            mode = "native" if width == D else ("pad" if width < D else "trunc_allraw")
            btr, bte, rtr, rte = adapt(Xtr, Xte, mi, D)[mode]
            t0 = time.perf_counter()
            ftr = _design(rtr, *basis_fn(btr), True)
            Z = torch.zeros(1, ftr.shape[1])
            ridge_readout(ftr, ytr, Z, lam)                      # the fit
            fit_s = time.perf_counter() - t0 + mi_s
            t1 = time.perf_counter()
            fte = _design(rte, *basis_fn(bte), True)
            pred = ridge_readout(ftr, ytr, fte, lam)[1]
            pred_s = time.perf_counter() - t1
            out.append((method, seed, pred.numpy() * ys + ym, fit_s, pred_s, f"{info};{mode}"))

        widths = [(width, "tabgpgo", self.args.seeds)] + \
                 [(D, f"tabgpgo_g{D}", self.args.grid_seeds) for D in self.args.grid]
        for D, method, k in widths:
            for el in self.models(D, k):
                readout(method, el["seed"], D,
                        lambda X, el=el, D=D: block_raw_terms(el["pi"], X, el["registry"], self.terms[D]),
                        el["lam"], f"D={D}")
        self.models(width, self.args.seeds)
        for s in range(self.args.seeds):
            basis = _random_basis(32, self.terms[width], self.p_c, 10_000 + s)
            readout("random32", s, width,
                    lambda X, b=basis: _random_basis_terms(b, X, self.terms[width]), 0.01, f"D={width}")
        t0 = time.perf_counter()
        pred = ridge_readout(Xtr, ytr, Xte, 0.01)[1]
        out.append(("ridge", -1, pred.numpy() * ys + ym, time.perf_counter() - t0, 0.0, ""))
        return out


def run_tabpfn(d, split):
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion
    kw = dict(random_state=split)
    if d["cat_idx"]:
        kw["categorical_features_indices"] = d["cat_idx"]
    m = TabPFNRegressor.create_default_for_version(ModelVersion.V3, **kw)
    t0 = time.perf_counter()
    m.fit(d["Xtr"], d["ytr"])
    fit_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    pred = np.concatenate([m.predict(d["Xte"][i:i + 5000]) for i in range(0, len(d["Xte"]), 5000)])
    return [("tabpfn_v3", -1, pred, fit_s, time.perf_counter() - t1, "")]


def _slim_job(job):
    """Worker: one SLIM fit. part "full": fit on the train split, predict the
    test split; part "val": fit on 80% of the train split, RMSE on the other
    20% (z-scored target), used only to choose SLIM_best."""
    torch.set_num_threads(1)
    did, split, vname, part, max_train, iters, pop = job
    name, X, y, cats = ctr23.load(did)
    d = ctr23.prepare_split(X, y, cats, split, max_train)
    Xtr, Xte, ytr, ym, ys = zviews(d)
    _, sig, two, op = next(v for v in SLIM6 if v[0] == vname)
    t0 = time.perf_counter()
    if part == "val":
        perm = np.random.RandomState(3000 + split).permutation(len(ytr))
        n_val = max(1, int(round(0.2 * len(ytr))))
        va, fi = torch.from_numpy(perm[:n_val]), torch.from_numpy(perm[n_val:])
        p = _slim_baseline(vname, sig, two, op, Xtr[fi], ytr[fi], Xtr[va], split, iters, pop)
        err = float(torch.sqrt(torch.mean((p.float() - ytr[va]) ** 2)))
        return did, split, vname, part, (err if np.isfinite(err) else float("inf")), \
            time.perf_counter() - t0
    pred = _slim_baseline(vname, sig, two, op, Xtr, ytr, Xte, split, iters, pop)
    return did, split, vname, part, pred.numpy() * ys + ym, time.perf_counter() - t0


def run_slim6(args, todo, cache, rows_for, meta):
    """All 12 SLIM fits per (dataset, split) in a process pool; a split's rows
    are written once its 12 fits are done."""
    from concurrent.futures import ProcessPoolExecutor, as_completed
    jobs = [(did, s, v[0], part, args.max_train, args.slim_iters, args.slim_pop)
            for did, s in todo for v in SLIM6 for part in ("full", "val")]
    acc = {}
    with ProcessPoolExecutor(max(1, args.workers)) as ex:
        futs = [ex.submit(_slim_job, j) for j in jobs]
        for f in as_completed(futs):
            did, s, vname, part, val, dt = f.result()
            acc.setdefault((did, s), {})[(vname, part)] = (val, dt)
            got = acc[(did, s)]
            if len(got) < 2 * len(SLIM6):
                continue
            name, X, y, cats = ctr23.load(did)
            d = ctr23.prepare_split(X, y, cats, s, args.max_train)
            res = []
            for v in SLIM6:
                pred, dt_full = got[(v[0], "full")]
                res.append((v[0], -1, pred, dt_full, 0.0, f"val_rmse={got[(v[0], 'val')][0]:.4f}"))
            best = min(SLIM6, key=lambda v: got[(v[0], "val")][0])[0]
            total = sum(t for _, t in got.values())          # selection cost: all 12 fits
            res.append(("SLIM_best", -1, got[(best, "full")][0], total, 0.0, f"chosen={best}"))
            cache.write(rows_for(did, s, d, res))
            del acc[(did, s)]
            print(f"  [slim6] {meta.loc[did, 'name']} split {s}: best={best}", flush=True)


# -------------------------------------------------------------------------- trees

def _sample(kind, rng):
    u = rng.uniform
    if kind == "xgboost":
        return dict(learning_rate=10 ** u(-2, -0.5), max_depth=int(rng.randint(2, 11)),
                    subsample=u(0.5, 1), colsample_bytree=u(0.5, 1),
                    min_child_weight=10 ** u(0, 2), reg_lambda=10 ** u(-3, 1), reg_alpha=10 ** u(-8, 0))
    if kind == "lightgbm":
        return dict(learning_rate=10 ** u(-2, -0.5), num_leaves=int(2 ** u(3, 8)),
                    min_child_samples=int(2 ** u(1, 6.6)), subsample=u(0.5, 1), subsample_freq=1,
                    colsample_bytree=u(0.5, 1), reg_lambda=10 ** u(-3, 1))
    if kind == "catboost":
        return dict(learning_rate=10 ** u(-2, -0.5), depth=int(rng.randint(4, 11)),
                    l2_leaf_reg=10 ** u(0, 1), bagging_temperature=u(0, 1),
                    random_strength=10 ** u(-2, 1))
    return dict(max_features=[1.0, 0.5, 0.33, "sqrt"][rng.randint(4)],
                min_samples_leaf=[1, 2, 4, 8, 16][rng.randint(5)],
                max_depth=[None, 8, 16, 32][rng.randint(4)], n_estimators=300)


def _fit_tree(kind, params, Xtr, ytr, cat_idx, seed, n_jobs, device, val=None, n_est=None):
    """Fit one model. val=(X, y) turns on early stopping (boosters, cap 2000
    rounds); n_est fixes the number of rounds. Returns (model, best_rounds)."""
    p = dict(params)
    if kind == "xgboost":
        from xgboost import XGBRegressor
        if val is not None:
            p.update(n_estimators=2000, early_stopping_rounds=50)
        elif n_est:
            p.update(n_estimators=n_est)
        m = XGBRegressor(**p, tree_method="hist", device=device, random_state=seed, n_jobs=n_jobs)
        m.fit(Xtr, ytr, **({"eval_set": [val], "verbose": False} if val is not None else {}))
        return m, (m.best_iteration + 1 if val is not None else None)
    if kind == "lightgbm":
        import lightgbm as lgb
        if val is not None:
            p.update(n_estimators=2000)
        elif n_est:
            p.update(n_estimators=n_est)
        m = lgb.LGBMRegressor(**p, random_state=seed, n_jobs=n_jobs, verbose=-1)
        kw = {"categorical_feature": cat_idx} if cat_idx else {}
        if val is not None:
            kw.update(eval_set=[val], callbacks=[lgb.early_stopping(50, verbose=False)])
        m.fit(Xtr, ytr, **kw)
        return m, (m.best_iteration_ if val is not None else None)
    if kind == "catboost":
        from catboost import CatBoostRegressor
        if val is not None:
            p.update(iterations=2000)
        elif n_est:
            p.update(iterations=n_est)
        m = CatBoostRegressor(**p, random_seed=seed, thread_count=n_jobs, verbose=0,
                              allow_writing_files=False)
        kw = {"cat_features": cat_idx} if cat_idx else {}
        if val is not None:
            kw.update(eval_set=_cb(*val, cat_idx), early_stopping_rounds=50)
        m.fit(_cb(Xtr, None, cat_idx), ytr, **kw)
        return m, (m.get_best_iteration() + 1 if val is not None else None)
    from sklearn.ensemble import RandomForestRegressor
    m = RandomForestRegressor(**p, random_state=seed, n_jobs=n_jobs)
    m.fit(Xtr, ytr)
    return m, None


def _cb(X, y, cat_idx):
    """CatBoost wants integer categorical columns: a DataFrame (or Pool with y)."""
    df = pd.DataFrame(X)
    for c in cat_idx:
        df[c] = df[c].astype(np.int64)
    if y is None:
        return df
    from catboost import Pool
    return Pool(df, y, cat_features=cat_idx or None)


def _predict(kind, m, X, cat_idx):
    return m.predict(_cb(X, None, cat_idx) if kind == "catboost" else X)


def run_trees(d, split, tuned, n_tune, n_jobs, device):
    Xtr, ytr, Xte, cat = d["Xtr"], d["ytr"], d["Xte"], d["cat_idx"]
    out = []
    for kind in TREES:
        t0 = time.perf_counter()
        if not tuned:
            m, _ = _fit_tree(kind, {}, Xtr, ytr, cat, split, n_jobs, device)
            info = "defaults"
        else:
            rng = np.random.RandomState(1000 + split)
            perm = np.random.RandomState(2000 + split).permutation(len(ytr))
            n_val = max(1, int(round(0.2 * len(ytr))))
            va, fi = perm[:n_val], perm[n_val:]
            best = None
            for i in range(n_tune):
                params = {} if i == 0 else _sample(kind, rng)
                es = (Xtr[va], ytr[va]) if (i > 0 and kind != "rf") else None
                m, rounds = _fit_tree(kind, params, Xtr[fi], ytr[fi], cat, split, n_jobs, device, val=es)
                score = metrics(ytr[va], _predict(kind, m, Xtr[va], cat))[0]
                if best is None or score < best[0]:
                    best = (score, params, rounds)
            _, params, rounds = best
            m, _ = _fit_tree(kind, params, Xtr, ytr, cat, split, n_jobs, device, n_est=rounds)
            info = f"tuned{n_tune};rounds={rounds};" + ";".join(f"{k}={v}" for k, v in params.items())
        fit_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        pred = _predict(kind, m, Xte, cat)
        out.append((kind + ("_tuned" if tuned else ""), -1, pred, fit_s, time.perf_counter() - t1, info))
    return out


# --------------------------------------------------------------------------- eval

def stage_eval(args):
    tab = datasets()
    tab.to_csv(os.path.join(LOG, f"{args.tag}_datasets.csv"), index=False)
    if args.datasets:
        tab = tab[tab.name.isin(args.datasets) | tab.did.astype(str).isin(args.datasets)]
    jobs = [(int(r.did), s) for r in tab.sort_values("rows", ascending=False).itertuples()
            for s in range(args.splits)]
    i, k = (int(x) for x in args.part.split("/"))
    jobs = jobs[i - 1::k]                         # round-robin shard, largest sets first
    suffix = f"_p{i}of{k}" if k > 1 else ""
    meta = tab.set_index("did")
    p_c, constants = CONSTANT_SETS[CONSTANT_SET_NAME]
    torch.set_num_threads(args.threads)

    def rows_for(did, split, d, results):
        m = meta.loc[did]
        rows = []
        for method, seed, pred, fit_s, pred_s, info in results:
            rmse, r2 = metrics(d["yte"], pred)
            rows.append({"did": did, "name": m["name"], "width": int(m.width), "overlap": m.overlap or "",
                         "split": split, "method": method, "seed": seed, "rmse": rmse, "r2": r2,
                         "fit_s": fit_s, "pred_s": pred_s, "n_train": len(d["ytr"]), "info": info})
        return rows

    for group in args.groups:
        cache = Cache(os.path.join(LOG, f"{args.tag}_cache_{group}{suffix}.csv"))
        todo = [(did, s) for did, s in jobs if (did, s) not in cache.done]
        print(f"[{group}] {len(todo)} of {len(jobs)} (dataset, split) jobs to run", flush=True)
        if group == "slim6":
            run_slim6(args, todo, cache, rows_for, meta)
            continue
        tg = TabGPGOEval(args) if group == "tabgpgo" else None
        loaded = {}
        with function_constant_set(FUNCTION_SETS[FUNCTION_SET_NAME], constants):
            for did, s in todo:
                if did not in loaded:
                    loaded = {did: ctr23.load(did)}           # keep one dataset in memory
                name, X, y, cats = loaded[did]
                d = ctr23.prepare_split(X, y, cats, s, args.max_train)
                t0 = time.perf_counter()
                if group == "tabgpgo":
                    res = tg.run(d, X.shape[1])
                elif group == "tabpfn":
                    res = run_tabpfn(d, s)
                else:
                    res = run_trees(d, s, group == "trees_tuned", args.n_tune, args.threads, args.tree_device)
                cache.write(rows_for(did, s, d, res))
                print(f"  [{group}] {name} (w={X.shape[1]}, n_train={len(d['ytr'])}) split {s}: "
                      f"{len(res)} methods in {time.perf_counter() - t0:.1f}s", flush=True)


# --------------------------------------------------------------------------- summary

def training_cost(args):
    """Median TabGPGO training wall time (hours) per width, from the per-gen logs."""
    out = {}
    for tag in [args.tag, *args.reuse_runs_from]:
        f = Paths(tag).log
        if not os.path.exists(f):
            continue
        d = pd.read_csv(f, header=None, usecols=[0, 3, 6])
        d = d[d[0].astype(str).str.startswith("READOUT_sparse_mi_dim")]
        for (algo, seed), g in d.groupby([0, 3]):
            w = int(str(algo).rsplit("dim", 1)[1])
            out.setdefault(w, []).append(g[6].astype(float).sum() / 3600)
    return {w: round(float(np.median(v)), 3) for w, v in sorted(out.items())}


def stage_summary(args):
    from scipy.stats import wilcoxon
    files = sorted(f for f in glob.glob(os.path.join(LOG, f"{args.tag}_cache_*.csv"))
                   if os.path.basename(f)[len(args.tag) + 7:].split(".")[0].split("_p")[0] in GROUPS)
    if not files:
        raise SystemExit("no cache files")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df["overlap"] = df["overlap"].fillna("")
    df.to_csv(os.path.join(LOG, f"{args.tag}_eval_results.csv"), index=False)
    per = df.groupby(["did", "name", "width", "overlap", "method"]).agg(
        r2=("r2", "mean"), rmse=("rmse", "mean"), fit_s=("fit_s", "median"),
        pred_s=("pred_s", "median"), n=("r2", "size")).reset_index()
    per.to_csv(os.path.join(LOG, f"{args.tag}_eval_per_dataset.csv"), index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)

    for label, sub in [("unseen (32)", per[per.overlap == ""]), ("PMLB duplicates (3)", per[per.overlap != ""])]:
        if sub.empty:
            print(f"\n######## {label}: no results ########")
            continue
        piv = sub.pivot_table(index="name", columns="method", values="r2")
        piv = piv.dropna(axis=1, thresh=max(1, int(0.8 * len(piv))))     # methods run on ~all sets
        full = piv.dropna()
        print(f"\n######## {label}: {len(piv)} sets, {len(full)} with every method ########")
        ranks = full.rank(axis=1, ascending=False).mean()
        ref = "tabgpgo" if "tabgpgo" in full else None
        rows = []
        for m in piv.columns:
            r = {"method": m, "median_r2": piv[m].median(), "mean_r2": piv[m].mean(),
                 "mean_rank": ranks.get(m, np.nan),
                 "fit_s": sub[sub.method == m].fit_s.median(), "pred_s": sub[sub.method == m].pred_s.median()}
            if ref and m != ref:
                dd = (full[ref] - full[m]).dropna()
                r["tabgpgo_wins"] = f"{int((dd > 0).sum())}/{len(dd)}"
                r["tabgpgo_minus"] = dd.median()
                r["wilcoxon_p"] = wilcoxon(dd).pvalue if (dd != 0).sum() > 5 else np.nan
            rows.append(r)
        print(pd.DataFrame(rows).sort_values("mean_rank").round(4).to_string(index=False))
        if label.startswith("unseen"):
            b = pd.cut(sub.drop_duplicates("name").set_index("name").width, [0, 8, 15, 32, 1000],
                       labels=["5-8", "9-15", "16-32", "33+"])
            print("\nmedian R^2 by width bucket:")
            print(piv.groupby(b.reindex(piv.index), observed=False).median().round(3).T.to_string())
        else:
            print(piv.round(3).T.to_string())
    print("\nTabGPGO training cost, median hours per run, by width:", training_cost(args))


# --------------------------------------------------------------------------- cli

def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["evolve", "eval", "summary"])
    ap.add_argument("--tag", default="tabgpgo_ctr23")
    ap.add_argument("--pool-tag", default="tabgpgo_dims_readout",
                    help="synthetic pool cache shared with the dims studies")
    ap.add_argument("--reuse-runs-from", nargs="*", default=["tabgpgo_dims_readout_sparse"],
                    help="tags whose sparse_mi runs (same config) count as already trained")
    ap.add_argument("--seeds", type=int, default=3, help="seeds per native-width model")
    ap.add_argument("--grid", type=int, nargs="+", default=[3, 5, 25, 50, 100])
    ap.add_argument("--grid-seeds", type=int, default=5)
    ap.add_argument("--widths", type=int, nargs="*", help="evolve: only these widths")
    ap.add_argument("--gens", type=int, default=500)
    ap.add_argument("--pop", type=int, default=200)
    ap.add_argument("--groups", nargs="+", default=GROUPS, choices=GROUPS)
    ap.add_argument("--datasets", nargs="*", help="eval: only these CTR23 names or OpenML ids")
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--max-train", type=int, default=10_000)
    ap.add_argument("--part", default="1/1", help="i/k: run every k-th (dataset, split) job from i")
    ap.add_argument("--threads", type=int, default=8, help="CPU threads (torch, tree libraries)")
    ap.add_argument("--workers", type=int, default=1, help="processes for the slim6 group")
    ap.add_argument("--slim-iters", type=int, default=500)
    ap.add_argument("--slim-pop", type=int, default=100)
    ap.add_argument("--n-tune", type=int, default=20, help="configs per tuned tree model (incl. defaults)")
    ap.add_argument("--tree-device", default="cpu", help="XGBoost device (cpu / cuda)")
    return ap.parse_args()


if __name__ == "__main__":
    args = parse()
    {"evolve": stage_evolve, "eval": stage_eval, "summary": stage_summary}[args.stage](args)
