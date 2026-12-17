"""
Ablation of the readout TabGPGO (main_tabgpgo_dims_readout.py): does any of
these make the evolved basis beat a same-size random basis?

Settings (each vs. `base`, the readout defaults at the same generation budget):
  base       readout defaults (D=32 tasks/chunk, k<=32, sweep patience 5)
  hxo        head crossover, p_xo=0.2
  bxo        term crossover, p_bxo=0.3 (child = random mix of both parents' blocks)
  sweep10    forced diversity: replace the worst half of the population with
             fresh individuals every 10 generations (the patience-5 sweep in
             `base` effectively never fires: the elite keeps improving on the
             active task chunk, and each chunk switch resets the counter)
  sparse_mi  fixk_D128 trained on the sparse nonlinear prior (tabgpgo/prior/
             sparse_nl.py) with every dataset's columns sorted by mutual
             information with the target (tabgpgo.readout.relevance_order,
             computed on train rows only: the inner-train rows of each
             synthetic dataset, the train split of each test set). The only
             setup where synthetic score predicted real score at dims 5 and 25
             (main/tabgpgo_dims_basis_corr.py: Spearman +0.28 / +0.33).
             Its eval adds a matching random_basis_mi control.
  fixk_D128  basis fixed at 32 blocks (grow to 32, then swap mutations only)
             + 128 synthetic datasets per chunk (less noisy fitness)
  sparse_raw sparse_mi without the column reordering   } which half of
  tabpfn_mi  fixk_D128 (TabPFN prior) + mi reordering   } sparse_mi matters

--extra-sets K (default 10) adds up to K non-Friedman PMLB sets per dim to the
eval only (tabgpgo.pmlb_sets.get_extra_sets: no Friedman / BNG / artificial
generators; evolution still tracks the standard 5), so existing elites can be
re-evaluated on them without re-evolving. Eval rows carry `source`
(standard|extra) and `group` (friedman|other); the summary is split by group.

Eval extras:
  --lam-cv (default on; --no-lam-cv) adds a `<method>_cv` twin of every
      readout / ridge_raw / random_basis row with the ridge strength chosen by
      5-fold CV on the train split (tabgpgo.readout.LAM_GRID); `lam` column.
  --with-tabpfn / --with-slim add TabPFN v3 and SLIM+2SIG (500 iters, pop 100,
      as in main_tabgpgo_dims.py) on every set/split. Both are cached per
      (dim, dataset, split, method) in <tag>_baselines_cache.csv, so re-running
      the eval (or adding one baseline later) never refits them.

Defaults: dims 5 and 25 (where the evolved basis lost most to the random
basis), 3 seeds, 500 generations (the full runs stopped improving by ~500).
Same synthetic pool (the readout run's cache is reused), same PMLB test sets,
same 80/20 splits as main_tabgpgo_dims*.py.

  python main/main_tabgpgo_dims_readout_ablate.py all
  python main/main_tabgpgo_dims_readout_ablate.py evolve --settings bxo sweep10 --dims 5
  python main/main_tabgpgo_dims_readout_ablate.py eval
A reduced smoke run:
  python main/main_tabgpgo_dims_readout_ablate.py all --dims 3 --seeds 1 --gens 10 \\
      --n-synth 160 --n-monitor 16 --pop 30 --splits 1 --tag tabgpgo_dims_readout_ablate_smoke

Outputs (main/log/, <tag> = --tag, default tabgpgo_dims_readout_ablate):
<tag>_results.csv (per-generation log, readout schema), <tag>_manifest.csv,
<tag>_runs/, <tag>_checkpoints/, <tag>_eval_results.csv, <tag>_eval_median.csv
(methods: readout_<setting>, random_basis, ridge_raw).
"""
import argparse
import copy
import csv
import dataclasses
import glob
import os
import pickle
import sys
import uuid

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time

import pandas as pd
import torch

from main_tabgpgo_dims import (SLIM_VARIANTS, Paths, _EncoderStub, _score, _slim_baseline,
                               _tabpfn_baseline, build_pool)
from main_tabgpgo_dims_readout import (CONSTANT_SET_NAME, FUNCTION_SET_NAME, HPT_OVERRIDES,
                                       POOL_VERIFY_BUDGET_BYTES, VARIANT, _design,
                                       _random_basis, _random_basis_terms, prepare_dim)
from main_tabgpgo_funcset import CONSTANT_SETS, FUNCTION_SETS, function_constant_set
from tabgpgo.config import TabGPGOConfig
from tabgpgo.evolution_freshpool import RunInterrupted, build_adapter, to_registry
from tabgpgo.evolution_readout import ReadoutSLIM
from tabgpgo.inference import block_raw_terms, reconstruct_expression, save_run, verify_inference
from tabgpgo.pmlb_sets import get_extra_sets, get_test_sets, is_friedman, standardize
from tabgpgo.preprocessing import zscore
from tabgpgo.prior import generate_datasets
from tabgpgo.readout import relevance_order, ridge_readout, ridge_readout_cv
from tabgpgo.tree_pool import make_terminals
from utils.utils import train_test_split

CHECKPOINT_EVERY = 250
BASE = dict(p_xo=0.0, p_bxo=0.0, patience=5, sweep_every=0, fixed_k=None, tasks_per_chunk=32,
            backend="tabpfn_v1", reorder="none")
SETTINGS = {
    "base":      {},
    "hxo":       dict(p_xo=0.2),
    "bxo":       dict(p_bxo=0.3),
    "sweep10":   dict(sweep_every=10),
    "fixk_D128": dict(fixed_k="max", tasks_per_chunk=128),   # "max" -> --max-blocks
    "sparse_mi": dict(fixed_k="max", tasks_per_chunk=128, backend="sparse_nl", reorder="mi"),
    "sparse_raw": dict(fixed_k="max", tasks_per_chunk=128, backend="sparse_nl", reorder="none"),
    "tabpfn_mi": dict(fixed_k="max", tasks_per_chunk=128, backend="tabpfn_v1", reorder="mi"),
}


def setting_args(args, name):
    """args with the setting's overrides applied (a copy)."""
    s = {**BASE, **SETTINGS[name]}
    a = copy.copy(args)
    for k, v in s.items():
        setattr(a, k, v)
    if a.fixed_k == "max":
        a.fixed_k = a.max_blocks
    a.setting = name
    return a


def run_tag(a, n, seed):
    return f"{a.setting}_k{a.max_blocks}_gens{a.gens}_pop{a.pop}_dim{n}_seed{seed}"


def build_pool_setting(a, paths, n, verbose=True):
    """Synthetic pool for a setting. The default (tabpfn_v1, no reordering)
    is the shared main_tabgpgo_dims cache; otherwise the pool is generated
    with a.backend (same seed 42) and, if a.reorder, each dataset's columns
    are sorted by relevance computed on its inner-train rows (the first 80%,
    the rows ReadoutSLIM fits its readout on). Cached per backend/reorder."""
    if a.backend == "tabpfn_v1" and a.reorder == "none":
        return build_pool(a, paths, n, verbose)
    os.makedirs(paths.artifacts, exist_ok=True)
    f = os.path.join(paths.artifacts,
                     f"pool_dim{n}_{a.n_synth}x{a.n_rows}_{a.backend}_reorder-{a.reorder}.pt")
    if os.path.exists(f):
        if verbose:
            print(f"[cached] dim {n} synthetic pool <- {os.path.basename(f)}")
        d = torch.load(f, weights_only=True)
        return d["X"], d["y"]
    t0 = time.time()
    n_fit = int(round(0.8 * a.n_rows))
    xs, ys = [], []
    for X, y in generate_datasets(a.n_synth, a.n_rows, n, n, seed=42, backend=a.backend):
        X, y = zscore(X)[0].float(), zscore(y.reshape(-1, 1))[0].flatten().float()
        if a.reorder != "none":
            X = X[:, relevance_order(X[:n_fit], y[:n_fit], a.reorder)]
        xs.append(X)
        ys.append(y)
    X, y = torch.cat(xs), torch.cat(ys)
    torch.save({"X": X, "y": y}, f)
    if verbose:
        print(f"[computed] dim {n} {a.backend}/reorder-{a.reorder} pool {tuple(X.shape)} "
              f"in {time.time() - t0:.1f}s")
    return X, y


def reorder_tracking_sets(sets, method):
    """Column-sort each test set for the per-generation tracking, using the
    same 80% rows ReadoutSLIM.elite_val_metrics fits on (perm seed 0)."""
    out = {}
    for name, s in sets.items():
        X, y = s["X"], s["y"]
        perm = torch.randperm(X.shape[0], generator=torch.Generator().manual_seed(0))
        tr = perm[:max(2, int(round(0.8 * X.shape[0])))]
        order = relevance_order(X[tr], y[tr], method)
        out[name] = {**s, "X": X[:, order]}
    return out


def _run_seed(a, paths, ctx, n, seed, unique_run_id, p_c):
    tag = run_tag(a, n, seed)
    algo = f"READOUT_{a.setting}_dim{n}"
    run_dir = os.path.join(paths.runs, tag)
    if os.path.isfile(os.path.join(run_dir, "elite.pkl")):
        print(f"[{tag}] already completed -> skipping")
        return None
    sets = ctx["sets"]
    cfg = dataclasses.replace(
        TabGPGOConfig(), val_datasets=tuple(sets.keys()), n_synth_datasets=a.n_synth,
        n_rows=a.n_rows, n_gens=a.gens, stagnation_patience=a.patience, p_xo=a.p_xo, p_c=p_c,
        log_path=paths.log, run_dir_base=paths.runs, artifacts_dir=paths.artifacts,
        **{**HPT_OVERRIDES, "pop_size": a.pop})
    device = ctx["T_train"].device
    T_val = {k: v["X"].to(device) for k, v in sets.items()}
    val_targets = {k: v["y"].to(device) for k, v in sets.items()}
    val_y_stats = {k: v["y_stats"] for k, v in sets.items()}
    T0, y0 = ctx["chunks"][0]
    common = (T0, T_val, y0, val_targets, val_y_stats, ctx["TERMINALS"])
    rot = dict(dataset_chunks=ctx["chunks"], dataset_switch_every=a.switch_every)
    kw = dict(n_per_dataset=a.n_rows, max_blocks=a.max_blocks, lam=a.lam, monitor=ctx["monitor"],
              include_raw=True, p_bxo=a.p_bxo, fixed_k=a.fixed_k, sweep_every=a.sweep_every)
    os.makedirs(paths.ckpt, exist_ok=True)
    ckpt = os.path.join(paths.ckpt, tag + ".ckpt")
    solve_kw = dict(log_path=paths.log, verbose=1, checkpoint_every=CHECKPOINT_EVERY,
                    checkpoint_path=ckpt)
    def with_snapshots(opt):
        """Save the elite (same format as elite.pkl) every a.snapshot_every
        generations to <run_dir>/snapshots/gen<g>.pkl, for the eval's
        per-generation-budget comparison. Wraps the instance's _log, which
        solve() calls once per generation."""
        if not a.snapshot_every:
            return opt
        orig = opt._log

        def _log(gen, *args_, **kw_):
            orig(gen, *args_, **kw_)
            if gen and gen % a.snapshot_every == 0 and gen < a.gens:
                pi_s, reg_s = to_registry(opt.elite)
                os.makedirs(os.path.join(run_dir, "snapshots"), exist_ok=True)
                with open(os.path.join(run_dir, "snapshots", f"gen{gen}.pkl"), "wb") as fh:
                    pickle.dump({"pi": pi_s, "registry": reg_s, "fitness": opt.elite.fitness,
                                 "dim": n, "seed": seed, "setting": a.setting, "gen": gen,
                                 "include_raw": True, "lam": a.lam, "backend": a.backend,
                                 "reorder": a.reorder}, fh)
        opt._log = _log
        return opt

    try:
        if os.path.exists(ckpt):
            opt, population, done, run_info = ReadoutSLIM.resume_from_checkpoint(
                ckpt, cfg, VARIANT, *common, seed=seed, readout_kw=kw, **rot)
            opt.algo = algo
            with_snapshots(opt)
            print(f"[{tag}] resuming from generation {done}")
            elite = opt.solve(run_info=run_info, resume_population=population,
                              resume_start_gen=done + 1, **solve_kw)
        else:
            opt = ReadoutSLIM(cfg, VARIANT, *common, seed=seed, **rot, **kw)
            opt.algo = algo
            with_snapshots(opt)
            elite = opt.solve(run_info=[algo, unique_run_id, "synthetic_prior"], **solve_kw)
    except RunInterrupted as exc:
        print(f"[{tag}] interrupted, checkpointed at generation {exc.completed_gen}. Re-run to resume.")
        raise SystemExit(0)

    _, probe = to_registry(elite)
    T_tr = ctx["T_train"]
    max_rows = min(T_tr.shape[0], max(1000, POOL_VERIFY_BUDGET_BYTES // (max(len(probe), 1) * 4)))
    if max_rows < T_tr.shape[0]:
        T_tr = T_tr[torch.randperm(T_tr.shape[0], device=T_tr.device)[:max_rows]]
    pi, registry, pool = build_adapter(elite, T_tr, ctx["TERMINALS"])
    verify_inference(pi, pool, T_tr, registry, ctx["TERMINALS"])
    save_run(run_dir, cfg, _EncoderStub(), registry, pi, *VARIANT, algo, seed=seed,
             expression=reconstruct_expression(pi, registry))
    pi, registry = to_registry(elite)
    mon_rmse, mon_r2 = opt._global_pool_metrics()
    with open(os.path.join(run_dir, "elite.pkl"), "wb") as fh:
        pickle.dump({"pi": pi, "registry": registry, "fitness": elite.fitness, "dim": n,
                     "seed": seed, "setting": a.setting, "include_raw": True, "lam": a.lam,
                     "backend": a.backend, "reorder": a.reorder}, fh)
    print(f"[{tag}] done: monitor_rmse={mon_rmse:.4f} monitor_median_R2={mon_r2:.3f} "
          f"blocks={len(elite.blocks)}")
    return {"run_id": unique_run_id, "setting": a.setting, "dim": n, "seed": seed,
            "elite_readout_rmse": elite.fitness, "monitor_rmse": mon_rmse,
            "monitor_median_r2": mon_r2, "elite_blocks": len(elite.blocks), "run_dir": run_dir}


def stage_evolve(args, paths):
    p_c, constants = CONSTANT_SETS[CONSTANT_SET_NAME]
    device = TabGPGOConfig().get_device()
    unique_run_id = uuid.uuid1()
    rows = []
    with function_constant_set(FUNCTION_SETS[FUNCTION_SET_NAME], constants):
        for n in args.dims:
            for name in args.settings:
                a = setting_args(args, name)
                ctx = prepare_dim(a, paths, n, device, verbose=(name == args.settings[0]),
                                  pool_fn=build_pool_setting)
                if a.reorder != "none":
                    ctx["sets"] = reorder_tracking_sets(ctx["sets"], a.reorder)
                for seed in range(args.seed_start, args.seed_start + args.seeds):
                    row = _run_seed(a, paths, ctx, n, seed, unique_run_id, p_c)
                    if row:
                        rows.append(row)
                        new = not os.path.exists(paths.manifest)
                        with open(paths.manifest, "a", newline="") as fh:
                            w = csv.DictWriter(fh, fieldnames=list(row.keys()))
                            if new:
                                w.writeheader()
                            w.writerow(row)
                del ctx
    print(f"{len(rows)} new runs; manifest -> {paths.manifest}")


class BaselineCache:
    """(dim, dataset, split, method) -> (rmse_raw, r2), appended to a CSV as
    each fit finishes so an interrupted eval loses nothing."""
    COLS = ["dim", "dataset", "split", "method", "rmse_raw", "r2"]

    def __init__(self, path):
        self.path = path
        self.d = {}
        if os.path.exists(path):
            for r in pd.read_csv(path).itertuples(index=False):
                self.d[(int(r.dim), r.dataset, int(r.split), r.method)] = (r.rmse_raw, r.r2)

    def get(self, key, fit):
        if key not in self.d:
            self.d[key] = fit()
            new = not os.path.exists(self.path)
            with open(self.path, "a", newline="") as fh:
                w = csv.writer(fh)
                if new:
                    w.writerow(self.COLS)
                w.writerow([*key, *self.d[key]])
        return self.d[key]


def _baselines(args, cache, n, dname, split, Xtr_z, ytr_z, Xte_z, yte, yst):
    """-> list of (method, rmse_raw, r2) for the requested reference baselines."""
    out = []
    if args.with_tabpfn:
        def fit():
            try:
                return _score(yte, _tabpfn_baseline(Xtr_z, ytr_z, Xte_z), yst)
            except Exception as exc:   # e.g. weights unavailable: record nothing
                print(f"  tabpfn failed on {dname}: {exc}")
                raise
        try:
            out.append(("tabpfn_v3", *cache.get((n, dname, split, "tabpfn_v3"), fit)))
        except Exception:
            pass
    if args.with_slim:
        for vname, sig, two, op in SLIM_VARIANTS:
            if vname != "SLIM+2SIG":
                continue
            out.append((vname, *cache.get(
                (n, dname, split, vname),
                lambda: _score(yte, _slim_baseline(vname, sig, two, op, Xtr_z, ytr_z, Xte_z, split,
                                                   args.slim_iters, args.slim_pop), yst))))
    return out


def eval_sets(args, n):
    """The eval's test sets for dim n: the standard 5 (+ --extra-sets)."""
    sets = {k: {**v, "source": "standard"} for k, v in get_test_sets(n, k=5).items()}
    if args.extra_sets:
        extra = get_extra_sets(n, k=args.extra_sets, exclude=set(sets))
        sets.update({k: {**v, "source": "extra"} for k, v in extra.items()})
    return sets


def _split_z(s, split):
    Xtr, Xte, ytr, yte = train_test_split(s["X_raw"], s["y_raw"], p_test=0.2, seed=split)
    Xtr_z, ytr_z, xst, yst = standardize(Xtr, ytr)
    Xte_z, _, _, _ = standardize(Xte, yte, xst, yst)
    return Xtr_z, ytr_z, Xte_z, yte, yst


def _slim_job(job):
    """Worker: one SLIM+2SIG fit -> (key, (rmse_raw, r2))."""
    torch.set_num_threads(1)
    key, Xtr_z, ytr_z, Xte_z, yte, yst, iters, pop = job
    vname, sig, two, op = next(v for v in SLIM_VARIANTS if v[0] == "SLIM+2SIG")
    t0 = time.time()
    res = _score(yte, _slim_baseline(vname, sig, two, op, Xtr_z, ytr_z, Xte_z, key[2], iters, pop), yst)
    return key, res, time.time() - t0


def prefill_slim(args, cache):
    """Fill the SLIM+2SIG baseline cache for every (dim, set, split) in
    parallel (--baseline-workers processes), before the serial eval loop."""
    from concurrent.futures import ProcessPoolExecutor, as_completed
    jobs = []
    for n in args.dims:
        for dname, s in eval_sets(args, n).items():
            for split in range(args.splits):
                key = (n, dname, split, "SLIM+2SIG")
                if key not in cache.d:
                    jobs.append((key, *_split_z(s, split), args.slim_iters, args.slim_pop))
    jobs.sort(key=lambda j: -j[1].shape[0])   # largest first: better load balance
    print(f"SLIM+2SIG prefill: {len(jobs)} fits on {args.baseline_workers} workers")
    with ProcessPoolExecutor(args.baseline_workers) as ex:
        futs = [ex.submit(_slim_job, j) for j in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            key, res, dt = f.result()
            cache.get(key, lambda: res)
            print(f"  [{i}/{len(jobs)}] {key[:3]} R2={res[1]:.3f} ({dt:.0f}s)", flush=True)


def stage_eval(args, paths):
    p_c, constants = CONSTANT_SETS[CONSTANT_SET_NAME]
    rows = []
    cache = BaselineCache(os.path.join(os.path.dirname(paths.eval_results),
                                       f"{paths.tag}_baselines_cache.csv"))
    if args.with_slim and args.baseline_workers > 1:
        prefill_slim(args, cache)
    with function_constant_set(FUNCTION_SETS[FUNCTION_SET_NAME], constants):
        for n in args.dims:
            sets = eval_sets(args, n)
            terminals = make_terminals(n)
            elites = []
            for name in args.settings:
                a = setting_args(args, name)
                for f in sorted(glob.glob(os.path.join(paths.runs, run_tag(a, n, "*"), "elite.pkl"))):
                    with open(f, "rb") as fh:
                        elites.append(pickle.load(fh))
                    if args.eval_snapshots:   # snapshots/gen<g>.pkl -> readout_<setting>_g<g>
                        for sf in glob.glob(os.path.join(os.path.dirname(f), "snapshots", "gen*.pkl")):
                            with open(sf, "rb") as fh:
                                snap = pickle.load(fh)
                            snap["setting"] = f"{snap['setting']}_g{snap['gen']}"
                            elites.append(snap)
            seeds = sorted({el["seed"] for el in elites}) or list(range(args.seeds))
            bases = {s: _random_basis(args.max_blocks, terminals, p_c, 10_000 + s) for s in seeds}
            reorders = sorted({el.get("reorder", "none") for el in elites} - {"none"})
            print(f"dim {n}: {len(elites)} elites over settings {args.settings}")
            for dname, s in sets.items():
                for split in range(args.splits):
                    Xtr, Xte, ytr, yte = train_test_split(s["X_raw"], s["y_raw"], p_test=0.2, seed=split)
                    Xtr_z, ytr_z, xst, yst = standardize(Xtr, ytr)
                    Xte_z, _, _, _ = standardize(Xte, yte, xst, yst)
                    base = {"dim": n, "dataset": dname, "kind": s["kind"], "source": s["source"],
                            "group": "friedman" if is_friedman(dname) else "other", "split": split}

                    def add(method, seed, pred_z, blocks, lam):
                        rm, rr = _score(yte, pred_z, yst)
                        rows.append({**base, "method": method, "seed": seed, "blocks": blocks,
                                     "lam": lam, "rmse_raw": rm, "r2": rr})

                    def readout(method, seed, ftr, fte, blocks, lam):
                        add(method, seed, ridge_readout(ftr, ytr_z, fte, lam)[1], blocks, lam)
                        if args.lam_cv:
                            _, pred, best = ridge_readout_cv(ftr, ytr_z, fte, seed=split)
                            add(method + "_cv", seed, pred, blocks, best)

                    views = {"none": (Xtr_z, Xte_z)}   # column order per reorder method
                    for m in reorders:
                        perm = relevance_order(Xtr_z, ytr_z, m)   # train split only
                        views[m] = (Xtr_z[:, perm], Xte_z[:, perm])

                    for el in elites:
                        xtr, xte = views[el.get("reorder", "none")]
                        ftr = _design(xtr, *block_raw_terms(el["pi"], xtr, el["registry"], terminals), True)
                        fte = _design(xte, *block_raw_terms(el["pi"], xte, el["registry"], terminals), True)
                        readout(f"readout_{el['setting']}", el["seed"], ftr, fte,
                                len(el["pi"].blocks), el["lam"])
                    readout("ridge_raw", -1, Xtr_z, Xte_z, 0, args.lam)
                    for m, (xtr, xte) in views.items():
                        label = "random_basis" if m == "none" else f"random_basis_{m}"
                        for sd, basis in bases.items():
                            ftr = _design(xtr, *_random_basis_terms(basis, xtr, terminals), True)
                            fte = _design(xte, *_random_basis_terms(basis, xte, terminals), True)
                            readout(label, sd, ftr, fte, args.max_blocks, args.lam)
                    for method, rm, rr in _baselines(args, cache, n, dname, split,
                                                     Xtr_z, ytr_z, Xte_z, yte, yst):
                        rows.append({**base, "method": method, "seed": -1, "blocks": 0,
                                     "lam": float("nan"), "rmse_raw": rm, "r2": rr})
                print(f"  dim {n} {dname} done")
    df = pd.DataFrame(rows)
    df.to_csv(paths.eval_results, index=False)
    keys = ["dim", "dataset", "kind", "source", "group", "method"]
    med = df.groupby(keys)[["rmse_raw", "r2", "blocks"]].median().reset_index()
    med.to_csv(paths.eval_median, index=False)
    print(med.pivot_table(index=["group", "dim", "dataset"], columns="method", values="r2").round(3).to_string())
    for grp, gm in [("all", med)] + list(med.groupby("group")):
        piv = gm.pivot_table(index=["dim", "dataset"], columns="method", values="r2")
        print(f"\n== {grp} sets: median R^2 per dim ({len(piv)} dim/set pairs) ==")
        print(gm.groupby(["dim", "method"]).r2.median().unstack().round(3).to_string())
        print("overall:", piv.median().round(3).to_dict())
        refs = ("random_basis", "ridge_raw", "tabpfn", "SLIM")
        for ref in [c for c in piv if c.startswith(refs)]:
            wins = {m: int((piv[m] > piv[ref]).sum()) for m in piv if m.startswith("readout_")}
            print(f"sets (of {len(piv)}) where each setting beats {ref}: {wins}")
    print(f"wrote {paths.eval_results} and {paths.eval_median}")


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", nargs="?", default="all", choices=["evolve", "eval", "all"])
    ap.add_argument("--settings", nargs="+", default=list(SETTINGS), choices=list(SETTINGS))
    ap.add_argument("--dims", type=int, nargs="+", default=[5, 25])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--gens", type=int, default=500)
    ap.add_argument("--pop", type=int, default=200)
    ap.add_argument("--n-synth", type=int, default=1000)
    ap.add_argument("--n-rows", type=int, default=500)
    ap.add_argument("--n-monitor", type=int, default=64)
    ap.add_argument("--switch-every", type=int, default=25)
    ap.add_argument("--max-blocks", type=int, default=32)
    ap.add_argument("--lam", type=float, default=1e-2)
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--snapshot-every", type=int, default=0,
                    help="save the elite every N generations (runs/<tag>/snapshots/)")
    ap.add_argument("--eval-snapshots", action="store_true",
                    help="also evaluate the saved snapshots as readout_<setting>_g<gen>")
    ap.add_argument("--runs-from", default=None,
                    help="eval the elites in this tag's _runs/ dir (outputs still go to --tag)")
    ap.add_argument("--no-lam-cv", dest="lam_cv", action="store_false",
                    help="skip the CV-tuned-lambda (_cv) twins of the readout rows")
    ap.add_argument("--with-tabpfn", action="store_true", help="add TabPFN v3 (cached)")
    ap.add_argument("--with-slim", action="store_true", help="add SLIM+2SIG per split (cached)")
    ap.add_argument("--slim-iters", type=int, default=500)
    ap.add_argument("--slim-pop", type=int, default=100)
    ap.add_argument("--baseline-workers", type=int, default=1,
                    help="processes for the SLIM+2SIG baseline (prefilled before the eval loop)")
    ap.add_argument("--extra-sets", type=int, default=10,
                    help="non-Friedman PMLB sets added per dim at eval (0 = standard 5 only)")
    ap.add_argument("--tag", default="tabgpgo_dims_readout_ablate")
    ap.add_argument("--pool-tag", default="tabgpgo_dims_readout",
                    help="reuse this tag's cached synthetic pools (same seed/size -> same data)")
    return ap.parse_args()


def main(args):
    paths = Paths(args.tag)
    paths.artifacts = Paths(args.pool_tag).artifacts
    if args.runs_from:
        paths.runs = Paths(args.runs_from).runs
    if args.stage in ("evolve", "all"):
        stage_evolve(args, paths)
    if args.stage in ("eval", "all"):
        stage_eval(args, paths)


if __name__ == "__main__":
    main(parse())
