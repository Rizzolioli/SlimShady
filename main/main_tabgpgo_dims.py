"""
TabGPGO without an encoder, at a fixed input dimensionality.

For each dimension n in DIMS the whole pipeline is built around exactly n
features:
  * synthetic training data: TabPFN-v1-prior datasets generated with exactly
    n features (min_features = max_features = n), z-scored and pooled;
  * tokens: the z-scored features themselves (identity "encoder"), so the GP
    terminals are z0..z{n-1} and there is no autoencoder / TabPFN embedding;
  * evolution: FreshPoolSLIM with the latest configuration (SLIM*MIX, pop 200,
    step 0.01, patience 5, 5 elites, full_extended functions + small_ints
    constants), one run per seed, head crossover optional (P_XO);
  * test data: 5 PMLB regression datasets with n features
    (tabgpgo/pmlb_sets.py: native where PMLB has them, otherwise reduced or
    zero-padded; every set is tagged), tracked unsplit during evolution
    exactly like the earlier validation protocol.

Stages (python main/main_tabgpgo_dims.py <stage> [options]):
  prepare   build + cache the synthetic pool and the PMLB test sets per dim
  evolve    run FreshPoolSLIM for every (dim, seed); resumable (checkpoints)
  eval      held-out comparison on 5 random 80/20 splits per test set:
            TabGPGO zero-shot elites vs TabPFN v3 vs standard SLIM variants
  all       prepare + evolve + eval

Options: --dims 1 3 --seeds 5 --seed-start 0 --gens 5000 --pop 200 --p-xo 0.0
         --n-synth 1000 --n-rows 500 --tag tabgpgo_dims --splits 5
         --slim-iters 500 --slim-pop 100 --skip-tabpfn --skip-slim
A reduced smoke run:
  python main/main_tabgpgo_dims.py all --dims 1 3 --seeds 1 --gens 20 \\
      --n-synth 5 --splits 2 --slim-iters 10 --slim-pop 20 --tag tabgpgo_dims_smoke

Outputs (main/log/, <tag> = --tag): <tag>_results.csv (per-generation log,
same schema as the other TabGPGO logs, one val triple per PMLB test set),
<tag>_manifest.csv, <tag>_testsets.csv, <tag>_runs/, <tag>_checkpoints/,
<tag>_artifacts/ (cached pools), <tag>_eval_results.csv, <tag>_eval_median.csv.
Seeds run sequentially in the main thread (FreshPoolSLIM installs signal
handlers for checkpointing, which needs the main thread); to parallelize, start
one process per dimension with --dims.
"""
import argparse
import csv
import dataclasses
import glob
import json
import os
import pickle
import sys
import time
import uuid

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import torch

from evaluators.fitness_functions import r2, rmse
from main_tabgpgo_funcset import CONSTANT_SETS, FUNCTION_SETS, function_constant_set
from tabgpgo.config import ALGO_NAMES, REPO_ROOT, TabGPGOConfig
from tabgpgo.evolution_freshpool import FreshPoolSLIM, RunInterrupted, build_adapter, to_registry
from tabgpgo.inference import reconstruct_expression, save_run, semantics_from_tokens, verify_inference
from tabgpgo.pmlb_sets import get_test_sets, standardize, testset_table
from tabgpgo.preprocessing import zscore
from tabgpgo.prior import generate_datasets
from tabgpgo.tree_pool import make_terminals
from utils.utils import train_test_split

DIMS = [1, 3, 5, 25, 50, 100]
VARIANT = ("mix", "mul")          # SLIM*MIX
HPT_OVERRIDES = dict(pop_size=200, tournament_size=2, p_inflate=0.5, n_elites=5)
MS = 0.01
PATIENCE = 5
FUNCTION_SET_NAME = "full_extended"
CONSTANT_SET_NAME = "small_ints"
CHECKPOINT_EVERY = 1000
POOL_VERIFY_BUDGET_BYTES = 500_000_000
SLIM_VARIANTS = [   # (name, sig, two_trees, operator)
    ("SLIM+2SIG", True, True, "sum"),
    ("SLIM*1SIG", True, False, "mul"),
    ("SLIM*ABS", False, False, "mul"),
]


class Paths:
    def __init__(self, tag):
        base = os.path.join(REPO_ROOT, "main", "log")
        self.tag = tag
        self.log = os.path.join(base, f"{tag}_results.csv")
        self.manifest = os.path.join(base, f"{tag}_manifest.csv")
        self.testsets = os.path.join(base, f"{tag}_testsets.csv")
        self.runs = os.path.join(base, f"{tag}_runs")
        self.ckpt = os.path.join(base, f"{tag}_checkpoints")
        self.artifacts = os.path.join(base, f"{tag}_artifacts")
        self.eval_results = os.path.join(base, f"{tag}_eval_results.csv")
        self.eval_median = os.path.join(base, f"{tag}_eval_median.csv")


class _EncoderStub:
    """save_run wants a model with .encoder; there is no encoder here."""
    encoder = torch.nn.Identity()


def build_config(args, paths, test_names, p_c):
    return dataclasses.replace(
        TabGPGOConfig(), val_datasets=tuple(test_names), n_synth_datasets=args.n_synth,
        n_rows=args.n_rows, n_gens=args.gens, stagnation_patience=PATIENCE,
        p_xo=args.p_xo, p_c=p_c, log_path=paths.log, run_dir_base=paths.runs,
        artifacts_dir=paths.artifacts, **{**HPT_OVERRIDES, "pop_size": args.pop})


def algo_label(args, n):
    pxo = f"_pxo{args.p_xo:g}" if args.p_xo > 0 else ""
    return (f"{ALGO_NAMES[VARIANT]}_ms{MS:g}_pat{PATIENCE}_fn-{FUNCTION_SET_NAME}"
            f"_const-{CONSTANT_SET_NAME}_ogens{args.gens}_pop{args.pop}{pxo}_dim{n}")


def run_tag(args, n, seed):
    return algo_label(args, n).replace("*", "x").replace("~", "t") + f"_seed{seed}"


# --------------------------------------------------------------------------- data

def build_pool(args, paths, n, verbose=True):
    """Synthetic pool with exactly n features: z-scored, concatenated."""
    os.makedirs(paths.artifacts, exist_ok=True)
    f = os.path.join(paths.artifacts, f"pool_dim{n}_{args.n_synth}x{args.n_rows}.pt")
    if os.path.exists(f):
        if verbose:
            print(f"[cached] dim {n} synthetic pool <- {os.path.basename(f)}")
        d = torch.load(f, weights_only=True)
        return d["X"], d["y"]
    t0 = time.time()
    xs, ys = [], []
    for X, y in generate_datasets(args.n_synth, args.n_rows, n, n, seed=42, backend="tabpfn_v1"):
        Xz, _, _ = zscore(X)
        yz, _, _ = zscore(y.reshape(-1, 1))
        xs.append(Xz.float())
        ys.append(yz.flatten().float())
    X, y = torch.cat(xs), torch.cat(ys)
    torch.save({"X": X, "y": y}, f)
    if verbose:
        print(f"[computed] dim {n} synthetic pool {tuple(X.shape)} in {time.time() - t0:.1f}s")
    return X, y


def prepare_dim(args, paths, n, device, verbose=True):
    X, y = build_pool(args, paths, n, verbose)
    sets = get_test_sets(n, k=5)
    if verbose:
        print(f"dim {n} test sets: " + ", ".join(f"{k}({v['kind']})" for k, v in sets.items()))
    return {"T_train": X.to(device), "y_target": y.to(device), "sets": sets,
            "TERMINALS": make_terminals(n)}


# --------------------------------------------------------------------------- evolve

def _run_seed(args, paths, cfg, ctx, n, seed, unique_run_id, verbose):
    tag = run_tag(args, n, seed)
    algo = algo_label(args, n)
    run_dir = os.path.join(paths.runs, tag)
    if os.path.isfile(os.path.join(run_dir, "elite.pkl")):
        print(f"[{tag}] already completed -> skipping")
        return None
    os.makedirs(paths.ckpt, exist_ok=True)
    ckpt = os.path.join(paths.ckpt, tag + ".ckpt")
    sets = ctx["sets"]
    device = ctx["T_train"].device
    T_val = {k: v["X"].to(device) for k, v in sets.items()}
    val_targets = {k: v["y"].to(device) for k, v in sets.items()}
    val_y_stats = {k: v["y_stats"] for k, v in sets.items()}
    common = (ctx["T_train"], T_val, ctx["y_target"], val_targets, val_y_stats, ctx["TERMINALS"])
    solve_kw = dict(log_path=paths.log, verbose=verbose, checkpoint_every=CHECKPOINT_EVERY,
                    checkpoint_path=ckpt)
    try:
        if os.path.exists(ckpt):
            opt, population, done, run_info = FreshPoolSLIM.resume_from_checkpoint(
                ckpt, cfg, VARIANT, *common, seed=seed, ms_spec=MS, use_ls=False)
            opt.algo = algo
            print(f"[{tag}] resuming from generation {done}")
            elite = opt.solve(run_info=run_info, resume_population=population,
                              resume_start_gen=done + 1, **solve_kw)
        else:
            opt = FreshPoolSLIM(cfg, VARIANT, *common, seed=seed, ms_spec=MS, use_ls=False)
            opt.algo = algo
            elite = opt.solve(run_info=[algo, unique_run_id, "synthetic_prior"], **solve_kw)
    except RunInterrupted as exc:
        print(f"[{tag}] interrupted, checkpointed at generation {exc.completed_gen}. Re-run to resume.")
        raise SystemExit(0)

    # bounded one-off consistency check (see main_tabgpgo_tabpfn_v3_pop200_ms001.py)
    _, probe = to_registry(elite)
    T_tr = ctx["T_train"]
    max_rows = min(T_tr.shape[0], max(1000, POOL_VERIFY_BUDGET_BYTES // (max(len(probe), 1) * 4)))
    if max_rows < T_tr.shape[0]:
        T_tr = T_tr[torch.randperm(T_tr.shape[0], device=T_tr.device)[:max_rows]]
    pi, registry, pool = build_adapter(elite, T_tr, ctx["TERMINALS"])
    verify_inference(pi, pool, T_tr, registry, ctx["TERMINALS"])
    expression = reconstruct_expression(pi, registry)
    save_run(run_dir, cfg, _EncoderStub(), registry, pi, "mix", "mul", algo, seed=seed,
             expression=expression)
    pi, registry = to_registry(elite)
    with open(os.path.join(run_dir, "elite.pkl"), "wb") as fh:
        pickle.dump({"pi": pi, "registry": registry, "fitness": elite.fitness, "dim": n,
                     "seed": seed, "test_sets": {k: v["kind"] for k, v in sets.items()}}, fh)
    print(f"[{tag}] done: train_rmse={elite.fitness:.4f} size={elite.size} -> {run_dir}")
    return {"run_id": unique_run_id, "algo": algo, "dim": n, "seed": seed,
            "elite_train_rmse": elite.fitness, "elite_size": elite.size, "run_dir": run_dir}


def stage_prepare(args, paths):
    device = TabGPGOConfig().get_device()
    all_sets = {}
    for n in args.dims:
        ctx = prepare_dim(args, paths, n, device)
        all_sets[n] = ctx["sets"]
        del ctx
    testsets = testset_table(all_sets)
    os.makedirs(os.path.dirname(paths.testsets), exist_ok=True)
    old = pd.read_csv(paths.testsets) if os.path.exists(paths.testsets) else None
    if old is not None:
        testsets = pd.concat([old[~old.dim.isin(args.dims)], testsets])
    testsets.sort_values(["dim", "dataset"]).to_csv(paths.testsets, index=False)
    print(f"wrote {paths.testsets}")


def stage_evolve(args, paths):
    p_c, constants = CONSTANT_SETS[CONSTANT_SET_NAME]
    device = TabGPGOConfig().get_device()
    unique_run_id = uuid.uuid1()
    rows = []
    with function_constant_set(FUNCTION_SETS[FUNCTION_SET_NAME], constants):
        for n in args.dims:
            ctx = prepare_dim(args, paths, n, device)
            cfg = build_config(args, paths, ctx["sets"].keys(), p_c)
            for seed in range(args.seed_start, args.seed_start + args.seeds):
                row = _run_seed(args, paths, cfg, ctx, n, seed, unique_run_id, verbose=1)
                if row:
                    rows.append(row)
            del ctx
    if rows:
        new = not os.path.exists(paths.manifest)
        with open(paths.manifest, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            if new:
                w.writeheader()
            w.writerows(rows)
        print(f"updated manifest -> {paths.manifest}")


# --------------------------------------------------------------------------- eval

def _slim_baseline(name, sig, two_trees, op, Xtr, ytr, Xte, seed, iters, pop):
    """Standard SLIM-GSGP (algorithms/SLIM_GSGP) fit on one train split;
    returns its test predictions (z-scored target space)."""
    from algorithms.GP.operators.initializers import rhh
    from algorithms.GSGP.operators.crossover_operators import geometric_crossover
    from algorithms.SLIM_GSGP.operators.mutators import deflate_mutation, inflate_mutation
    from algorithms.SLIM_GSGP.operators.selection_algorithms import tournament_selection_min_slim
    from algorithms.SLIM_GSGP.slim_gsgp import SLIM_GSGP
    from utils.utils import generate_random_uniform, get_best_min, protected_div

    FUNCS = {
        'add': {'function': lambda x, y: torch.add(x, y), 'arity': 2},
        'subtract': {'function': lambda x, y: torch.sub(x, y), 'arity': 2},
        'multiply': {'function': lambda x, y: torch.mul(x, y), 'arity': 2},
        'divide': {'function': lambda x, y: protected_div(x, y), 'arity': 2},
    }
    CONSTS = {'constant_2': lambda x: torch.tensor(2).float(), 'constant_3': lambda x: torch.tensor(3).float(),
              'constant_4': lambda x: torch.tensor(4).float(), 'constant_5': lambda x: torch.tensor(5).float(),
              'constant__1': lambda x: torch.tensor(-1).float()}
    TERMS = {f"x{i}": i for i in range(Xtr.shape[1])}
    pi_init = {'init_pop_size': pop, 'init_depth': 6, 'FUNCTIONS': FUNCS, 'CONSTANTS': CONSTS,
               'p_c': 0, 'TERMINALS': TERMS}
    opt = SLIM_GSGP(
        pi_init=pi_init, initializer=rhh, selector=tournament_selection_min_slim(2),
        crossover=geometric_crossover, ms=generate_random_uniform(0, 1),
        inflate_mutator=inflate_mutation(FUNCTIONS=FUNCS, TERMINALS=TERMS, CONSTANTS=CONSTS,
                                         two_trees=two_trees, operator=op, sig=sig),
        deflate_mutator=deflate_mutation, p_m=1, p_xo=0, pop_size=pop, p_inflate=0.3, p_deflate=0.7,
        find_elit_func=get_best_min, copy_parent=None, operator=op, two_trees=two_trees,
        settings_dict={"p_test": 0.2}, seed=seed)
    opt.solve(X_train=Xtr, X_test=Xte, y_train=ytr, y_test=torch.zeros(len(Xte)),
              curr_dataset="pmlb", run_info=[name, "dims", "pmlb"], elitism=True, log=0, verbose=0,
              test_elite=True, log_path=None, ffunction=rmse, n_iter=iters, max_depth=None,
              n_elites=1, reconstruct=True)
    sem = opt.elite.test_semantics
    pred = torch.sum(sem, dim=0) if op == "sum" else torch.prod(sem, dim=0)
    return torch.clamp(pred, -1e12, 1e12)


def _tabpfn_baseline(Xtr, ytr, Xte):
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion
    model = TabPFNRegressor.create_default_for_version(ModelVersion.V3)
    model.fit(Xtr.numpy().astype(np.float32), ytr.numpy().astype(np.float32))
    return torch.as_tensor(np.asarray(model.predict(Xte.numpy().astype(np.float32)))).float()


def _score(y_true_raw, pred_z, y_stats):
    ym, ys = y_stats[0].squeeze(), y_stats[1].squeeze()
    pred = pred_z * ys + ym
    return float(rmse(y_true_raw, pred)), float(r2(y_true_raw, pred))


def stage_eval(args, paths):
    p_c, constants = CONSTANT_SETS[CONSTANT_SET_NAME]
    rows = []
    with function_constant_set(FUNCTION_SETS[FUNCTION_SET_NAME], constants):
        for n in args.dims:
            sets = get_test_sets(n, k=5)
            terminals = make_terminals(n)
            elites = []
            for f in sorted(glob.glob(os.path.join(paths.runs, f"*_dim{n}_seed*", "elite.pkl"))):
                with open(f, "rb") as fh:
                    elites.append(pickle.load(fh))
            print(f"dim {n}: {len(elites)} elites, {len(sets)} test sets")
            for name, s in sets.items():
                for split in range(args.splits):
                    Xtr, Xte, ytr, yte = train_test_split(s["X_raw"], s["y_raw"], p_test=0.2, seed=split)
                    Xtr_z, ytr_z, xst, yst = standardize(Xtr, ytr)
                    Xte_z, _, _, _ = standardize(Xte, yte, xst, yst)
                    base = {"dim": n, "dataset": name, "kind": s["kind"], "split": split}

                    for el in elites:   # TabGPGO zero-shot (no fitting on the test set)
                        pred = semantics_from_tokens(el["pi"], Xte_z, el["registry"], terminals)
                        rm, rr = _score(yte, pred, yst)
                        rows.append({**base, "method": "tabgpgo_zeroshot", "seed": el["seed"],
                                     "rmse_raw": rm, "r2": rr})
                    if not args.skip_tabpfn:
                        try:
                            rm, rr = _score(yte, _tabpfn_baseline(Xtr_z, ytr_z, Xte_z), yst)
                        except Exception as exc:   # e.g. weights unavailable
                            print(f"  tabpfn failed on {name}: {exc}")
                            rm = rr = float("nan")
                        rows.append({**base, "method": "tabpfn_v3", "seed": -1, "rmse_raw": rm, "r2": rr})
                    if not args.skip_slim:
                        for vname, sig, two, op in SLIM_VARIANTS:
                            pred = _slim_baseline(vname, sig, two, op, Xtr_z, ytr_z, Xte_z,
                                                  split, args.slim_iters, args.slim_pop)
                            rm, rr = _score(yte, pred, yst)
                            rows.append({**base, "method": vname, "seed": -1, "rmse_raw": rm, "r2": rr})
                    print(f"  dim {n} {name} split {split} done")
    df = pd.DataFrame(rows)
    df.to_csv(paths.eval_results, index=False)
    med = (df.groupby(["dim", "dataset", "kind", "method"])[["rmse_raw", "r2"]].median().reset_index())
    med.to_csv(paths.eval_median, index=False)
    print(med.pivot_table(index=["dim", "dataset", "kind"], columns="method", values="r2").round(3).to_string())
    print(f"wrote {paths.eval_results} and {paths.eval_median}")


# --------------------------------------------------------------------------- cli

def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", nargs="?", default="all", choices=["prepare", "evolve", "eval", "all"])
    ap.add_argument("--dims", type=int, nargs="+", default=DIMS)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--gens", type=int, default=5000)
    ap.add_argument("--pop", type=int, default=200)
    ap.add_argument("--p-xo", type=float, default=0.0)
    ap.add_argument("--n-synth", type=int, default=1000)
    ap.add_argument("--n-rows", type=int, default=500)
    ap.add_argument("--tag", default="tabgpgo_dims")
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--slim-iters", type=int, default=500)
    ap.add_argument("--slim-pop", type=int, default=100)
    ap.add_argument("--skip-tabpfn", action="store_true")
    ap.add_argument("--skip-slim", action="store_true")
    return ap.parse_args()


if __name__ == "__main__":
    args = parse()
    paths = Paths(args.tag)
    if args.stage in ("prepare", "all"):
        stage_prepare(args, paths)
    if args.stage in ("evolve", "all"):
        stage_evolve(args, paths)
    if args.stage in ("eval", "all"):
        stage_eval(args, paths)
