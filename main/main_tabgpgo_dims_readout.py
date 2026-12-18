"""
TabGPGO dims sweep, readout variant: evolve a symbolic feature basis on the
TabPFN-v1 prior, deploy it with a per-dataset ridge readout.

Motivation (see tabgpgo/evolution_readout.py): in main_tabgpgo_dims.py one
fixed expression is fit to 1000 stacked prior datasets whose feature->target
mechanisms differ per dataset, so the best single expression is ~0 (zero-shot
R^2 ~0 on every PMLB set). Here each individual's head + block terms are a
basis; fitness is the held-out RMSE of a ridge readout fit per synthetic
dataset, and on a real dataset the same readout is fit on its train split.

Same data as main_tabgpgo_dims.py (identity encoder, prior datasets with
exactly n features, same PMLB test sets, same 80/20 splits via
train_test_split(seed=split)), so its existing tabpfn_v3 / SLIM baseline
numbers in tabgpgo_dims_eval_median.csv are directly comparable; they are
only recomputed here with --with-tabpfn / --with-slim.

Stages (python main/main_tabgpgo_dims_readout.py <stage> [options]):
  prepare   build + cache the synthetic pool and the PMLB test sets per dim
  evolve    run ReadoutSLIM for every (dim, seed); resumable (checkpoints)
  eval      per split: tabgpgo_readout (each elite) vs ridge_raw vs
            random_basis (same-size random-tree basis, same readout)
  all       prepare + evolve + eval

Options: --dims 1 3 --seeds 5 --seed-start 0 --gens 5000 --pop 200 --p-xo 0.0
         --n-synth 1000 --n-rows 500 --n-monitor 64 --tasks-per-chunk 32
         --switch-every 25 --max-blocks 32 --lam 0.01 --no-raw
         --tag tabgpgo_dims_readout --splits 5 --with-tabpfn --with-slim
A reduced smoke run:
  python main/main_tabgpgo_dims_readout.py all --dims 1 3 --seeds 1 --gens 20 \\
      --n-synth 96 --n-monitor 16 --pop 40 --splits 2 --tag tabgpgo_dims_readout_smoke

Outputs (main/log/, <tag> = --tag): <tag>_results.csv (per-generation log:
the FreshPoolSLIM schema with rotation columns; elite_train_rmse is the
readout held-out RMSE on the active task chunk, val_* use a readout fit on 80%
of each PMLB set, global_pool_rmse/r2 are mean RMSE / median R^2 on the
held-out monitor datasets), <tag>_manifest.csv, <tag>_testsets.csv,
<tag>_runs/, <tag>_checkpoints/, <tag>_artifacts/, <tag>_eval_results.csv,
<tag>_eval_median.csv.
"""
import argparse
import csv
import dataclasses
import glob
import os
import pickle
import random
import sys
import uuid

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import torch

from main_tabgpgo_dims import (Paths, SLIM_VARIANTS, _EncoderStub, _score, _slim_baseline,
                               _tabpfn_baseline, build_pool, stage_prepare)
from main_tabgpgo_funcset import CONSTANT_SETS, FUNCTION_SETS, function_constant_set
from tabgpgo.config import ALGO_NAMES, WRAPPERS, TabGPGOConfig
from tabgpgo.evolution import wrapper_output
from tabgpgo.evolution_freshpool import RunInterrupted, _raw_semantics, build_adapter, to_registry
from tabgpgo.evolution_readout import ReadoutSLIM
from tabgpgo.inference import block_raw_terms, reconstruct_expression, save_run, verify_inference
from tabgpgo.pmlb_sets import get_test_sets, standardize
from tabgpgo.readout import ridge_readout
from tabgpgo.tree_pool import BOUND, generate_ramped_structures, make_terminals
from utils.utils import train_test_split

DIMS = [1, 3, 5, 25, 50, 100]
VARIANT = ("mix", "sum")          # SLIM+MIX: the readout is linear in the blocks
HPT_OVERRIDES = dict(pop_size=200, tournament_size=2, p_inflate=0.5, n_elites=5)
PATIENCE = 5
FUNCTION_SET_NAME = "full_extended"
CONSTANT_SET_NAME = "small_ints"
CHECKPOINT_EVERY = 1000
POOL_VERIFY_BUDGET_BYTES = 500_000_000


def build_config(args, paths, test_names, p_c):
    return dataclasses.replace(
        TabGPGOConfig(), val_datasets=tuple(test_names), n_synth_datasets=args.n_synth,
        n_rows=args.n_rows, n_gens=args.gens, stagnation_patience=PATIENCE,
        p_xo=args.p_xo, p_c=p_c, log_path=paths.log, run_dir_base=paths.runs,
        artifacts_dir=paths.artifacts, **{**HPT_OVERRIDES, "pop_size": args.pop})


def algo_label(args, n):
    pxo = f"_pxo{args.p_xo:g}" if args.p_xo > 0 else ""
    raw = "" if args.include_raw else "_noraw"
    return (f"READOUT_{ALGO_NAMES[VARIANT]}_k{args.max_blocks}_lam{args.lam:g}{raw}"
            f"_D{args.tasks_per_chunk}_sw{args.switch_every}_pat{PATIENCE}"
            f"_fn-{FUNCTION_SET_NAME}_const-{CONSTANT_SET_NAME}_ogens{args.gens}"
            f"_pop{args.pop}{pxo}_dim{n}")


def run_tag(args, n, seed):
    return algo_label(args, n).replace("*", "x").replace("~", "t").replace("+", "p") + f"_seed{seed}"


def readout_kw(args, monitor):
    return dict(n_per_dataset=args.n_rows, max_blocks=args.max_blocks, lam=args.lam,
                monitor=monitor, include_raw=args.include_raw)


# --------------------------------------------------------------------------- data

def prepare_dim(args, paths, n, device, verbose=True, pool_fn=build_pool, sets_fn=get_test_sets):
    """The prior pool (same cache/seed as main_tabgpgo_dims by default;
    `pool_fn(args, paths, n, verbose) -> (X, y)` swaps in another one), split
    by dataset into training task chunks and a held-out monitor set.
    `sets_fn(n, k)` gives the real sets tracked during evolution (PMLB by
    default; return {} to train on synthetic data only, with no tracking)."""
    X, y = pool_fn(args, paths, n, verbose)
    R = args.n_rows
    n_ds = X.shape[0] // R
    if n_ds * R != X.shape[0] or n_ds != args.n_synth:
        raise ValueError(f"pool has {X.shape[0]} rows, expected {args.n_synth} datasets x {R}")
    n_train = n_ds - args.n_monitor
    if n_train < 1:
        raise ValueError("--n-monitor leaves no training datasets")
    X, y = X.to(device), y.to(device)
    D = args.tasks_per_chunk
    chunks = [(X[a * R:min(a + D, n_train) * R], y[a * R:min(a + D, n_train) * R])
              for a in range(0, n_train, D)]
    monitor = (X[n_train * R:], y[n_train * R:]) if args.n_monitor > 0 else None
    sets = sets_fn(n, k=5)
    if verbose:
        print(f"dim {n}: {n_train} training datasets in {len(chunks)} chunks of <= {D}, "
              f"{args.n_monitor} monitor datasets; test sets: "
              + ", ".join(f"{k}({v['kind']})" for k, v in sets.items()))
    return {"T_train": X[:n_train * R], "chunks": chunks, "monitor": monitor, "sets": sets,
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
    T0, y0 = ctx["chunks"][0]
    common = (T0, T_val, y0, val_targets, val_y_stats, ctx["TERMINALS"])
    rot = dict(dataset_chunks=ctx["chunks"], dataset_switch_every=args.switch_every)
    kw = readout_kw(args, ctx["monitor"])
    solve_kw = dict(log_path=paths.log, verbose=verbose, checkpoint_every=CHECKPOINT_EVERY,
                    checkpoint_path=ckpt)
    try:
        if os.path.exists(ckpt):
            opt, population, done, run_info = ReadoutSLIM.resume_from_checkpoint(
                ckpt, cfg, VARIANT, *common, seed=seed, readout_kw=kw, **rot)
            opt.algo = algo
            print(f"[{tag}] resuming from generation {done}")
            elite = opt.solve(run_info=run_info, resume_population=population,
                              resume_start_gen=done + 1, **solve_kw)
        else:
            opt = ReadoutSLIM(cfg, VARIANT, *common, seed=seed, **rot, **kw)
            opt.algo = algo
            elite = opt.solve(run_info=[algo, unique_run_id, "synthetic_prior"], **solve_kw)
    except RunInterrupted as exc:
        print(f"[{tag}] interrupted, checkpointed at generation {exc.completed_gen}. Re-run to resume.")
        raise SystemExit(0)

    # genotype consistency check on a bounded sample of training rows
    _, probe = to_registry(elite)
    T_tr = ctx["T_train"]
    max_rows = min(T_tr.shape[0], max(1000, POOL_VERIFY_BUDGET_BYTES // (max(len(probe), 1) * 4)))
    if max_rows < T_tr.shape[0]:
        T_tr = T_tr[torch.randperm(T_tr.shape[0], device=T_tr.device)[:max_rows]]
    pi, registry, pool = build_adapter(elite, T_tr, ctx["TERMINALS"])
    verify_inference(pi, pool, T_tr, registry, ctx["TERMINALS"])
    expression = reconstruct_expression(pi, registry)
    save_run(run_dir, cfg, _EncoderStub(), registry, pi, *VARIANT, algo, seed=seed,
             expression=expression)
    pi, registry = to_registry(elite)
    mon_rmse, mon_r2 = opt._global_pool_metrics()
    with open(os.path.join(run_dir, "elite.pkl"), "wb") as fh:
        pickle.dump({"pi": pi, "registry": registry, "fitness": elite.fitness, "dim": n,
                     "seed": seed, "readout": True, "include_raw": args.include_raw,
                     "lam": args.lam, "test_sets": {k: v["kind"] for k, v in sets.items()}}, fh)
    print(f"[{tag}] done: readout_rmse={elite.fitness:.4f} monitor_rmse={mon_rmse:.4f} "
          f"monitor_median_R2={mon_r2:.3f} blocks={len(elite.blocks)} -> {run_dir}")
    return {"run_id": unique_run_id, "algo": algo, "dim": n, "seed": seed,
            "elite_readout_rmse": elite.fitness, "monitor_rmse": mon_rmse,
            "monitor_median_r2": mon_r2, "elite_blocks": len(elite.blocks), "run_dir": run_dir}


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

def _design(X, head, raw_terms, include_raw):
    cols = [head, *raw_terms]
    F = torch.stack(cols, dim=1)
    return torch.cat([X, F], dim=1) if include_raw else F


def _random_basis(n_terms, terminals, p_c, seed):
    """A same-size random basis: head + n_terms random-wrapper blocks over
    fresh ramped trees -- what evolution starts from, without selection."""
    rng = random.Random(seed)
    random.seed(seed)
    np.random.seed(seed)
    trees = generate_ramped_structures(2 * n_terms + 1, TabGPGOConfig().init_depth, p_c, terminals)
    trees = [t["structure"] for t in trees]
    head, rest = trees[0], trees[1:]
    blocks = []
    for k in range(n_terms):
        wrapper = rng.choice(WRAPPERS)
        blocks.append((wrapper, rest[2 * k], rest[2 * k + 1] if wrapper == "sig2" else None))
    return head, blocks


def _random_basis_terms(basis, X, terminals):
    head, blocks = basis
    h = torch.clamp(_raw_semantics(head, X, terminals), -BOUND, BOUND)
    raw = [wrapper_output(w, _raw_semantics(s1, X, terminals),
                          _raw_semantics(s2, X, terminals) if s2 is not None else None)
           for w, s1, s2 in blocks]
    return h, raw


def stage_eval(args, paths):
    p_c, constants = CONSTANT_SETS[CONSTANT_SET_NAME]
    rows = []
    with function_constant_set(FUNCTION_SETS[FUNCTION_SET_NAME], constants):
        for n in args.dims:
            sets = get_test_sets(n, k=5)
            terminals = make_terminals(n)
            pattern = os.path.join(paths.runs, run_tag(args, n, "*"), "elite.pkl")
            elites = []
            for f in sorted(glob.glob(pattern)):
                with open(f, "rb") as fh:
                    elites.append(pickle.load(fh))
            seeds = [el["seed"] for el in elites] or list(range(args.seeds))
            bases = {s: _random_basis(args.max_blocks, terminals, p_c, 10_000 + s) for s in seeds}
            print(f"dim {n}: {len(elites)} elites, {len(sets)} test sets")
            for name, s in sets.items():
                for split in range(args.splits):
                    Xtr, Xte, ytr, yte = train_test_split(s["X_raw"], s["y_raw"], p_test=0.2, seed=split)
                    Xtr_z, ytr_z, xst, yst = standardize(Xtr, ytr)
                    Xte_z, _, _, _ = standardize(Xte, yte, xst, yst)
                    base = {"dim": n, "dataset": name, "kind": s["kind"], "split": split}

                    def add(method, seed, pred_z):
                        rm, rr = _score(yte, pred_z, yst)
                        rows.append({**base, "method": method, "seed": seed, "rmse_raw": rm, "r2": rr})

                    for el in elites:
                        inc = el.get("include_raw", True)
                        ftr = _design(Xtr_z, *block_raw_terms(el["pi"], Xtr_z, el["registry"], terminals), inc)
                        fte = _design(Xte_z, *block_raw_terms(el["pi"], Xte_z, el["registry"], terminals), inc)
                        add("tabgpgo_readout", el["seed"], ridge_readout(ftr, ytr_z, fte, el["lam"])[1])
                    add("ridge_raw", -1, ridge_readout(Xtr_z, ytr_z, Xte_z, args.lam)[1])
                    for sd, basis in bases.items():
                        ftr = _design(Xtr_z, *_random_basis_terms(basis, Xtr_z, terminals), args.include_raw)
                        fte = _design(Xte_z, *_random_basis_terms(basis, Xte_z, terminals), args.include_raw)
                        add("random_basis", sd, ridge_readout(ftr, ytr_z, fte, args.lam)[1])
                    if args.with_tabpfn:
                        try:
                            add("tabpfn_v3", -1, _tabpfn_baseline(Xtr_z, ytr_z, Xte_z))
                        except Exception as exc:   # e.g. weights unavailable
                            print(f"  tabpfn failed on {name}: {exc}")
                    if args.with_slim:
                        for vname, sig, two, op in SLIM_VARIANTS:
                            add(vname, -1, _slim_baseline(vname, sig, two, op, Xtr_z, ytr_z, Xte_z,
                                                          split, args.slim_iters, args.slim_pop))
                    print(f"  dim {n} {name} split {split} done")
    df = pd.DataFrame(rows)
    df.to_csv(paths.eval_results, index=False)
    med = (df.groupby(["dim", "dataset", "kind", "method"])[["rmse_raw", "r2"]].median().reset_index())
    med.to_csv(paths.eval_median, index=False)
    print(med.pivot_table(index=["dim", "dataset", "kind"], columns="method", values="r2").round(3).to_string())
    print(med.groupby(["dim", "method"]).r2.median().unstack().round(3).to_string())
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
    ap.add_argument("--n-monitor", type=int, default=64,
                    help="last N synthetic datasets held out from selection (monitor only)")
    ap.add_argument("--tasks-per-chunk", type=int, default=32)
    ap.add_argument("--switch-every", type=int, default=25)
    ap.add_argument("--max-blocks", type=int, default=32)
    ap.add_argument("--lam", type=float, default=1e-2)
    ap.add_argument("--no-raw", dest="include_raw", action="store_false",
                    help="do not give the readout the raw inputs as linear columns")
    ap.add_argument("--tag", default="tabgpgo_dims_readout")
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--with-tabpfn", action="store_true")
    ap.add_argument("--with-slim", action="store_true")
    ap.add_argument("--slim-iters", type=int, default=500)
    ap.add_argument("--slim-pop", type=int, default=100)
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
