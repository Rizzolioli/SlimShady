"""
Capacity and fine-tuning sweep for readout TabGPGO (sparse_mi), on the PMLB
dev sets (the standard 5 + extra non-Friedman sets per width). CTR23 is NOT
touched here: it stays the final test.

Question: does anything scale? Two axes, each with a matched control.

  capacity     pretrained bases with K = --ks blocks (K=32 reuses the
               tabgpgo_dims_readout_sparse runs) vs random bases of the same
               K, ridge readout with fixed lambda and with CV lambda.
  fine-tuning  start from the pretrained K=32 basis and search further on the
               dataset's own train split, vs the same search started from
               scratch, at equal budgets:
                 gp    ReadoutSLIM (the pretraining algorithm itself) on the
                       train split, population = copies of the pretrained
                       elite (ft) or the usual random init (scratch);
                       fitness = ridge RMSE on a held-out 20% of the train
                       split. Budget = generations x --ft-pop evaluations.
                 sshc  hill climbing over the K blocks: each step scores
                       --ft-pop random swaps (block slot -> random candidate
                       block from a precomputed pool) on the same held-out
                       20% and takes the best if it improves. ft starts from
                       the pretrained basis, scratch from a random K=32 one.
                       Steps = generations, so evaluations match gp.
               After the search the readout is refit on the full train split.
               SLIM+2SIG (500 iters x pop 100) comes from the ablation's
               baseline cache for reference.

Stages:
  evolve   pretrain the extra K bases on the GPU (through the ablation
           script; tag tabgpgo_capacity, resumable)
  eval     one job per (width, dataset, split, seed) in a CPU process pool;
           rows cached per job in <tag>_cache.csv (resumable)
  summary  median R^2 tables, wins and Wilcoxon tests

Usage (Windows CUDA box):
  python main/tabgpgo_finetune_sweep.py evolve
  python main/tabgpgo_finetune_sweep.py eval --workers 24
  python main/tabgpgo_finetune_sweep.py summary
"""
import argparse
import dataclasses
import glob
import os
import pickle
import random
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import torch

import main_tabgpgo_dims_readout_ablate as ablate
from main_tabgpgo_dims import Paths, _score
from main_tabgpgo_dims_readout import (CONSTANT_SET_NAME, FUNCTION_SET_NAME, HPT_OVERRIDES, VARIANT,
                                       _design, _random_basis, _random_basis_terms)
from main_tabgpgo_funcset import CONSTANT_SETS, FUNCTION_SETS, function_constant_set
from tabgpgo.config import TabGPGOConfig
from tabgpgo.evolution import wrapper_output
from tabgpgo.evolution_freshpool import FreshBlock, FreshIndividual, _raw_semantics, to_registry
from tabgpgo.evolution_readout import ReadoutSLIM
from tabgpgo.inference import block_raw_terms
from tabgpgo.pmlb_sets import is_friedman
from tabgpgo.readout import _prep, relevance_order, ridge_readout, ridge_readout_cv
from tabgpgo.tree_pool import BOUND, make_terminals

LOG = os.path.join(REPO_ROOT, "main", "log")
PRETRAINED_K = 32
SETTING = "sparse_mi"


# -- pretrained bases ---------------------------------------------------------

def elite_path(args, K, n, seed):
    """elite.pkl of the sparse_mi run with K blocks: own tag first, then
    --reuse-runs-from (the original K=32 runs)."""
    tag = f"{SETTING}_k{K}_gens{args.gens}_pop{args.pop}_dim{n}_seed{seed}"
    for t in [args.evolve_tag, *args.reuse_runs_from]:
        f = os.path.join(Paths(t).runs, tag, "elite.pkl")
        if os.path.isfile(f):
            return f
    return None


def stage_evolve(args):
    for K in args.ks:
        missing = [(n, s) for n in args.dims for s in range(args.seeds) if not elite_path(args, K, n, s)]
        if not missing:
            print(f"K={K}: all runs present")
            continue
        argv = ["evolve", "--settings", SETTING, "--max-blocks", str(K), "--dims",
                *map(str, sorted({n for n, _ in missing})), "--seeds", str(args.seeds),
                "--gens", str(args.gens), "--pop", str(args.pop), "--tag", args.evolve_tag,
                "--pool-tag", args.pool_tag, "--extra-sets", "0"]
        print(f"K={K}: evolving {missing}")
        old = sys.argv
        sys.argv = [old[0], *argv]
        try:
            a = ablate.parse()
        finally:
            sys.argv = old
        ablate.main(a)


def individual_from(el):
    """elite.pkl (pi, registry) -> FreshIndividual (features rebuilt lazily)."""
    pi, reg = el["pi"], el["registry"]
    blocks = []
    for b in pi.blocks:
        s2 = reg[b.idx2] if b.idx2 is not None else None
        blocks.append(FreshBlock(reg[b.idx1]["structure"], s2["structure"] if s2 else None,
                                 reg[b.idx1]["nodes"], s2["nodes"] if s2 else None,
                                 b.ms, b.wrapper, b.operator))
    h = reg[pi.head_idx]
    return FreshIndividual(h["structure"], h["nodes"], None, blocks)


def terms_of(el, X, terminals):
    return block_raw_terms(el["pi"], X, el["registry"], terminals)


# -- fine-tuning: GP (ReadoutSLIM on the train split) -------------------------

def gp_search(xtr, ytr, terminals, p_c, init, budgets, pop, seed, lam):
    """ReadoutSLIM on one dataset. Rows are shuffled so the inner 80/20
    (fit/score) split is random. Returns {gens: (pi, registry)}."""
    perm = torch.randperm(len(ytr), generator=torch.Generator().manual_seed(seed))
    T, y = xtr[perm], ytr[perm]
    cfg = dataclasses.replace(
        TabGPGOConfig(), val_datasets=(), n_gens=max(budgets), stagnation_patience=5, p_xo=0.0,
        p_c=p_c, device="cpu", **{**HPT_OVERRIDES, "pop_size": pop})
    opt = ReadoutSLIM(cfg, VARIANT, T, {}, y, {}, {}, terminals, seed, n_per_dataset=len(y),
                      max_blocks=PRETRAINED_K, lam=lam, monitor=None, include_raw=True,
                      fixed_k=PRETRAINED_K)
    snaps = {}
    orig = opt._log

    def _log(gen, *a, **kw):
        orig(gen, *a, **kw)
        if gen in budgets:
            snaps[gen] = to_registry(opt.elite)
    opt._log = _log
    if init is None:
        opt.solve(run_info=None, log_path=None, verbose=0, track_val=False)
    else:
        opt._evaluate(init)
        population = []
        for _ in range(pop):
            c = FreshIndividual(init.head_structure, init.head_nodes, init.aggregate, list(init.blocks))
            c.features, c.fitness, c.nodes_count = init.features, init.fitness, init.nodes_count
            population.append(c)
        opt.elite = population[0]
        opt.best_fitness_ever, opt.stall_count = init.fitness, 0
        opt.solve(run_info=None, log_path=None, verbose=0, track_val=False,
                  resume_population=population, resume_start_gen=1)
    return snaps


# -- fine-tuning: SSHC over the K block slots ---------------------------------

def _zstd(F_fit, *others):
    F_fit = _prep(F_fit, F_fit.device)
    mu, sd = F_fit.mean(0), F_fit.std(0, unbiased=False)
    ok = sd > 1e-8
    sd = torch.where(ok, sd, torch.ones_like(sd))
    out = [torch.where(ok, (F_fit - mu) / sd, torch.zeros_like(F_fit))]
    for F in others:
        F = _prep(F, F.device)
        out.append(torch.clamp(torch.where(ok, (F - mu) / sd, torch.zeros_like(F)), -1e3, 1e3))
    return out


def sshc_search(F_fixed, F_blocks, C, ytr, budgets, m, seed, lam):
    """Hill climbing over which K candidate columns fill the block slots.
    F_fixed (n, f): raw columns + head (never swapped); F_blocks (n, K): start
    blocks; C (n, P): candidate block columns. Each step scores m random
    (slot, candidate) swaps by ridge RMSE on a held-out 20% of the rows (fit
    on the other 80%, standardized on them, as ridge_readout does) through
    a rank-two update of the Gram matrix, and moves if the best one improves.
    Returns {steps: tensor of the K chosen column indices into
    [F_blocks | C]}, i.e. index < K means an original block."""
    g = torch.Generator().manual_seed(seed)
    n, f, K, P = len(ytr), F_fixed.shape[1], F_blocks.shape[1], C.shape[1]
    perm = torch.randperm(n, generator=g)
    k = int(round(0.8 * n))
    fi, va = perm[:k], perm[k:]
    ALL = torch.cat([F_fixed, F_blocks, C], dim=1)
    Zfi, Zva = _zstd(ALL[fi], ALL[va])
    y = ytr.double()
    yfi, yva = y[fi] - y[fi].mean(), y[va] - y[fi].mean()
    pen = lam * k
    cur = torch.arange(f, f + K)                        # columns of ALL in the block slots
    cols = lambda c: torch.cat([torch.arange(f), c])

    def fit(c):
        A = Zfi[:, cols(c)]
        w = torch.linalg.solve(A.T @ A + pen * torch.eye(A.shape[1], dtype=A.dtype), A.T @ yfi)
        return float(torch.sqrt(torch.mean((Zva[:, cols(c)] @ w - yva) ** 2)))

    best = fit(cur)
    snaps = {}
    for step in range(1, max(budgets) + 1):
        A, Ava = Zfi[:, cols(cur)], Zva[:, cols(cur)]
        G = A.T @ A + pen * torch.eye(f + K, dtype=A.dtype)
        b = A.T @ yfi
        slot = torch.randint(K, (m,), generator=g)
        cand = f + K + torch.randint(P, (m,), generator=g)
        Zc, Zcv = Zfi[:, cand], Zva[:, cand]                     # (k, m), (n_va, m)
        q = A.T @ Zc                                             # (d, m)
        p = f + slot
        Gb = G.expand(m, -1, -1).clone()
        ar = torch.arange(m)
        Gb[ar, p, :] = q.T
        Gb[ar, :, p] = q.T
        Gb[ar, p, p] = (Zc ** 2).sum(0) + pen
        bb = b.expand(m, -1).clone()
        bb[ar, p] = Zc.T @ yfi
        W = torch.linalg.solve(Gb, bb.unsqueeze(-1)).squeeze(-1)  # (m, d)
        pred = (Ava @ W.T) - Ava[:, p] * W[ar, p] + Zcv * W[ar, p]
        err = torch.sqrt(torch.mean((pred - yva.unsqueeze(1)) ** 2, dim=0))
        err = torch.nan_to_num(err, nan=float("inf"))
        j = int(torch.argmin(err))
        if float(err[j]) < best - 1e-12 and int(cand[j]) not in set(cur.tolist()):
            cur = cur.clone()
            cur[int(slot[j])] = cand[j]
            best = float(err[j])
        if step in budgets:
            snaps[step] = cur - f
    return snaps


def candidate_columns(n_cand, X_list, terminals, p_c, seed):
    """n_cand random blocks (random wrapper, ramped trees) evaluated on each X."""
    head, blocks = _random_basis(n_cand, terminals, p_c, seed)
    del head
    return [torch.stack([wrapper_output(w, _raw_semantics(s1, X, terminals),
                                        _raw_semantics(s2, X, terminals) if s2 is not None else None)
                         for w, s1, s2 in blocks], dim=1) for X in X_list]


# -- one eval job --------------------------------------------------------------

def _job(job):
    torch.set_num_threads(1)
    n, dname, split, seed, d, files, args = job
    p_c, constants = CONSTANT_SETS[CONSTANT_SET_NAME]
    rows = []
    with function_constant_set(FUNCTION_SETS[FUNCTION_SET_NAME], constants):
        terminals = make_terminals(n)
        Xtr_z, ytr_z, Xte_z, yte, yst = (d[k] for k in ("Xtr", "ytr", "Xte", "yte", "yst"))
        order = relevance_order(Xtr_z, ytr_z, "mi")                   # train rows only
        xtr, xte = Xtr_z[:, order], Xte_z[:, order]

        def add(method, K, budget, ftr, fte, t0, info=""):
            dt = time.perf_counter() - t0
            rm, rr = _score(yte, ridge_readout(ftr, ytr_z, fte, args.lam)[1], yst)
            rows.append(dict(method=method, K=K, budget=budget, lam="fixed", rmse_raw=rm, r2=rr,
                             fit_s=dt, info=info))
            if args.lam_cv and method in ("pre", "rand", "ridge_raw"):
                _, pred, best = ridge_readout_cv(ftr, ytr_z, fte, seed=split)
                rm, rr = _score(yte, pred, yst)
                rows.append(dict(method=method, K=K, budget=budget, lam="cv", rmse_raw=rm, r2=rr,
                                 fit_s=dt, info=f"lam={best}"))

        t0 = time.perf_counter()
        add("ridge_raw", 0, 0, xtr, xte, t0)
        # capacity: pretrained vs random bases of K blocks
        elites = {}
        for K in args.ks:
            if files.get(K):
                with open(files[K], "rb") as fh:
                    elites[K] = pickle.load(fh)
                t0 = time.perf_counter()
                add("pre", K, 0, _design(xtr, *terms_of(elites[K], xtr, terminals), True),
                    _design(xte, *terms_of(elites[K], xte, terminals), True), t0)
            t0 = time.perf_counter()
            basis = _random_basis(K, terminals, p_c, 10_000 + seed)
            add("rand", K, 0, _design(xtr, *_random_basis_terms(basis, xtr, terminals), True),
                _design(xte, *_random_basis_terms(basis, xte, terminals), True), t0)

        # fine-tuning from the K=32 basis vs from scratch, equal budgets
        el = elites.get(PRETRAINED_K)
        if el is not None and args.budgets:
            budgets = set(args.budgets)
            for init_name in ("ft", "scratch"):
                t0 = time.perf_counter()
                snaps = gp_search(xtr, ytr_z, terminals, p_c,
                                  individual_from(el) if init_name == "ft" else None,
                                  budgets, args.ft_pop, 100 + seed, args.lam)
                total = time.perf_counter() - t0
                for g_, (pi, reg) in sorted(snaps.items()):   # search time pro rata to g_
                    s = {"pi": pi, "registry": reg}
                    add(f"gp_{init_name}", PRETRAINED_K, g_,
                        _design(xtr, *terms_of(s, xtr, terminals), True),
                        _design(xte, *terms_of(s, xte, terminals), True),
                        time.perf_counter() - total * g_ / max(budgets),
                        info=f"blocks={len(pi.blocks)}")

            t0 = time.perf_counter()
            Ctr, Cte = candidate_columns(args.n_cand, [xtr, xte], terminals, p_c, 20_000 + seed)
            cand_s = time.perf_counter() - t0
            starts = {"ft": (terms_of(el, xtr, terminals), terms_of(el, xte, terminals))}
            rb = _random_basis(PRETRAINED_K, terminals, p_c, 10_000 + seed)
            starts["scratch"] = (_random_basis_terms(rb, xtr, terminals),
                                 _random_basis_terms(rb, xte, terminals))
            for init_name, ((h_tr, b_tr), (h_te, b_te)) in starts.items():
                Btr, Bte = torch.stack(b_tr, 1), torch.stack(b_te, 1)
                Fx_tr = torch.cat([xtr, h_tr.unsqueeze(1)], 1)
                Fx_te = torch.cat([xte, h_te.unsqueeze(1)], 1)
                t0 = time.perf_counter()
                snaps = sshc_search(Fx_tr, Btr, Ctr, ytr_z, budgets, args.ft_pop, 200 + seed, args.lam)
                total = cand_s + time.perf_counter() - t0
                Atr, Ate = torch.cat([Btr, Ctr], 1), torch.cat([Bte, Cte], 1)
                for s_, idx in sorted(snaps.items()):
                    kept = int((idx < Btr.shape[1]).sum())
                    add(f"sshc_{init_name}", PRETRAINED_K, s_,
                        torch.cat([Fx_tr, Atr[:, idx]], 1), torch.cat([Fx_te, Ate[:, idx]], 1),
                        time.perf_counter() - total * s_ / max(budgets), info=f"kept={kept}")
    return [{"dim": n, "dataset": dname, "split": split, "seed": seed, **r} for r in rows]


def stage_eval(args):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    cache = os.path.join(LOG, f"{args.tag}_cache.csv")
    done = set()
    if os.path.exists(cache):
        c = pd.read_csv(cache)
        done = set(zip(c.dim, c.dataset, c.split, c.seed))
    jobs = []
    for n in args.dims:
        sets = ablate.eval_sets(args, n)
        for dname, s in sets.items():
            if args.datasets and dname not in args.datasets:
                continue
            for split in range(args.splits):
                Xtr, ytr, Xte, yte, yst = ablate._split_z(s, split)
                d = dict(Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte, yst=yst)
                for seed in range(args.seeds):
                    if (n, dname, split, seed) in done:
                        continue
                    files = {K: elite_path(args, K, n, seed) for K in args.ks}
                    jobs.append((n, dname, split, seed, d, files, args))
    jobs.sort(key=lambda j: -j[4]["Xtr"].shape[0])            # largest first
    print(f"{len(jobs)} jobs ({len(done)} cached) on {args.workers} workers")
    meta = {}
    for n in args.dims:
        for dname, s in ablate.eval_sets(args, n).items():
            meta[(n, dname)] = (s["source"], "friedman" if is_friedman(dname) else "other")
    with ProcessPoolExecutor(max(1, args.workers)) as ex:
        futs = {ex.submit(_job, j): j[:4] for j in jobs}
        for i, f in enumerate(as_completed(futs), 1):
            rows = pd.DataFrame(f.result())
            n, dname = futs[f][:2]
            rows.insert(2, "source", meta[(n, dname)][0])
            rows.insert(3, "group", meta[(n, dname)][1])
            rows.to_csv(cache, mode="a", header=not os.path.exists(cache), index=False)
            print(f"  [{i}/{len(jobs)}] {futs[f]}", flush=True)


def stage_summary(args):
    from scipy.stats import wilcoxon
    c = pd.read_csv(os.path.join(LOG, f"{args.tag}_cache.csv"))
    c["label"] = c.method + "_K" + c.K.astype(str) + np.where(c.budget > 0, "_b" + c.budget.astype(str), "") \
        + np.where(c.lam == "cv", "_cv", "")
    bc = os.path.join(LOG, "tabgpgo_dims_readout_ablate_baselines_cache.csv")
    if os.path.exists(bc):
        b = pd.read_csv(bc)
        b = b[b.method == "SLIM+2SIG"]
        keys = c[["dim", "dataset", "split", "source", "group"]].drop_duplicates()
        b = b.merge(keys, on=["dim", "dataset", "split"])
        c = pd.concat([c, b.assign(label="SLIM+2SIG", seed=-1)], ignore_index=True)
    # per (dim, dataset): median over splits and seeds
    med = c.groupby(["dim", "dataset", "group", "label"]).r2.median().unstack("label")
    med.to_csv(os.path.join(LOG, f"{args.tag}_median.csv"))
    ref = f"pre_K{PRETRAINED_K}"
    for grp, m in [("all", med), *med.groupby(level="group")]:
        print(f"\n######## {grp}: {len(m)} width/dataset pairs ########")
        rows = []
        for col in m.columns:
            if col == ref:
                rows.append(dict(label=col, median_r2=m[col].median(), mean_r2=m[col].mean()))
                continue
            x = m[[col, ref]].dropna()
            diff = x[col] - x[ref]
            p = wilcoxon(diff).pvalue if len(x) > 5 and (diff != 0).any() else np.nan
            rows.append(dict(label=col, median_r2=m[col].median(), mean_r2=m[col].mean(),
                             vs_pre32=f"{int((diff > 0).sum())}/{len(x)}",
                             median_diff=diff.median(), wilcoxon_p=p))
        print(pd.DataFrame(rows).set_index("label").round(4).to_string())
        print("median R^2 per width:")
        print(m.groupby(level="dim").median().T.round(3).to_string())
    t = c.groupby("label").fit_s.median().round(2)
    print("\nmedian fit seconds:", t.to_dict())


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["evolve", "eval", "summary"])
    ap.add_argument("--dims", type=int, nargs="+", default=[5, 25])
    ap.add_argument("--ks", type=int, nargs="+", default=[8, 16, 32, 64, 128])
    ap.add_argument("--seeds", type=int, default=3, help="pretraining seeds (evolve and eval)")
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--gens", type=int, default=500, help="pretraining generations")
    ap.add_argument("--pop", type=int, default=200, help="pretraining population")
    ap.add_argument("--budgets", type=int, nargs="*", default=[20, 100, 500, 2000],
                    help="fine-tuning generations (gp) / steps (sshc) to report; [] skips fine-tuning")
    ap.add_argument("--ft-pop", type=int, default=100,
                    help="gp population = sshc neighbourhood (evaluations per generation/step)")
    ap.add_argument("--n-cand", type=int, default=2000, help="sshc candidate pool size")
    ap.add_argument("--lam", type=float, default=1e-2)
    ap.add_argument("--no-lam-cv", dest="lam_cv", action="store_false")
    ap.add_argument("--extra-sets", type=int, default=10)
    ap.add_argument("--datasets", nargs="*", default=None, help="only these PMLB sets")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--tag", default="tabgpgo_finetune_sweep")
    ap.add_argument("--evolve-tag", default="tabgpgo_capacity")
    ap.add_argument("--reuse-runs-from", nargs="*", default=["tabgpgo_dims_readout_sparse"])
    ap.add_argument("--pool-tag", default="tabgpgo_dims_readout")
    return ap.parse_args()


if __name__ == "__main__":
    a = parse()
    {"evolve": stage_evolve, "eval": stage_eval, "summary": stage_summary}[a.stage](a)
