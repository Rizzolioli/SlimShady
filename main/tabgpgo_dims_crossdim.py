"""
Cross-width evaluation of the readout TabGPGO: how well does a basis evolved
for D input columns do on a dataset with t columns?

Matrix: model width D (--source-dims) x test-set width t (--target-dims),
using the trained elites of an ablation tag (default: sparse_mi from
tabgpgo_dims_readout_sparse, 5 seeds per width) on the same test sets, 80/20
splits and column ordering as main_tabgpgo_dims_readout_ablate.py's eval:

  t == D   native    -- exactly the ablation eval (the diagonal reproduces it)
  t <  D   pad       -- columns sorted by relevance (MI on the train split),
                        then zero-padded to D. Padded columns have zero MI,
                        so the real columns sit in positions 0..t-1; terms that
                        only use padded columns become constants and the ridge
                        readout drops them (TabPFN v1 zero-pads to 100 too).
  t >  D   truncate  -- keep the top-D columns by MI (train split); the basis
                        and the linear raw columns see only those D columns
           trunc_allraw  same basis terms on the top-D columns, but the linear
                        part of the readout gets all t raw columns

Every model row also has a `_cv` twin (ridge strength by 5-fold CV on the
train split). Controls at each model width: random_basis (the ablation's
random 32-term sets, seeds 10000+s, adapted to t the same way), and ridge_raw
on the native t columns.

CPU only, so it can run next to a GPU job. Results go to one CSV per target
width (main/log/<tag>_t<t>.csv), appended per dataset and resumed per
dataset, so several processes can split the target widths:
  python main/tabgpgo_dims_crossdim.py run --target-dims 1 3 5
  python main/tabgpgo_dims_crossdim.py run --target-dims 25 100
  python main/tabgpgo_dims_crossdim.py summary
`run` is per target width and needs the elites of every --source-dims width
(<runs-from>_runs/); `summary` merges the CSVs into <tag>_results.csv and
<tag>_median.csv and prints the D x t matrices (all / friedman / other sets).
"""
import argparse
import glob
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import torch

import main_tabgpgo_dims_readout_ablate as ablate
from main_tabgpgo_dims import Paths, _score
from main_tabgpgo_dims_readout import (CONSTANT_SET_NAME, FUNCTION_SET_NAME, _design,
                                       _random_basis, _random_basis_terms)
from main_tabgpgo_funcset import CONSTANT_SETS, FUNCTION_SETS, function_constant_set
from tabgpgo.inference import block_raw_terms
from tabgpgo.pmlb_sets import is_friedman
from tabgpgo.readout import relevance_order, ridge_readout, ridge_readout_cv
from tabgpgo.tree_pool import make_terminals

LOG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "main", "log")


def load_elites(args, D):
    out = []
    runs = Paths(args.runs_from).runs
    for name in args.settings:
        a = ablate.setting_args(args, name)
        for f in sorted(glob.glob(os.path.join(runs, ablate.run_tag(a, D, "*"), "elite.pkl"))):
            with open(f, "rb") as fh:
                out.append(pickle.load(fh))
    return out


def adapt(Xtr, Xte, order, D):
    """t-column (train, test) -> D-column views for a width-D basis.
    Returns {mode: (basis_tr, basis_te, raw_tr, raw_te)}: the columns the
    basis terms read, and the columns the linear raw part of the readout gets."""
    t = Xtr.shape[1]
    Otr, Ote = Xtr[:, order], Xte[:, order]
    if t == D:
        return {"native": (Otr, Ote, Otr, Ote)}
    if t < D:
        ztr = torch.zeros(Xtr.shape[0], D - t)
        zte = torch.zeros(Xte.shape[0], D - t)
        Ptr, Pte = torch.cat([Otr, ztr], 1), torch.cat([Ote, zte], 1)
        return {"pad": (Ptr, Pte, Ptr, Pte)}
    Ttr, Tte = Otr[:, :D], Ote[:, :D]
    return {"truncate": (Ttr, Tte, Ttr, Tte),
            "trunc_allraw": (Ttr, Tte, Otr, Ote)}


def run_target(args, t):
    out_path = os.path.join(LOG, f"{args.tag}_t{t}.csv")
    done = set()
    if os.path.exists(out_path):
        done = set(pd.read_csv(out_path, usecols=["dataset"]).dataset)
    p_c, constants = CONSTANT_SETS[CONSTANT_SET_NAME]
    with function_constant_set(FUNCTION_SETS[FUNCTION_SET_NAME], constants):
        elites = {D: load_elites(args, D) for D in args.source_dims}
        terms = {D: make_terminals(D) for D in args.source_dims}
        bases = {D: {s: _random_basis(args.max_blocks, terms[D], p_c, 10_000 + s)
                     for s in sorted({e["seed"] for e in elites[D]}) or range(args.seeds)}
                 for D in args.source_dims}
        print(f"t={t}: elites per model width "
              f"{ {D: len(v) for D, v in elites.items()} }; {len(done)} sets already done")
        for dname, s in ablate.eval_sets(args, t).items():
            if dname in done:
                continue
            rows = []
            for split in range(args.splits):
                Xtr, ytr, Xte, yte, yst = ablate._split_z(s, split)
                base = {"target_dim": t, "dataset": dname, "kind": s["kind"],
                        "source": s["source"], "group": "friedman" if is_friedman(dname) else "other",
                        "split": split}

                def add(D, mode, method, seed, pred, lam):
                    rm, rr = _score(yte, pred, yst)
                    rows.append({**base, "source_dim": D, "mode": mode, "method": method,
                                 "seed": seed, "lam": lam, "rmse_raw": rm, "r2": rr})

                def readout(D, mode, method, seed, ftr, fte, lam):
                    add(D, mode, method, seed, ridge_readout(ftr, ytr, fte, lam)[1], lam)
                    if args.lam_cv:
                        _, pred, best = ridge_readout_cv(ftr, ytr, fte, seed=split)
                        add(D, mode, method + "_cv", seed, pred, best)

                readout(t, "native", "ridge_raw", -1, Xtr, Xte, args.lam)
                mi = relevance_order(Xtr, ytr, "mi")          # train split only
                ident = torch.arange(t)
                for D in args.source_dims:
                    for el in elites[D]:
                        # elites trained on MI-ordered data see MI-ordered columns;
                        # truncation needs a ranking whatever the training order
                        order = mi if (el.get("reorder", "none") == "mi" or t > D) else ident
                        for mode, (btr, bte, rtr, rte) in adapt(Xtr, Xte, order, D).items():
                            ftr = _design(rtr, *block_raw_terms(el["pi"], btr, el["registry"], terms[D]), True)
                            fte = _design(rte, *block_raw_terms(el["pi"], bte, el["registry"], terms[D]), True)
                            readout(D, mode, f"readout_{el['setting']}", el["seed"], ftr, fte, el["lam"])
                    if args.random:
                        for sd, basis in bases[D].items():
                            for mode, (btr, bte, rtr, rte) in adapt(Xtr, Xte, mi, D).items():
                                ftr = _design(rtr, *_random_basis_terms(basis, btr, terms[D]), True)
                                fte = _design(rte, *_random_basis_terms(basis, bte, terms[D]), True)
                                readout(D, mode, "random_basis_mi", sd, ftr, fte, args.lam)
            df = pd.DataFrame(rows)
            df.to_csv(out_path, mode="a", header=not os.path.exists(out_path), index=False)
            print(f"  t={t} {dname} done ({len(rows)} rows)", flush=True)


def summary(args):
    files = sorted(glob.glob(os.path.join(LOG, f"{args.tag}_t*.csv")))
    if not files:
        raise SystemExit(f"no {args.tag}_t*.csv files in {LOG}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df.to_csv(os.path.join(LOG, f"{args.tag}_results.csv"), index=False)
    keys = ["group", "target_dim", "dataset", "source_dim", "mode", "method"]
    per_set = df.groupby(keys).r2.mean().reset_index()   # mean over splits and seeds
    per_set.to_csv(os.path.join(LOG, f"{args.tag}_median.csv"), index=False)
    pd.set_option("display.width", 220)
    for grp, g in [("all", per_set)] + list(per_set.groupby("group")):
        print(f"\n######## {grp} sets ########")
        for method in sorted(g.method.unique()):
            if method.startswith("ridge_raw"):
                continue
            m = g[g.method == method]
            piv = m.groupby(["source_dim", "mode", "target_dim"]).r2.median().unstack("target_dim")
            print(f"\n-- {method}: median R^2, rows = model width/mode, cols = test-set width --")
            print(piv.round(3).to_string())
        rr = g[g.method == "ridge_raw"].groupby("target_dim").r2.median()
        print("\nridge_raw (native):", rr.round(3).to_dict())
    # each model width vs the native model, paired per (target width, dataset)
    print("\n######## vs the native-width model (paired per set) ########")
    for method in sorted(m for m in per_set.method.unique() if m.startswith("readout_")):
        m = per_set[per_set.method == method]
        nat = m[m["mode"] == "native"].set_index(["target_dim", "dataset"]).r2
        for (D, mode), g in m[m["mode"] != "native"].groupby(["source_dim", "mode"]):
            d = (g.set_index(["target_dim", "dataset"]).r2 - nat).dropna()
            if len(d):
                print(f"{method} D={D} {mode:12s}: n={len(d):3d}  median diff {d.median():+.3f}  "
                      f"wins {(d > 0).sum()}/{len(d)}")


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["run", "summary"])
    ap.add_argument("--settings", nargs="+", default=["sparse_mi"], choices=list(ablate.SETTINGS))
    ap.add_argument("--source-dims", type=int, nargs="+", default=[1, 3, 5, 25, 100])
    ap.add_argument("--target-dims", type=int, nargs="+", default=[1, 3, 5, 25, 100])
    ap.add_argument("--runs-from", default="tabgpgo_dims_readout_sparse")
    ap.add_argument("--tag", default="tabgpgo_dims_crossdim")
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--extra-sets", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--max-blocks", type=int, default=32)
    ap.add_argument("--lam", type=float, default=1e-2)
    ap.add_argument("--no-lam-cv", dest="lam_cv", action="store_false")
    ap.add_argument("--no-random", dest="random", action="store_false",
                    help="skip the random_basis_mi controls (halves the cost)")
    ap.add_argument("--threads", type=int, default=4, help="torch CPU threads per process")
    # setting_args() reads these ablation fields; their values do not matter here
    ap.add_argument("--gens", type=int, default=500)
    ap.add_argument("--pop", type=int, default=200)
    return ap.parse_args()


if __name__ == "__main__":
    args = parse()
    torch.set_num_threads(args.threads)
    if args.stage == "run":
        for t in args.target_dims:
            run_target(args, t)
    else:
        summary(args)
