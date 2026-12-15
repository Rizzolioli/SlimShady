"""
Readout TabGPGO v2: the winning ablation setting on the full dims sweep.

Setting `fixk_D128` from main_tabgpgo_dims_readout_ablate.py (basis fixed at
32 blocks -- grow to 32, then swap mutations only -- and 128 synthetic
datasets per task chunk), 500 generations (the 5000-gen readout runs drifted:
dim 5 R^2 0.82 at 500 gens vs 0.56 at 5000), on all six dims, 5 seeds.

This is the ablation script with different defaults; every ablation option
can still be overridden on the command line:
  python main/main_tabgpgo_dims_readout_v2.py all
  python main/main_tabgpgo_dims_readout_v2.py evolve --dims 50 100     # e.g. one process per dim group
  python main/main_tabgpgo_dims_readout_v2.py eval

Outputs: main/log/tabgpgo_dims_readout_v2_{results,manifest,eval_results,
eval_median}.csv and _runs/, _checkpoints/; the synthetic pools are reused from
the tabgpgo_dims_readout cache (built on first use for any missing dim).
Eval: readout_fixk_D128 vs random_basis (5 seeds) and ridge_raw, on the same
splits as main_tabgpgo_dims_eval_median.csv (tabpfn_v3 / SLIM baselines).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import main_tabgpgo_dims_readout_ablate as ablate

DEFAULTS = ["--settings", "fixk_D128", "--dims", "1", "3", "5", "25", "50", "100",
            "--seeds", "5", "--gens", "500", "--tag", "tabgpgo_dims_readout_v2"]

if __name__ == "__main__":
    stage = sys.argv[1:2] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else []
    sys.argv = [sys.argv[0], *stage, *DEFAULTS, *sys.argv[1 + len(stage):]]   # later flags win
    args = ablate.parse()
    paths = ablate.Paths(args.tag)
    paths.artifacts = ablate.Paths(args.pool_tag).artifacts
    if args.stage in ("evolve", "all"):
        ablate.stage_evolve(args, paths)
    if args.stage in ("eval", "all"):
        ablate.stage_eval(args, paths)
