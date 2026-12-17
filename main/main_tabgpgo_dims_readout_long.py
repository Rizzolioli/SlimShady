"""
Readout TabGPGO, long run: does `sparse_mi` keep improving past 500 generations?

Setting `sparse_mi` from main_tabgpgo_dims_readout_ablate.py (sparse nonlinear
prior + mutual-information column reordering, basis fixed at 32 blocks, 128
synthetic datasets per task chunk) for 2000 generations on dims 3, 5, 25, 100
(dim 1 is skipped: every setting scores the same there), 5 seeds.

The elite is snapshotted every 500 generations, and the eval scores every
snapshot, so one run gives readout_sparse_mi_g500 / _g1000 / _g1500 and the
final readout_sparse_mi (gen 2000) on identical sets and splits. At 500 gens
dims 3 and 100 were still improving on the real-set tracking; the 5000-gen
runs of the old (TabPFN-prior) readout got worse after ~500, so both outcomes
are plausible.

Eval: the standard 5 + up to 10 non-Friedman PMLB sets per dim, every readout
also with a CV-tuned ridge strength (_cv), random_basis(_mi) and ridge_raw
controls. TabPFN v3 / SLIM+2SIG are off here (computed on the Mac for the same
sets/splits); add --with-tabpfn / --with-slim to compute them too.

This is the ablation script with different defaults; any ablation option can
still be overridden on the command line (later flags win):
  python main/main_tabgpgo_dims_readout_long.py all
  python main/main_tabgpgo_dims_readout_long.py evolve --dims 3 5      # e.g. split across processes
  python main/main_tabgpgo_dims_readout_long.py evolve --dims 25 100
  python main/main_tabgpgo_dims_readout_long.py eval
Interrupt with Ctrl+C at any time: runs checkpoint every 250 generations and
resume on re-run; completed runs are skipped.

Outputs: main/log/tabgpgo_dims_readout_long_{results,manifest,eval_results,
eval_median}.csv, _runs/ (incl. snapshots/), _checkpoints/; the synthetic pools
are reused from the tabgpgo_dims_readout cache (sparse_nl/mi pools already
built there by the sparse ablation).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import main_tabgpgo_dims_readout_ablate as ablate

DEFAULTS = ["--settings", "sparse_mi", "--dims", "3", "5", "25", "100", "--seeds", "5",
            "--gens", "2000", "--snapshot-every", "500", "--eval-snapshots",
            "--tag", "tabgpgo_dims_readout_long"]

if __name__ == "__main__":
    stage = sys.argv[1:2] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else []
    sys.argv = [sys.argv[0], *stage, *DEFAULTS, *sys.argv[1 + len(stage):]]   # later flags win
    ablate.main(ablate.parse())
