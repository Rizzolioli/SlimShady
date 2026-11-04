# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Project Is

**SlimShady** is a PhD research implementation of **SLIM-GSGP** (Structured Locally Interpretable Models – Geometric Semantic Genetic Programming) for symbolic regression, plus baselines (GP, GSGP, SSHC). Computation is PyTorch-tensor-based. Work is organised in research branches; the `TabGPGO` branch adds **TabGPGO**: SLIM evolved over a precomputed pool of random trees on learned/TabPFN latent tokens of synthetic datasets, then transferred zero-shot (or fine-tuned) to real datasets. Check `git branch --show-current` — other branches (e.g. `head-scrambling-xo`) carry different experiment scripts and analysis code.

## Running things

No build step, no test suite, no linter. Run scripts from the repo root (they `sys.path.insert` the root). Install: `pip install -r requirements.txt` (install the matching CUDA `torch` first; see comments in that file). Validation = inspecting CSV logs in `main/log/`.

```bash
python main/smoke_test_tabgpgo.py          # end-to-end CPU smoke test with hard assertions (the closest thing to a test; run after touching tabgpgo/)
python main/main_tabgpgo.py                # full TabGPGO pipeline
python main/main_tabgpgo.py prepare        # phases 1-3 only (fill artifact cache)
python main/main_tabgpgo.py eval-ae        # autoencoder reconstruction check
python main/main_tabgpgo.py evolve         # phases 4-5, reusing cache
python main/hpt_tabgpgo.py                 # small HP grid (pop, tournament, p_inflate, n_elites) on the MIX variants with OMS
python main/main_slim.py                   # plain SLIM-GSGP on real datasets (gitignored locally, along with main/parametrization.py)
```

The many `main/main_tabgpgo_*.py` scripts are one-off experiment variants (aux encoder, freshpool, latent, local search, OMT, TabPFN encoder/rotate/long-run/popsweep/V3 …). Each one overrides `TabGPGOConfig` fields and reuses `main_tabgpgo.py` helpers; copy the closest one rather than editing the base. Held-out-split evaluation of these runs lives in `tabpfn_baseline/run_*_eval.py`; initial-population convex-hull studies in `tabgpgo_chull/`.

## TabGPGO architecture (`tabgpgo/`)

Pipeline phases (cached in `cfg.artifacts_dir` = `main/log/tabgpgo_artifacts`, reused unless `reuse_artifacts=False`; pool semantics are *not* cached, recomputed at startup):

1. `preprocessing.py` + `prior/` — synthetic datasets from the vendored **TabPFN v1** prior (`prior/` / `tabpfn_v1`, MIT, tag v1.0.0) or `simple_scm`; real validation sets are z-scored, scaled by 100/k, PCA/RF-reduced and zero-padded to 100 features.
2. `autoencoder.py` / `tabpfn_encoder.py` / `setquery_encoder.py` — frozen encoder → static 512-d latent tokens.
3. `tree_pool.py` — fixed pool (default 5000) of random rhh trees over the tokens; raw semantics precomputed once. `evaluate_structure` is the single tree interpreter used for both pool construction and inference.
4. `evolution.py` (`TensorSLIM`) — SLIM loop where an individual is a genotype of pool indices (head + `Block`s of wrapper, tree idx, ms); all semantics are gathered from the pool as tensors. `evolution_freshpool.py` (`FreshPoolSLIM`) is the variant with fresh reservoir trees, anti-stagnation sweeps, Optimal Mutation Tree (OMT) search, and throttled resync/val-metric knobs.
5. `inference.py` — reconstructs the symbolic expression from the genotype + registry and re-predicts; `verify_inference` asserts it matches evolution-time semantics after every run.

`config.py` (`TabGPGOConfig`) is the single source of truth for hyperparameters; scripts differ only by overrides. Variants are `(wrapper, operator)` pairs: wrapper ∈ `abs|sig1|sig2|mix` (+`omt`), operator ∈ `sum|mul|mix`; names in `ALGO_NAMES` (`SLIM+2SIG`, `SLIM*ABS`, `SLIM~MIX`, `SLIM+OT`, …). `ms_hi_values` entries are floats (ms ~ U(0, v)) or `"oms"` (regularized Optimal Mutation Step); algo labels encode these (e.g. `SLIM+ABS_ms10`). Runs for a `(variant, ms_hi, seed)` execute concurrently in a thread pool (`max_workers`), sharing a lock-guarded CSV (`main/log/tabgpgo_results.csv`, schema documented in `main_tabgpgo.py`'s docstring; per-run artifacts in `main/log/tabgpgo_runs/`).

Wrapper deltas mirror `algorithms/SLIM_GSGP/operators/mutators.py` but the pool stores *raw* semantics so sigmoid is applied in `evolution.py`; `mul` variants use `1 + delta`; aggregated output is clamped to ±1e12.

### Non-obvious environment facts
- `torch` is pinned around **2.6.0+cpu** on the dev machine: numpy 2.x breaks torch 2.2.1's numpy bridge and torch 2.12 fails to load DLLs on this Windows box. No local NVIDIA GPU; full-scale runs happen on a separate CUDA machine (needs torch ≥2.4).
- Dataset key for Istanbul is misspelled **`instanbul`** in the data loader. `ppb` has only 91 training rows, so PCA caps at 91 components (zero-pad path).
- `.gitignore` excludes `*.csv`, `*.txt` (except requirements), `*.pdf`, so logs/results are local only.

## Core SLIM-GSGP code (shared across branches)

- `algorithms/SLIM_GSGP/slim_gsgp.py` — optimizer (`.solve()`); `representations/{individual,population}.py`; `operators/{mutators,selection_algorithms}.py`. An `Individual` is a **list of GSGP `Tree` blocks** combined by `sum` or `product`; inflate adds a block, deflate removes one. Each `Tree` caches `train_semantics`/`test_semantics` tensors, so fitness after mutation is O(1).
- `algorithms/{GP,GSGP,SSHC}` — baselines. `evaluators/fitness_functions.py` (RMSE/MAE/MSE/R²), `utils/` (protected ops, logger, diversity, TIE, convex hull).
- `datasets/data_loader.py` — `load_preloaded(dataset, seed)` returns pre-split tensors (seeds are 1-indexed there, 0-indexed in logs); `load_merged_data` returns the unsplit merged file used by TabGPGO validation.
- Mutation variants are named by `(sig, two_trees, operator)`: `SLIM+2SIG`, `SLIM+1SIG`, `SLIM+ABS`, `SLIM*1SIG`, `SLIM*ABS`.
- Classic experiment logs (non-TabGPGO) are headerless CSVs: `algo, run_id, dataset, seed, gen, train_fit, timing, nodes, test_fit, nodes_count, log_level`; scripts using `ProcessPoolExecutor` resume by matching `(algo, dataset, seed)` at the final generation.
