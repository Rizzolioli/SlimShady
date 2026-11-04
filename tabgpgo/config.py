"""
Single source of truth for all TabGPGO pipeline hyperparameters.

Every stage (synthetic prior, preprocessing, autoencoder, tree pool,
evolution, inference) reads its knobs from a TabGPGOConfig instance, so the
smoke test and the full experiment differ only in the overrides they pass.
"""
import os
from dataclasses import dataclass, field

import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# A variant is (wrapper, operator). wrapper selects the mutation function
# used to build each new block: "abs" | "sig1" | "sig2" (fixed for the whole
# run) or "mix" (chosen uniformly at random, independently, for every new
# block). operator selects how blocks aggregate onto the head: "sum" | "mul"
# (fixed) or "mix" (chosen uniformly at random per block, sum vs mul). The
# *MIX variants keep the wrapper (or operator) that was actually drawn on
# each Block, so heterogeneous individuals remain fully reconstructable.
WRAPPERS = ("abs", "sig1", "sig2")
OPERATORS = ("sum", "mul")

VARIANTS = [
    ("sig2", "sum"),   # SLIM+2SIG
    ("sig2", "mul"),   # SLIM*2SIG
    ("sig1", "sum"),   # SLIM+1SIG
    ("sig1", "mul"),   # SLIM*1SIG
    ("abs",  "sum"),   # SLIM+ABS
    ("abs",  "mul"),   # SLIM*ABS
    ("mix",  "sum"),   # SLIM+MIX: wrapper uniform per block, sum-only aggregation
    ("mix",  "mul"),   # SLIM*MIX: wrapper uniform per block, mul-only aggregation
    ("mix",  "mix"),   # SLIM~MIX: wrapper AND aggregation both uniform per block
]

ALGO_NAMES = {
    ("sig2", "sum"): "SLIM+2SIG",
    ("sig2", "mul"): "SLIM*2SIG",
    ("sig1", "sum"): "SLIM+1SIG",
    ("sig1", "mul"): "SLIM*1SIG",
    ("abs",  "sum"): "SLIM+ABS",
    ("abs",  "mul"): "SLIM*ABS",
    ("mix",  "sum"): "SLIM+MIX",
    ("mix",  "mul"): "SLIM*MIX",
    ("mix",  "mix"): "SLIM~MIX",
    # Optimal Mutation Tree variants: every block's wrapper is "omt" (no
    # abs/sig1/sig2 squashing at all -- see FreshPoolSLIM._inflate), so
    # calling these "MIX" would be misleading even though the AGGREGATION
    # operator axis (sum/mul/mix) is identical to the wrapper="mix" variants.
    ("omt",  "sum"): "SLIM+OT",
    ("omt",  "mul"): "SLIM*OT",
    ("omt",  "mix"): "SLIM~OT",
}


@dataclass
class TabGPGOConfig:
    # --- device -------------------------------------------------------------
    device: str = "auto"                # "auto" | "cuda" | "mps" | "cpu"

    # --- synthetic prior (Phase 1) -------------------------------------------
    prior_backend: str = "tabpfn_v1"    # "tabpfn_v1" | "simple_scm"
    n_synth_datasets: int = 1000
    n_rows: int = 500                   # rows per synthetic dataset
    max_features: int = 100
    min_features: int = 2
    data_seed: int = 42

    # --- real validation datasets (merged files, used unsplit) -----------------
    val_datasets: tuple = ("ppb", "toxicity", "resid_build_sale_price",
                           "instanbul", "energy", "concrete")
    reducer: str = "pca"                # "pca" | "rf" (for datasets with >100 features)
    val_seed: int = 1                   # random_state for the reducer

    # --- autoencoder (Phase 2) ------------------------------------------------
    ae_hidden: int = 256
    latent_dim: int = 512
    ae_epochs: int = 50
    ae_batch: int = 4096
    ae_lr: float = 1e-3
    # Auxiliary target-prediction head weight (see tabgpgo/autoencoder.py::
    # train_autoencoder) -- 0.0 (default) reproduces the original
    # unsupervised-only autoencoder training exactly.
    ae_aux_weight: float = 0.0

    # --- tree pool (Phase 3) ---------------------------------------------------
    pool_size: int = 5000
    pool_dtype: str = "float32"         # "float32" | "float16"
    init_depth: int = 6
    p_c: float = 0.0                    # probability of constants in random trees

    # --- evolution (Phase 4) ----------------------------------------------------
    pop_size: int = 100
    n_gens: int = 200
    p_inflate: float = 0.5
    ms_lo: float = 0.0
    ms_hi: float = 1.0                  # default/fallback, overridden per run by ms_hi_values
    # Mutation-step strategy sweep: a float means "sample ms ~ U(ms_lo, that
    # value)" per mutation event (unchanged behaviour); the literal "oms"
    # means use the regularized Optimal Mutation Step (see TensorSLIM.
    # _optimal_ms) instead of random sampling.
    ms_hi_values: tuple = (1.0, 10.0, 100.0, "oms")
    oms_bound: float = 1.0              # msl: OMS result clipped to [-oms_bound, oms_bound]
    oms_eps: float = 1e-4               # ms_eps: |OMS| below this cancels the mutation (ms=0)
    tournament_size: int = 2
    # Head crossover (FreshPoolSLIM only; TensorSLIM never reads these): each
    # offspring PAIR is produced by swapping random subtrees of two
    # tournament-selected parents' head trees with probability p_xo; otherwise
    # the usual inflate/deflate mutation (p_inflate/1-p_inflate) is applied.
    # p_xo=0 (default) reproduces today's behavior exactly (no extra RNG draws).
    # A child whose head would exceed max_head_depth is replaced by its parent.
    p_xo: float = 0.0
    max_head_depth: int | None = 17
    n_elites: int = 1
    n_runs: int = 1                     # seeds per variant
    variants: tuple = tuple(VARIANTS)
    max_workers: int = 4                # concurrent (variant, ms_hi, seed) runs in evolve()

    # --- anti-stagnation (FreshPoolSLIM only -- tabgpgo/evolution_freshpool.py;
    # TensorSLIM never reads these) ----------------------------------------------
    # None or <=0 disables the mechanism entirely.
    stagnation_patience: int | None = 5   # gens with no elite-fitness improvement before a sweep
    stagnation_replace_frac: float = 0.5   # fraction of the population (worst-fitness-ranked) replaced per sweep
    # Sweep of stagnation_patience settings for main/main_tabgpgo_freshpool.py's
    # evolve_freshpool(), analogous to ms_hi_values -- crossed with
    # variants x ms_hi_values x n_runs, each combo getting its own run.
    stagnation_patience_values: tuple = (None, 5, 10, 50)

    # Gens between full elite drift-resyncs (FreshPoolSLIM._resync_elite) --
    # that refold is a from-scratch re-evaluation of every one of the
    # elite's blocks, so its cost grows with elite size; it exists only to
    # correct float32 drift accumulated by the O(1) incremental inflate/
    # deflate updates, not to keep selection correct, so throttling it is a
    # pure numerical-hygiene/performance knob (see FreshPoolSLIM.solve()).
    # 1 reproduces today's every-generation behavior exactly.
    resync_elite_every: int = 25

    # Gens between full elite_val_metrics() recomputes (FreshPoolSLIM._log)
    # -- a semantic re-fold of the WHOLE elite over every val_datasets entry,
    # same O(elite size) shape as _resync_elite's refold above but, unlike
    # it, purely diagnostic: val metrics are only ever written to the CSV
    # log, never read by selection/fitness/mutation (see FreshPoolSLIM's
    # elite = self._best(population), which only ever looks at
    # fitness/nodes_count). So unlike resync_elite_every there is no
    # drift/correctness tradeoff to validate here at all -- throttling this
    # only coarsens the logged val-R2 curve's generation resolution, it can
    # never desync training from what solve() actually returns. Skipped
    # generations repeat the last-computed val columns in the CSV rather
    # than omitting them, so every consumer of the existing 29-column
    # schema keeps working unchanged. 1 reproduces today's every-generation
    # behavior exactly.
    val_metrics_every: int = 25

    # --- Optimal Mutation Tree (FreshPoolSLIM only; TensorSLIM never reads
    # these) -- instead of drawing one random reservoir tree per inflate and
    # wrapping it in abs/sig1/sig2, search for a tree whose raw semantics
    # directly match the current residual via a small embedded GP run, then
    # add it as T + ms*TO (ms still the usual OMS/random step) -- see
    # FreshPoolSLIM._omt_search / _inflate. omt_frac=0 (default) disables it
    # entirely, reproducing today's behavior exactly. ---------------------------
    omt_frac: float = 0.0        # fraction of inflate events that use OMT instead of a random reservoir tree
    omt_pop_size: int = 100      # inner GP population size for the OMT search
    omt_gens: int = 10           # inner GP generations for the OMT search
    # Each generation's OMT searches are independent (own parent/residual/
    # seed) and batched via a thread pool -- separate from cfg.max_workers
    # (which governs concurrent *runs*, e.g. different variant/ms/seed jobs
    # in main_tabgpgo.py's evolve()) since the two are unrelated levels of
    # parallelism that could otherwise be run nested/multiplied together.
    omt_max_workers: int = 4

    # --- paths / artifact caching -------------------------------------------------
    log_path: str = os.path.join(REPO_ROOT, "main", "log", "tabgpgo_results.csv")
    run_dir_base: str = os.path.join(REPO_ROOT, "main", "log", "tabgpgo_runs")
    # Phase 1-3 artifacts (synthetic data, encoder, latent tokens, tree
    # registry) are cached here and reused across invocations instead of
    # being recomputed. Delete the directory or set reuse_artifacts=False to
    # start fresh. Pool semantics (pool_size x n_rows, up to ~10 GB) are NOT
    # cached — they are recomputed from registry + tokens at startup.
    artifacts_dir: str = os.path.join(REPO_ROOT, "main", "log", "tabgpgo_artifacts")
    reuse_artifacts: bool = True

    def get_device(self):
        if self.device == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            if torch.backends.mps.is_available():
                return torch.device("mps")
            return torch.device("cpu")
        return torch.device(self.device)

    def get_pool_dtype(self):
        return {"float32": torch.float32, "float16": torch.float16}[self.pool_dtype]
