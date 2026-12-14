"""
Phase 4 (readout variant): SLIM evolves a symbolic *feature basis* that is
scored by a per-dataset linear readout, instead of one fixed expression.

Why: the zero-shot objective (one f(z) fit to the stacked, per-dataset
z-scored synthetic pool) is ill-posed under the TabPFN prior -- each dataset
draws its own feature->target mechanism, so E[y|x] over the pool is ~0 and
the best single expression is ~the constant 0 (dims sweep: zero-shot R^2 ~0
on all 30 PMLB sets, train RMSE 0.999 -> 0.997 over 5000 gens). Fitting a
cheap linear readout per dataset restores the per-dataset adaptation TabPFN
relies on, while the evolved part stays a symbolic expression.

Model for dataset d:  y_hat = w_d0 + v_d . x + w_dh * head(x) + sum_k w_dk * phi_k(x),
phi_k = wrapper_output of block k (abs/sig1/sig2 of a random tree), w_d a
closed-form ridge fit (tabgpgo/readout.py). The raw inputs x enter as
always-on linear columns (include_raw=True, the default), so evolution only
has to supply the nonlinear terms and the model cannot do worse than plain
ridge by construction (up to selection noise).

Fitness: mean over the active mini-batch of D synthetic datasets of the
held-out RMSE (ridge fit on the first `inner_train_frac` of each dataset's
rows, scored on the rest) -- blocks that only add variance are penalised.

Mechanics, relative to FreshPoolSLIM:
  * operator fixed to "sum", ms fixed to 1 (the readout weights absorb scale),
    OMT and linear scaling disabled;
  * each individual caches `features` (n_rows, 1 + n_blocks) on the active
    mini-batch: inflate appends a column, deflate drops one, head XO replaces
    column 0 -- all O(1) in tree evaluations; anything without a valid cache
    is recomputed lazily;
  * `max_blocks` caps the basis size (inflate on a full individual deflates);
  * mini-batching reuses FreshPoolSLIM's dataset rotation: each chunk is D
    whole datasets of `n_per_dataset` rows each, stored contiguously;
  * `aggregate` holds the readout predictions on the active chunk (in-sample
    on the inner-train rows, held-out on the rest), so the base logger's
    train_r2 column stays meaningful;
  * the rotation-only "global pool" log columns are the elite's readout
    RMSE / median per-dataset R^2 on a fixed held-out `monitor` set of
    synthetic datasets never used for selection.

The persisted genotype (to_registry / save_run / verify_inference /
semantics_from_tokens) is unchanged: with ms=1 and operator "sum" the stored
aggregate is head + sum_k phi_k, and `inference.block_raw_terms` returns
exactly the readout's feature columns.
"""
import torch

from evaluators.fitness_functions import r2, rmse

from .evolution import FreshIndividual, wrapper_output
from .evolution_freshpool import FreshPoolSLIM, _raw_semantics
from .readout import ridge_readout
from .tree_pool import BOUND


class ReadoutSLIM(FreshPoolSLIM):

    def __init__(self, cfg, variant, T_train, T_val, y_target, val_targets, val_y_stats,
                 TERMINALS, seed, *, n_per_dataset, max_blocks=32, lam=1e-2,
                 inner_train_frac=0.8, monitor=None, include_raw=True, p_bxo=0.0,
                 fixed_k=None, sweep_every=0, **kw):
        wrapper, operator = variant
        if operator != "sum":
            raise ValueError("ReadoutSLIM needs operator='sum' (the readout is linear in the blocks)")
        if cfg.omt_frac:
            raise ValueError("ReadoutSLIM does not support OMT (omt_frac must be 0)")
        if kw.get("use_ls"):
            raise ValueError("ReadoutSLIM replaces linear scaling; use_ls must be False")
        kw.pop("ms_spec", None)   # ms is fixed to 1
        super().__init__(cfg, variant, T_train, T_val, y_target, val_targets, val_y_stats,
                         TERMINALS, seed, ms_spec=1.0, **kw)
        self.ms_fn = lambda: 1.0
        self.n_per_dataset = int(n_per_dataset)
        self.n_inner_train = int(round(inner_train_frac * self.n_per_dataset))
        if not 2 <= self.n_inner_train < self.n_per_dataset:
            raise ValueError("inner_train_frac leaves no train or no held-out rows")
        self.max_blocks = int(max_blocks)
        self.lam = float(lam)
        self.include_raw = bool(include_raw)
        self.monitor = monitor   # (T, y) of whole held-out synthetic datasets, or None
        # term crossover: probability that an offspring slot is filled by
        # _block_xo (a random mix of two tournament parents' blocks)
        self.p_bxo = float(p_bxo)
        # fixed basis size: individuals grow to exactly fixed_k blocks, after
        # which every mutation is a swap (drop one block, add a fresh one)
        self.fixed_k = int(fixed_k) if fixed_k else None
        if self.fixed_k:
            self.max_blocks = self.fixed_k
        # forced diversity: every sweep_every generations, replace the worst
        # cfg.stagnation_replace_frac of the population with fresh
        # individuals, regardless of stagnation (the patience-based sweep
        # rarely fires here: the elite keeps "improving" on the active chunk)
        self.sweep_every = int(sweep_every or 0)
        self.algo = f"READOUT_{self.algo}_kmax{self.max_blocks}"

    # -- features --------------------------------------------------------------

    def _features_on(self, ind, T, cache=None):
        """(n_rows, 1 + n_blocks): head semantics, then each block's unscaled
        wrapper term. `cache` (id(structure) -> tensor) dedupes shared
        structures across a population refresh."""
        def sem(s):
            if cache is None:
                return _raw_semantics(s, T, self.TERMINALS)
            out = cache.get(id(s))
            if out is None:
                out = cache[id(s)] = _raw_semantics(s, T, self.TERMINALS)
            return out

        cols = [torch.clamp(sem(ind.head_structure), -BOUND, BOUND)]
        for b in ind.blocks:
            tr2 = sem(b.structure2) if b.structure2 is not None else None
            cols.append(wrapper_output(b.wrapper, sem(b.structure1), tr2))
        return torch.stack(cols, dim=1)

    def _feats(self, ind):
        F = getattr(ind, "features", None)
        if F is None or F.shape[0] != self.T_train.shape[0] or F.shape[1] != 1 + len(ind.blocks):
            F = self._features_on(ind, self.T_train)
            ind.features = F
        return F

    def _design(self, F, T):
        """Readout design matrix: the raw inputs T as always-on linear columns
        (when include_raw), then the evolved features F."""
        return torch.cat([T.to(F.dtype), F], dim=1) if self.include_raw else F

    def _readout_split(self, F, y):
        """Reshape chunk rows into (D, n_per_dataset, ...) and fit/predict.
        F is already a full design matrix (see _design)."""
        n = self.n_per_dataset
        D = F.shape[0] // n
        F3, y2 = F.reshape(D, n, -1), y.reshape(D, n)
        k = self.n_inner_train
        p_tr, p_te = ridge_readout(F3[:, :k], y2[:, :k], F3[:, k:], self.lam)
        return y2, p_tr, p_te

    def _evaluate(self, ind):
        y2, p_tr, p_te = self._readout_split(self._design(self._feats(ind), self.T_train),
                                             self.y_target)
        y_te = y2[:, self.n_inner_train:]
        per_ds = torch.sqrt(torch.mean((p_te - y_te) ** 2, dim=1))
        fit = float(per_ds.mean())
        ind.fitness = fit if fit == fit else float("inf")   # NaN -> worst
        ind.aggregate = torch.cat([p_tr, p_te], dim=1).reshape(-1)
        ind.nodes_count = self._nodes_count(ind)

    # -- variation operators (keep the feature cache in step) -------------------

    def _apply_block(self, parent, operator, delta, block):
        F = self._feats(parent)
        child = FreshIndividual(parent.head_structure, parent.head_nodes, parent.aggregate,
                                [*parent.blocks, block])
        child.features = torch.cat([F, delta.unsqueeze(1).to(F.dtype)], dim=1)
        return child

    def _inflate_random(self, parent, operator):
        if self.fixed_k:
            return self._fixed_k_mutation(parent)
        if len(parent.blocks) >= self.max_blocks:
            return self._deflate(parent)
        return super()._inflate_random(parent, operator)

    def _deflate(self, parent):
        if self.fixed_k:
            return self._fixed_k_mutation(parent)
        return self._drop_block(parent)

    def _fixed_k_mutation(self, parent):
        """fixed_k mode: below fixed_k blocks, add one; at fixed_k, swap one
        (drop a random block, then add a fresh reservoir block). Uses at most
        two reservoir trees, within _worst_case_demand's per-slot budget."""
        base = self._drop_block(parent) if len(parent.blocks) >= self.fixed_k else parent
        return FreshPoolSLIM._inflate_random(self, base, "sum")

    def _block_xo(self, p1, p2):
        """Term crossover: the child keeps p1's head and takes each block of
        either parent with probability 1/2 (at most max_blocks, at least one
        when the parents have any). Feature columns are copied from the
        parents' caches, so no tree is re-evaluated."""
        F1, F2 = self._feats(p1), self._feats(p2)
        pool = [(b, F1[:, i + 1]) for i, b in enumerate(p1.blocks)]
        pool += [(b, F2[:, i + 1]) for i, b in enumerate(p2.blocks)]
        chosen = [t for t in pool if self.rng.random() < 0.5]
        if not chosen and pool:
            chosen = [self.rng.choice(pool)]
        if len(chosen) > self.max_blocks:
            chosen = self.rng.sample(chosen, self.max_blocks)
        child = FreshIndividual(p1.head_structure, p1.head_nodes, p1.aggregate,
                                [b for b, _ in chosen])
        child.features = torch.stack([F1[:, 0], *[c for _, c in chosen]], dim=1)
        return child

    def _make_offspring(self, population, n_needed, gen, verbose):
        n_bxo = sum(self.rng.random() < self.p_bxo for _ in range(n_needed)) if self.p_bxo > 0 else 0
        children = [self._block_xo(self._tournament(population), self._tournament(population))
                    for _ in range(n_bxo)]
        if n_needed - n_bxo > 0:
            children += super()._make_offspring(population, n_needed - n_bxo, gen, verbose)
        return children

    def _check_stagnation(self, population, gen):
        super()._check_stagnation(population, gen)
        if self.sweep_every and gen % self.sweep_every == 0:
            self._sweep_stagnant(population, gen)

    def _head_xo(self, p1, p2):
        """Base head crossover, but the children keep their parent's feature
        cache with only the head column recomputed (the base wraps children
        in fresh FreshIndividuals, which would force a full recompute)."""
        c1, c2 = super()._head_xo(p1, p2)
        for c, p in ((c1, p1), (c2, p2)):
            F = self._feats(p)
            if c.head_structure is not p.head_structure:
                F = F.clone()
                F[:, 0] = torch.clamp(_raw_semantics(c.head_structure, self.T_train, self.TERMINALS),
                                      -BOUND, BOUND)
            c.features = F
        return c1, c2

    def _drop_block(self, parent):
        F = self._feats(parent)
        if not parent.blocks:
            child = FreshIndividual(parent.head_structure, parent.head_nodes,
                                    parent.aggregate, [])
            child.features = F
            return child
        point = self.rng.randrange(len(parent.blocks))
        child = FreshIndividual(parent.head_structure, parent.head_nodes, parent.aggregate,
                                [b for i, b in enumerate(parent.blocks) if i != point])
        keep = [c for c in range(F.shape[1]) if c != point + 1]
        child.features = F[:, keep]
        return child

    def _swap_head(self, parent, new_head, new_nodes):
        F = self._feats(parent).clone()
        F[:, 0] = torch.clamp(_raw_semantics(new_head, self.T_train, self.TERMINALS), -BOUND, BOUND)
        child = FreshIndividual(new_head, new_nodes, parent.aggregate, list(parent.blocks))
        child.features = F
        return child

    def _refold(self, head_structure, blocks):
        raise RuntimeError("ReadoutSLIM never refolds an aggregate (operator is fixed to 'sum')")

    # -- rotation / resync -----------------------------------------------------

    def _switch_dataset(self, population, gen, verbose):
        idx = self._next_chunk_index()
        self.active_dataset_idx = idx
        self.T_train, self.y_target = self._dataset_chunks[idx]
        cache = {}
        for ind in population:
            ind.features = self._features_on(ind, self.T_train, cache)
            self._evaluate(ind)
        self.elite = self._best(population)
        self.best_fitness_ever = self.elite.fitness
        self.stall_count = 0
        if verbose:
            print(f"  [{self.algo} seed {self.seed}] gen {gen}: switched to task chunk #{idx} "
                  f"({len(cache)} distinct structures, elite_readout_rmse={self.elite.fitness:.4f})")

    def _resync_elite(self):
        self.elite.features = self._features_on(self.elite, self.T_train)
        self._evaluate(self.elite)

    # -- metrics ---------------------------------------------------------------

    def _global_pool_metrics(self):
        """Elite readout on the fixed held-out monitor datasets: (mean
        per-dataset held-out RMSE, median per-dataset held-out R^2)."""
        if self.monitor is None:
            return float("nan"), float("nan")
        T, y = self.monitor
        y2, _, p_te = self._readout_split(self._design(self._features_on(self.elite, T), T), y)
        y_te = y2[:, self.n_inner_train:]
        rm = torch.sqrt(torch.mean((p_te - y_te) ** 2, dim=1))
        ss_res = torch.sum((p_te - y_te) ** 2, dim=1)
        ss_tot = torch.sum((y_te - y_te.mean(dim=1, keepdim=True)) ** 2, dim=1).clamp_min(1e-12)
        return float(rm.mean()), float(torch.median(1 - ss_res / ss_tot))

    def elite_val_metrics(self):
        """Readout fit on a fixed 80% of each validation set, scored on the
        other 20% (the dims protocol tracks each PMLB set unsplit)."""
        scaled, raw, r2s = [], [], []
        for name in self.cfg.val_datasets:
            T, y = self.T_val[name], self.val_targets[name]
            n = T.shape[0]
            perm = torch.randperm(n, generator=torch.Generator().manual_seed(0)).to(T.device)
            k = max(2, int(round(0.8 * n)))
            tr, te = perm[:k], perm[k:]
            F = self._design(self._features_on(self.elite, T), T)
            _, pred = ridge_readout(F[tr], y[tr], F[te], self.lam)
            scaled.append(float(rmse(y[te], pred)))
            r2s.append(float(r2(y[te], pred)))
            mean, std = self.val_y_stats[name]
            mean, std = mean.to(pred.device).squeeze(), std.to(pred.device).squeeze()
            raw.append(float(rmse(y[te] * std + mean, pred * std + mean)))
        return scaled, raw, r2s

    # -- checkpointing ---------------------------------------------------------

    def _save_checkpoint(self, population, gen, path, run_info):
        """Feature caches are large and fully recomputable: strip them from
        the checkpoint (they are rebuilt lazily after resume)."""
        stash = [getattr(ind, "features", None) for ind in population]
        for ind in population:
            ind.features = None
        try:
            super()._save_checkpoint(population, gen, path, run_info)
        finally:
            for ind, F in zip(population, stash):
                ind.features = F

    @classmethod
    def resume_from_checkpoint(cls, path, cfg, variant, T_train, T_val, y_target,
                               val_targets, val_y_stats, TERMINALS, seed, *,
                               readout_kw, dataset_chunks=None, dataset_switch_every=0,
                               map_location=None):
        """Same restore logic as FreshPoolSLIM.resume_from_checkpoint, but the
        instance is built with the readout-specific constructor arguments
        (`readout_kw`: n_per_dataset, max_blocks, lam, inner_train_frac,
        monitor). Feature caches were stripped at save time and are rebuilt
        lazily."""
        inst = cls(cfg, variant, T_train, T_val, y_target, val_targets, val_y_stats,
                   TERMINALS, seed, dataset_chunks=dataset_chunks,
                   dataset_switch_every=dataset_switch_every, **readout_kw)
        state = torch.load(path, map_location=map_location or cfg.get_device(), weights_only=False)
        if state["seed"] != seed:
            raise ValueError(f"checkpoint seed {state['seed']} != requested seed {seed}")
        population = state["population"]
        inst.reservoir = state["reservoir"]
        inst.rng.setstate(state["rng_state"])
        inst._refill_counter = state["refill_counter"]
        inst._omt_calls = state["omt_calls"]
        inst.best_fitness_ever = state["best_fitness_ever"]
        inst.stall_count = state["stall_count"]
        inst.elite = population[state["elite_index"]]
        if inst._rotating:
            rot = state["rotation"]
            inst.active_dataset_idx = rot["active_dataset_idx"]
            inst._chunk_order = rot["chunk_order"]
            inst._chunk_cursor = rot["chunk_cursor"]
            inst._gens_since_switch = rot["gens_since_switch"]
            inst.T_train, inst.y_target = dataset_chunks[inst.active_dataset_idx]
        return inst, population, state["completed_gen"], state.get("run_info")
