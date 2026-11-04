"""
generate_results_table.py
=========================
Summarise all head-XO experiments: train RMSE, test RMSE, model size
at the last generation (median ± IQR across seeds).

One CSV + one LaTeX table per experiment, plus a combined CSV.
Output: main/log/latex/tables/
"""

import os
import re
import json
import math
import pandas as pd
import numpy as np
from scipy import stats as _scipy_stats

# ── PATHS ─────────────────────────────────────────────────────────────────────

_HERE    = os.path.dirname(os.path.abspath(__file__))
_LOG     = os.path.join(_HERE, "..", "log")
_OUT     = os.path.join(_LOG, "latex", "tables")
os.makedirs(_OUT, exist_ok=True)

# The 3 variants this work focuses on (strong empirical performance in prior
# studies + simplicity of formulation) -- same set used throughout the rest
# of the analysis pipeline (figures, STN grids, op_stats/decay_xo).
_STUDY_VARIANTS = ["SLIM+2SIG", "SLIM*ABS", "SLIM*1SIG"]

# Significance marker convention for the ranking/decay tables: the best cell
# per metric/group is bolded; every other cell is tested against it with a
# two-sided Mann-Whitney U test (Wilcoxon rank-sum) and marked "~" (not
# significantly different -- statistically comparable to the best) or "*"
# (significantly different), same test/alpha as generate_decay_xo_tables.py.
_ALPHA = 0.05


def _mwu_marker(sample, best_sample):
    """Mann-Whitney U two-sided test of *sample* vs *best_sample* -> "$\\sim$"
    (not significant / comparable) or "*" (significant), next to the number.
    Degenerate inputs (too few points, all-identical values) fall back to
    "$\\sim$" rather than raising -- can't demonstrate a difference."""
    sample = np.asarray(sample, dtype=float)
    best_sample = np.asarray(best_sample, dtype=float)
    sample = sample[~np.isnan(sample)]
    best_sample = best_sample[~np.isnan(best_sample)]
    if len(sample) < 2 or len(best_sample) < 2:
        return r"$\sim$"
    try:
        _, p = _scipy_stats.mannwhitneyu(sample, best_sample, alternative="two-sided")
    except ValueError:
        return r"$\sim$"
    if math.isnan(p):
        return r"$\sim$"
    return "*" if p < _ALPHA else r"$\sim$"

# ── HELPERS ───────────────────────────────────────────────────────────────────

_COLS = {0:"algo",1:"run_id",2:"dataset",3:"seed",4:"gen",
         5:"train",6:"timing",7:"nodes",8:"test",9:"nodes_count",10:"log"}

def _load(path):
    try:
        df = pd.read_csv(path, header=None).rename(columns=_COLS)
    except pd.errors.ParserError:
        # Tolerate stray torn/malformed lines from concurrent-write
        # corruption (fixed at the source via merge_task_log, but older
        # logs may still have a few bad lines): skip only those.
        print(f"  [WARN] {path}: malformed lines found, skipping bad rows")
        df = pd.read_csv(path, header=None, engine="python",
                          on_bad_lines="skip").rename(columns=_COLS)
    df["seed"] = df["seed"].astype(int)
    return df


# log level 9 (op_stats, decay_xo) extends the 11-col schema with per-gen
# operator application/improvement counts before the trailing log column.
_COLS9 = {0: "algo", 1: "run_id", 2: "dataset", 3: "seed", 4: "gen",
          5: "train", 6: "timing", 7: "nodes", 8: "test", 9: "nodes_count",
          10: "inflate_n", 11: "inflate_improved", 12: "deflate_n", 13: "deflate_improved",
          14: "xo_n", 15: "xo_improved", 16: "log"}
_OPS = ["inflate", "deflate", "xo"]
_OP_LABELS = {"inflate": "Inflate", "deflate": "Deflate", "xo": "Head XO"}


def _load9(path):
    df = pd.read_csv(path, header=None).rename(columns=_COLS9)
    df["seed"] = df["seed"].astype(int)
    return df


def _op_usage_efficacy(df):
    """For each (algo, dataset): median, across seeds, of the per-seed
    across-the-whole-run average of each operator's usage share (% of that
    generation's total operator applications) and efficacy (% of its
    applications that improved fitness) -- i.e. a single summary number of
    behaviour through evolution, not just a final-generation snapshot."""
    d = df.copy()
    total = d[[f"{op}_n" for op in _OPS]].sum(axis=1)
    for op in _OPS:
        d[f"{op}_usage_pct"]    = d[f"{op}_n"] / total.replace(0, np.nan) * 100
        d[f"{op}_efficacy_pct"] = d[f"{op}_improved"] / d[f"{op}_n"].replace(0, np.nan) * 100

    per_gen_cols = [f"{op}_{m}" for op in _OPS for m in ("usage_pct", "efficacy_pct")]
    per_seed = (d.groupby(["algo", "dataset", "seed"])[per_gen_cols]
                  .mean()
                  .reset_index())
    agg = (per_seed.groupby(["algo", "dataset"])
                    .agg({**{c: "median" for c in per_gen_cols}, "seed": "nunique"})
                    .rename(columns={"seed": "n_seeds"})
                    .reset_index())
    return agg


def _last_gen(df):
    """Keep only the final generation row per (algo, dataset, seed).
    For pop_xo the last gen varies per algo; for all others it is 2000."""
    last = (df.groupby(["algo", "dataset", "seed"])["gen"]
              .max()
              .reset_index()
              .rename(columns={"gen": "last_gen"}))
    df = df.merge(last, on=["algo", "dataset", "seed"])
    return df[df["gen"] == df["last_gen"]].copy()


def _stats(df):
    """Median + IQR over seeds for train, test, nodes_count."""
    def iqr(x):
        return x.quantile(0.75) - x.quantile(0.25)

    agg = (df.groupby(["algo", "dataset"])
             .agg(
                 train_med  =("train",       "median"),
                 train_iqr  =("train",       iqr),
                 test_med   =("test",        "median"),
                 test_iqr   =("test",        iqr),
                 size_med   =("nodes_count", "median"),
                 size_iqr   =("nodes_count", iqr),
                 n_seeds    =("seed",        "nunique"),
             )
             .reset_index())
    return agg


def _fmt(med, iqr, decimals=2):
    """Format as 'med (iqr)' string."""
    fmt = f"{{:.{decimals}f}}"
    return (fmt + " ({})").format(med, fmt.format(iqr))


# ── Compact table helpers (prob_xo / pop_xo only) ─────────────────────────────
# Transposed (rows = variant, columns blocked by sweep config, each block =
# 3 metric columns), escaped underscores, plain colour-coded median values
# (no explicit IQR text), rank-based red/yellow/green performance shading
# matching the style used in the NORM-mutation study tables, no resizebox.
# Requires in the LaTeX preamble: \usepackage[table]{xcolor}, booktabs, adjustbox
# adjustbox{max width=\textwidth} shrinks a table only if it would overflow
# the page; a naturally-narrow table is left at its natural size (unlike
# \resizebox, which always stretches/shrinks to exactly fill the width).

def _esc(s):
    """Escape LaTeX-special characters in a raw text cell."""
    return str(s).replace("_", r"\_")


# Pastel red -> pale yellow -> pastel green (same family as the NORM-mutation
# study tables), interpolated as two linear segments in HTML hex.
_HEX_WORST, _HEX_MID, _HEX_BEST = "FAAAA5", "FFF3A7", "AEDBB0"


def _lerp_hex(c1, c2, t):
    r1, g1, b1 = int(c1[0:2], 16), int(c1[2:4], 16), int(c1[4:6], 16)
    r2, g2, b2 = int(c2[0:2], 16), int(c2[2:4], 16), int(c2[4:6], 16)
    r = round(r1 + (r2 - r1) * t)
    g = round(g1 + (g2 - g1) * t)
    b = round(b1 + (b2 - b1) * t)
    return f"{r:02X}{g:02X}{b:02X}"


def _cellcolor(pct):
    """pct in [0,100], 100=best(pastel green) 0=worst(pastel red), via a
    red -> yellow -> green gradient."""
    if pct is None or pd.isna(pct):
        return ""
    t = min(100, max(0, pct)) / 100.0
    hexcol = (_lerp_hex(_HEX_WORST, _HEX_MID, t / 0.5) if t <= 0.5
              else _lerp_hex(_HEX_MID, _HEX_BEST, (t - 0.5) / 0.5))
    return f"\\cellcolor[HTML]{{{hexcol}}} "


def _fmt_num(value, decimals=None):
    if decimals is None:
        decimals = 4 if abs(value) < 1 else 2
    return f"{{:.{decimals}f}}".format(value)


def _rank_pct(series, ascending=True):
    """Normalised rank in [0,100] within *series* (100=best). NaN-safe;
    singleton groups get no shading (50, i.e. caller may skip coloring)."""
    n = series.notna().sum()
    if n <= 1:
        return pd.Series([None] * len(series), index=series.index)
    ranks = series.rank(method="average", ascending=ascending)
    return (1 - (ranks - 1) / (n - 1)) * 100


_VARIANT_SHORT = {"SLIM+2SIG": "+2SIG", "SLIM*ABS": "*ABS", "SLIM*1SIG": "*1SIG"}

# (data column, header label, decimals-or-None-for-adaptive, ascending [lower=better])
_METRICS3 = [("train_med", "Train RMSE", None, True),
             ("test_med",  "Test RMSE",  None, True),
             ("size_med",  "Model Size", 0,    True)]


def _to_latex_transposed(df_stats, caption, label, config_cols, config_label=None,
                          dataset_order=None, variant_order=None, metrics=None,
                          color_group_cols=None, sig_raw=None, block_by="config",
                          combo_order=None):
    """
    Rows = variant (short label); one dataset section per table block, same
    style as the NORM-mutation study tables. Wrapped in
    adjustbox{max width=\\textwidth} -- shrinks only if wider than the page,
    never stretches a naturally-narrow table.

    block_by : "config" (default) blocks columns by the *config_cols* combo
    (e.g. p_xo value, or pop/n_iter), each block = len(metrics) sub-columns
    -- used by prob_xo/pop_xo. "metric" blocks columns by metric instead
    (e.g. Train RMSE | Test RMSE | Model Size), each block = the config_cols
    combos as sub-columns (e.g. baseline | fixed | decay) -- used by
    decay_xo, grouping the comparison that actually matters (same metric,
    different schedule) together instead of splitting it across blocks.

    color_group_cols : columns (besides "dataset") the colour-rank is
    computed within. Defaults to config_cols (colour shared across variants
    only, separately per config block/column). Pass [] to share the colour
    scale across variants AND config blocks for the same dataset instead
    (one ranking per dataset section as a whole).

    sig_raw : optional dict {(dataset, variant, *config_cols combo): {metric:
    raw per-seed array}}. When given, within *each dataset section* the best
    (lowest, for RMSE/size) cell per metric across every variant/config
    combo in that section is bolded, and every other cell in that section is
    marked "$\\sim$" (not significantly different, Mann-Whitney U) or "*"
    (significantly different) against it -- i.e. the same significance
    scope as color_group_cols=[] (shared across the whole dataset section).

    combo_order : optional explicit list of config_cols combo tuples, in the
    display order wanted. Overrides the default sort (numeric ascending,
    else alphabetical), for cases like "baseline, fixed, decay" that aren't
    alphabetical.
    """
    metrics = metrics or _METRICS3
    n_metrics = len(metrics)
    d = df_stats.copy()
    color_group_cols = config_cols if color_group_cols is None else color_group_cols
    group_keys = ["dataset"] + color_group_cols
    for metric, _, _, asc in metrics:
        d[metric + "_pct"] = d.groupby(group_keys)[metric].transform(
            lambda s: _rank_pct(s, ascending=asc))

    def _numeric_key(combo):
        key = []
        for v in combo:
            try:
                key.append((0, float(v)))
            except (TypeError, ValueError):
                key.append((1, str(v)))
        return tuple(key)

    if combo_order is not None:
        combos = combo_order
    elif config_cols:
        combos = sorted({tuple(r) for r in d[config_cols].drop_duplicates().itertuples(index=False)},
                         key=_numeric_key)
    else:
        combos = [()]  # single, unlabeled block
    n_combos = len(combos)

    def _label(combo):
        # config_label is caller-supplied LaTeX (e.g. math mode) -- not escaped.
        # The fallback, built from raw config values, is escaped for safety.
        if config_label:
            return config_label(combo)
        return _esc(", ".join(f"{c}={v}" for c, v in zip(config_cols, combo)))

    if block_by == "metric":
        n_blocks, sub_per_block = n_metrics, n_combos
        block_label = lambda i, mtuple: mtuple[1]
        sub_header_parts = [_label(combo) for _ in metrics for combo in combos]
        cell_order = [(mtuple, combo) for mtuple in metrics for combo in combos]
    else:
        n_blocks, sub_per_block = n_combos, n_metrics
        block_label = lambda i, combo: _label(combo)
        sub_header_parts = [mtuple[1] for _ in combos for mtuple in metrics]
        cell_order = [(mtuple, combo) for combo in combos for mtuple in metrics]

    col_spec = "l" + "|".join("c" * sub_per_block for _ in range(n_blocks))
    sub_header = " & ".join(sub_header_parts)

    lines = [
        r"\begin{table}[!ht]", r"\centering",
        r"\begin{adjustbox}{max width=\textwidth}",
        r"\begin{tabular}{" + col_spec + "}",
        r"\toprule",
    ]
    if config_cols:
        block_items = metrics if block_by == "metric" else combos
        block_headers = [
            r"\multicolumn{" + str(sub_per_block) + r"}{c" + ("|" if i < n_blocks - 1 else "") + "}{" +
            block_label(i, item) + "}"
            for i, item in enumerate(block_items)
        ]
        cmidrules = "".join(f"\\cmidrule(lr){{{2 + sub_per_block*i}-{1 + sub_per_block*(i+1)}}}"
                             for i in range(n_blocks))
        lines.append(r" & " + " & ".join(block_headers) + r" \\")
        lines.append(cmidrules)
    lines.append(r"Variant & " + sub_header + r" \\")
    lines.append(r"\midrule")

    datasets = dataset_order or sorted(d["dataset"].unique())
    variants = variant_order or [v for v in _VARIANT_SHORT if v in d["variant"].unique()]

    # (dataset, variant, *config combo as str) -> row, built once instead of
    # re-masking per cell.
    lookup = {}
    for _, row in d.iterrows():
        lk = (row["dataset"], row["variant"]) + tuple(str(row[c]) for c in config_cols)
        lookup[lk] = row

    for di, dataset in enumerate(datasets):
        if di > 0:
            lines.append(r"\midrule")
        lines.append(r" & \multicolumn{" + str(n_metrics * n_combos) + r"}{c}{\textbf{" +
                      _esc(dataset.replace("_", " ")) + r"}} \\")
        lines.append(r"\midrule")

        best_key = {}
        if sig_raw is not None:
            for metric, _, _, asc in metrics:
                best_val, best_k = None, None
                for variant in variants:
                    for combo in combos:
                        k = (dataset, variant) + tuple(str(v) for v in combo)
                        row = lookup.get(k)
                        if row is None:
                            continue
                        val = row[metric]
                        if best_val is None or (asc and val < best_val) or \
                           (not asc and val > best_val):
                            best_val, best_k = val, k
                best_key[metric] = best_k

        for variant in variants:
            row_cells = [_VARIANT_SHORT.get(variant, variant)]
            for mtuple, combo in cell_order:
                metric, _, decimals, _ = mtuple
                k = (dataset, variant) + tuple(str(v) for v in combo)
                row = lookup.get(k)
                if row is None:
                    row_cells.append("--")
                    continue
                val = _fmt_num(row[metric], decimals)
                if sig_raw is not None:
                    if k == best_key.get(metric):
                        val = r"\textbf{" + val + "}"
                    else:
                        raw_here = sig_raw.get(k, {}).get(metric)
                        raw_best = sig_raw.get(best_key.get(metric), {}).get(metric)
                        if raw_here is not None and raw_best is not None:
                            val += _mwu_marker(raw_here, raw_best)
                row_cells.append(_cellcolor(row[metric + "_pct"]) + val)
            lines.append(" & ".join(row_cells) + r" \\")

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{adjustbox}",
        r"\caption{" + caption + r"}",
        r"\label{" + label + r"}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def _ranks(df_stats, group_cols):
    """Median rank across datasets (1=best) for each (variant, *group_cols)
    combo, computed per-dataset *within each variant* (i.e. ranked only
    against the other swept config values for that same variant, not
    against the other variants), then aggregated with the median (no IQR).

    Also returns a dict keyed by (variant, *group_cols combo) -> {metric:
    raw per-dataset rank array}, i.e. one rank value per dataset (not
    aggregated), used as the sample for the Mann-Whitney U significance
    marker against the best combo in the same variant block."""
    d = df_stats.copy()
    key = ["variant"] + group_cols
    for metric, asc in (("train_med", True), ("test_med", True), ("size_med", True)):
        d[metric.replace("_med", "_rank")] = (
            d.groupby(["dataset", "variant"])[metric].rank(method="average", ascending=asc))
    agg = (d.groupby(key)
             .agg(train_rank=("train_rank", "median"),
                  test_rank=("test_rank", "median"),
                  size_rank=("size_rank", "median"),
                  n_datasets=("dataset", "nunique"))
             .reset_index())
    raw = {}
    for combo_key, sub in d.groupby(key):
        combo_key = combo_key if isinstance(combo_key, tuple) else (combo_key,)
        raw[combo_key] = {m: sub[m].to_numpy()
                           for m in ("train_rank", "test_rank", "size_rank")}
    return agg, raw


def _to_latex_ranks(df_ranks, raw, caption, label, group_cols,
                     group_col_labels=None, special_combo_labels=None,
                     visible_group_cols=None):
    """Compact ranking table: median rank per metric (1=best), no IQR,
    colour-shaded, Variant column collapsed via centred \\multirow. Within
    each variant block, the best (lowest) rank per metric is bolded; every
    other row is marked "$\\sim$" (not significantly different from the
    best -- Mann-Whitney U, $p \\geq 0.05$) or "*" (significantly
    different, $p < 0.05$), tested on the underlying per-dataset rank
    values (see _ranks). special_combo_labels optionally collapses a
    specific group_cols combo (e.g. the true no-XO baseline) into a single
    merged \\multicolumn label instead of showing its literal values.
    visible_group_cols optionally renders only a subset of group_cols as
    actual columns (the rest still distinguish rows/raw-data lookups, e.g.
    an "xo" flag folded entirely into a special_combo_labels merged cell)."""
    d = df_ranks.copy()
    for metric in ("train_rank", "test_rank", "size_rank"):
        d[metric + "_pct"] = d.groupby("variant")[metric].transform(
            lambda s: _rank_pct(s, ascending=True))

    special_combo_labels = special_combo_labels or {}
    visible_group_cols = group_cols if visible_group_cols is None else visible_group_cols
    n_visible = len(visible_group_cols)
    group_col_labels = group_col_labels or [
        _esc(c.replace("_", " ").title()) for c in visible_group_cols]

    col_spec = "l" + "c" * n_visible + "|rrr"
    config_head = " & ".join(group_col_labels)
    top_header = " & ".join([""] * (1 + n_visible) +
                             [r"\multicolumn{3}{c}{Rank}"]) + r" \\"
    header = (r"Variant & " + (config_head + " & " if config_head else "") +
               r"Train  & Test  & Model-Size  \\")

    lines = [
        r"\begin{table}[htbp]", r"\centering",
        r"\begin{adjustbox}{max width=\textwidth}",
        r"\begin{tabular}{" + col_spec + "}",
        r"\toprule", top_header, header, r"\midrule",
    ]

    d = d.sort_values(["variant"] + group_cols).reset_index(drop=True)
    vi = 0
    first_block = True
    while vi < len(d):
        if not first_block:
            lines.append(r"\midrule")
        first_block = False

        variant = d.loc[vi, "variant"]
        var_block = d[d["variant"] == variant]
        var_span = len(var_block)

        best_idx = {m: var_block[m].idxmin()
                    for m in ("train_rank", "test_rank", "size_rank")}
        best_key = {m: (variant,) + tuple(d.loc[best_idx[m], c] for c in group_cols)
                    for m in best_idx}

        for j, (ridx, row) in enumerate(var_block.iterrows()):
            combo = tuple(row[c] for c in group_cols)
            str_combo = tuple(str(c) for c in combo)
            if str_combo in special_combo_labels:
                cfg_cells = (r"\multicolumn{" + str(n_visible) + r"}{c|}{" +
                             special_combo_labels[str_combo] + "}")
            else:
                cfg_cells = " & ".join(_esc(row[c]) for c in visible_group_cols)

            combo_key = (variant,) + combo
            metric_cells = []
            for m in ("train_rank", "test_rank", "size_rank"):
                val = f"{row[m]:.1f}"
                if ridx == best_idx[m]:
                    val = r"\textbf{" + val + "}"
                else:
                    val += _mwu_marker(raw[combo_key][m], raw[best_key[m]][m])
                metric_cells.append(_cellcolor(row[m + "_pct"]) + val)

            cells = []
            if j == 0:
                cells.append(r"\multirow[c]{" + str(var_span) + r"}{*}{" + _esc(variant) + "}")
            else:
                cells.append("")
            if cfg_cells:
                cells.append(cfg_cells)
            cells.extend(metric_cells)
            lines.append(" & ".join(cells) + r" \\")
        vi += var_span

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{adjustbox}",
        r"\caption{" + caption + r"}",
        r"\label{" + label + r"}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def _save_table(df_stats, name, caption, label, config_cols, config_label=None, metrics=None):
    """Writes <name>_table.{csv,tex} only -- no ranking-across-datasets
    table, for metrics (e.g. operator usage/efficacy) where that concept
    doesn't apply the way it does for RMSE/model size."""
    csv_path = os.path.join(_OUT, f"{name}_table.csv")
    df_stats.to_csv(csv_path, index=False, float_format="%.4f")
    print(f"  CSV  -> {csv_path}")

    tex = _to_latex_transposed(df_stats, caption, label, config_cols,
                                config_label=config_label, metrics=metrics)
    tex_path = os.path.join(_OUT, f"{name}_table.tex")
    with open(tex_path, "w", encoding="utf-8") as fh:
        fh.write(tex)
    print(f"  TEX  -> {tex_path}")


def _save_compact(df_stats, name, caption, label, config_cols, ranking_caption=None,
                   config_label=None, color_group_cols=None, sig_raw=None,
                   group_col_labels=None, special_combo_labels=None,
                   visible_group_cols=None, block_by="config", combo_order=None):
    """Writes <name>_table.{csv,tex} (detailed, compact) and
    <name>_ranking_table.{csv,tex} (median rank across datasets).

    sig_raw, block_by : forwarded to _to_latex_transposed for the detail
    table only (per-dataset bold/significance marking and column-blocking
    order, e.g. the decay_xo table).
    group_col_labels, special_combo_labels : forwarded to _to_latex_ranks
    for the ranking table only (header text / merged-cell overrides, e.g.
    "$p_{xo}$" or a "No HXO" multicolumn for a specific combo)."""
    csv_path = os.path.join(_OUT, f"{name}_table.csv")
    df_stats.to_csv(csv_path, index=False, float_format="%.4f")
    print(f"  CSV  -> {csv_path}")

    tex = _to_latex_transposed(df_stats, caption, label, config_cols, config_label=config_label,
                                color_group_cols=color_group_cols, sig_raw=sig_raw,
                                block_by=block_by, combo_order=combo_order)
    tex_path = os.path.join(_OUT, f"{name}_table.tex")
    with open(tex_path, "w", encoding="utf-8") as fh:
        fh.write(tex)
    print(f"  TEX  -> {tex_path}")

    ranks, rank_raw = _ranks(df_stats, config_cols)
    n_combos = df_stats.groupby(["dataset", "variant"])["algo"].nunique().max()
    rcsv_path = os.path.join(_OUT, f"{name}_ranking_table.csv")
    ranks.to_csv(rcsv_path, index=False, float_format="%.2f")
    print(f"  CSV  -> {rcsv_path}")

    rtex = _to_latex_ranks(
        ranks, rank_raw,
        caption=ranking_caption or
                (r"Median rank across datasets at final generation (1 = best "
                 fr"of {n_combos}, ranked within each variant; no IQR). Cell "
                 r"shading: green = best, red = worst within each variant. "
                 r"Bold = best; $\sim$ = not significantly different from "
                 r"the best (Mann-Whitney U, $p \geq 0.05$); "
                 r"* = significantly different ($p < 0.05$)."),
        label=label + "_ranking", group_cols=config_cols,
        group_col_labels=group_col_labels, special_combo_labels=special_combo_labels,
        visible_group_cols=visible_group_cols)
    rtex_path = os.path.join(_OUT, f"{name}_ranking_table.tex")
    with open(rtex_path, "w", encoding="utf-8") as fh:
        fh.write(rtex)
    print(f"  TEX  -> {rtex_path}")


def _to_latex(df_stats, caption, label, config_cols):
    """
    Build a LaTeX longtable string.

    config_cols : list of extra column names extracted from the algo string
                  to display between 'variant' and the metric columns.
    """
    metric_header = (
        r"\multicolumn{2}{c}{Train RMSE} & "
        r"\multicolumn{2}{c}{Test RMSE} & "
        r"\multicolumn{2}{c}{Model Size}"
    )
    sub_header = r"Med & IQR & Med & IQR & Med & IQR"

    col_spec = "ll" + "l" * len(config_cols) + "rrrrrr"
    config_head = " & ".join(c.replace("_", " ").title() for c in config_cols)

    lines = [
        r"\begin{longtable}{" + col_spec + "}",
        r"\caption{" + caption + r"} \label{" + label + r"} \\",
        r"\toprule",
        r"Dataset & Variant & " + (config_head + " & " if config_head else "") +
        metric_header + r" \\",
        r"\cmidrule(lr){" + str(3 + len(config_cols)) + "-" +
        str(4 + len(config_cols)) + r"}"
        r"\cmidrule(lr){" + str(5 + len(config_cols)) + "-" +
        str(6 + len(config_cols)) + r"}"
        r"\cmidrule(lr){" + str(7 + len(config_cols)) + "-" +
        str(8 + len(config_cols)) + r"}",
        r" & & " + (" & " * len(config_cols)) + sub_header + r" \\",
        r"\midrule",
        r"\endfirsthead",
        r"\toprule",
        r"Dataset & Variant & " + (config_head + " & " if config_head else "") +
        metric_header + r" \\",
        r" & & " + (" & " * len(config_cols)) + sub_header + r" \\",
        r"\midrule",
        r"\endhead",
        r"\bottomrule",
        r"\endfoot",
    ]

    prev_dataset = None
    for _, row in df_stats.sort_values(["dataset", "variant"] + config_cols).iterrows():
        ds = row["dataset"] if row["dataset"] != prev_dataset else ""
        if prev_dataset is not None and row["dataset"] != prev_dataset:
            lines.append(r"\midrule")
        prev_dataset = row["dataset"]

        cfg_cells = " & ".join(str(row[c]) for c in config_cols)
        train = _fmt(row["train_med"], row["train_iqr"])
        test  = _fmt(row["test_med"],  row["test_iqr"])
        size  = _fmt(row["size_med"],  row["size_iqr"], decimals=0)

        row_str = f"{ds} & {row['variant']}"
        if cfg_cells:
            row_str += f" & {cfg_cells}"
        row_str += f" & {train} & {test} & {size} \\\\"
        lines.append(row_str)

    lines.append(r"\end{longtable}")
    return "\n".join(lines)


def _save(df_stats, csv_name, tex_name, caption, label, config_cols):
    csv_path = os.path.join(_OUT, csv_name)
    df_stats.to_csv(csv_path, index=False, float_format="%.4f")
    print(f"  CSV  -> {csv_path}")

    tex = _to_latex(df_stats, caption, label, config_cols)
    tex_path = os.path.join(_OUT, tex_name)
    with open(tex_path, "w", encoding="utf-8") as fh:
        fh.write(tex)
    print(f"  TEX  -> {tex_path}")


# ══════════════════════════════════════════════════════════════════════════════
# EXP 1 — Scramble / periodic XO frequency
# ══════════════════════════════════════════════════════════════════════════════

def table_scramble():
    print("\n-- Scramble XO")
    df = _load(os.path.join(_LOG, "results_scramble_xo_05052026.csv"))
    df = _last_gen(df)

    df["variant"] = df["algo"].str.extract(r"^(SLIM[+*]\w+)_head_xo")
    df["xo_freq"] = df["algo"].str.extract(r"_head_xo(\w+)$")

    stats = _stats(df)
    meta  = df[["algo","variant","xo_freq"]].drop_duplicates("algo")
    stats = stats.merge(meta, on="algo")

    _save(stats, "scramble_xo_table.csv", "scramble_xo_table.tex",
          caption="Scramble XO: median (IQR) at final generation",
          label="tab:scramble_xo",
          config_cols=["xo_freq"])


# ══════════════════════════════════════════════════════════════════════════════
# EXP 2 — Head-size sweep
# ══════════════════════════════════════════════════════════════════════════════

def table_head_size():
    print("\n-- Head-size sweep")
    df = _load(os.path.join(_LOG, "results_head_size_07052026.csv"))
    df = _last_gen(df)

    df["variant"] = df["algo"].str.extract(r"^(SLIM[+*]\w+)_hd")
    df["max_depth"] = df["algo"].str.extract(r"_hd(\d+)_xo")
    df["xo_freq"]   = df["algo"].str.extract(r"_xo(\d+)$")

    stats = _stats(df)
    meta  = df[["algo","variant","max_depth","xo_freq"]].drop_duplicates("algo")
    stats = stats.merge(meta, on="algo")

    _save(stats, "head_size_table.csv", "head_size_table.tex",
          caption="Head-size sweep: median (IQR) at final generation",
          label="tab:head_size",
          config_cols=["max_depth", "xo_freq"])


# ══════════════════════════════════════════════════════════════════════════════
# EXP 3 — Probabilistic XO
# ══════════════════════════════════════════════════════════════════════════════

def _standard_slim_raw(seed_max=None):
    """Raw (per-seed, final-generation) rows for the p_xo=0.0 standard-SLIM
    baseline -- see _standard_slim_stats. Kept separate so callers that need
    per-seed arrays (e.g. the decay_xo table's significance test) don't have
    to re-derive them from the already-median-collapsed stats."""
    path = os.path.join(_LOG, "results_scramble_xo_05052026.csv")
    if not os.path.exists(path):
        return pd.DataFrame()
    df = _load(path)
    if seed_max is not None:
        df = df[df["seed"] < seed_max]
    df = _last_gen(df)
    df["variant"] = df["algo"].str.extract(r"^(SLIM[+*]\w+)_head_xo")
    df["xo_freq"] = df["algo"].str.extract(r"_head_xo(\w+)$")
    return df[(df["xo_freq"] == "None") & (df["variant"].isin(_STUDY_VARIANTS))]


def _standard_slim_stats(seed_max=None):
    """p_xo=0.0 is never actually swept by main_prob_xo.py or main_pop_xo.py
    -- it is standard SLIM with no head XO at all, i.e. the xo_freq=None
    condition already run as part of the scramble_xo sweep. Reused as the
    p_xo=0.0 baseline row for both the prob_xo and pop_xo tables (callers
    attach whatever config columns they need, e.g. p_xo="0.0" or
    pop="100"/n_iter="2000")."""
    df = _standard_slim_raw(seed_max)
    if df.empty:
        return pd.DataFrame()
    stats = _stats(df)
    meta  = df[["algo", "variant"]].drop_duplicates("algo")
    stats = stats.merge(meta, on="algo")
    return stats


def _prob_xo_build_stats(path=None, seed_max=None):
    """Assembles the per-(dataset, variant, p_xo) median-over-seeds stats
    table_prob_xo renders -- factored out so other consumers (e.g. the
    per-dataset ranking grid plots) can reuse the exact same data (including
    the standard-SLIM p_xo=0.0 baseline reuse) without re-deriving it."""
    df = _load(path or os.path.join(_LOG, "results_prob_xo_12052026.csv"))
    if seed_max is not None:
        df = df[df["seed"] < seed_max]
    df = _last_gen(df)

    df["variant"] = df["algo"].str.extract(r"^(SLIM[+*]\w+)_pxo")
    df["p_xo"]    = df["algo"].str.extract(r"_pxo([0-9.]+)$")

    stats = _stats(df)
    meta  = df[["algo","variant","p_xo"]].drop_duplicates("algo")
    stats = stats.merge(meta, on="algo")

    baseline = _standard_slim_stats(seed_max)
    if not baseline.empty:
        baseline = baseline.copy()
        baseline["p_xo"] = "0.0"
        stats = pd.concat([stats, baseline[stats.columns]], ignore_index=True, sort=False)

    return stats[stats["variant"].isin(_STUDY_VARIANTS)]


_RAW_COLS = ["dataset", "variant", "seed", "train", "test", "nodes_count"]


def _prob_xo_build_raw(path=None, seed_max=None):
    """Per-seed (not median-collapsed) rows backing _prob_xo_build_stats --
    for distributional plots (boxplots) that need the real seed-to-seed
    spread rather than a single summary number. Same p_xo=0.0 baseline
    reuse as _prob_xo_build_stats, sourced raw via _standard_slim_raw."""
    df = _load(path or os.path.join(_LOG, "results_prob_xo_12052026.csv"))
    if seed_max is not None:
        df = df[df["seed"] < seed_max]
    df = _last_gen(df)
    df["variant"] = df["algo"].str.extract(r"^(SLIM[+*]\w+)_pxo")
    df["p_xo"]    = df["algo"].str.extract(r"_pxo([0-9.]+)$")
    df = df[df["variant"].isin(_STUDY_VARIANTS)]

    parts = [df[_RAW_COLS + ["p_xo"]]]
    baseline = _standard_slim_raw(seed_max)
    if not baseline.empty:
        baseline = baseline.copy()
        baseline["p_xo"] = "0.0"
        parts.append(baseline[_RAW_COLS + ["p_xo"]])
    return pd.concat(parts, ignore_index=True, sort=False)


def table_prob_xo(path=None, seed_max=None):
    print("\n-- Probabilistic XO")
    stats = _prob_xo_build_stats(path, seed_max)

    _save_compact(stats, "prob_xo",
          caption="Probabilistic XO (max\\_depth=17): median at final generation. "
                  "$p_{xo}=0.0$ is standard SLIM (no head XO), reused from the scramble-XO sweep. "
                  "Each cell is colour-coded red (worst) to green (best) relative to the "
                  "other variants within the same dataset and $p_{xo}$ column.",
          ranking_caption=(
              r"Comparison of different \gls{hxo} probabilities and how they affect "
              r"the performance of the \gls{slim}. Median rank across datasets at "
              r"final generation, divided according to the variant used and the "
              r"probability of applying the crossover operator. Cells are color "
              r"coded, where green is the best (lower) value and red is the worst "
              r"(higher) value. Bold = best; $\sim$ = not significantly different "
              r"from the best (Mann-Whitney U, $p \geq 0.05$); "
              r"* = significantly different ($p < 0.05$)."),
          label="tab:prob_xo",
          config_cols=["p_xo"],
          config_label=lambda combo: f"$p_{{xo}}={combo[0]}$",
          group_col_labels=["$p_{xo}$"])


# ══════════════════════════════════════════════════════════════════════════════
# EXP 4 — Population / budget sweep
# ══════════════════════════════════════════════════════════════════════════════

def _pop_xo_recovered_stats():
    """4/6 pop_xo datasets (instanbul, ppb, resid_build_sale_price, energy)
    are no longer present in the local raw 5-seed log (OneDrive sync gap).
    Recovered from the last commit where the complete table existed --
    see main/log/_recovered/pop_xo_5seed_recovered.json for provenance."""
    path = os.path.join(_LOG, "_recovered", "pop_xo_5seed_recovered.json")
    if not os.path.exists(path):
        return pd.DataFrame()
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    df = pd.DataFrame(data["rows"])
    df["pop"] = df["pop"].astype(str)
    df["n_iter"] = df["n_iter"].astype(str)
    df["xo"] = "0.7"  # recovered rows are all from the p_xo=0.7 pop/budget sweep
    return df


def _with_xo_baseline_stats(prob_xo_path=None, seed_max=None):
    """$p_{xo}=0.7$ at the *original* pop=100/iter=2000 budget, sourced from
    the prob_xo sweep -- the "with XO, same budget" counterpart to the
    standard-SLIM ($p_{xo}=0.0$) baseline, so the pop_xo table/ranking can
    show the effect of adding XO and the effect of reallocating budget as
    two separate steps rather than conflating them."""
    path = prob_xo_path or os.path.join(_LOG, "results_prob_xo_12052026.csv")
    if not os.path.exists(path):
        return pd.DataFrame()
    df = _load(path)
    if seed_max is not None:
        df = df[df["seed"] < seed_max]
    df = _last_gen(df)
    df["variant"] = df["algo"].str.extract(r"^(SLIM[+*]\w+)_pxo")
    df["p_xo"]    = df["algo"].str.extract(r"_pxo([0-9.]+)$")
    df = df[(df["p_xo"] == "0.7") & (df["variant"].isin(_STUDY_VARIANTS))]

    stats = _stats(df)
    meta  = df[["algo", "variant"]].drop_duplicates("algo")
    stats = stats.merge(meta, on="algo")
    return stats


def _pop_xo_config_label(combo):
    pop, n_iter, xo = combo
    xo_label = "no XO" if xo == "0.0" else f"$p_{{xo}}={xo}$"
    return f"pop={pop} (iter={n_iter}), {xo_label}"


def _pop_xo_build_stats(seed_max=5, prob_xo_path=None):
    """Assembles the per-(dataset, variant, pop, n_iter, xo) median-over-seeds
    stats table_pop_xo renders -- factored out so other consumers (e.g. the
    per-dataset ranking grid plots) can reuse the exact same data (recovered
    rows, both baselines) without re-deriving it."""
    df = _load(os.path.join(_LOG, "results_pop_xo_15052026.csv"))
    if seed_max is not None:
        df = df[df["seed"] < seed_max]
    df = _last_gen(df)   # last gen varies per algo (200 / 400 / 1000)

    df["variant"] = df["algo"].str.extract(r"^(SLIM[+*]\w+)_pop")
    df["pop"]     = df["algo"].str.extract(r"_pop(\d+)_")
    df["n_iter"]  = df["algo"].str.extract(r"_iter(\d+)_")
    df = df[df["variant"].isin(_STUDY_VARIANTS)]
    df["xo"] = "0.7"  # main_pop_xo.py only ever sweeps p_xo=0.7

    stats = _stats(df)
    meta  = df[["algo","variant","pop","n_iter","xo"]].drop_duplicates("algo")
    stats = stats.merge(meta, on="algo")

    present = set(zip(stats["dataset"], stats["variant"], stats["pop"]))
    recovered = _pop_xo_recovered_stats()
    if not recovered.empty:
        recovered = recovered[recovered["variant"].isin(_STUDY_VARIANTS)]
        recovered = recovered[~recovered.apply(
            lambda r: (r["dataset"], r["variant"], r["pop"]) in present, axis=1)]
        if not recovered.empty:
            print("  Recovered (dataset, variant, pop) combos (plot-era snapshot): " +
                  ", ".join(f"{d}/{v}/pop{p}" for d, v, p in
                            sorted(set(zip(recovered["dataset"], recovered["variant"],
                                            recovered["pop"])))))
            stats = pd.concat([stats, recovered[stats.columns]],
                               ignore_index=True, sort=False)

    baseline = _standard_slim_stats(seed_max)
    if not baseline.empty:
        baseline = baseline.copy()
        baseline["pop"], baseline["n_iter"], baseline["xo"] = "100", "2000", "0.0"
        stats = pd.concat([stats, baseline[stats.columns]], ignore_index=True, sort=False)

    with_xo = _with_xo_baseline_stats(prob_xo_path, seed_max)
    if not with_xo.empty:
        with_xo = with_xo.copy()
        with_xo["pop"], with_xo["n_iter"], with_xo["xo"] = "100", "2000", "0.7"
        stats = pd.concat([stats, with_xo[stats.columns]], ignore_index=True, sort=False)

    return stats


def _pop_xo_build_raw(seed_max=5, prob_xo_path=None):
    """Per-seed (not median-collapsed) rows backing _pop_xo_build_stats --
    for distributional plots (boxplots). Only covers the (dataset, variant,
    pop) combos present in the local raw pop_xo log, plus the two raw
    baselines (standard-SLIM and with-XO-same-budget). The 4 datasets only
    available via _pop_xo_recovered_stats (median+IQR snapshot, see that
    function) have NO raw per-seed samples locally -- callers needing a box
    for those combos must fall back to an approximate box built from that
    recovered median+IQR instead of true per-seed quartiles."""
    df = _load(os.path.join(_LOG, "results_pop_xo_15052026.csv"))
    if seed_max is not None:
        df = df[df["seed"] < seed_max]
    df = _last_gen(df)
    df["variant"] = df["algo"].str.extract(r"^(SLIM[+*]\w+)_pop")
    df["pop"]     = df["algo"].str.extract(r"_pop(\d+)_")
    df["n_iter"]  = df["algo"].str.extract(r"_iter(\d+)_")
    df = df[df["variant"].isin(_STUDY_VARIANTS)]
    df["xo"] = "0.7"

    cfg_cols = ["pop", "n_iter", "xo"]
    parts = [df[_RAW_COLS + cfg_cols]]

    baseline = _standard_slim_raw(seed_max)
    if not baseline.empty:
        baseline = baseline.copy()
        baseline["pop"], baseline["n_iter"], baseline["xo"] = "100", "2000", "0.0"
        parts.append(baseline[_RAW_COLS + cfg_cols])

    path = prob_xo_path or os.path.join(_LOG, "results_prob_xo_12052026.csv")
    if os.path.exists(path):
        wx = _load(path)
        if seed_max is not None:
            wx = wx[wx["seed"] < seed_max]
        wx = _last_gen(wx)
        wx["variant"] = wx["algo"].str.extract(r"^(SLIM[+*]\w+)_pxo")
        wx["p_xo"]    = wx["algo"].str.extract(r"_pxo([0-9.]+)$")
        wx = wx[(wx["p_xo"] == "0.7") & (wx["variant"].isin(_STUDY_VARIANTS))].copy()
        wx["pop"], wx["n_iter"], wx["xo"] = "100", "2000", "0.7"
        parts.append(wx[_RAW_COLS + cfg_cols])

    return pd.concat(parts, ignore_index=True, sort=False)


def table_pop_xo(seed_max=5, prob_xo_path=None):
    print("\n-- Pop/budget sweep")
    stats = _pop_xo_build_stats(seed_max, prob_xo_path)

    _save_compact(stats, "pop_xo",
          caption="Population/budget sweep (max\\_depth=17; {} seeds): median at final "
                  "generation. Baselines at the original pop=100/iter=2000 budget: "
                  "$p_{{xo}}=0.0$ (standard SLIM, no head XO) and $p_{{xo}}=0.7$ (XO added, "
                  "budget unchanged), both reused from the scramble-XO/prob\\_xo sweeps; "
                  "remaining columns reallocate that same budget across pop/iter at "
                  "$p_{{xo}}=0.7$. Each cell is colour-coded red (worst) to green (best) "
                  "relative to the other variants within the same dataset and column. "
                  "Rows for dataset/variant combos no longer in the local raw log "
                  "are recovered from an earlier complete snapshot "
                  "(see main/log/\\_recovered/).".format(seed_max or "all"),
          ranking_caption=(
              r"Comparison of different budget allocation and how they affect the "
              r"perfomance of the \gls{hxo}. Median rank across datasets at final "
              r"generation, divided according to the variant used and the "
              r"probability of applying the crossover operator. Cells are color "
              r"coded, where green is the best (lower) value and red is the worst "
              r"(higher) value. Bold = best; $\sim$ = not significantly different "
              r"from the best (Mann-Whitney U, $p \geq 0.05$); "
              r"* = significantly different ($p < 0.05$)."),
          label="tab:pop_xo",
          config_cols=["pop", "n_iter", "xo"],
          config_label=_pop_xo_config_label,
          special_combo_labels={("100", "2000", "0.0"): "No HXO"},
          visible_group_cols=["pop", "n_iter"])


# ══════════════════════════════════════════════════════════════════════════════
# EXP 5 — Operator improvement-rate stats (fixed p_xo=0.7)
# ══════════════════════════════════════════════════════════════════════════════

_OPSTATS_METRICS = [("usage_med",    "Usage (\\%)",    1, False),
                     ("efficacy_med", "Efficacy (\\%)", 1, False)]
# ascending=False: higher value -> greener (most-used / most-effective).
# Usage isn't a "better/worse" axis the way efficacy is, but colouring it
# the same way makes the dominant operator visible at a glance.


def table_op_stats(seed_max=5):
    print("\n-- Operator stats (fixed p_xo=0.7)")
    # Uses ALL generations (not just the final one): usage/efficacy are
    # summarised across the whole run ("through evolution"), unlike the
    # fitness tables which report the final-generation snapshot.
    df = _load9(os.path.join(_LOG, "results_op_stats_19062026.csv"))
    if seed_max is not None:
        df = df[df["seed"] < seed_max]

    df["variant"] = df["algo"].str.extract(r"^(SLIM[+*]\w+)_pop")
    df = df[df["variant"].isin(_STUDY_VARIANTS)]

    agg  = _op_usage_efficacy(df)
    meta = df[["algo", "variant"]].drop_duplicates("algo")
    agg  = agg.merge(meta, on="algo")

    rows = []
    for _, r in agg.iterrows():
        for op in _OPS:
            rows.append({
                "algo": r["algo"], "dataset": r["dataset"], "variant": r["variant"],
                "operator": op,
                "usage_med":    r[f"{op}_usage_pct"],
                "efficacy_med": r[f"{op}_efficacy_pct"],
                "n_seeds":      r["n_seeds"],
            })
    stats = pd.DataFrame(rows)

    # No p_xo baseline here: operator improvement-rate stats (inflate/deflate/
    # head-XO counts, log level 9) don't exist for standard SLIM (p_xo=0.0,
    # scramble_xo log is level 8), so there is nothing to compare against.
    _save_table(stats, "op_stats",
          caption=f"Operator usage and efficacy through evolution ($p_{{xo}}=0.7$, pop=500, "
                  f"iter=400, {seed_max or 'all'} seeds). Usage: share of that generation's "
                  "operator applications; Efficacy: share of an operator's applications that "
                  "improved training fitness; both averaged over the run, then median across "
                  "seeds. Cell shading: green = highest, red = lowest, within each "
                  "dataset/operator column.",
          label="tab:op_stats",
          config_cols=["operator"],
          config_label=lambda combo: _OP_LABELS.get(combo[0], combo[0]),
          metrics=_OPSTATS_METRICS)


# ══════════════════════════════════════════════════════════════════════════════
# EXP 6 — Cosine² p_xo decay schedule
# ══════════════════════════════════════════════════════════════════════════════

def _build_sig_raw(raw_df, config_cols, metric_cols=("train", "test", "nodes_count"),
                    metric_names=("train_med", "test_med", "size_med")):
    """Per-(dataset, variant, *config_cols combo) raw per-seed arrays, keyed
    to match a _METRICS3-style metrics tuple (train_med/test_med/size_med)
    for direct lookup during the significance test in _to_latex_transposed."""
    out = {}
    group_cols = ["dataset", "variant"] + config_cols
    for key, sub in raw_df.groupby(group_cols):
        key = key if isinstance(key, tuple) else (key,)
        str_key = tuple(str(k) for k in key)
        out[str_key] = {name: sub[col].to_numpy()
                         for col, name in zip(metric_cols, metric_names)}
    return out


def table_decay_xo(seed_max=5):
    print("\n-- Decay XO (cosine² schedule)")

    def _load_variant_raw(path, schedule_tag):
        d = _load(path)
        if seed_max is not None:
            d = d[d["seed"] < seed_max]
        d = _last_gen(d)
        d["variant"] = d["algo"].str.extract(r"^(SLIM[+*]\w+)_pop")
        d = d[d["variant"].isin(_STUDY_VARIANTS)].copy()
        d["schedule"] = schedule_tag
        return d

    # decay/fixed are log=9 (17 raw columns, only 0-10 named by _COLS) while
    # the scramble_xo baseline is log=8 (11 columns) -- keep only the named
    # columns actually needed downstream so the concat below doesn't choke
    # on the extra unnamed (integer-labelled) operator-count columns.
    _keep = list(_COLS.values()) + ["variant", "schedule"]
    decay_raw = _load_variant_raw(os.path.join(_LOG, "results_decay_xo_22062026.csv"), "decay_cos2")
    fixed_raw = _load_variant_raw(os.path.join(_LOG, "results_op_stats_19062026.csv"), "fixed_0.7")
    raw = pd.concat([decay_raw[_keep], fixed_raw[_keep]], ignore_index=True, sort=False)

    baseline_raw = _standard_slim_raw(seed_max)
    if not baseline_raw.empty:
        baseline_raw = baseline_raw.copy()
        baseline_raw["schedule"] = "baseline_0.0"
        raw = pd.concat([raw, baseline_raw[raw.columns]], ignore_index=True, sort=False)

    stats = _stats(raw)
    meta = raw[["algo", "variant", "schedule"]].drop_duplicates("algo")
    stats = stats.merge(meta, on="algo")

    sig_raw = _build_sig_raw(raw, config_cols=["schedule"])

    _save_compact(stats, "decay_xo",
          caption="Cosine\\textsuperscript{2} $p_{xo}$ decay schedule vs.\\ fixed "
                  f"$p_{{xo}}=0.7$ and standard-SLIM $p_{{xo}}=0.0$ baseline (pop=500, "
                  f"iter=400 for decay/fixed; {seed_max or 'all'} seeds): median at final "
                  "generation. Each cell is colour-coded red (worst) to green (best) "
                  "relative to every variant/schedule combination within the same dataset. "
                  "Within each dataset, bold marks the best (variant, schedule) combination "
                  "per metric; $\\sim$ marks a combination not significantly different from "
                  "the best (Mann-Whitney U, $p \\geq 0.05$); * marks one that is "
                  "significantly different ($p < 0.05$).",
          label="tab:decay_xo",
          config_cols=["schedule"],
          config_label=lambda combo: {
              "baseline_0.0": "baseline",
              "fixed_0.7":    "fixed",
              "decay_cos2":   "decay",
          }.get(combo[0], _esc(combo[0])),
          color_group_cols=[],
          sig_raw=sig_raw,
          block_by="metric",
          combo_order=[("baseline_0.0",), ("fixed_0.7",), ("decay_cos2",)])


# ══════════════════════════════════════════════════════════════════════════════
# COMBINED CSV
# ══════════════════════════════════════════════════════════════════════════════

def table_combined():
    print("\n-- Combined CSV")
    frames = []

    specs = [
        ("results_scramble_xo_05052026.csv", "scramble_xo",
         r"^(SLIM[+*]\w+)_head_xo", {"xo_freq": r"_head_xo(\w+)$"}),
        ("results_head_size_07052026.csv", "head_size",
         r"^(SLIM[+*]\w+)_hd",    {"max_depth": r"_hd(\d+)_xo", "xo_freq": r"_xo(\d+)$"}),
        ("results_prob_xo_12052026.csv", "prob_xo",
         r"^(SLIM[+*]\w+)_pxo",   {"p_xo": r"_pxo([0-9.]+)$"}),
        ("results_pop_xo_15052026.csv", "pop_xo",
         r"^(SLIM[+*]\w+)_pop",   {"pop": r"_pop(\d+)_", "n_iter": r"_iter(\d+)_"}),
    ]

    for fname, exp_label, variant_pat, cfg_pats in specs:
        df = _load(os.path.join(_LOG, fname))
        df = _last_gen(df)
        df["variant"]    = df["algo"].str.extract(variant_pat)
        df["experiment"] = exp_label
        for col, pat in cfg_pats.items():
            df[col] = df["algo"].str.extract(pat)

        stats = _stats(df)
        meta_cols = ["algo", "experiment", "variant"] + list(cfg_pats.keys())
        meta  = df[meta_cols].drop_duplicates("algo")
        stats = stats.merge(meta, on="algo")
        frames.append(stats)

    combined = pd.concat(frames, ignore_index=True, sort=False)
    # put key columns first
    front = ["experiment", "dataset", "variant", "algo",
             "train_med","train_iqr","test_med","test_iqr","size_med","size_iqr","n_seeds"]
    rest  = [c for c in combined.columns if c not in front]
    combined = combined[front + rest]

    path = os.path.join(_OUT, "all_experiments_table.csv")
    combined.to_csv(path, index=False, float_format="%.4f")
    print(f"  CSV  -> {path}")


# ── ENTRY POINT ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    table_scramble()
    table_head_size()
    table_prob_xo()
    table_pop_xo()
    table_op_stats()
    table_decay_xo()
    table_combined()
    print(f"\nAll tables written to {_OUT}")
