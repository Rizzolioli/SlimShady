"""
generate_decay_xo_figs.py
=========================
Analyse the cosine² p_xo decay experiment.

Compares:
  • decay_cos2  (results_decay_xo_22062026.csv)    – p_xo: 0.70 → 0.30
  • fixed p_xo=0.7 (results_op_stats_19062026.csv) – p_xo: 0.70 constant

Two figure sets per dataset:

  Fig-1  Fitness convergence: 3 variants × 2 metrics (train/test RMSE)
         decay_cos2 (solid orange) vs fixed-0.7 (dashed blue), median ± IQR

  Fig-2  Operator dynamics during decay: 3 variants, 2 columns
         col-0 = improvement rate (%), col-1 = n applications
         inflate=red, deflate=blue, xo=green
         secondary right axis: actual p_xo schedule (grey dashed)

Plus a summary CSV: final-gen (400) mean/std test_fit and nodes_count.
"""

import os
import glob
import math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

try:
    import matplot2tikz as tikzplotlib
    _TIKZ = True
except ImportError:
    _TIKZ = False

# ── paths ─────────────────────────────────────────────────────────────────────

_HERE    = os.path.dirname(os.path.abspath(__file__))
_LOG_DIR = os.path.join(_HERE, "..", "log")
_OUT     = os.path.join(_LOG_DIR, "latex_final", "decay_xo")

_DECAY_CSV    = os.path.join(_LOG_DIR, "results_decay_xo_22062026.csv")
_FIXED_CSV    = os.path.join(_LOG_DIR, "results_op_stats_19062026.csv")
_BASELINE_CSV = os.path.join(_LOG_DIR, "results_scramble_xo_05052026.csv")

# ── constants ─────────────────────────────────────────────────────────────────

_VARIANTS = ["SLIM+2SIG", "SLIM*ABS", "SLIM*1SIG"]
_DATASETS = ["toxicity", "concrete", "instanbul", "ppb",
             "resid_build_sale_price", "energy"]

_COLS9 = {0:'algo',1:'run_id',2:'dataset',3:'seed',4:'gen',
          5:'train_fit',6:'timing',7:'nodes',8:'test_fit',9:'nodes_count',
          10:'inflate_n',11:'inflate_improved',12:'deflate_n',13:'deflate_improved',
          14:'xo_n',15:'xo_improved',16:'log_level'}

_OPS       = ["inflate", "deflate", "xo"]
_OP_COLORS = {"inflate": "#e41a1c", "deflate": "#377eb8", "xo": "#4daf4a"}
_OP_LABELS = {"inflate": "Inflate", "deflate": "Deflate", "xo": "Head XO"}

_C_DECAY = "#e67e22"    # orange – decay_cos2
_C_FIXED = "#2980b9"    # blue   – fixed p_xo=0.7

N_ITER = 400

# ── schedule ──────────────────────────────────────────────────────────────────

def _cos2_pxo(t, n_iter=N_ITER, lo=0.3, hi=0.7):
    return lo + (hi - lo) * (0.5 * (1 + math.cos(math.pi * t / n_iter))) ** 2

_GEN_RANGE  = np.arange(0, N_ITER + 1)
_SCHEDULE   = np.array([_cos2_pxo(t) for t in _GEN_RANGE])

# ── loaders ───────────────────────────────────────────────────────────────────

def _load_log9(path):
    df = pd.read_csv(path, header=None).rename(columns=_COLS9)
    df["seed"]    = df["seed"].astype(int)
    df = df.drop_duplicates(subset=["algo","dataset","seed","gen"], keep="last")
    df["variant"] = df["algo"].str.extract(r'^(SLIM[+*]\w+)_pop')
    # operator rates
    for op in _OPS:
        df[f"{op}_rate"] = (
            df[f"{op}_improved"] / df[f"{op}_n"].replace(0, np.nan)
        ) * 100
    return df[df["variant"].isin(_VARIANTS)]


def _pivot_med_iqr(sub, col):
    piv = sub.pivot_table(index="gen", columns="seed", values=col)
    return piv.median(axis=1), piv.quantile(0.25, axis=1), piv.quantile(0.75, axis=1)


# p_xo=0.0 baseline (standard SLIM, no head XO) -- never swept by either
# main_decay_xo.py or main_op_stats.py, reused from the scramble_xo sweep's
# xo_freq=None condition (log level 8, so no operator counts exist for it).
_COLS8 = {0: 'algo', 1: 'run_id', 2: 'dataset', 3: 'seed', 4: 'gen',
          5: 'train_fit', 6: 'timing', 7: 'nodes', 8: 'test_fit',
          9: 'nodes_count', 10: 'log_level'}


def _load_baseline():
    df = pd.read_csv(_BASELINE_CSV, header=None).rename(columns=_COLS8)
    df["seed"] = df["seed"].astype(int)
    df = df.drop_duplicates(subset=["algo", "dataset", "seed", "gen"], keep="last")
    df["variant"] = df["algo"].str.extract(r'^(SLIM[+*]\w+)_head_xo')
    df["xo_freq"] = df["algo"].str.extract(r'_head_xo(\w+)$')
    return df[(df["xo_freq"] == "None") & (df["variant"].isin(_VARIANTS))]


# Total evaluation budget is the same (200k) for all three schedules:
# decay/fixed run pop=500 x iter=400; baseline runs pop=100 x iter=2000.
# Resampling onto a common evaluations grid makes the comparison budget-fair.
_BUDGET    = 200_000
_EVAL_STEP = 1_000
_EVAL_GRID = np.arange(0, _BUDGET + 1, _EVAL_STEP)


def _resample_med_iqr(sub, col, pop_size):
    sub = sub.copy()
    sub["evals"] = sub["gen"] * pop_size
    resampled = {}
    for seed, g in sub.groupby("seed"):
        g = g.sort_values("evals")
        resampled[seed] = np.interp(_EVAL_GRID, g["evals"].values, g[col].values,
                                     left=np.nan, right=np.nan)
    mat = pd.DataFrame(resampled)
    return (_EVAL_GRID, mat.median(axis=1).values,
            mat.quantile(0.25, axis=1).values, mat.quantile(0.75, axis=1).values)

# ── save ──────────────────────────────────────────────────────────────────────

def _save(fig, name):
    path = os.path.join(_OUT, name)
    os.makedirs(_OUT, exist_ok=True)
    fig.savefig(path + ".png", dpi=150, bbox_inches="tight")
    print(f"  saved: {name}.png")
    if _TIKZ:
        try:
            tikzplotlib.save(path + ".tex", figure=fig, strict=False)
            print(f"  saved: {name}.tex")
        except Exception as e:
            print(f"  [WARN] tikz: {e}")
    plt.close(fig)

# ── Shared 2x3 (datasets) grid helper, all curves overlaid together ──────────

_VARIANT_STYLES = {"SLIM+2SIG": "-", "SLIM*ABS": "--", "SLIM*1SIG": ":"}


def _grid_2x3(curves, title, ylabel, colors, labels, ylim=None, pct=False,
              x_label="Generation", x_in_k=False):
    """curves: {dataset: {curve_key: (x, med, q25, q75)}}"""
    n_legend = len(set(colors.keys()))
    legend_rows = -(-n_legend // 4)
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5 + 0.3 * legend_rows))

    for idx, dataset in enumerate(_DATASETS):
        r, c = divmod(idx, 3)
        ax = axes[r, c]
        ax.set_title(dataset.replace("_", " "), fontsize=10, pad=3)
        ds_curves = curves.get(dataset, {})
        if not ds_curves:
            ax.text(0.5, 0.5, "no data", ha="center", va="center",
                     fontsize=9, color="grey", transform=ax.transAxes)
        for key, (x, med, q25, q75) in ds_curves.items():
            variant, tag = key
            ax.plot(x, med, color=colors[key], linestyle=_VARIANT_STYLES[variant],
                     linewidth=1.3)
            ax.fill_between(x, q25, q75, color=colors[key], alpha=0.12)
        if ylim is not None:
            ax.set_ylim(*ylim)
        elif not pct:
            ax.set_ylim(bottom=0)
        if pct:
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0f}%"))
        if x_in_k:
            ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v/1000:.0f}K"))
        ax.grid(True, linewidth=0.4, alpha=0.5)
        ax.tick_params(labelsize=8)
        if r == 1:
            ax.set_xlabel(x_label, fontsize=9)
        if c == 0:
            ax.set_ylabel(ylabel, fontsize=9)

    legend_handles = [
        Line2D([0], [0], color=colors[k], linestyle=_VARIANT_STYLES[k[0]],
               linewidth=2, label=labels[k])
        for k in colors
    ]
    fig.legend(handles=legend_handles, loc="lower center",
               ncol=min(4, len(legend_handles)), fontsize=8, framealpha=0.9,
               bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.995)
    bottom_margin = 0.04 + 0.035 * legend_rows
    fig.tight_layout(rect=[0, bottom_margin, 1, 0.95])
    return fig


# ── Fig-1: fitness convergence ────────────────────────────────────────────────

_C_BASELINE = "#555555"   # grey -- baseline p_xo=0.0 (standard SLIM)


def fig_convergence(df_decay, df_fixed, df_baseline=None):
    metrics = [
        ("train_fit",    "Train RMSE"),
        ("test_fit",     "Test RMSE"),
        ("nodes_count",  "Model size (nodes)"),
    ]
    # (data, tag, pop_size, color, label) -- pop_size is only used to convert
    # gen -> evaluations so all three schedules share a budget-fair x-axis.
    schedules = [(df_decay, "decay", 500, _C_DECAY, "decay cos2 (0.70->0.30)"),
                 (df_fixed, "fixed", 500, _C_FIXED, "fixed p_xo=0.70")]
    if df_baseline is not None and not df_baseline.empty:
        schedules.append((df_baseline, "baseline", 100, _C_BASELINE, "baseline p_xo=0.0"))

    for col, ylabel in metrics:
        curves, colors, labels = {}, {}, {}
        for dataset in _DATASETS:
            curves[dataset] = {}
            for variant in _VARIANTS:
                for data, tag, pop_size, color, label in schedules:
                    sub = data[(data["dataset"] == dataset) & (data["variant"] == variant)]
                    if sub.empty:
                        continue
                    key = (variant, tag)
                    curves[dataset][key] = _resample_med_iqr(sub, col, pop_size)
                    colors[key] = color
                    labels[key] = f"{variant}, {label}"

        fig = _grid_2x3(curves,
                         f"Convergence — Cosine² decay (0.70->0.30) vs fixed $p_{{xo}}$=0.70 "
                         f"vs baseline $p_{{xo}}$=0.0 — {ylabel}",
                         ylabel, colors, labels, x_label="Evaluations", x_in_k=True)
        _save(fig, f"convergence_grid_{col}")


# ── Fig-2: operator dynamics + schedule overlay ───────────────────────────────

def fig_operator_dynamics(df_decay):
    panels = [("rate", "Improvement rate (%)", True), ("n", "Applications per generation", False)]

    for suffix, ylabel, pct in panels:
        curves, colors, labels = {}, {}, {}
        for dataset in _DATASETS:
            dec = df_decay[df_decay["dataset"] == dataset]
            curves[dataset] = {}
            if dec.empty:
                continue
            for variant in _VARIANTS:
                sub = dec[dec["variant"] == variant]
                for op in _OPS:
                    med, q25, q75 = _pivot_med_iqr(sub, f"{op}_{suffix}")
                    key = (variant, op)
                    curves[dataset][key] = (med.index.values, med.values,
                                             q25.values, q75.values)
                    colors[key] = _OP_COLORS[op]
                    labels[key] = f"{variant}, {_OP_LABELS[op]}"

        ylim = (-2, 102) if pct else None
        fig = _grid_2x3(curves, f"Operator dynamics under cosine² decay — {ylabel}",
                         ylabel, colors, labels, ylim=ylim, pct=pct)
        _save(fig, f"op_dynamics_grid_{suffix}")


# ── Fig-3: final-gen box plots (test RMSE) ───────────────────────────────────

def fig_final_boxplots(df_decay, df_fixed):
    final_dec = df_decay[df_decay["gen"] == N_ITER]
    final_fix = df_fixed[df_fixed["gen"] == N_ITER]

    row_metrics = [("test_fit", "Test RMSE"), ("nodes_count", "Model size (nodes)")]
    fig, axes = plt.subplots(
        len(row_metrics), len(_VARIANTS),
        figsize=(5 * len(_VARIANTS), 5 * len(row_metrics)),
    )
    fig.suptitle(
        "Final-generation comparison (gen 400)\nTest RMSE & Model size",
        fontsize=13, fontweight="bold",
    )

    for ci, variant in enumerate(_VARIANTS):
        axes[0, ci].set_title(variant, fontsize=10, fontweight="bold", pad=4)
        for ri, (col, ylabel) in enumerate(row_metrics):
            ax = axes[ri, ci]
            dec_v = final_dec[final_dec["variant"] == variant]
            fix_v = final_fix[final_fix["variant"] == variant]

            data_by_dataset = []
            labels = []
            colors = []
            for ds in _DATASETS:
                d = dec_v[dec_v["dataset"] == ds][col].dropna()
                f = fix_v[fix_v["dataset"] == ds][col].dropna()
                if not d.empty:
                    data_by_dataset.append(d.values)
                    labels.append(ds[:6])
                    colors.append(_C_DECAY)
                if not f.empty:
                    data_by_dataset.append(f.values)
                    labels.append("")
                    colors.append(_C_FIXED)

            bp = ax.boxplot(data_by_dataset, patch_artist=True,
                            widths=0.6, medianprops=dict(color="black", lw=1.5))
            for patch, color in zip(bp["boxes"], colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.6)
            ax.set_xticklabels(labels, rotation=45, fontsize=7, ha="right")
            ax.set_ylabel(ylabel, fontsize=8)
            ax.grid(True, axis="y", linewidth=0.4, alpha=0.5)
            ax.tick_params(labelsize=7)

    legend_handles = [
        Line2D([0],[0], color=_C_DECAY, lw=6, alpha=0.6, label="decay cos²"),
        Line2D([0],[0], color=_C_FIXED, lw=6, alpha=0.6, label="fixed p_xo=0.70"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=2,
               fontsize=9, framealpha=0.9, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    _save(fig, "final_boxplots")


# ── Summary CSV ───────────────────────────────────────────────────────────────

def write_summary(df_decay, df_fixed):
    rows = []
    for df, label in [(df_decay, "decay_cos2"), (df_fixed, "fixed_0.7")]:
        final = df[df["gen"] == N_ITER]
        for variant in _VARIANTS:
            for dataset in _DATASETS:
                sub = final[(final["variant"] == variant) & (final["dataset"] == dataset)]
                if sub.empty:
                    continue
                rows.append({
                    "config":    label,
                    "variant":   variant,
                    "dataset":   dataset,
                    "test_mean": sub["test_fit"].mean(),
                    "test_std":  sub["test_fit"].std(),
                    "test_med":  sub["test_fit"].median(),
                    "nodes_mean":sub["nodes_count"].mean(),
                    "nodes_std": sub["nodes_count"].std(),
                })
    out = pd.DataFrame(rows)
    path = os.path.join(_OUT, "decay_xo_summary.csv")
    os.makedirs(_OUT, exist_ok=True)
    out.to_csv(path, index=False, float_format="%.4f")
    print(f"  saved: decay_xo_summary.csv")

    # pivot for quick reading
    pivot = out.pivot_table(
        index=["variant","dataset"],
        columns="config",
        values=["test_med","nodes_mean"],
        aggfunc="first"
    )
    pivot["test_delta"] = pivot[("test_med","decay_cos2")] - pivot[("test_med","fixed_0.7")]
    pivot["nodes_delta"] = pivot[("nodes_mean","decay_cos2")] - pivot[("nodes_mean","fixed_0.7")]
    print("\n== Test RMSE median (decay - fixed): negative = decay wins ==")
    print(pivot["test_delta"].to_string())
    print("\n== Node count mean (decay - fixed): negative = decay more compact ==")
    print(pivot["nodes_delta"].to_string())

    return out


# ── entry ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Loading decay_cos2 log...")
    df_decay = _load_log9(_DECAY_CSV)
    print(f"  {len(df_decay)} rows")

    print("Loading fixed p_xo=0.7 log...")
    df_fixed = _load_log9(_FIXED_CSV)
    print(f"  {len(df_fixed)} rows")

    print("Loading p_xo=0.0 baseline log (scramble_xo, xo_freq=None)...")
    df_baseline = _load_baseline()
    print(f"  {len(df_baseline)} rows")

    os.makedirs(_OUT, exist_ok=True)
    print(f"\nOutput -> {_OUT}\n")

    print("[1/4] Fitness convergence figures...")
    fig_convergence(df_decay, df_fixed, df_baseline)

    print("\n[2/4] Operator dynamics figures...")
    fig_operator_dynamics(df_decay)

    print("\n[3/4] Final-gen box plots...")
    fig_final_boxplots(df_decay, df_fixed)

    print("\n[4/4] Summary CSV + deltas...")
    write_summary(df_decay, df_fixed)

    print("\nDone.")
