"""
generate_op_stats_figs.py
=========================
Visualise per-generation operator improvement rates from a log=9 CSV.

One figure per dataset:
  rows = 3 variants (SLIM+2SIG, SLIM*ABS, SLIM*1SIG)
  col 0 = improvement rate  (n_improved / n_applied, as %)
  col 1 = n applications per generation

Each panel shows 3 coloured lines (inflate / deflate / xo),
median over seeds with IQR shading.

X axis: generation  (secondary label: evaluations = gen × pop_size)

Outputs -> main/log/latex_final/op_stats/
    op_stats_{dataset}.{png,tex}
"""

import os
import sys
import glob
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

_HERE    = os.path.dirname(os.path.abspath(__file__))
_LOG_DIR = os.path.join(_HERE, "..", "log")
_OUT     = os.path.join(_LOG_DIR, "latex_final", "op_stats")
# Main-text figures live alongside prob_xo_grid_*/pop_xo_grid_* (the
# "Figures/..." the LaTeX doc actually \input{}s); the 2x3 grids above stay
# in latex_final/op_stats as supplementary material.
_OUT_MAIN = os.path.join(_LOG_DIR, "latex", "evolution")

_VARIANTS = ["SLIM+2SIG", "SLIM*ABS", "SLIM*1SIG"]
_DATASETS = ["toxicity", "concrete", "instanbul", "ppb",
             "resid_build_sale_price", "energy"]

_OPS = ["inflate", "deflate", "xo"]
_OP_COLORS = {"inflate": "#e41a1c", "deflate": "#377eb8", "xo": "#4daf4a"}
_OP_LABELS = {"inflate": "Inflate", "deflate": "Deflate", "xo": "Head XO"}

_COLS = {
    0: "algo", 1: "run_id", 2: "dataset", 3: "seed", 4: "gen",
    5: "train_fit", 6: "timing", 7: "nodes", 8: "test_fit", 9: "nodes_count",
    10: "inflate_n", 11: "inflate_improved",
    12: "deflate_n", 13: "deflate_improved",
    14: "xo_n",     15: "xo_improved",
    16: "log_level",
}

POP_SIZE = 500   # for evaluations label


def _find_log():
    pattern = os.path.join(_LOG_DIR, "results_op_stats_*.csv")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No op_stats log found matching: {pattern}")
    return files[-1]


def _load(path):
    df = pd.read_csv(path, header=None).rename(columns=_COLS)
    df["seed"] = df["seed"].astype(int)
    df = df.drop_duplicates(subset=["algo", "dataset", "seed", "gen"], keep="last")
    df["variant"] = df["algo"].str.extract(r'^(SLIM[+*]\w+)_pop')
    df = df[df["variant"].isin(_VARIANTS)]
    # compute rates (NaN when n_applied == 0)
    for op in _OPS:
        df[f"{op}_rate"] = (df[f"{op}_improved"] / df[f"{op}_n"].replace(0, np.nan)) * 100
    # usage share of that generation's total operator applications
    total_n = df[[f"{op}_n" for op in _OPS]].sum(axis=1)
    for op in _OPS:
        df[f"{op}_usage"] = (df[f"{op}_n"] / total_n.replace(0, np.nan)) * 100
    return df


def _median_iqr(sub, col):
    """Return (gen_index, median, q25, q75) aggregated over seeds."""
    pivot = sub.pivot_table(index="gen", columns="seed", values=col)
    med = pivot.median(axis=1)
    q25 = pivot.quantile(0.25, axis=1)
    q75 = pivot.quantile(0.75, axis=1)
    return med, q25, q75


def _save_fig(fig, stem):
    os.makedirs(os.path.dirname(stem), exist_ok=True)
    fig.savefig(stem + ".png", dpi=150, bbox_inches="tight")
    print(f"  Saved: {os.path.basename(stem)}.png")
    if _TIKZ:
        try:
            tikzplotlib.save(stem + ".tex", figure=fig, strict=False)
            print(f"  Saved: {os.path.basename(stem)}.tex")
        except Exception as e:
            print(f"  [WARN] tikz: {e}")
    plt.close(fig)


def _esc(s):
    """Escape LaTeX-special characters in a raw text label."""
    return str(s).replace("_", r"\_")


_TIKZ_DASH = {"-": "solid", "--": "dashed", ":": "dotted", "-.": "dashdotted"}


def _tikz_line_legend(color_map, color_labels, style_map, style_labels):
    """Hand-built two-row LaTeX legend, since matplot2tikz only exports
    Axes-level legends, not fig.legend() -- same criteria as the
    prob_xo/pop_xo grid legends in generate_report_figs.py:
      row 1 -- one solid colour swatch per colour-coded key (here: operator).
      row 2 -- one neutral-colour dash-style swatch per style-coded key
               (here: variant), independent of colour.
    """
    defs = []
    color_entries = []
    for i, key in enumerate(color_map):
        hexcol = color_map[key].lstrip("#").upper()
        cname = f"legendc{i}"
        defs.append(f"\\definecolor{{{cname}}}{{HTML}}{{{hexcol}}}")
        swatch = (f"\\tikz[baseline=-0.5ex]{{\\draw[{cname}, solid, "
                  f"line width=1.1pt] (0,0) -- (0.5,0);}}")
        color_entries.append(f"{swatch}\\,{_esc(color_labels.get(key, key))}")

    style_entries = []
    for key, style in style_map.items():
        dash = _TIKZ_DASH.get(style, "solid")
        swatch = (f"\\tikz[baseline=-0.5ex]{{\\draw[black, {dash}, "
                  f"line width=1.1pt] (0,0) -- (0.5,0);}}")
        style_entries.append(f"{swatch}\\,{_esc(style_labels.get(key, key))}")

    # Pad the shorter row so both rows share the same column count/width
    # and line up cleanly instead of each being independently centered.
    ncol = max(len(color_entries), len(style_entries))
    color_entries += [""] * (ncol - len(color_entries))
    style_entries += [""] * (ncol - len(style_entries))

    def _row(entries):
        return ("\\begin{tabular}{" + "l" * len(entries) + "}\n" +
                 " & ".join(entries) + r" \\" + "\n\\end{tabular}")

    # Wrap both rows (one outer tabular row each) in one adjustbox so they
    # scale down together, consistently, if the labels are too wide for
    # \textwidth -- otherwise the row(s) silently overflow the page (an
    # "Overfull \hbox ... too wide" warning) instead of shrinking to fit.
    combined = (r"\begin{tabular}{c}" + "\n" + _row(color_entries) +
                r"\\[0.6em]" + "\n" + _row(style_entries) + "\n\\end{tabular}")
    legend = ("\\begin{adjustbox}{max width=\\textwidth}\n{\\small\n" +
              combined + "\n}\n\\end{adjustbox}")
    return "\n".join(defs) + "\n" + legend


def _save_wrapped_fig(fig, stem, caption, label, color_map, color_labels,
                       style_map, style_labels):
    """Save as PNG + a standalone LaTeX \\figure: the plot wrapped in
    adjustbox{max width=\\textwidth}, a hand-built two-row legend below it,
    then \\caption/\\label. Requires:
    \\usepackage{adjustbox,tikz,pgfplots,xcolor}"""
    os.makedirs(os.path.dirname(stem), exist_ok=True)
    png_path, tex_path = stem + ".png", stem + ".tex"
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    if not _TIKZ:
        plt.close(fig)
        print(f"  Saved: {png_path}")
        return
    tikzplotlib.save(tex_path, figure=fig, strict=False)
    plt.close(fig)

    with open(tex_path, "r", encoding="utf-8", errors="replace") as fh:
        content = fh.read()
    marker = r"\end{groupplot}" if r"\end{groupplot}" in content else r"\end{axis}"
    if marker in content:
        pre, _, _post = content.rpartition(marker)
        content = pre + marker + "\n\\end{tikzpicture}\n"

    # Widen the gap between the two panels so they don't crowd each other
    # (font size and line width are left exactly as matplot2tikz exports
    # them -- no need to fight pgfplots' own sizing here).
    content = content.replace(
        r"\begin{groupplot}[group style={group size=2 by 1}]",
        r"\begin{groupplot}[group style={group size=2 by 1, horizontal sep=2.4cm}]")

    legend = _tikz_line_legend(color_map, color_labels, style_map, style_labels)
    wrapped = (
        "\\begin{figure}[htbp]\n\\centering\n"
        "\\begin{adjustbox}{max width=\\textwidth}\n"
        + content.strip() + "\n"
        "\\end{adjustbox}\n\n\\vspace{0.3em}\n"
        + legend + "\n\n"
        "\\caption{" + caption + "}\n"
        "\\label{" + label + "}\n"
        "\\end{figure}\n"
    )
    with open(tex_path, "w", encoding="utf-8") as fh:
        fh.write(wrapped)
    print(f"  Saved: {png_path}")
    print(f"  Saved: {tex_path}")


_VARIANT_STYLES = {"SLIM+2SIG": "-", "SLIM*ABS": "--", "SLIM*1SIG": ":"}


def _grid_2x3(curves, title, ylabel, ylim=None, pct=False):
    """One 2x3 figure (one subplot per dataset), all variant x op curves
    overlaid together. curves: {dataset: {(variant, op): (gen, med, q25, q75)}}."""
    n_legend = len(_VARIANTS) * len(_OPS)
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
        for (variant, op), (gen, med, q25, q75) in ds_curves.items():
            ax.plot(gen, med, color=_OP_COLORS[op], linestyle=_VARIANT_STYLES[variant],
                     linewidth=1.3)
            ax.fill_between(gen, q25, q75, color=_OP_COLORS[op], alpha=0.12)
        if ylim is not None:
            ax.set_ylim(*ylim)
        if pct:
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0f}%"))
        else:
            ax.set_ylim(bottom=0)
        ax.grid(True, linewidth=0.4, alpha=0.5)
        ax.tick_params(labelsize=8)
        if r == 1:
            ax.set_xlabel("Generation", fontsize=9)
        if c == 0:
            ax.set_ylabel(ylabel, fontsize=9)

    legend_handles = [
        Line2D([0], [0], color=_OP_COLORS[op], linestyle=_VARIANT_STYLES[variant],
               linewidth=2, label=f"{variant}, {_OP_LABELS[op]}")
        for variant in _VARIANTS for op in _OPS
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=min(4, len(legend_handles)),
               fontsize=8, framealpha=0.9, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.995)
    bottom_margin = 0.04 + 0.035 * legend_rows
    fig.tight_layout(rect=[0, bottom_margin, 1, 0.95])
    return fig


def make_figures(df):
    rate_curves, count_curves = {}, {}
    for dataset in _DATASETS:
        dset = df[df["dataset"] == dataset]
        if dset.empty:
            print(f"  [SKIP] {dataset}")
            continue
        rate_curves[dataset], count_curves[dataset] = {}, {}
        for variant in _VARIANTS:
            sub = dset[dset["variant"] == variant]
            for op in _OPS:
                med, q25, q75 = _median_iqr(sub, f"{op}_rate")
                rate_curves[dataset][(variant, op)] = (
                    med.index.values, med.values, q25.values, q75.values)
                med_n, q25_n, q75_n = _median_iqr(sub, f"{op}_n")
                count_curves[dataset][(variant, op)] = (
                    med_n.index.values, med_n.values, q25_n.values, q75_n.values)

    fig_rate = _grid_2x3(rate_curves, "Operator improvement rate (median +/- IQR)",
                          "Improvement rate (%)", ylim=(-2, 102), pct=True)
    _save_fig(fig_rate, os.path.join(_OUT, "op_stats_grid_rate"))

    fig_count = _grid_2x3(count_curves, "Operator applications per generation (median +/- IQR)",
                           "Applications per generation")
    _save_fig(fig_count, os.path.join(_OUT, "op_stats_grid_count"))


# ── Single-dataset usage + efficacy figure (replaces the op_stats table in
# the main text; the 2x3 grids above stay as supplementary material). ────────

def fig_usage_efficacy_single(df, dataset):
    """One figure, two panels (Usage | Efficacy), one dataset, all 3
    variants x 3 operators overlaid, median over seeds, no shading."""
    dset = df[df["dataset"] == dataset]
    if dset.empty:
        print(f"  [SKIP] {dataset} — no data")
        return

    panels = [("usage", "Usage (% of applications)"),
              ("rate",  "Efficacy (% improved)")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))

    for ax, (suffix, ylabel) in zip(axes, panels):
        col = f"{{op}}_usage" if suffix == "usage" else f"{{op}}_rate"
        for variant in _VARIANTS:
            sub = dset[dset["variant"] == variant]
            for op in _OPS:
                med, _, _ = _median_iqr(sub, col.format(op=op))
                ax.plot(med.index, med.values, color=_OP_COLORS[op],
                         linestyle=_VARIANT_STYLES[variant], linewidth=1.4)
        ax.set_title(ylabel.split(" (")[0], fontsize=11)
        ax.set_ylim(-2, 102)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0f}%"))
        ax.set_xlabel("Generation", fontsize=9)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.grid(True, linewidth=0.4, alpha=0.5)
        ax.tick_params(labelsize=8)

    # Usage and Efficacy share the same 0-100% scale -- drop the Efficacy
    # (right) panel's duplicate tick numbers; its y-label stays on its
    # normal left side (next to its own now-hidden ticks).
    axes[1].tick_params(labelleft=False)

    op_handles = [Line2D([0], [0], color=_OP_COLORS[op], linewidth=2,
                          label=_OP_LABELS[op]) for op in _OPS]
    variant_handles = [Line2D([0], [0], color="#333333", linestyle=_VARIANT_STYLES[v],
                               linewidth=2, label=v) for v in _VARIANTS]

    fig.tight_layout(rect=[0, 0.15, 1, 0.95])
    fig.subplots_adjust(wspace=0.22)
    fig.legend(handles=op_handles, loc="lower center", ncol=len(op_handles),
               fontsize=9, framealpha=0.9, bbox_to_anchor=(0.5, 0.075))
    fig.legend(handles=variant_handles, loc="lower center", ncol=len(variant_handles),
               fontsize=9, framealpha=0.9, bbox_to_anchor=(0.5, 0.0))

    ds_label = dataset.replace("_", " ")
    caption = (f"Operator usage (share of that generation's applications) and "
               f"efficacy (share of applications that improved training fitness) "
               f"through evolution for the {ds_label} dataset ($p_{{xo}}=0.7$, "
               f"pop=500, iter=400), median over seeds.")
    label = f"fig:op_stats_usage_efficacy_{dataset}"
    _save_wrapped_fig(fig, os.path.join(_OUT_MAIN, f"op_stats_usage_efficacy_{dataset}"),
                       caption, label, _OP_COLORS, _OP_LABELS,
                       _VARIANT_STYLES, {v: v for v in _VARIANTS})


if __name__ == "__main__":
    log_path = _find_log()
    print(f"Loading: {log_path}")
    df = _load(log_path)
    print(f"  {len(df)} rows | algos: {sorted(df['variant'].unique())}")

    os.makedirs(_OUT, exist_ok=True)
    os.makedirs(_OUT_MAIN, exist_ok=True)
    print(f"\nOutput -> {_OUT}\n")

    make_figures(df)
    fig_usage_efficacy_single(df, "concrete")
    print("\nDone.")
