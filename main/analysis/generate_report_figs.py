"""
generate_report_figs.py
=======================
Generate PNG + TikZ figures for all head-XO experiments.
Filtered to three SLIM variants: SLIM+2SIG, SLIM*ABS, SLIM*1SIG.

Requirements
------------
    pip install matplot2tikz

    matplot2tikz is the maintained successor to the abandoned tikzplotlib.
    It fixes the `common_textification` ImportError that tikzplotlib >= 0.11
    has with matplotlib 3.7+.

Outputs
-------
main/log/latex/
  evolution/
    head_size_<dataset>.{png,tex}
    headsize_vs_slim_<dataset>.{png,tex}
    scramble_xo_<dataset>.{png,tex}
    prob_xo_<dataset>.{png,tex}
    pop_xo_<dataset>.{png,tex}
  stns/
    <dataset>/
      <dataset>_<layout>_<node_size>_stn.{png,tex}

Include in LaTeX:
    \\usepackage{tikz}
\\input{figure.tex}
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D
import matplotlib.patches as mpatches
import networkx as nx
import matplot2tikz as tikzplotlib

# ── PATH SETUP ────────────────────────────────────────────────────────────────

_HERE     = os.path.dirname(os.path.abspath(__file__))
_LOG_DIR  = os.path.join(_HERE, "..", "log")
_OUT_ROOT = os.path.join(_LOG_DIR, "latex")
_STN_ROOT = os.path.join(_LOG_DIR, "stns")

sys.path.insert(0, _HERE)   # so stn_plot imports resolve when run from any cwd

# ── SHARED CONFIG ─────────────────────────────────────────────────────────────

VARIANTS = ["SLIM+2SIG", "SLIM*ABS", "SLIM*1SIG"]

import re as _re
# stn_prep.py sanitizes algo names for filenames (+ and * become _).
# Pre-compute sanitized forms for matching against d["alg"] in pkl files.
_SAFE_VARIANTS = [_re.sub(r'[^A-Za-z0-9_\-]', '_', v) for v in VARIANTS]
# e.g. ["SLIM_2SIG", "SLIM_ABS", "SLIM_1SIG"]
DATASETS = ["toxicity", "concrete", "instanbul", "ppb",
            "resid_build_sale_price", "energy"]

N_ITER = 2000
SMOOTH = 50

_COLS = {0: "algo", 1: "run_id", 2: "dataset", 3: "seed", 4: "gen",
         5: "train", 6: "timing", 7: "nodes",  8: "test", 9: "nodes_count", 10: "log"}

METRICS = [
    ("train",       "Train RMSE",  "%.0f"),
    ("test",        "Test RMSE",   "%.0f"),
    ("nodes_count", "Elite nodes", "%.0f"),
]

# Fixed per-variant colour, shared across every grid figure in this module.
_VARIANT_COLORS = {"SLIM+2SIG": "#e41a1c", "SLIM*ABS": "#377eb8", "SLIM*1SIG": "#4daf4a"}

# ── HELPERS ───────────────────────────────────────────────────────────────────

def _load_csv(path, n_iter=N_ITER):
    try:
        df = pd.read_csv(path, header=None).rename(columns=_COLS)
    except pd.errors.ParserError:
        # Tolerate stray torn/malformed lines from concurrent-write corruption
        # (fixed at the source via merge_task_log, but older logs may still
        # have a few bad lines): skip only those, keep everything else.
        print(f"  [WARN] {path}: malformed lines found, skipping bad rows")
        df = pd.read_csv(path, header=None, engine="python",
                          on_bad_lines="skip").rename(columns=_COLS)
    df["seed"] = df["seed"].astype(int)
    complete = df[df["gen"] == n_iter][["algo", "dataset", "seed"]].drop_duplicates()
    df = df.merge(complete, on=["algo", "dataset", "seed"])
    df = df.drop_duplicates(subset=["algo", "dataset", "seed", "gen"], keep="last")
    return df


def _save_fig(fig, stem):
    """Save *fig* as <stem>.png and <stem>.tex (TikZ) then close it."""
    os.makedirs(os.path.dirname(stem), exist_ok=True)
    png_path = stem + ".png"
    tex_path = stem + ".tex"
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    tikzplotlib.save(tex_path, figure=fig, strict=False)
    plt.close(fig)
    print(f"  Saved: {png_path}")
    print(f"  Saved: {tex_path}")


def _esc(s):
    """Escape LaTeX-special characters in a raw text cell/label."""
    return str(s).replace("_", r"\_")


_TIKZ_DASH = {"-": "solid", "--": "dashed", ":": "dotted", "-.": "dashdotted",
              # custom matplotlib dash tuple (densely dash-dot-dot), used
              # when 4 named styles ('-','--','-.',':') aren't enough (e.g.
              # a 5th config value) -- matplot2tikz still auto-translates
              # the tuple for the actual plotted lines, this entry is only
              # needed for the hand-built legend swatch.
              (0, (3, 1, 1, 1)): "densely dashdotted"}


def _tikz_line_legend(variant_colors, cfg_styles, cfg_labels):
    """Hand-built two-row LaTeX legend, since matplot2tikz only exports
    Axes-level legends (ax.legend()), not the Figure-level fig.legend()
    used for the PNG preview:
      row 1 -- one solid colour swatch per variant (colour identifies the
               variant, independent of dash style).
      row 2 -- one neutral-colour dash-style swatch per config value
               (p_xo / pop-budget), independent of variant.
    """
    defs = []
    variant_entries = []
    for i, variant in enumerate(variant_colors):
        hexcol = variant_colors[variant].lstrip("#").upper()
        cname = f"legendv{i}"
        defs.append(f"\\definecolor{{{cname}}}{{HTML}}{{{hexcol}}}")
        swatch = (f"\\tikz[baseline=-0.5ex]{{\\draw[{cname}, solid, "
                  f"line width=2.2pt] (0,0) -- (0.8,0);}}")
        variant_entries.append(f"{swatch}\\,{_esc(variant)}")

    cfg_entries = []
    for cfg, style in cfg_styles.items():
        dash = _TIKZ_DASH.get(style, "solid")
        swatch = (f"\\tikz[baseline=-0.5ex]{{\\draw[black, {dash}, "
                  f"line width=2.2pt] (0,0) -- (0.8,0);}}")
        cfg_entries.append(f"{swatch}\\,{cfg_labels.get(cfg, _esc(cfg))}")

    # Pad the shorter row with blank cells so both rows share the same
    # column count/width and line up cleanly instead of each being
    # independently centered at a different width.
    ncol = max(len(variant_entries), len(cfg_entries))
    variant_entries += [""] * (ncol - len(variant_entries))
    cfg_entries += [""] * (ncol - len(cfg_entries))

    def _row(entries):
        return ("\\begin{tabular}{" + "l" * len(entries) + "}\n" +
                 " & ".join(entries) + r" \\" + "\n\\end{tabular}")

    # Wrap both rows (as a single combined box, one outer tabular row each)
    # in one adjustbox so they scale down together -- consistently, not
    # independently -- if the labels (e.g. "pop=1000 (iter=200)" x4) are
    # too wide for \textwidth. Without this the row(s) silently overflowed
    # the page (an "Overfull \hbox ... too wide" LaTeX warning), which is
    # what actually made the figures look oversized, not the tikzpicture.
    combined = (r"\begin{tabular}{c}" + "\n" + _row(variant_entries) +
                r"\\[0.6em]" + "\n" + _row(cfg_entries) + "\n\\end{tabular}")
    legend = ("\\begin{adjustbox}{max width=\\textwidth}\n{\\LARGE\n" +
              combined + "\n}\n\\end{adjustbox}")
    return "\n".join(defs) + "\n" + legend


def _save_grid_fig(fig, stem, caption, label, variant_colors, cfg_styles, cfg_labels):
    """Save a _grid_2x3 figure as a standalone LaTeX \\figure: the
    groupplot wrapped in adjustbox{max width=\\textwidth} (shrinks only if
    wider than the page), a hand-built two-row legend below it (see
    _tikz_line_legend), then \\caption/\\label. Also saves the plain PNG.
    Requires in the LaTeX preamble: \\usepackage{adjustbox,tikz,pgfplots,xcolor}
    """
    os.makedirs(os.path.dirname(stem), exist_ok=True)
    png_path = stem + ".png"
    tex_path = stem + ".tex"
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    tikzplotlib.save(tex_path, figure=fig, strict=False)
    plt.close(fig)

    with open(tex_path, "r", encoding="utf-8", errors="replace") as fh:
        content = fh.read()
    # Defensive: drop anything matplot2tikz may have placed after the
    # groupplot closes (e.g. a floating suptitle node) and re-close cleanly.
    marker = r"\end{groupplot}"
    if marker in content:
        pre, _, _post = content.partition(marker)
        content = pre + marker + "\n\\end{tikzpicture}\n"

    # matplot2tikz carries over neither matplotlib's fontsize= settings nor
    # its subplot spacing. An earlier attempt explicitly pinned each axis to
    # a small width/height fraction of \textwidth *and* asked for very large
    # fonts (\Huge/\LARGE/\Large) -- but pgfplots' width/height set the
    # TOTAL box including label margins, so the oversized fonts needed more
    # room than that fixed box allowed; pgfplots grew past it anyway, and
    # the outer adjustbox{max width=\textwidth} then had to shrink far more
    # aggressively to compensate, silently cancelling the increase out
    # (confirmed: the compiled PDF showed no visible change even though the
    # raw .tex unambiguously had e.g. a literal "line width=2.0pt" on every
    # \addplot -- a plain text substitution, not something that could be
    # second-guessed by style precedence). Fix: don't pre-constrain axis
    # size at all -- let pgfplots size each axis naturally for the
    # requested font, and let the single outer adjustbox do one uniform,
    # predictable shrink to fit \textwidth. Style keys are injected on
    # *every* \nextgroupplot (not just once at the groupplot level) so
    # they're maximally local and win over any global pgfplots style the
    # including document's preamble might set -- wrapping \input{...} in
    # {\Huge ...} from that document has no effect either way, since these
    # are explicit font switches that always beat ambient scope.
    axis_style = (
        "title style={font=\\huge},"
        "label style={font=\\normalsize},"
        "tick label style={font=\\large},"
    )
    content = content.replace(
        r"\begin{groupplot}[group style={group size=3 by 2}]",
        "\\begin{groupplot}[group style={group size=3 by 2, "
        "horizontal sep=1.6cm, vertical sep=3cm}, " + axis_style + "]")
    content = content.replace(r"\nextgroupplot[", "\\nextgroupplot[\n" + axis_style)
    content = _re.sub(r"line width=[\d.]+pt", "line width=2.2pt", content)

    legend = _tikz_line_legend(variant_colors, cfg_styles, cfg_labels)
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


def _make_grid(nrows, title):
    """Create a (nrows × 3-metric) subplot grid."""
    fig, axes = plt.subplots(
        nrows=nrows, ncols=len(METRICS),
        figsize=(14, 3.5 * nrows),
        sharex=True,
    )
    if nrows == 1:
        axes = axes[np.newaxis, :]
    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.005)
    return fig, axes


def _plot_lines(ax, groups, colors, metric, fmt):
    """
    groups : dict {key: DataFrame with columns gen, seed, <metric>}
    Draws mean ± 1-std lines on *ax* for each key, applying SMOOTH rolling mean.
    """
    for key, fdata in groups.items():
        if fdata.empty:
            continue
        pivot = fdata.pivot_table(index="gen", columns="seed", values=metric)
        if SMOOTH > 1:
            pivot = pivot.rolling(SMOOTH, min_periods=1).mean()
        mean = pivot.mean(axis=1)
        std  = pivot.std(axis=1)
        ax.plot(mean.index, mean.values, color=colors[key], linewidth=1.5)
        ax.fill_between(mean.index, mean - std, mean + std,
                        color=colors[key], alpha=0.12)
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter(fmt))
    ax.tick_params(labelsize=8)
    ax.grid(True, linewidth=0.4, alpha=0.5)


def _legend_lines(colors, labels):
    return [Line2D([0], [0], color=c, linewidth=2, label=labels[k])
            for k, c in colors.items()]


def _grid_2x3(curves, dataset_order, ylabel, fmt, xlabel,
              variant_colors, cfg_styles, cfg_labels, x_in_k=False):
    """
    One figure, 2 rows x 3 cols (one subplot per dataset in *dataset_order*),
    overlaying every curve for that dataset together. Lines only (no IQR/
    variance shading, for clarity). No Figure-level title is drawn
    (matplot2tikz doesn't export Figure-level suptitles anyway, and an
    overlapping title/x-tick collision resulted); callers build the LaTeX
    \\caption{} instead.

    curves : dict {dataset: {(variant, cfg): (x_array, center_array, lower_array, upper_array)}}
             center is plotted as the line (median where available, mean
             otherwise); lower/upper are accepted for a uniform call
             signature but no longer drawn.
    variant_colors : {variant: hex colour} -- legend row 1 (colour = variant).
    cfg_styles     : {cfg: linestyle}      -- legend row 2 (dash = cfg).
    cfg_labels     : {cfg: display label}, e.g. "$p_{xo}=0.3$" or
                     "pop=200 (iter=1000)".
    """
    fig, axes = plt.subplots(2, 3, figsize=(16, 7.2))

    for idx, dataset in enumerate(dataset_order):
        r, c = divmod(idx, 3)
        ax = axes[r, c]
        ax.set_title(dataset.replace("_", " "), fontsize=14, pad=10)

        ds_curves = curves.get(dataset, {})
        if not ds_curves:
            ax.text(0.5, 0.5, "no data", ha="center", va="center",
                     fontsize=11, color="grey", transform=ax.transAxes)
        for (variant, cfg), (x, center, lower, upper) in ds_curves.items():
            ax.plot(x, center, color=variant_colors[variant],
                     linestyle=cfg_styles.get(cfg, "-"), linewidth=2.2)

        ax.yaxis.set_major_formatter(ticker.FormatStrFormatter(fmt))
        if x_in_k:
            ax.xaxis.set_major_formatter(
                ticker.FuncFormatter(lambda v, _: f"{v/1000:.0f}K"))
        ax.tick_params(labelsize=11)
        ax.grid(True, linewidth=0.4, alpha=0.5)
        if r == 1:
            ax.set_xlabel(xlabel, fontsize=13)
        if c == 0:
            ax.set_ylabel(ylabel, fontsize=13)

    variant_handles = [
        Line2D([0], [0], color=variant_colors[v], linewidth=2.8, label=v)
        for v in variant_colors
    ]
    cfg_handles = [
        Line2D([0], [0], color="#333333", linestyle=cfg_styles[c],
               linewidth=2.4, label=cfg_labels.get(c, c))
        for c in cfg_styles
    ]
    # Pad the shorter row with invisible handles so both legend rows share
    # the same column count/width and line up cleanly instead of each being
    # independently centered at a different width.
    ncol = max(len(variant_handles), len(cfg_handles))
    pad = Line2D([0], [0], color="none", label=" ")
    variant_handles += [pad] * (ncol - len(variant_handles))
    cfg_handles += [pad] * (ncol - len(cfg_handles))

    fig.tight_layout(rect=[0, 0.17, 1, 0.97])
    fig.subplots_adjust(hspace=0.48, wspace=0.28)
    fig.legend(handles=variant_handles, loc="lower center",
               ncol=ncol, fontsize=12, framealpha=0.9,
               bbox_to_anchor=(0.5, 0.085))
    fig.legend(handles=cfg_handles, loc="lower center",
               ncol=ncol, fontsize=12, framealpha=0.9,
               bbox_to_anchor=(0.5, 0.0))
    return fig


def _select_best_by_final_value(curves, candidate_cfgs):
    """curves: {dataset: {(variant, cfg): (x, center, lower, upper)}}.
    Among the configs in *candidate_cfgs* present for each (dataset, variant),
    picks the one whose last non-NaN center value (i.e. at the final
    generation / full evaluation budget) is lowest -- used to collapse a
    multi-curve sweep (p_xo values, or budget-allocation configs) down to a
    single "best" line so panels aren't cluttered with every sweep value.
    Returns {(dataset, variant): best_cfg}.
    """
    best = {}
    for dataset, ds_curves in curves.items():
        for (variant, cfg), (x, center, lower, upper) in ds_curves.items():
            if cfg not in candidate_cfgs:
                continue
            center = np.asarray(center, dtype=float)
            valid = center[~np.isnan(center)]
            if valid.size == 0:
                continue
            final_val = valid[-1]
            key = (dataset, variant)
            if key not in best or final_val < best[key][1]:
                best[key] = (cfg, final_val)
    return {k: v[0] for k, v in best.items()}


# ── Recover full mean/std curves from an already-rendered pop_xo tikz plot,
# for datasets whose raw per-seed log is unavailable locally. The addplot
# table gives the mean line; the fill-path polygon gives, for every x, the
# upper/lower band bounds (std = half their spread). ─────────────────────────

_POPXO_TIKZ_VARIANTS = ["SLIM+2SIG", "SLIM*ABS", "SLIM*1SIG"]
_POPXO_TIKZ_METRICS  = ["train", "test", "nodes_count"]
_POPXO_TIKZ_CFG      = {"dimgray85": "baseline", "mediumseagreen7717574": "pop200",
                        "steelblue55126184": "pop500", "crimson2282628": "pop1000"}

_POPXO_PATH_RE  = _re.compile(
    r"\\path \[draw=(\w+), fill=\1, opacity=0\.12\]\s*\n(.*?);", _re.DOTALL)
_POPXO_ADDPLOT_RE = _re.compile(
    r"\\addplot \[semithick, (\w+)\]\s*\ntable \{%\s*\n(.*?)\n\};", _re.DOTALL)
_POPXO_COORD_RE = _re.compile(r"\(axis cs:([\-0-9.eE+]+),([\-0-9.eE+]+)\)")
_POPXO_TABLE_RE = _re.compile(
    r"^([\-0-9.eE+]+)\s+([\-0-9.eE+]+)\s*$", _re.MULTILINE)


def _load_pop_xo_curves_from_tikz(tex_path):
    """Returns {(variant, metric, cfg): (x_array, mean_array, std_array)}."""
    with open(tex_path, "r", encoding="utf-8") as fh:
        text = fh.read()
    blocks = text.split(r"\nextgroupplot")[1:]
    if len(blocks) != 9:
        raise ValueError(f"expected 9 groupplot blocks, got {len(blocks)} in {tex_path}")

    out = {}
    for vi, variant in enumerate(_POPXO_TIKZ_VARIANTS):
        for mi, metric in enumerate(_POPXO_TIKZ_METRICS):
            block = blocks[vi * 3 + mi]

            stds = {}
            for m in _POPXO_PATH_RE.finditer(block):
                cfg = _POPXO_TIKZ_CFG.get(m.group(1))
                if not cfg:
                    continue
                by_x = {}
                for x_str, y_str in _POPXO_COORD_RE.findall(m.group(2)):
                    by_x.setdefault(float(x_str), []).append(float(y_str))
                xs = np.array(sorted(by_x))
                std = np.array([(max(by_x[x]) - min(by_x[x])) / 2.0 for x in xs])
                stds[cfg] = (xs, std)

            means = {}
            for m in _POPXO_ADDPLOT_RE.finditer(block):
                cfg = _POPXO_TIKZ_CFG.get(m.group(1))
                if not cfg:
                    continue
                pairs = sorted((float(x), float(y))
                                for x, y in _POPXO_TABLE_RE.findall(m.group(2)))
                xs = np.array([p[0] for p in pairs])
                ys = np.array([p[1] for p in pairs])
                means[cfg] = (xs, ys)

            for cfg in _POPXO_TIKZ_CFG.values():
                if cfg not in means:
                    continue
                mx, my = means[cfg]
                sx, sy = stds.get(cfg, (mx, np.zeros_like(my)))
                std_aligned = np.interp(mx, sx, sy) if len(sx) else np.zeros_like(my)
                out[(variant, metric, cfg)] = (mx, my, std_aligned)
    return out


# ══════════════════════════════════════════════════════════════════════════════
# EXPERIMENT 0 — Head-size sweep
# ══════════════════════════════════════════════════════════════════════════════

def plot_head_size():
    print("\n── Head-size sweep ──────────────────────────────────────────────")
    log_path = os.path.join(_LOG_DIR, "results_head_size_07052026.csv")
    out_dir  = os.path.join(_OUT_ROOT, "evolution")

    HD_VALUES = ["5", "17", "25"]
    XO_VALUES = ["50", "500"]

    COLORS = {"5": "#e41a1c", "17": "#377eb8", "25": "#4daf4a"}
    LINES  = {"50": "-",      "500": "--"}
    ALPHAS = {"50": 0.9,      "500": 0.75}

    df = _load_csv(log_path)
    df["variant"] = df["algo"].str.extract(r'^(SLIM[+*]\w+)_hd')
    df["hd"]      = df["algo"].str.extract(r'_hd(\d+)_xo')
    df["xo_freq"] = df["algo"].str.extract(r'_xo(\d+)$')
    df = df[df["variant"].isin(VARIANTS)]

    for dataset in DATASETS:
        dset = df[df["dataset"] == dataset]
        if dset.empty:
            print(f"  [SKIP] {dataset} — no data")
            continue

        fig, axes = _make_grid(len(VARIANTS),
                               f"Head-size XO sweep — {dataset}")

        for row, variant in enumerate(VARIANTS):
            sub = dset[dset["variant"] == variant]
            for col, (metric, ylabel, fmt) in enumerate(METRICS):
                ax = axes[row, col]
                ax.set_title(variant, fontsize=10, pad=3)
                ax.set_ylabel(ylabel, fontsize=9)

                for hd in HD_VALUES:
                    for xo in XO_VALUES:
                        fdata = (sub[(sub["hd"] == hd) & (sub["xo_freq"] == xo)]
                                 .sort_values(["seed", "gen"]))
                        if fdata.empty:
                            continue
                        pivot = fdata.pivot_table(index="gen", columns="seed", values=metric)
                        if SMOOTH > 1:
                            pivot = pivot.rolling(SMOOTH, min_periods=1).mean()
                        mean = pivot.mean(axis=1)
                        std  = pivot.std(axis=1)
                        ax.plot(mean.index, mean.values,
                                color=COLORS[hd], linestyle=LINES[xo],
                                linewidth=1.3, alpha=ALPHAS[xo])
                        ax.fill_between(mean.index, mean - std, mean + std,
                                        color=COLORS[hd], alpha=0.10)
                ax.yaxis.set_major_formatter(ticker.FormatStrFormatter(fmt))
                ax.tick_params(labelsize=8)
                ax.grid(True, linewidth=0.4, alpha=0.5)

        for ax in axes[-1, :]:
            ax.set_xlabel("Generation", fontsize=9)

        legend_elems = ([Line2D([0], [0], color=COLORS[h], linewidth=2,
                                label=f"max_depth={h}") for h in HD_VALUES]
                        + [Line2D([0], [0], color="k", linestyle=LINES[x],
                                  linewidth=1.5, label=f"XO every {x} gen")
                           for x in XO_VALUES])
        fig.legend(handles=legend_elems, loc="upper right", fontsize=9,
                   framealpha=0.85, bbox_to_anchor=(1.0, 1.0))
        fig.tight_layout()

        _save_fig(fig, os.path.join(out_dir, f"head_size_{dataset}"))


# ══════════════════════════════════════════════════════════════════════════════
# EXPERIMENT 0b — Best head-XO config vs standard SLIM
# ══════════════════════════════════════════════════════════════════════════════

def plot_headsize_vs_slim():
    print("\n── Head-XO vs standard SLIM ─────────────────────────────────────")
    out_dir = os.path.join(_OUT_ROOT, "evolution")

    COLORS = {"hd17_xo500": "#377eb8", "standard": "#555555"}
    LABELS = {"hd17_xo500": "Head XO  hd=17, xo=500",
              "standard":   "Standard SLIM (no head XO)"}

    hs = _load_csv(os.path.join(_LOG_DIR, "results_head_size_07052026.csv"))
    hs["variant"] = hs["algo"].str.extract(r'^(SLIM[+*]\w+)_hd')
    hs["hd"]      = hs["algo"].str.extract(r'_hd(\d+)_xo')
    hs["xo_freq"] = hs["algo"].str.extract(r'_xo(\d+)$')
    hs = hs[(hs["hd"] == "17") & (hs["xo_freq"] == "500")].copy()
    hs["config"]  = "hd17_xo500"

    sc = _load_csv(os.path.join(_LOG_DIR, "results_scramble_xo_05052026.csv"))
    sc["variant"] = sc["algo"].str.extract(r'^(SLIM[+*]\w+)_head_xo')
    sc["xo_freq"] = sc["algo"].str.extract(r'_head_xo(\w+)$')
    sc = sc[sc["xo_freq"] == "None"].copy()
    sc["config"]  = "standard"

    df = pd.concat([hs, sc], ignore_index=True)
    df = df[df["variant"].isin(VARIANTS)]

    for dataset in DATASETS:
        dset = df[df["dataset"] == dataset]
        if dset.empty:
            print(f"  [SKIP] {dataset} — no data")
            continue

        fig, axes = _make_grid(len(VARIANTS),
                               f"Head XO (hd=17, xo=500) vs Standard SLIM — {dataset}")

        for row, variant in enumerate(VARIANTS):
            sub = dset[dset["variant"] == variant]
            for col, (metric, ylabel, fmt) in enumerate(METRICS):
                ax = axes[row, col]
                ax.set_title(variant, fontsize=10, pad=3)
                ax.set_ylabel(ylabel, fontsize=9)
                groups = {cfg: sub[sub["config"] == cfg].sort_values(["seed", "gen"])
                          for cfg in ("standard", "hd17_xo500")}
                _plot_lines(ax, groups, COLORS, metric, fmt)

        for ax in axes[-1, :]:
            ax.set_xlabel("Generation", fontsize=9)

        fig.legend(handles=_legend_lines(COLORS, LABELS),
                   loc="upper right", fontsize=10,
                   framealpha=0.85, bbox_to_anchor=(1.0, 1.0))
        fig.tight_layout()

        _save_fig(fig, os.path.join(out_dir, f"headsize_vs_slim_{dataset}"))


# ══════════════════════════════════════════════════════════════════════════════
# EXPERIMENT 1 — Scramble / periodic XO frequency
# ══════════════════════════════════════════════════════════════════════════════

def plot_scramble_xo():
    print("\n── Scramble XO (frequency sweep) ───────────────────────────────")
    log_path = os.path.join(_LOG_DIR, "results_scramble_xo_05052026.csv")
    out_dir  = os.path.join(_OUT_ROOT, "evolution")

    FREQS  = ["None", "10", "50", "100", "500"]
    COLORS = {"None": "#555555", "10": "#e41a1c", "50": "#ff7f00",
              "100": "#377eb8",  "500": "#4daf4a"}
    LABELS = {"None": "No XO",      "10":  "XO every 10",
              "50":  "XO every 50", "100": "XO every 100",
              "500": "XO every 500"}

    df = _load_csv(log_path)
    df["variant"] = df["algo"].str.extract(r'^(SLIM[+*]\w+)_head_xo')
    df["xo_freq"] = df["algo"].str.extract(r'_head_xo(\w+)$')
    df = df[df["variant"].isin(VARIANTS)]

    for dataset in DATASETS:
        dset = df[df["dataset"] == dataset]
        if dset.empty:
            print(f"  [SKIP] {dataset} — no data")
            continue

        fig, axes = _make_grid(len(VARIANTS), f"Scramble XO (frequency) — {dataset}")

        for row, variant in enumerate(VARIANTS):
            sub = dset[dset["variant"] == variant]
            for col, (metric, ylabel, fmt) in enumerate(METRICS):
                ax = axes[row, col]
                ax.set_title(variant, fontsize=10, pad=3)
                ax.set_ylabel(ylabel, fontsize=9)
                groups = {f: sub[sub["xo_freq"] == f].sort_values(["seed", "gen"])
                          for f in FREQS}
                _plot_lines(ax, groups, COLORS, metric, fmt)

        for ax in axes[-1, :]:
            ax.set_xlabel("Generation", fontsize=9)

        fig.legend(handles=_legend_lines(COLORS, LABELS),
                   loc="upper right", fontsize=9,
                   framealpha=0.85, bbox_to_anchor=(1.0, 1.0))
        fig.tight_layout()

        _save_fig(fig, os.path.join(out_dir, f"scramble_xo_{dataset}"))


# ══════════════════════════════════════════════════════════════════════════════
# EXPERIMENT 2 — Probabilistic XO
# ══════════════════════════════════════════════════════════════════════════════

def _prob_xo_baseline_curves(seed_max=None):
    """$p_{xo}=0.0$ is standard SLIM (no head XO) -- it is never actually
    swept by main_prob_xo.py itself (p_xo_values = [0.3, 0.5, 0.7]), so
    without this the "solid" p_xo=0.0 curve has no data and silently never
    gets drawn. Reused from the scramble_xo xo_freq=None condition, same
    source as the p_xo=0.0 baseline row in the prob_xo *table*."""
    path = os.path.join(_LOG_DIR, "results_scramble_xo_05052026.csv")
    if not os.path.exists(path):
        return pd.DataFrame()
    df = _load_csv(path)
    if seed_max is not None:
        df = df[df["seed"] < seed_max]
    df["variant"] = df["algo"].str.extract(r'^(SLIM[+*]\w+)_head_xo')
    df["xo_freq"] = df["algo"].str.extract(r'_head_xo(\w+)$')
    df = df[(df["xo_freq"] == "None") & (df["variant"].isin(VARIANTS))].copy()
    df["pxo"] = "0.0"
    return df


def plot_prob_xo(log_path=None, seed_max=None):
    print("\n── Probabilistic XO ─────────────────────────────────────────────")
    log_path = log_path or os.path.join(_LOG_DIR, "results_prob_xo_12052026.csv")
    out_dir  = os.path.join(_OUT_ROOT, "evolution")

    PXO_SWEEP = ["0.3", "0.5", "0.7"]
    # Generic baseline/hxo config names rather than one line per swept p_xo
    # value -- the sweep is collapsed to a single "best" HXO curve per
    # (dataset, variant) below, so the style/label only ever needs to
    # distinguish "no HXO" from "HXO", not which p_xo was picked (that
    # varies per panel and so can't be captured by one shared legend entry).
    CFG_STYLES = {"baseline": "-", "hxo": "--"}
    CFG_LABELS = {"baseline": "$p_{xo}=0.0$ (no HXO)",
                  "hxo": "Best HXO $p_{xo}$ (lowest median Test RMSE, final gen)"}

    df = _load_csv(log_path)
    if seed_max is not None:
        df = df[df["seed"] < seed_max]
    df["variant"] = df["algo"].str.extract(r'^(SLIM[+*]\w+)_pxo')
    df["pxo"]     = df["algo"].str.extract(r'_pxo([0-9.]+)$')
    df = df[df["variant"].isin(VARIANTS)]

    baseline = _prob_xo_baseline_curves(seed_max)
    if not baseline.empty:
        df = pd.concat([df, baseline[df.columns]], ignore_index=True, sort=False)

    def _build_curve(fdata, metric):
        pivot = fdata.pivot_table(index="gen", columns="seed", values=metric)
        if SMOOTH > 1:
            pivot = pivot.rolling(SMOOTH, min_periods=1).mean()
        med = pivot.median(axis=1)
        q25 = pivot.quantile(0.25, axis=1)
        q75 = pivot.quantile(0.75, axis=1)
        # Downsample to every 10th generation (~200 pts/curve, matching the
        # pop_xo grid's point density, which does compile): at 2000 gens x
        # many curves x 6 datasets x 3 metrics, finer strides were too much
        # for pgfplots -- pdfTeX hit "TeX capacity exceeded" inside
        # \tikzexternal@hashfct on \end{tikzpicture}.
        return (med.index.values[::10], med.values[::10],
                q25.values[::10], q75.values[::10])

    # Determine, per (dataset, variant), which HXO p_xo wins on Test RMSE at
    # the final generation -- that single choice is then reused for every
    # metric panel below so a dataset/variant shows one consistent HXO line
    # across all 3 figures (train/test/nodes_count), not a different "best"
    # p_xo per metric.
    sel_curves = {}
    for dataset in DATASETS:
        dset = df[df["dataset"] == dataset]
        if dset.empty:
            continue
        sel_curves[dataset] = {}
        for variant in VARIANTS:
            sub_v = dset[dset["variant"] == variant]
            for pxo in PXO_SWEEP:
                fdata = sub_v[sub_v["pxo"] == pxo].sort_values(["seed", "gen"])
                if fdata.empty:
                    continue
                sel_curves[dataset][(variant, pxo)] = _build_curve(fdata, "test")
    best_pxo = _select_best_by_final_value(sel_curves, set(PXO_SWEEP))

    for metric, ylabel, fmt in METRICS:
        curves = {}
        for dataset in DATASETS:
            dset = df[df["dataset"] == dataset]
            if dset.empty:
                print(f"  [SKIP] {dataset} — no data")
                continue
            curves[dataset] = {}
            for variant in VARIANTS:
                sub_v = dset[dset["variant"] == variant]
                chosen = best_pxo.get((dataset, variant))
                cfg_pxo = [("baseline", "0.0")]
                if chosen is not None:
                    cfg_pxo.append(("hxo", chosen))
                for cfg_name, pxo in cfg_pxo:
                    fdata = sub_v[sub_v["pxo"] == pxo].sort_values(["seed", "gen"])
                    if fdata.empty:
                        continue
                    curves[dataset][(variant, cfg_name)] = _build_curve(fdata, metric)

        fig = _grid_2x3(curves, DATASETS, ylabel, fmt, "Generation",
                         _VARIANT_COLORS, CFG_STYLES, CFG_LABELS)
        caption = (f"Probabilistic head crossover (max\\_depth=17): {ylabel} per generation, "
                   f"median over seeds, for each dataset and variant -- showing the no-HXO "
                   f"baseline against the best-performing HXO probability ($p_{{xo}} \\in "
                   f"\\{{0.3,0.5,0.7\\}}$, selected per dataset/variant by lowest median Test "
                   f"RMSE at the final generation).")
        _save_grid_fig(fig, os.path.join(out_dir, f"prob_xo_grid_{metric}"),
                        caption, f"fig:prob_xo_grid_{metric}",
                        _VARIANT_COLORS, CFG_STYLES, CFG_LABELS)


# ══════════════════════════════════════════════════════════════════════════════
# EXPERIMENT 3 — Population / budget allocation with XO
# ══════════════════════════════════════════════════════════════════════════════

def plot_pop_xo(prob_xo_path=None):
    print("\n── Pop/budget sweep ─────────────────────────────────────────────")
    log_pop  = os.path.join(_LOG_DIR, "results_pop_xo_15052026.csv")
    out_dir  = os.path.join(_OUT_ROOT, "evolution")

    BUDGET    = 200_000
    EVAL_STEP = 1_000
    SMOOTH_POP = 10
    EVAL_GRID = np.arange(0, BUDGET + 1, EVAL_STEP)

    # baseline:    p_xo=0.0, pop=100, iter=2000 (no HXO at all)
    # baseline_xo: p_xo=0.7, pop=100, iter=2000 (HXO added, budget unchanged)
    # pop200:      p_xo=0.7, pop=200,  iter=1000
    # pop500:      p_xo=0.7, pop=500,  iter=400
    # pop1000:     p_xo=0.7, pop=1000, iter=200
    CFG_NAMES  = ["baseline", "baseline_xo", "pop200", "pop500", "pop1000"]
    CFG_STYLES = {"baseline": "-", "baseline_xo": (0, (3, 1, 1, 1)),
                  "pop200": "--", "pop500": "-.", "pop1000": ":"}
    CFG_LABELS = {"baseline": "pop=100 (iter=2000), no HXO",
                  "baseline_xo": "pop=100 (iter=2000), $p_{xo}=0.7$",
                  "pop200": "pop=200 (iter=1000)",
                  "pop500": "pop=500 (iter=400)", "pop1000": "pop=1000 (iter=200)"}

    # --- pop_xo log ---
    dp = pd.read_csv(log_pop, header=None).rename(columns=_COLS)
    dp["seed"]    = dp["seed"].astype(int)
    dp["variant"] = dp["algo"].str.extract(r"^(SLIM[+*]\w+)_pop")
    dp["pop"]     = dp["algo"].str.extract(r"_pop(\d+)_").astype(int)
    dp["n_iter"]  = dp["algo"].str.extract(r"_iter(\d+)_").astype(int)
    dp["cfg"]     = dp["pop"].map({200: "pop200", 500: "pop500", 1000: "pop1000"})
    dp["evals"]   = dp["gen"] * dp["pop"]
    complete_mask = dp.apply(lambda r: r["gen"] == r["n_iter"], axis=1)
    complete_keys = dp[complete_mask][["algo", "dataset", "seed"]].drop_duplicates()
    dp = dp.merge(complete_keys, on=["algo", "dataset", "seed"])
    dp = dp.drop_duplicates(subset=["algo", "dataset", "seed", "gen"], keep="last")

    # --- baseline: p_xo=0.0, pop=100, iter=2000 (standard SLIM, no XO) ---
    # Never actually produced by main_pop_xo.py (p_xo_values=[0.7] only),
    # and NOT present in the prob_xo log either -- main_prob_xo.py sweeps
    # p_xo in [0.3, 0.5, 0.7], never 0.0, so the old "scan the prob_xo log
    # for _pxo0.0 lines" approach always found zero rows (the baseline/
    # solid-line curve was silently missing from every pop_xo_grid plot).
    # Reused from the scramble_xo xo_freq=None condition instead -- same
    # source as the table's and the prob_xo plot's p_xo=0.0 baseline.
    log_scramble = os.path.join(_LOG_DIR, "results_scramble_xo_05052026.csv")
    db = _load_csv(log_scramble)
    db["variant"] = db["algo"].str.extract(r"^(SLIM[+*]\w+)_head_xo")
    db["xo_freq"] = db["algo"].str.extract(r"_head_xo(\w+)$")
    db = db[(db["xo_freq"] == "None") & (db["variant"].isin(VARIANTS))].copy()
    db["pop"]   = 100
    db["cfg"]   = "baseline"
    db["evals"] = db["gen"] * 100

    # --- baseline_xo: p_xo=0.7, pop=100, iter=2000 (HXO added, same budget
    # as the no-HXO baseline above -- isolates the effect of adding HXO from
    # the effect of reallocating budget, same reasoning as the pop_xo
    # table's "with XO" baseline). Sourced from the prob_xo sweep's own
    # p_xo=0.7 condition (main_prob_xo.py always runs at pop=100, iter=2000).
    log_prob = prob_xo_path or os.path.join(_LOG_DIR, "results_prob_xo_12052026.csv")
    dxo = _load_csv(log_prob)
    dxo["variant"] = dxo["algo"].str.extract(r"^(SLIM[+*]\w+)_pxo")
    dxo["p_xo"]    = dxo["algo"].str.extract(r"_pxo([0-9.]+)$")
    dxo = dxo[(dxo["p_xo"] == "0.7") & (dxo["variant"].isin(VARIANTS))].copy()
    dxo["pop"]   = 100
    dxo["cfg"]   = "baseline_xo"
    dxo["evals"] = dxo["gen"] * 100

    df = pd.concat([dp, db, dxo], ignore_index=True, sort=False)
    df = df[df["variant"].isin(VARIANTS)]

    # Based on dp (the swept pop_xo log) alone, not the merged df -- db
    # (the baseline) now covers all 6 datasets unconditionally, so checking
    # df here would call every dataset "present" and skip the tikz-recovery
    # fallback below even for datasets whose pop200/pop500/pop1000 sweep
    # data is genuinely missing (only their baseline would end up plotted).
    present = set(dp["dataset"].unique())
    missing = [d for d in DATASETS if d not in present]

    # Datasets missing from the local raw log are recovered from the
    # already-rendered per-dataset tikz plots (built earlier from complete
    # data). Those plots only cover baseline/pop200/pop500/pop1000 at the
    # same 3 variants, so coverage is identical to the raw-log path.
    tikz_curves = {}
    if missing:
        print(f"  Recovering {missing} from existing pop_xo tikz plots in {out_dir}")
        for dataset in missing:
            tex_path = os.path.join(out_dir, f"pop_xo_{dataset}.tex")
            if not os.path.exists(tex_path):
                print(f"  [WARNING] {dataset}: {tex_path} not found, will be skipped")
                continue
            tikz_curves[dataset] = _load_pop_xo_curves_from_tikz(tex_path)

    def _resample(sub_seed, eval_col, metric):
        s = sub_seed.sort_values(eval_col)
        return np.interp(EVAL_GRID, s[eval_col].values, s[metric].values,
                         left=np.nan, right=np.nan)

    def _build_curves_for_metric(cfg_names, metric):
        curves = {}
        for dataset in DATASETS:
            dset = df[df["dataset"] == dataset]
            curves[dataset] = {}
            parsed = tikz_curves.get(dataset)

            for variant in VARIANTS:
                sub_var = dset[dset["variant"] == variant]
                for cfg_name in cfg_names:
                    # Real data first (the baseline is always real now,
                    # pulled from scramble_xo for every dataset; the swept
                    # configs are real only for datasets in `present`).
                    sub_cfg = sub_var[sub_var["cfg"] == cfg_name]
                    if not sub_cfg.empty:
                        resampled = [_resample(grp, "evals", metric)
                                     for _, grp in sub_cfg.groupby("seed")]
                        if resampled:
                            mat = np.vstack(resampled)
                            df_mat = pd.DataFrame(mat.T)
                            if SMOOTH_POP > 1:
                                df_mat = df_mat.rolling(SMOOTH_POP, min_periods=1).mean()
                            med = df_mat.median(axis=1).values
                            q25 = df_mat.quantile(0.25, axis=1).values
                            q75 = df_mat.quantile(0.75, axis=1).values
                            curves[dataset][(variant, cfg_name)] = (EVAL_GRID, med, q25, q75)
                            continue
                    # Fall back to the tikz-recovered curve (mean/std only,
                    # no quantiles -- that's what the original per-dataset
                    # plot rendered) for a dataset missing from the raw log.
                    if parsed is not None:
                        entry = parsed.get((variant, metric, cfg_name))
                        if entry is not None:
                            x, mean, std = entry
                            curves[dataset][(variant, cfg_name)] = (
                                x, mean, mean - std, mean + std)

            if not curves[dataset]:
                print(f"  [SKIP] {dataset} — no data")
        return curves

    # Collapse the 4 non-baseline configs (same-budget HXO + 3 budget
    # reallocations) down to a single "best" curve per (dataset, variant),
    # chosen on Test RMSE at the full evaluation budget -- reused across all
    # 3 metric panels so a given dataset/variant shows one consistent
    # "HXO" line everywhere rather than a different winner per metric.
    HXO_CANDIDATES = {"baseline_xo", "pop200", "pop500", "pop1000"}
    sel_curves = _build_curves_for_metric(CFG_NAMES, "test")
    best_cfg = _select_best_by_final_value(sel_curves, HXO_CANDIDATES)

    GENERIC_STYLES = {"baseline": "-", "hxo": (0, (3, 1, 1, 1))}
    GENERIC_LABELS = {
        "baseline": "pop=100 (iter=2000), no HXO",
        "hxo": "Best HXO config (lowest median Test RMSE, full budget)",
    }

    for metric, ylabel, fmt in METRICS:
        full_curves = _build_curves_for_metric(CFG_NAMES, metric)
        curves = {}
        for dataset in DATASETS:
            curves[dataset] = {}
            ds_full = full_curves.get(dataset, {})
            for variant in VARIANTS:
                base_entry = ds_full.get((variant, "baseline"))
                if base_entry is not None:
                    curves[dataset][(variant, "baseline")] = base_entry
                chosen = best_cfg.get((dataset, variant))
                if chosen is not None:
                    chosen_entry = ds_full.get((variant, chosen))
                    if chosen_entry is not None:
                        curves[dataset][(variant, "hxo")] = chosen_entry

        fig = _grid_2x3(curves, DATASETS, ylabel, fmt, "Evaluations",
                         _VARIANT_COLORS, GENERIC_STYLES, GENERIC_LABELS, x_in_k=True)
        caption = (f"Population/budget sweep (max\\_depth=17): {ylabel} as a function of "
                   f"evaluation budget, median over seeds, for each dataset and variant -- "
                   f"showing the no-HXO baseline (pop=100, iter=2000) against the "
                   f"best-performing HXO configuration (selected per dataset/variant by "
                   f"lowest median Test RMSE at the full evaluation budget, among "
                   f"$p_{{xo}}=0.7$ at the same budget or reallocated across "
                   f"pop=200/500/1000).")
        _save_grid_fig(fig, os.path.join(out_dir, f"pop_xo_grid_{metric}"),
                        caption, f"fig:pop_xo_grid_{metric}",
                        _VARIANT_COLORS, GENERIC_STYLES, GENERIC_LABELS)


# ══════════════════════════════════════════════════════════════════════════════
# RANKING-TABLE COMPANION GRIDS
#
# The prob_xo/pop_xo *ranking* tables (generate_results_table.py) collapse
# every dataset down to one median-rank-across-datasets number per
# (variant, config). These grids break that back open: one panel per
# dataset, grouped bar chart per panel (x-groups = variant, bars within a
# group = config, actual median metric value -- not rank -- as the bar
# height), so the per-dataset detail behind each ranking table is visible
# directly instead of only through its aggregate.
# ══════════════════════════════════════════════════════════════════════════════

def _hex_lighten(hexcolor, t):
    """Interpolate hexcolor toward white by fraction t in [0,1] (0=unchanged,
    1=white). Used to give each config within a variant's bar group a
    distinct shade of that variant's own colour (dark=first config in
    config_order, light=last)."""
    hexcolor = hexcolor.lstrip("#")
    r, g, b = int(hexcolor[0:2], 16), int(hexcolor[2:4], 16), int(hexcolor[4:6], 16)
    r = round(r + (255 - r) * t)
    g = round(g + (255 - g) * t)
    b = round(b + (255 - b) * t)
    return f"#{r:02x}{g:02x}{b:02x}"


def _tikz_bar_legend(variant_colors, cfg_shades, cfg_labels):
    """Two-row legend for grouped-bar grids, same layout convention as
    _tikz_line_legend: row 1 = one solid-colour square per variant (colour
    identifies the variant); row 2 = one neutral-gray square per config,
    shaded dark->light in the same order/intensity as the bars themselves
    (gray rather than variant-tinted, since one config swatch has to stand
    for that config across all 3 differently-coloured variant groups)."""
    defs = []
    variant_entries = []
    for i, variant in enumerate(variant_colors):
        hexcol = variant_colors[variant].lstrip("#").upper()
        cname = f"legendv{i}"
        defs.append(f"\\definecolor{{{cname}}}{{HTML}}{{{hexcol}}}")
        swatch = f"\\tikz{{\\fill[{cname}] (0,0) rectangle (0.3,0.3);}}"
        variant_entries.append(f"{swatch}\\,{_esc(variant)}")

    cfg_entries = []
    for i, (cfg, t) in enumerate(cfg_shades.items()):
        gray_hex = _hex_lighten("#555555", t).lstrip("#").upper()
        cname = f"legendcfg{i}"
        defs.append(f"\\definecolor{{{cname}}}{{HTML}}{{{gray_hex}}}")
        swatch = f"\\tikz{{\\fill[{cname}] (0,0) rectangle (0.3,0.3);}}"
        cfg_entries.append(f"{swatch}\\,{cfg_labels.get(cfg, _esc(cfg))}")

    ncol = max(len(variant_entries), len(cfg_entries))
    variant_entries += [""] * (ncol - len(variant_entries))
    cfg_entries += [""] * (ncol - len(cfg_entries))

    def _row(entries):
        return ("\\begin{tabular}{" + "l" * len(entries) + "}\n" +
                 " & ".join(entries) + r" \\" + "\n\\end{tabular}")

    combined = (r"\begin{tabular}{c}" + "\n" + _row(variant_entries) +
                r"\\[0.6em]" + "\n" + _row(cfg_entries) + "\n\\end{tabular}")
    legend = ("\\begin{adjustbox}{max width=\\textwidth}\n{\\LARGE\n" +
              combined + "\n}\n\\end{adjustbox}")
    return "\n".join(defs) + "\n" + legend


def _save_grid_bar_fig(fig, stem, caption, label, variant_colors, cfg_shades, cfg_labels):
    """Same groupplot cleanup / big-font injection / adjustbox wrap as
    _save_grid_fig, but for a grouped-bar grid: no forced `line width=`
    substitution (that targets \\addplot line strokes, not bar edges) and a
    _tikz_bar_legend instead of the line-style legend."""
    os.makedirs(os.path.dirname(stem), exist_ok=True)
    png_path = stem + ".png"
    tex_path = stem + ".tex"
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    tikzplotlib.save(tex_path, figure=fig, strict=False)
    plt.close(fig)

    with open(tex_path, "r", encoding="utf-8", errors="replace") as fh:
        content = fh.read()
    marker = r"\end{groupplot}"
    if marker in content:
        pre, _, _post = content.partition(marker)
        content = pre + marker + "\n\\end{tikzpicture}\n"

    axis_style = (
        "title style={font=\\huge},"
        "label style={font=\\normalsize},"
        "tick label style={font=\\large},"
    )
    content = content.replace(
        r"\begin{groupplot}[group style={group size=3 by 2}]",
        "\\begin{groupplot}[group style={group size=3 by 2, "
        "horizontal sep=1.6cm, vertical sep=3cm}, " + axis_style + "]")
    content = content.replace(r"\nextgroupplot[", "\\nextgroupplot[\n" + axis_style)

    legend = _tikz_bar_legend(variant_colors, cfg_shades, cfg_labels)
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


def _grid_box_dataset(raw, metric_col, ylabel, fmt, cfg_col, config_order,
                       config_labels=None, recovered=None, recovered_cfg_col=None,
                       recovered_base=None):
    """One figure, 2 rows x 3 cols (one subplot per dataset). Each panel is
    a grouped boxplot: x-groups = the 3 variants, one box per config
    (config_order) within a group, same left-to-right order/shading in
    every panel -- box colour = the variant's own colour, shaded dark
    (config_order[0]) to light (config_order[-1]).

    raw must have per-SEED rows (columns: dataset, variant, <cfg_col>,
    <metric_col>) -- a real box (true quartiles/whiskers/outliers) is drawn
    straight from that sample wherever at least 2 seeds are present.

    recovered (optional): covers (dataset, variant, <recovered_cfg_col>)
    combos with NO raw per-seed samples available locally -- a median+IQR
    -only snapshot (see _pop_xo_recovered_stats). For those, an
    *approximate* box is drawn instead (median, q1/q3 = median -+ IQR/2, no
    real whiskers/outliers) with a dashed edge and reduced alpha so it's
    visually distinct from a real box -- not silently passed off as one.
    Returns (fig, cfg_shades, has_recovered) -- has_recovered flags whether
    any dashed/approximate box was drawn, for the caller's caption.
    """
    fig, axes = plt.subplots(2, 3, figsize=(16, 7.2))
    n_cfg = len(config_order)
    group_w = 0.8
    box_w = group_w / n_cfg
    x_base = np.arange(len(VARIANTS))
    cfg_shades = {cfg: (i / max(n_cfg - 1, 1)) * 0.65 for i, cfg in enumerate(config_order)}
    has_recovered = False

    for idx, dataset in enumerate(DATASETS):
        r, c = divmod(idx, 3)
        ax = axes[r, c]
        ax.set_title(dataset.replace("_", " "), fontsize=14, pad=10)
        sub = raw[raw["dataset"] == dataset]
        rec_sub = recovered[recovered["dataset"] == dataset] if recovered is not None else None

        any_drawn = False
        for ci, cfg in enumerate(config_order):
            for vi, variant in enumerate(VARIANTS):
                xpos = x_base[vi] - group_w / 2 + box_w * (ci + 0.5)
                color = _hex_lighten(_VARIANT_COLORS[variant], cfg_shades[cfg])
                vals = (sub[(sub["variant"] == variant) & (sub[cfg_col] == cfg)]
                        [metric_col].dropna().to_numpy())

                if len(vals) >= 2:
                    bp = ax.boxplot([vals], positions=[xpos], widths=box_w * 0.85,
                                     patch_artist=True, showfliers=True,
                                     flierprops=dict(marker="o", markersize=2.5,
                                                      markerfacecolor=color,
                                                      markeredgecolor="black", alpha=0.7))
                    for box in bp["boxes"]:
                        box.set(facecolor=color, edgecolor="black", linewidth=0.8)
                    for part in ("medians", "whiskers", "caps"):
                        for el in bp[part]:
                            el.set(color="black", linewidth=0.8)
                    any_drawn = True
                elif rec_sub is not None and recovered_cfg_col is not None:
                    rrow = rec_sub[(rec_sub["variant"] == variant) &
                                    (rec_sub[recovered_cfg_col] == cfg)]
                    if not rrow.empty:
                        med = float(rrow[f"{recovered_base}_med"].iloc[0])
                        iqr = float(rrow[f"{recovered_base}_iqr"].iloc[0])
                        q1, q3 = med - iqr / 2, med + iqr / 2
                        stats_dict = {"med": med, "q1": q1, "q3": q3,
                                      "whislo": q1, "whishi": q3,
                                      "fliers": [], "mean": med}
                        bp = ax.bxp([stats_dict], positions=[xpos], widths=box_w * 0.85,
                                     patch_artist=True, showfliers=False)
                        for box in bp["boxes"]:
                            box.set(facecolor=color, edgecolor="black",
                                     linewidth=0.8, linestyle="--", alpha=0.75)
                        for part in ("medians", "whiskers", "caps"):
                            for el in bp[part]:
                                el.set(color="black", linewidth=0.8, linestyle="--")
                        any_drawn = True
                        has_recovered = True

        if not any_drawn:
            ax.text(0.5, 0.5, "no data", ha="center", va="center",
                     fontsize=11, color="grey", transform=ax.transAxes)

        ax.set_xlim(-0.5, len(VARIANTS) - 0.5)
        ax.set_xticks(x_base)
        ax.set_xticklabels([_VARIANT_SHORT.get(v, v) for v in VARIANTS], fontsize=10)
        ax.yaxis.set_major_formatter(ticker.FormatStrFormatter(fmt))
        ax.tick_params(labelsize=10)
        ax.grid(True, axis="y", linewidth=0.4, alpha=0.5)
        if c == 0:
            ax.set_ylabel(ylabel, fontsize=13)

    variant_handles = [
        mpatches.Patch(color=_VARIANT_COLORS[v], label=v) for v in VARIANTS
    ]
    config_labels = config_labels or {}
    cfg_handles = [
        mpatches.Patch(color=_hex_lighten("#555555", cfg_shades[cfg]),
                        label=config_labels.get(cfg, str(cfg)))
        for cfg in config_order
    ]
    ncol = max(len(variant_handles), len(cfg_handles))
    pad = mpatches.Patch(color="none", label=" ")
    variant_handles += [pad] * (ncol - len(variant_handles))
    cfg_handles += [pad] * (ncol - len(cfg_handles))

    fig.tight_layout(rect=[0, 0.17, 1, 0.97])
    fig.subplots_adjust(hspace=0.55, wspace=0.28)
    fig.legend(handles=variant_handles, loc="lower center",
               ncol=ncol, fontsize=12, framealpha=0.9,
               bbox_to_anchor=(0.5, 0.085))
    fig.legend(handles=cfg_handles, loc="lower center",
               ncol=ncol, fontsize=12, framealpha=0.9,
               bbox_to_anchor=(0.5, 0.0))
    return fig, cfg_shades, has_recovered


_VARIANT_SHORT = {"SLIM+2SIG": "+2SIG", "SLIM*ABS": "*ABS", "SLIM*1SIG": "*1SIG"}

_PROB_XO_CFG_ORDER  = ["0.0", "0.3", "0.5", "0.7"]
_PROB_XO_CFG_LABELS = {"0.0": "No HXO", "0.3": "$p_{xo}=0.3$",
                        "0.5": "$p_{xo}=0.5$", "0.7": "$p_{xo}=0.7$"}

_POP_XO_CFG_ORDER  = [("100", "2000", "0.0"), ("100", "2000", "0.7"),
                       ("200", "1000", "0.7"), ("500", "400", "0.7"),
                       ("1000", "200", "0.7")]
_POP_XO_CFG_LABELS = {
    ("100", "2000", "0.0"): "No HXO",
    ("100", "2000", "0.7"): "pop=100 (iter=2000), $p_{xo}=0.7$",
    ("200", "1000", "0.7"): "pop=200 (iter=1000)",
    ("500", "400",  "0.7"): "pop=500 (iter=400)",
    ("1000", "200", "0.7"): "pop=1000 (iter=200)",
}

_RECOVERED_NOTE = (" Dashed, semi-transparent boxes have no raw per-seed data "
                    "available locally and show an approximate box (median, "
                    "$Q1/Q3 = $ median $\\mp$ IQR/2, no real whiskers/outliers) "
                    "reconstructed from an earlier recovered median+IQR snapshot "
                    "(see main/log/\\_recovered/) rather than a true distribution.")


def _plot_prob_xo_ranking_grid(metric_col, ylabel, fmt, out_suffix, path=None, seed_max=None):
    from generate_results_table import _prob_xo_build_raw

    print(f"\n── Prob-XO ranking grid ({ylabel}) ─────────────────────────────")
    out_dir = os.path.join(_LOG_DIR, "latex", "tables")
    raw = _prob_xo_build_raw(path, seed_max)

    fig, cfg_shades, _ = _grid_box_dataset(raw, metric_col, ylabel, fmt,
                                            "p_xo", _PROB_XO_CFG_ORDER, _PROB_XO_CFG_LABELS)
    caption = (f"Probabilistic head crossover (max\\_depth=17): {ylabel} at the final "
               f"generation, per dataset and variant -- the per-seed distribution "
               f"behind Table~\\ref{{tab:prob_xo_ranking}}'s median-rank summary.")
    _save_grid_bar_fig(fig, os.path.join(out_dir, f"prob_xo_ranking_grid_{out_suffix}"),
                        caption, f"fig:prob_xo_ranking_grid_{out_suffix}",
                        _VARIANT_COLORS, cfg_shades, _PROB_XO_CFG_LABELS)


def plot_prob_xo_ranking_grid_test(path=None, seed_max=None):
    _plot_prob_xo_ranking_grid("test", "Test RMSE", "%.0f", "test", path, seed_max)


def plot_prob_xo_ranking_grid_size(path=None, seed_max=None):
    _plot_prob_xo_ranking_grid("nodes_count", "Model Size", "%.0f", "size", path, seed_max)


def plot_pop_xo_ranking_grid_test(seed_max=5, prob_xo_path=None):
    from generate_results_table import _pop_xo_build_raw, _pop_xo_recovered_stats

    print("\n── Pop-XO ranking grid (Test RMSE) ─────────────────────────────")
    out_dir = os.path.join(_LOG_DIR, "latex", "tables")
    raw = _pop_xo_build_raw(seed_max, prob_xo_path).copy()
    raw["_cfg_key"] = list(zip(raw["pop"], raw["n_iter"], raw["xo"]))

    recovered = _pop_xo_recovered_stats()
    if not recovered.empty:
        recovered = recovered[recovered["variant"].isin(VARIANTS)].copy()
        recovered["_cfg_key"] = list(zip(recovered["pop"], recovered["n_iter"], recovered["xo"]))

    fig, cfg_shades, has_recovered = _grid_box_dataset(
        raw, "test", "Test RMSE", "%.0f", "_cfg_key", _POP_XO_CFG_ORDER, _POP_XO_CFG_LABELS,
        recovered=recovered if not recovered.empty else None,
        recovered_cfg_col="_cfg_key", recovered_base="test")

    caption = (r"Population/budget sweep (max\_depth=17): Test RMSE at the final "
               r"generation, per dataset and variant -- the per-seed distribution "
               r"behind Table~\ref{tab:pop_xo_ranking}'s median-rank summary.")
    if has_recovered:
        caption += _RECOVERED_NOTE
    _save_grid_bar_fig(fig, os.path.join(out_dir, "pop_xo_ranking_grid_test"),
                        caption, "fig:pop_xo_ranking_grid_test",
                        _VARIANT_COLORS, cfg_shades, _POP_XO_CFG_LABELS)


# ══════════════════════════════════════════════════════════════════════════════
# STN PLOTS
# (imports from stn_plot.py in the same directory)
# ══════════════════════════════════════════════════════════════════════════════

def plot_stns():
    print("\n── STN plots ────────────────────────────────────────────────────")

    from stn_plot import plot_stn, _get_layout, _NODE, FSIZE

    out_root = os.path.join(_OUT_ROOT, "stns")

    STN_JOBS = [
        # (layout, node_sizes, ncols, x_attr, y_attr, models)
        ("stress",  ("tree", "node"), 3, "TreeSize", "Fitness",
         ("genotype", "hypercube", "clustering")),
        ("fitness", ("tree", "node"), 3, "TreeSize", "Fitness",
         ("genotype", "hypercube", "clustering")),
        ("bivar",   ("tree", "node"), 2, "TreeSize", "Fitness",
         ("genotype", "hypercube")),
        ("bivar",   ("tree", "node"), 1, "ClusterID", "Fitness",
         ("clustering",)),
    ]

    for benchmark in DATASETS:
        infolder  = os.path.join(_STN_ROOT, benchmark)
        outfolder = os.path.join(out_root,  benchmark)

        if not os.path.isdir(infolder):
            print(f"  [SKIP] {benchmark} — STN folder not found: {infolder}")
            continue

        print(f"\n  {benchmark}")

        for layout, node_sizes, ncols, x_attr, y_attr, models in STN_JOBS:
            pkls = sorted(f for f in os.listdir(infolder)
                          if f.endswith(".pkl") and any(m in f for m in models))
            if not pkls:
                print(f"    [SKIP] no PKL files for models={models}")
                continue

            graphs = []
            for p in pkls:
                with open(os.path.join(infolder, p), "rb") as fh:
                    d = pickle.load(fh)
                    if any(sv in d["alg"] for sv in _SAFE_VARIANTS):
                        graphs.append(d)

            if not graphs:
                all_algs = []
                for p in pkls:
                    with open(os.path.join(infolder, p), "rb") as fh:
                        all_algs.append(pickle.load(fh)["alg"])
                print(f"    [SKIP] no graphs matched for layout={layout}")
                print(f"           alg names in pkl files: {sorted(set(all_algs))}")
                print(f"           looking for (sanitized): {_SAFE_VARIANTS}")
                continue

            # global scaling limits
            all_fit, all_tree, all_count, all_edge = [], [], [], []
            all_x, all_y = [], []
            for d in graphs:
                G = d["G"]
                all_fit.extend(nx.get_node_attributes(G, "Fitness").values())
                all_tree.extend(nx.get_node_attributes(G, "TreeSize").values())
                all_count.extend(nx.get_node_attributes(G, "Count").values())
                all_edge.extend(nx.get_edge_attributes(G, "Count").values() or [1])
                if layout == "bivar":
                    all_x.extend(nx.get_node_attributes(G, x_attr).values())
                    all_y.extend(nx.get_node_attributes(G, y_attr).values())

            tree_range  = (min(all_tree),  max(all_tree))
            count_range = (min(all_count), max(all_count))
            edge_range  = (min(all_edge),  max(all_edge))
            x_limits    = (min(all_x), max(all_x)) if all_x else None
            y_limits    = (min(all_y), max(all_y)) if all_y else None

            # compute layouts once, reuse across node_size variants
            pos_list = [_get_layout(d["G"], layout, x_attr=x_attr, y_attr=y_attr)
                        for d in graphs]

            n     = len(graphs)
            ncols = min(ncols, n)
            nrows = (n + ncols - 1) // ncols
            w     = 4.5 * ncols + 1.8
            h     = 4.2 * nrows + 0.6

            model_tag = "" if len(models) == 3 else "_" + "+".join(models)

            for node_size in node_sizes:
                size_range = tree_range if node_size == "tree" else count_range
                attr       = "TreeSize" if node_size == "tree" else "Count"

                fig, axes = plt.subplots(nrows, ncols, figsize=(w, h), squeeze=False)

                for idx, (d, pos) in enumerate(zip(graphs, pos_list)):
                    r, c = divmod(idx, ncols)
                    plot_stn(axes[r][c], d["G"], d["model"], d["alg"],
                             layout=layout, node_size_attr=attr,
                             size_range=size_range, edge_range=edge_range,
                             x_attr=x_attr, y_attr=y_attr,
                             x_limits=x_limits, y_limits=y_limits,
                             pos=pos)

                for idx in range(n, nrows * ncols):
                    r, c = divmod(idx, ncols)
                    axes[r][c].set_visible(False)

                legend_handles = [
                    mpatches.Patch(color=_NODE["Start"][0],  label="Start"),
                    mpatches.Patch(color=_NODE["Medium"][0], label="Medium", alpha=0.45),
                    mpatches.Patch(color=_NODE["End"][0],    label="End"),
                    mpatches.Patch(color=_NODE["Best"][0],   label="Best"),
                ]
                fig.legend(handles=legend_handles, loc="center right",
                           fontsize=FSIZE, framealpha=0.9,
                           bbox_to_anchor=(1.0, 0.5))
                fig.suptitle(
                    f"STN — {benchmark}  |  layout={layout}  node={node_size}",
                    fontsize=FSIZE + 1, fontweight="bold")
                fig.tight_layout(rect=[0, 0, 0.88, 0.97])

                stem = os.path.join(
                    outfolder,
                    f"{benchmark}_{layout}{model_tag}_{node_size}_stn"
                )
                _save_fig(fig, stem)


# ══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    os.makedirs(_OUT_ROOT, exist_ok=True)

    plot_head_size()
    plot_headsize_vs_slim()
    plot_scramble_xo()
    plot_prob_xo()
    plot_pop_xo()
    plot_prob_xo_ranking_grid_test()
    plot_prob_xo_ranking_grid_size()
    plot_pop_xo_ranking_grid_test()
    plot_stns()

    print(f"\nAll figures written to: {_OUT_ROOT}")
