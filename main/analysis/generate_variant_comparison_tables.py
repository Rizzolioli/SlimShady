"""
generate_variant_comparison_tables.py
======================================
Pairwise statistical comparisons between SLIM variants, one table per
head-XO experiment (prob_xo, pop_xo, op_stats, decay_xo).

For each experiment, at the final generation, per dataset (and per sweep
config where applicable — p_xo for prob_xo, pop/iter budget for pop_xo),
every pair of variants is compared with a two-sided Mann-Whitney U test
(same convention as generate_decay_xo_tables.py) on test RMSE and model
size (node count).

Output: main/log/latex/tables/
    <experiment>_variant_tests.csv
    <experiment>_variant_tests.tex
"""

import os
import re
import json
import math
import pandas as pd
from scipy import stats

_HERE = os.path.dirname(os.path.abspath(__file__))
_LOG  = os.path.join(_HERE, "..", "log")
_OUT  = os.path.join(_LOG, "latex", "tables")
os.makedirs(_OUT, exist_ok=True)

_ALPHA = 0.05

_COLS8 = {0: "algo", 1: "run_id", 2: "dataset", 3: "seed", 4: "gen",
          5: "train", 6: "timing", 7: "nodes", 8: "test", 9: "nodes_count", 10: "log"}
_COLS9 = {0: "algo", 1: "run_id", 2: "dataset", 3: "seed", 4: "gen",
          5: "train", 6: "timing", 7: "nodes", 8: "test", 9: "nodes_count",
          10: "inflate_n", 11: "inflate_improved", 12: "deflate_n", 13: "deflate_improved",
          14: "xo_n", 15: "xo_improved", 16: "log_level"}

_METRICS = [("test", "Test RMSE"), ("nodes_count", "Model Size")]


def _last_gen(df):
    last = (df.groupby(["algo", "dataset", "seed"])["gen"]
              .max().reset_index().rename(columns={"gen": "last_gen"}))
    df = df.merge(last, on=["algo", "dataset", "seed"])
    return df[df["gen"] == df["last_gen"]].copy()


def _pairwise(df, variants, group_cols):
    """Pairwise Mann-Whitney U across *variants* within each
    (dataset, *group_cols) group. Returns a long-format DataFrame."""
    rows = []
    keys = ["dataset"] + group_cols
    for key, g in df.groupby(keys):
        key_t = key if isinstance(key, tuple) else (key,)
        keyd = dict(zip(keys, key_t))
        for i, va in enumerate(variants):
            for vb in variants[i + 1:]:
                a = g[g["variant"] == va]
                b = g[g["variant"] == vb]
                if a.empty or b.empty:
                    continue
                for metric, _ in _METRICS:
                    av = a[metric].dropna()
                    bv = b[metric].dropna()
                    if len(av) < 2 or len(bv) < 2:
                        continue
                    try:
                        _, p = stats.mannwhitneyu(av, bv, alternative="two-sided")
                    except ValueError:
                        p = float("nan")
                    rows.append({
                        **keyd,
                        "variant_a": va, "variant_b": vb, "metric": metric,
                        "median_a": round(av.median(), 4),
                        "median_b": round(bv.median(), 4),
                        "n_a": len(av), "n_b": len(bv),
                        "p": round(p, 4) if not math.isnan(p) else float("nan"),
                        "significant": (not math.isnan(p)) and p < _ALPHA,
                        "source": "raw_mannwhitney",
                        "test": "Mann-Whitney U",
                    })
    return pd.DataFrame(rows)


# ── Recover (mean, std) from an already-rendered tikz plot, for datasets
# whose raw per-seed log is unavailable locally. Approximate: only the
# final-budget (evals=200000) point of the mean+/-std band is recoverable,
# so pairs are compared with Welch's t-test (needs mean/std/n, not raw
# samples) rather than the exact Mann-Whitney U used everywhere else. ──────

_TIKZ_VARIANTS = ["SLIM+2SIG", "SLIM*ABS", "SLIM*1SIG"]
_TIKZ_METRICS  = ["train", "test", "nodes_count"]
_TIKZ_CFG_POP  = {"baseline": "100", "pop200": "200", "pop500": "500", "pop1000": "1000"}
_TIKZ_COLOR_TO_CFG = {
    "dimgray85": "baseline",
    "mediumseagreen7717574": "pop200",
    "steelblue55126184": "pop500",
    "crimson2282628": "pop1000",
}
_TIKZ_FINAL_X = 200000

_PATH_RE = re.compile(r"\\path \[draw=(\w+), fill=\1, opacity=0\.12\]\s*\n(.*?);", re.DOTALL)
_ADDPLOT_RE = re.compile(r"\\addplot \[semithick, (\w+)\]\s*\ntable \{%\s*\n(.*?)\n\};", re.DOTALL)
_COORD_RE = re.compile(r"\(axis cs:([\-0-9.]+),([\-0-9.eE+]+)\)")
_TABLE_COORD_RE = re.compile(r"^([\-0-9.]+)\s+([\-0-9.eE+]+)\s*$", re.MULTILINE)


def _tikz_mean_at_final(body):
    for x_str, y_str in _TABLE_COORD_RE.findall(body):
        if abs(float(x_str) - _TIKZ_FINAL_X) < 1:
            return float(y_str)
    return None


def _tikz_std_at_final(body):
    ys = [float(y) for x, y in _COORD_RE.findall(body) if abs(float(x) - _TIKZ_FINAL_X) < 1]
    if len(ys) < 2:
        return None
    return (max(ys) - min(ys)) / 2.0


def _parse_pop_xo_tikz(tex_path):
    """Recover {(variant, metric, cfg): (mean, std)} from a pop_xo_<dataset>.tex
    file produced by generate_report_figs.py::plot_pop_xo."""
    with open(tex_path, "r", encoding="utf-8") as fh:
        text = fh.read()
    blocks = text.split(r"\nextgroupplot")[1:]
    if len(blocks) != 9:
        raise ValueError(f"expected 9 groupplot blocks, got {len(blocks)} in {tex_path}")

    out = {}
    for vi, variant in enumerate(_TIKZ_VARIANTS):
        for mi, metric in enumerate(_TIKZ_METRICS):
            block = blocks[vi * 3 + mi]
            stds = {}
            for m in _PATH_RE.finditer(block):
                cfg = _TIKZ_COLOR_TO_CFG.get(m.group(1))
                if cfg:
                    stds[cfg] = _tikz_std_at_final(m.group(2))
            means = {}
            for m in _ADDPLOT_RE.finditer(block):
                cfg = _TIKZ_COLOR_TO_CFG.get(m.group(1))
                if cfg:
                    means[cfg] = _tikz_mean_at_final(m.group(2))
            for cfg in _TIKZ_CFG_POP:
                out[(variant, metric, cfg)] = (means.get(cfg), stds.get(cfg))
    return out


def _welch_p(mean_a, std_a, n_a, mean_b, std_b, n_b):
    if None in (mean_a, std_a, mean_b, std_b) or std_a == 0 and std_b == 0:
        return float("nan")
    se2_a = (std_a ** 2) / n_a
    se2_b = (std_b ** 2) / n_b
    se = math.sqrt(se2_a + se2_b)
    if se == 0:
        return float("nan")
    t = (mean_a - mean_b) / se
    denom = (se2_a ** 2) / (n_a - 1) + (se2_b ** 2) / (n_b - 1)
    dof = (se2_a + se2_b) ** 2 / denom if denom > 0 else n_a + n_b - 2
    p = 2 * stats.t.sf(abs(t), dof)
    return p


def pairwise_from_pop_xo_tikz(evolution_dir, datasets, n_seeds=5):
    """Welch's t-test pairwise variant comparison recovered from existing
    pop_xo tikz plots, for datasets whose raw log is unavailable locally."""
    rows = []
    for ds in datasets:
        tex_path = os.path.join(evolution_dir, f"pop_xo_{ds}.tex")
        if not os.path.exists(tex_path):
            print(f"  [SKIP] {ds}: {tex_path} not found")
            continue
        parsed = _parse_pop_xo_tikz(tex_path)
        for cfg, pop_val in _TIKZ_CFG_POP.items():
            for i, va in enumerate(_TIKZ_VARIANTS):
                for vb in _TIKZ_VARIANTS[i + 1:]:
                    for metric in ("test", "nodes_count"):
                        mean_a, std_a = parsed[(va, metric, cfg)]
                        mean_b, std_b = parsed[(vb, metric, cfg)]
                        p = _welch_p(mean_a, std_a, n_seeds, mean_b, std_b, n_seeds)
                        rows.append({
                            "dataset": ds, "pop": pop_val,
                            "variant_a": va, "variant_b": vb, "metric": metric,
                            "median_a": round(mean_a, 4) if mean_a is not None else float("nan"),
                            "median_b": round(mean_b, 4) if mean_b is not None else float("nan"),
                            "n_a": n_seeds, "n_b": n_seeds,
                            "p": round(p, 4) if not math.isnan(p) else float("nan"),
                            "significant": (not math.isnan(p)) and p < _ALPHA,
                            "source": "tikz_welch_ttest_approx",
                            "test": "Welch t-test (mean/std read off plot curve)",
                        })
    return pd.DataFrame(rows)


def _to_latex(df, caption, label, group_cols):
    metric_names = dict(_METRICS)
    has_source = "source" in df.columns and df["source"].nunique() > 1
    col_spec = "ll" + "l" * len(group_cols) + "llrrl" + ("l" if has_source else "")
    group_head = " & ".join(c.replace("_", " ").title() for c in group_cols)
    header = (r"Dataset & " + (group_head + " & " if group_head else "") +
              r"Variant A vs. B & Metric & Median A & Median B & $p$" +
              (r" & Test" if has_source else "") + r" \\")

    lines = [
        r"\begin{longtable}{" + col_spec + "}",
        r"\caption{" + caption + r"} \label{" + label + r"} \\",
        r"\toprule", header, r"\midrule", r"\endfirsthead",
        r"\toprule", header, r"\midrule", r"\endhead",
        r"\bottomrule", r"\endfoot",
    ]

    sort_cols = ["dataset"] + group_cols + ["variant_a", "variant_b", "metric"]
    prev_ds = None
    for _, row in df.sort_values(sort_cols).iterrows():
        ds = row["dataset"] if row["dataset"] != prev_ds else ""
        if prev_ds is not None and row["dataset"] != prev_ds:
            lines.append(r"\midrule")
        prev_ds = row["dataset"]

        cfg_cells = " & ".join(str(row[c]) for c in group_cols)
        vs = f"{row['variant_a']} vs {row['variant_b']}"
        metric_lbl = metric_names.get(row["metric"], row["metric"])
        p_str = "---" if pd.isna(row["p"]) else f"{row['p']:.4f}"
        if row.get("significant"):
            p_str = r"\textbf{" + p_str + "}"

        cells = f"{ds} & "
        if cfg_cells:
            cells += f"{cfg_cells} & "
        cells += (f"{vs} & {metric_lbl} & {row['median_a']:.4f} & "
                  f"{row['median_b']:.4f} & {p_str}")
        if has_source:
            short = "MWU (raw)" if row.get("source") == "raw_mannwhitney" else "Welch (plot est.)"
            cells += f" & {short}"
        cells += r" \\"
        lines.append(cells)

    lines.append(r"\end{longtable}")
    return "\n".join(lines)


def _save(df, name, caption, label, group_cols):
    csv_path = os.path.join(_OUT, f"{name}_variant_tests.csv")
    df.to_csv(csv_path, index=False)
    print(f"  CSV  -> {csv_path}")

    tex_path = os.path.join(_OUT, f"{name}_variant_tests.tex")
    with open(tex_path, "w", encoding="utf-8") as fh:
        fh.write(_to_latex(df, caption, label, group_cols))
    print(f"  TEX  -> {tex_path}")


# ══════════════════════════════════════════════════════════════════════════════
# EXP 1 — Probabilistic XO (5 variants x 3 p_xo values)
# ══════════════════════════════════════════════════════════════════════════════

def compare_prob_xo(path, seed_max=5):
    print("\n-- Probabilistic XO: pairwise variant comparisons")
    df = pd.read_csv(path, header=None).rename(columns=_COLS8)
    df["seed"] = df["seed"].astype(int)
    if seed_max is not None:
        df = df[df["seed"] < seed_max]
    df = _last_gen(df)
    df["variant"] = df["algo"].str.extract(r"^(SLIM[+*]\w+)_pxo")
    df["p_xo"]    = df["algo"].str.extract(r"_pxo([0-9.]+)$")

    variants = sorted(df["variant"].dropna().unique())
    result = _pairwise(df, variants, ["p_xo"])
    _save(result, "prob_xo",
          caption=f"Probabilistic XO ({seed_max} seeds): pairwise Mann-Whitney U "
                  r"test on test RMSE and model size at final generation. "
                  r"$p<0.05$ in bold.",
          label="tab:prob_xo_variant_tests",
          group_cols=["p_xo"])
    return result


# ══════════════════════════════════════════════════════════════════════════════
# EXP 2 — Population / budget sweep (5 variants x 3 pop/iter configs)
# ══════════════════════════════════════════════════════════════════════════════

def compare_pop_xo(path=None, seed_max=5, evolution_dir=None, recover_from_tikz=True):
    print("\n-- Pop/budget sweep: pairwise variant comparisons")
    path = path or os.path.join(_LOG, "results_pop_xo_15052026.csv")
    df = pd.read_csv(path, header=None).rename(columns=_COLS8)
    df["seed"] = df["seed"].astype(int)
    if seed_max is not None:
        df = df[df["seed"] < seed_max]
    df = _last_gen(df)
    df["variant"] = df["algo"].str.extract(r"^(SLIM[+*]\w+)_pop")
    df["pop"]     = df["algo"].str.extract(r"_pop(\d+)_")

    present = sorted(df["dataset"].unique())
    expected = ["toxicity", "concrete", "instanbul", "ppb",
                "resid_build_sale_price", "energy"]
    missing = [d for d in expected if d not in present]

    variants = sorted(df["variant"].dropna().unique())
    raw_result = _pairwise(df, variants, ["pop"])

    tikz_result = pd.DataFrame()
    if missing and recover_from_tikz:
        evolution_dir = evolution_dir or os.path.join(_LOG, "latex", "evolution")
        print(f"  Recovering {missing} from existing pop_xo tikz plots in {evolution_dir}")
        tikz_result = pairwise_from_pop_xo_tikz(evolution_dir, missing, n_seeds=seed_max or 5)
        still_missing = [d for d in missing
                          if tikz_result.empty or d not in tikz_result["dataset"].unique()]
        if still_missing:
            print(f"  [WARNING] still missing (no tikz plot found either): {still_missing}")

    result = pd.concat([raw_result, tikz_result], ignore_index=True, sort=False)

    note = (" Rows marked 'Welch (plot est.)' are recovered from the already-"
            "rendered convergence plots (mean/std at the final evaluation "
            "budget only, 3 variants), not the raw per-seed log — used only "
            "for the 4 datasets whose raw log is unavailable on this machine."
            if not tikz_result.empty else "")
    _save(result, "pop_xo",
          caption=f"Population/budget sweep ({seed_max} seeds): pairwise "
                  r"significance test on test RMSE and model size at "
                  r"final generation. $p<0.05$ in bold." + note,
          label="tab:pop_xo_variant_tests",
          group_cols=["pop"])
    return result, [d for d in missing if tikz_result.empty or
                     d not in tikz_result["dataset"].unique()]


# ══════════════════════════════════════════════════════════════════════════════
# EXP 3 — Operator stats (3 variants, fixed config)
# ══════════════════════════════════════════════════════════════════════════════

def compare_op_stats(path=None, seed_max=5):
    print("\n-- Operator stats: pairwise variant comparisons")
    path = path or os.path.join(_LOG, "results_op_stats_19062026.csv")
    df = pd.read_csv(path, header=None).rename(columns=_COLS9)
    df["seed"] = df["seed"].astype(int)
    if seed_max is not None:
        df = df[df["seed"] < seed_max]
    df = _last_gen(df)
    df["variant"] = df["algo"].str.extract(r"^(SLIM[+*]\w+)_pop")

    variants = sorted(df["variant"].dropna().unique())
    result = _pairwise(df, variants, [])
    _save(result, "op_stats",
          caption=f"Operator improvement-rate experiment ({seed_max} seeds, "
                  r"p\_xo=0.7): pairwise Mann-Whitney U test on test RMSE and "
                  r"model size at final generation. $p<0.05$ in bold.",
          label="tab:op_stats_variant_tests",
          group_cols=[])
    return result


# ══════════════════════════════════════════════════════════════════════════════
# EXP 4 — Decay XO (3 variants, fixed config)
# ══════════════════════════════════════════════════════════════════════════════

def compare_decay_xo(path=None, seed_max=5):
    print("\n-- Decay XO: pairwise variant comparisons")
    path = path or os.path.join(_LOG, "results_decay_xo_22062026.csv")
    df = pd.read_csv(path, header=None).rename(columns=_COLS9)
    df["seed"] = df["seed"].astype(int)
    if seed_max is not None:
        df = df[df["seed"] < seed_max]
    df = _last_gen(df)
    df["variant"] = df["algo"].str.extract(r"^(SLIM[+*]\w+)_pop")

    variants = sorted(df["variant"].dropna().unique())
    result = _pairwise(df, variants, [])
    _save(result, "decay_xo",
          caption=f"Cosine\\textsuperscript{{2}} decay schedule ({seed_max} seeds): "
                  r"pairwise Mann-Whitney U test on test RMSE and model size at "
                  r"final generation. $p<0.05$ in bold.",
          label="tab:decay_xo_variant_tests",
          group_cols=[])
    return result


# ── ENTRY POINT ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    prob_xo_path = (sys.argv[1] if len(sys.argv) > 1
                     else os.path.join(_LOG, "results_prob_xo_12052026.csv"))

    compare_prob_xo(prob_xo_path, seed_max=5)
    compare_pop_xo(seed_max=5)
    compare_op_stats(seed_max=5)
    compare_decay_xo(seed_max=5)

    print(f"\nAll variant-comparison tables written to {_OUT}")
