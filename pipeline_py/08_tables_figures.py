# Step 08: every table, figure and number the manuscript takes from the benchmark, so that none of them is
# transcribed by hand.
# Stages (python 08_tables_figures.py <stage>, default all):
#   sweep        the simulation sweep (step 07's merged results): the top sets, Table 3, Supplementary Tables S1
#                and S2 (HS_B), Figure 2, the HS_B supplementary figure (S1) and the supplementary figure of the
#                sensitivity against the observed FDR and against the cohort-specific genes called,
#                under HS_A and HS_B (S2)
#   application  the real data (step 05's methods): interferon recovery, the methods' agreement, Figure 3, Figure 4
#   all          both, and the manuscript's numbers
# What the sweep stage computes:
#   - the MCC of a method at a configuration, from its counts summed over the cell types and the replicates, as every
#     other measure: what the figures, Table 3, the supplementary tables and every number give
#   - the TOP SET at every level of every axis: the best method, the one with the highest of those MCCs, and every
#     method, the merged analysis included, whose paired two-sided t-test against the best, on the MCC of each
#     replicate, has a Holm-adjusted p of at least 0.05, Holm over the k - 1 comparisons. Paired, because the methods
#     are scored on the same generated data, so the marginal SE in the mcc files overstates the uncertainty of a
#     difference between two methods.
#   - Table 3: per axis the best achievable range and the widest gap between methods, rows in the order of Figure 2's
#     panels, which is the reorder statistic, lowest first: the lowest rank correlation between a level's ordering of
#     the methods and the base ordering.
#   - Supplementary Table S1: the base configuration method by method, and every level of every axis.
# What the application stage computes:
#   - interferon recovery: per method and cell type, the HALLMARK_INTERFERON_ALPHA_RESPONSE genes called at
#     BH < 0.05 among those the cell type tested (Liberzon et al. 2015, pre-registered)
#   - the methods' agreement: Spearman correlation between their ranked gene lists per cell type, averaged over the
#     cell types, and the Jaccard overlap of their significant sets, both drawn in Figure 4 and quoted in the text
#   - Kendall's W of the methods' orderings by interferon detections across the cell types
# Usage: python 08_tables_figures.py [sweep|application|all] [--install]
#        (ATLAS_RUN=<folder of 02_integration.py>, default 02_integration; SIM_DIR=<step 07's folder>, default
#        simulation; METHODS_DIR=<step 05's folder>, default 05_meta_methods; STEP08_DIR=<output folder>, default
#        08_tables_figures, for example 08_tables_figures_pilot for a pilot, which --install refuses;
#        --install also copies the figures into manuscript/figures/, the tables into results/tables/ and
#        manuscript_numbers.tex into manuscript/ of REPO_ROOT, where the manuscript reads them)
# Input, under $PIPELINE_OUT/py/joint/<ATLAS_RUN>/:
#   07_simulation/<SIM_DIR>/{mcc,sim_results}_kcohort_<tag>.tsv, <METHODS_DIR>/methods.tsv.gz,
#   joint.h5ad (step 02), 03_annotation/cells_manual_annotation.tsv.gz,
#   06_simulation_parameters/{splatpop_similarity,real_data_properties_lupus,celltype_structure_lupus}.tsv;
#   and pipeline_py/reference/h.all.v2025.1.Hs.symbols.gmt, inputs/configurations.tsv,
#   inputs/GSE135779_paediatric_samples.tsv
# Output: $PIPELINE_OUT/py/joint/<ATLAS_RUN>/<STEP08_DIR>/
#   figures/fig2_simulation.pdf, fig3_blood_k5.pdf, fig4_concordance.pdf, figS_hsb_simulation.pdf (S1),
#   figS_base_sensitivity.pdf (S2)
#   tables/table3_axiseffect.tex, Supplementary_Table_S1.xlsx, Supplementary_Table_S2.xlsx (HS_B), topsets_hsb.tsv
#   manuscript_numbers.tex, manuscript_numbers.tsv   every number the manuscript quotes, as LaTeX macros and as a table
#   topsets.tsv, application_ifn_counts.tsv, application_agreement.tsv   the numbers behind the tables and figures
import contextlib
import os
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402
from matplotlib.patches import PathPatch  # noqa: E402
from matplotlib.path import Path as MplPath  # noqa: E402
from scipy.cluster.hierarchy import linkage  # noqa: E402
from scipy.spatial.distance import squareform  # noqa: E402
from scipy.stats import rankdata, ttest_rel  # noqa: E402
from statsmodels.stats.multitest import multipletests  # noqa: E402

from config import EXCLUDED_LABELS, OUT_ROOT, PIPELINE_DIR, REPO, log
from confint import agresti_coull, mcc_delta  # noqa: E402  (lib/, put on the path by config)

RUN = OUT_ROOT / "joint" / os.environ.get("ATLAS_RUN", "02_integration")
SWEEP = RUN / "07_simulation" / (os.environ.get("SIM_DIR", "") or "simulation")
METHODS_FILE = RUN / (os.environ.get("METHODS_DIR", "") or "05_meta_methods") / "methods.tsv.gz"   # step 05's output
GMT = PIPELINE_DIR / "reference" / "h.all.v2025.1.Hs.symbols.gmt"
IFN_SET = "HALLMARK_INTERFERON_ALPHA_RESPONSE"
OUT_NAME = os.environ.get("STEP08_DIR", "") or "08_tables_figures"   # 08_tables_figures_pilot for a pilot sweep
OUT = RUN / OUT_NAME
PADJ = 0.05

# ---- house style ------------------------------------------------------------------------------------------------
# Helvetica is not in the image; Nimbus Sans has its metrics and is used in its place.
DPI = 450
BASE_SIZE = 7              # pt
LABEL_SIZE = 8             # panel letters, bold lower case
MIN_SIZE = 6               # pt, the minimum size of any text (secondary text, BASE_SIZE - 1)
# Figures 2 to 4 are drawn at the size they have in the manuscript's PDF and included there at 100%, in TeX points
# (1/72.27 inch): the text width of the OUP template and each figure's height on its page.
MAIN_TEXTWIDTH_PT = 526.376
FIG2_PT = (MAIN_TEXTWIDTH_PT, 579.385)
FIG3_PT = (MAIN_TEXTWIDTH_PT, 267.408)
FIG4_PT = (MAIN_TEXTWIDTH_PT, 505.105)
HEATMAP_LOW, HEATMAP_HIGH = "#FFFFFF", "#0072B2"
DIVERGING_LOW = "#B2182B"
# twelve distinct hues, one per method, chosen and validated for print and for colour vision deficiency; the merged
# analysis has no family and is black
METHOD_COLORS = {
    "REM": "#337f2c", "FEM": "#5294f6", "AWFisher": "#9e21f8", "maxP": "#087aaf", "minP": "#bb533c",
    "logit": "#89195f", "wStouffer": "#30a39a", "Stouffer": "#a256a1", "Fisher": "#fc587f",
    "PR": "#a58e27", "SR": "#793e0d", "rOP": "#4338ae"}   # PR and SR: rank product and rank sum
MERGED = "Merged"          # shown name of the merged analysis; "merged" in the pipeline's files
METHOD_COLORS[MERGED] = "black"
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Nimbus Sans", "Arial", "DejaVu Sans"],
    "font.size": BASE_SIZE, "axes.labelsize": BASE_SIZE, "axes.titlesize": BASE_SIZE,
    "xtick.labelsize": BASE_SIZE, "ytick.labelsize": BASE_SIZE, "legend.fontsize": BASE_SIZE - 1,
    "axes.linewidth": 0.3, "xtick.major.width": 0.3, "ytick.major.width": 0.3,
    "xtick.major.size": 1.5, "ytick.major.size": 1.5, "pdf.fonttype": 42, "savefig.dpi": DPI})
SEQ_CMAP = LinearSegmentedColormap.from_list("count", [HEATMAP_LOW, HEATMAP_HIGH])
DIV_CMAP = LinearSegmentedColormap.from_list("rho", [DIVERGING_LOW, "#FFFFFF", HEATMAP_HIGH])

# ---- the axes: one definition, for the tables and for Figure 2 --------------------------------------------------
# The axes and their levels come from inputs/configurations.tsv: every configuration with an axis name runs at that
# axis's level, and the base configuration (axis "base", tag BASE_TAG) is every axis's base level. A configuration
# without an axis would be in no table or figure. Here only how each axis is shown: its x label and panel title, the
# row label in Table 3 and its base level; Figure 2 places the levels at equal spacing in their numeric order. Twelve
# axes.
BASE_TAG = "cs25"
AXIS_STYLE = {
    "median effect size": dict(xlab="|log$_2$FC|", title="Median effect size |log$_2$FC|", panel="Median effect size",
                               tab=r"Median effect size $|\log_2\text{FC}|$", base="1"),
    "donors per cohort": dict(xlab="donors", title="Donors per cohort", tab="Donors per cohort", base="50",
                              dfrac=0.78, labgap=0.06),
    "cells per donor": dict(xlab="cells", title="Cells per donor", tab="Cells per donor", base="4000"),
    "sequencing depth": dict(xlab="UMIs per cell", title="Sequencing depth", tab="Sequencing depth", base="4000"),
    "number of cohorts": dict(xlab="k", title="Number of cohorts", tab="Number of cohorts", base="5"),
    "proportion of DE genes": dict(xlab="DE genes / all genes", title="Proportion of DE genes",
                                   tab="Proportion of DE genes", base="0.05"),
    "between-cohort heterogeneity": dict(xlab="τ (log$_2$ scale)", title="Between-cohort heterogeneity (τ)",
                                         panel="Between-cohort heterogeneity",
                                         tab=r"Between-cohort heterogeneity ($\tau$)", base="0.25"),
    "cohort-size imbalance": dict(xlab="largest:smallest", title="Cohort-size imbalance", tab="Cohort-size imbalance",
                                  base="1:1"),
    "batch effect": dict(xlab="SD (log$_2$ scale)", title="Batch effect", tab="Batch effect", base="0.5"),
    "proportion of cohort-specific genes": dict(xlab="cohort-specific genes / affected genes",
                                                title="Proportion of cohort-specific genes",
                                                tab="Proportion of cohort-specific genes", base="0.25"),
    "case-control imbalance": dict(xlab="proportion of cases in the cohorts", title="Case-control imbalance",
                                   tab="Case-control imbalance", base="0.6"),
    "between-donor SD": dict(xlab="SD (log$_2$ scale)", title="Between-donor SD",
                             tab="Between-donor SD", base="0.30"),
}
# The keys are the parameter names of configurations.tsv's axis column; the names above are the reader's. title names
# the axis in the tables (the Axis column of Supplementary Tables S1 and S2) and panel, where given, on the figures;
# the figures follow one rule: the panel title names the parameter, the x label says how its levels
# are measured and never repeats the title. One axis shows its levels differently from how configurations.tsv keys
# them (show_level):
#   case-control imbalance  keyed by the case proportion of the cohort with most cases, shown as the range of the
#                           cohorts' case proportions, symmetric about 0.5 (the totals of cases and controls stay
#                           equal): 0.6 is shown as 0.4 to 0.6 in the tables and 0.4–0.6 in the figures, 0.5 as 0.5


def show_level(axis, level, figure=False):
    """A level as a reader sees it, in the tables (figure=False, "to") or on a figure's ticks (an en dash)."""
    if axis == "case-control imbalance":
        hi = float(level)
        if abs(hi - 0.5) < 1e-9:
            return "0.5"
        return f"{1 - hi:.1f}{'–' if figure else ' to '}{hi:.1f}"
    return level


def level_value(level):
    """The numeric value of a level, which orders an axis's levels: the number itself, or the largest-to-smallest
    ratio of an imbalance level."""
    return float(level.split(":")[0]) / float(level.split(":")[1]) if ":" in level else float(level)


def axes_from_config(path=PIPELINE_DIR / "inputs" / "configurations.tsv"):
    """AXES from configurations.tsv: for each axis of AXIS_STYLE, in its order, the levels ascending with their tags,
    the base level on BASE_TAG. An axis in the file without a style, or a style without levels, stops the step."""
    cfg = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    if cfg.loc[cfg.tag == BASE_TAG, "axis"].tolist() != ["base"]:
        raise SystemExit(f"configurations.tsv: {BASE_TAG} must be the one configuration with axis 'base'")
    rows = cfg[~cfg.axis.isin(["", "base"])]
    unknown = sorted(set(rows.axis) - set(AXIS_STYLE))
    empty = sorted(set(AXIS_STYLE) - set(rows.axis))
    if unknown or empty:
        raise SystemExit(f"configurations.tsv and AXIS_STYLE disagree: axes without a style {unknown}, "
                         f"styles without levels {empty}")
    axes = {}
    for name, st in AXIS_STYLE.items():
        r = rows[rows.axis == name]
        lv = dict(zip(r.level, r.tag))
        if st["base"] in lv:
            raise SystemExit(f"axis '{name}': level {st['base']} is the base, run under {BASE_TAG}")
        lv[st["base"]] = BASE_TAG
        lv = dict(sorted(lv.items(), key=lambda kv: level_value(kv[0])))
        a = {k: v for k, v in st.items() if k != "base"}
        axes[name] = dict(a, lv=lv)
    return axes


AXES = axes_from_config()


def shown(m):
    """The merged analysis is "merged" in the pipeline's files and "Merged" everywhere a reader sees it."""
    return MERGED if m == "merged" else m


# ---- the sweep -------------------------------------------------------------------------------------------------
# The truth a gene is scored against, in the hypothesis settings of Song and Tseng 2014 (Ann Appl Stat 8:777), and the
# classes that are positives under each. HS_A, DE in all studies, is the main scoring and the one step 07 uses:
# cohort-specific genes are negatives with the nulls. HS_B, DE in at least one study, counts them as positives, so
# only null genes are negatives. Every simulated DE gene is shared by all cohorts or specific to one, so HS_r for any
# r >= 2 gives the counts of HS_A, and HS_B is the only other distinct truth.
POSITIVES = {"HS_A": ("de",), "HS_B": ("de", "cohort_specific")}


def mcc_de(d, truth="HS_A"):
    """MCC of DE from a true_class x detected count table under a truth definition (POSITIVES); HS_A is step 07's.
    Where a method makes no call the MCC is undefined and 0 is returned, which only the test between methods over the
    replicates uses (per_replicate): base_table stops if a method calls no gene in a whole configuration."""
    n = d.Freq.sum()
    pos = d.true_class.isin(POSITIVES[truth])
    tp = d.Freq[pos & (d.detected == "DE")].sum()
    fn = d.Freq[pos].sum() - tp
    fp = d.Freq[d.detected == "DE"].sum() - tp
    tn = n - tp - fn - fp
    den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return 0.0 if den <= 0 else (float(tp) * tn - float(fp) * fn) / den


def shards(tag, universe="tested_by_any"):
    """Step 07's merged results for one configuration, over a universe of genes: by default the main one, the genes
    tested by at least one method, the merged analysis included (07_simulation.py's score_type); tested_by_all, the
    genes every method tested, for the Results' sensitivity of SR and PR on the genes they test. Results without a
    universe column are read whole."""
    f = SWEEP / f"sim_results_kcohort_{tag}.tsv"
    if not f.exists():
        raise FileNotFoundError(f"missing input: {f} (step 07's merge for {tag} has not run)")
    d = pd.read_csv(f, sep="\t", keep_default_na=False)
    return d[d.universe == universe].drop(columns="universe") if "universe" in d.columns else d


def per_replicate(tag, truth="HS_A", cache={}):
    """MCC per method and replicate under a truth definition, {method: {replicate: mcc}}, from the counts summed over
    the cell types, 0 in a replicate where the method calls no gene. Only the top sets' test between methods uses it
    (topset()); the MCC reported for a configuration is config_mcc()'s."""
    if (tag, truth) not in cache:
        d = shards(tag)
        g = d.groupby(["method", "replicate", "true_class", "detected"], observed=True).Freq.sum().reset_index()
        out = {}
        for (m, p), x in g.groupby(["method", "replicate"], observed=True):
            out.setdefault(shown(m), {})[int(p)] = mcc_de(x, truth)
        cache[(tag, truth)] = out
    return cache[(tag, truth)]


def config_mcc(tag, truth="HS_A"):
    """The MCC of every method at a configuration under a truth definition, {method: mcc}, from its counts summed over
    the cell types and the replicates (base_table)."""
    bt = base_table(tag, truth)
    return dict(zip(bt.method.map(shown), bt.mcc.astype(float)))


def topset(pp, mcc, alpha=0.05):
    """The best method and the top set. The best method has the highest of `mcc`, the MCCs of the summed counts
    ({method: mcc}, config_mcc()). Each other method is compared with it by a paired two-sided t-test on the MCCs of the
    replicates, pp (per_replicate(); scipy ttest_rel), the k - 1 p-values adjusted by Holm's procedure (Holm 1979;
    statsmodels multipletests, method "holm"). A method is in the top set when its Holm-adjusted p is at least 0.05;
    the best is always in it. Replicates where any method has no MCC are left out, so every comparison uses the same
    replicates; a method identical to the best in every replicate (paired SD zero, as wStouffer is to Stouffer under
    equal cohort sizes) has no t statistic and is given p = 1. Of methods with the same MCC the first by name is the
    best. mean_best is the method with the highest mean MCC over the replicates, only to say where it is another one."""
    methods = sorted(pp)
    if methods != sorted(mcc):
        raise SystemExit(f"topset: the replicates' methods {methods} are not those of the summed counts {sorted(mcc)}")
    replicates = sorted(set.intersection(*(set(pp[m]) for m in methods)))
    Y = {m: np.array([pp[m][r] for r in replicates], dtype=float) for m in methods}
    ok = np.all([np.isfinite(Y[m]) for m in methods], axis=0)
    Y = {m: y[ok] for m, y in Y.items()}
    best = max(methods, key=mcc.get)
    others = [m for m in methods if m != best]
    p = np.array([ttest_rel(Y[best], Y[m]).pvalue for m in others], dtype=float)
    p = np.where(np.isfinite(p), p, 1.0)
    adj = multipletests(p, alpha=alpha, method="holm")[1] if len(p) else p
    keep = [best] + [m for m, q in zip(others, adj) if q >= alpha]
    return dict(best=best, best_mcc=mcc[best], set=keep, mcc={m: mcc[m] for m in methods},
                p_holm=dict(zip(others, adj)), replicates=int(ok.sum()),
                mean_best=max(methods, key=lambda m: float(Y[m].mean())))


def base_table(tag=BASE_TAG, truth="HS_A", universe="tested_by_any", cache={}):
    """One row per method at a level: the four counts per meta-analysis, that is per cell type within a replicate,
    and the rates derived from them, under a truth definition (POSITIVES). Each cell type of a replicate is scored over
    the genes tested by at least one method, the merged analysis included, the same set for every method, a gene in it
    that the method did not test counting as not called (shards(); step 07), so every method's counts sum
    to that set per meta-analysis. FP and TN follow mcc_de: under HS_A a cohort-specific gene called is a false positive
    and one not called a true negative, so the specificity is over those negatives too, while the false-positive rate
    is over null genes only; under HS_B cohort-specific genes are positives. fp_null and fp_cohort_specific split the
    genes called that are not DE by their class. mcc is the coefficient of the counts summed over every meta-analysis,
    the cell types and the replicates, the one MCC reported for a configuration, and the rates come from the same
    counts. with_ci() adds the 95% intervals, from these mean counts (nulls is the mean number of null genes per
    meta-analysis, the denominator of the false-positive rate). Stops if a method calls no gene at all, since its MCC
    is undefined."""
    if (tag, truth, universe) in cache:
        return cache[(tag, truth, universe)].copy()
    x = shards(tag, universe)
    pos_cls = POSITIVES[truth]
    rows = []
    for m, d in x.groupby("method", observed=True):
        n = d.Freq.sum()
        pos = d.true_class.isin(pos_cls)
        tp = d.Freq[pos & (d.detected == "DE")].sum()
        fn = d.Freq[pos].sum() - tp
        fp = d.Freq[d.detected == "DE"].sum() - tp
        if tp + fp == 0:
            raise SystemExit(f"{tag}, {truth}, {universe}: {m} calls no gene in any replicate, so it has no MCC")
        tn = n - tp - fn - fp
        nulls = d.Freq[d.true_class == "null"].sum()
        cohort_specific = d.Freq[d.true_class == "cohort_specific"].sum()
        # meta-analyses behind the counts: one per replicate and cell type
        nc = len(d[["replicate", "type"]].drop_duplicates())
        called = d.detected == "DE"
        rows.append(dict(method=m, tp=tp / nc, tn=tn / nc, fp=fp / nc, fn=fn / nc, mcc=mcc_de(d, truth),
                         fp_null=d.Freq[called & (d.true_class == "null")].sum() / nc,
                         fp_cohort_specific=d.Freq[called & (d.true_class == "cohort_specific")].sum() / nc,
                         sens=tp / (tp + fn) if tp + fn else np.nan,
                         prec=tp / (tp + fp) if tp + fp else np.nan,
                         spec=tn / (tn + fp) if tn + fp else np.nan,
                         fpr_null=d.Freq[(d.true_class == "null") & (d.detected == "DE")].sum() / max(nulls, 1),
                         cohort_specific_rate=d.Freq[(d.true_class == "cohort_specific")
                                                     & (d.detected == "DE")].sum() / max(cohort_specific, 1),
                         nulls=nulls / nc, combines=nc, replicates=d.replicate.nunique(),
                         analysed=int((d.groupby(["replicate", "type"]).Freq.sum() > 0).sum())))
    out = with_ci(pd.DataFrame(rows).sort_values("mcc", ascending=False).reset_index(drop=True))
    cache[(tag, truth, universe)] = out
    return out.copy()


def with_ci(bt):
    """The 95% intervals, from each method's mean confusion matrix (the counts per meta-analysis of
    base_table, which the tables show): Agresti-Coull for sensitivity, specificity, precision and the false-positive
    rate over null genes, the delta method on the multinomial for the MCC (lib/confint.py).
    A method that called no gene has no interval."""
    ci = {k: [] for k in ("mcc_lo", "mcc_hi", "sens_lo", "sens_hi", "spec_lo", "spec_hi", "prec_lo", "prec_hi",
                          "fpr_lo", "fpr_hi")}
    for r in bt.itertuples():
        _, lo, hi, _ = mcc_delta(r.tp, r.fp, r.fn, r.tn)
        pairs = dict(mcc=(lo, hi), sens=agresti_coull(r.tp, r.tp + r.fn), spec=agresti_coull(r.tn, r.tn + r.fp),
                     prec=agresti_coull(r.tp, r.tp + r.fp) if r.tp + r.fp > 0 else (np.nan, np.nan),
                     fpr=agresti_coull(r.fp_null, r.nulls))
        for k, (lo_, hi_) in pairs.items():
            ci[f"{k}_lo"].append(lo_)
            ci[f"{k}_hi"].append(hi_)
    return bt.assign(**ci)


def axis_results(axes, truth="HS_A"):
    """The top sets of every level of every axis under a truth definition, with what Table 3 and Figure 2 need, the
    axes sorted by their reorder statistic. Every level of every axis must have been merged by step 07."""
    res = {}
    base_mcc = config_mcc(BASE_TAG, truth)
    for ax, A in axes.items():
        missing = [t for t in A["lv"].values() if not (SWEEP / f"sim_results_kcohort_{t}.tsv").exists()]
        if missing:
            raise FileNotFoundError(f"axis '{ax}': step 07's merge has not run for {sorted(set(missing))}")
        out = {lev: topset(per_replicate(tag, truth), config_mcc(tag, truth)) for lev, tag in A["lv"].items()}
        bm = [o["best_mcc"] for o in out.values()]
        order = sorted(base_mcc)
        reorder = min(float(pd.Series([out[l]["mcc"].get(m, np.nan) for m in order]).corr(
            pd.Series([base_mcc[m] for m in order]), method="spearman")) for l in out)
        res[ax] = dict(levels=list(A["lv"]), tags=list(A["lv"].values()), xlab=A["xlab"],
                       title=A["title"], panel=A.get("panel", A["title"]), tab=A["tab"], dfrac=A.get("dfrac"), labgap=A.get("labgap"),
                       best_range=(min(bm), max(bm)),
                       delta_max=max(max(o["mcc"].values()) - min(o["mcc"].values()) for o in out.values()),
                       ts=out, reorder=reorder, truth=truth)
    return dict(sorted(res.items(), key=lambda kv: kv[1]["reorder"]))


def write_table3(res, tdir):
    """Table 3, whole, because the manuscript inputs it: per axis the best achievable range and the widest gap between
    methods, rows in Figure 2's panel order."""
    rows = [f"{a['tab']} & {a['best_range'][0]:.3f} to {a['best_range'][1]:.3f} & {a['delta_max']:.3f} \\\\"
            for a in res.values()]
    out = ([f"% generated by 08_tables_figures.py on {pd.Timestamp.today():%Y-%m-%d} - do not edit",
             r"\begin{tabular}{@{}lcc@{}}", r"\toprule",
             r"& Best achievable & Widest gap \\",
             r"Parameter & range & between methods \\", r"\midrule"]
            + rows + [r"\botrule", r"\end{tabular}"])
    (tdir / "table3_axiseffect.tex").write_text("\n".join(out) + "\n")
    log(f"wrote table3_axiseffect.tex ({len(rows)} axes)")


# the columns of Supplementary Tables S1 and S2 with an interval: shown name, base_table column, format
CI_COLS = [("MCC", "mcc", "0.000"), ("Sensitivity", "sens", "0.000"), ("Specificity", "spec", "0.0000"),
           ("Precision", "prec", "0.000"), ("FPR", "fpr_null", "0.0000")]
CI_KEY = {"mcc": "mcc", "sens": "sens", "spec": "spec", "prec": "prec", "fpr_null": "fpr"}


def with_ci_columns(bt, first):
    """The table columns from a base_table frame: `first` (an ordered dict of leading columns), the four counts, then
    the MCC and each rate with its low and high limits (CI_COLS)."""
    cols = dict(first)
    for k in ("tp", "tn", "fp", "fn"):
        cols[k.upper()] = bt[k].to_numpy()
    for name, col, _ in CI_COLS:
        cols[name] = bt[col].to_numpy()
        cols[f"{name} low"] = bt[f"{CI_KEY[col]}_lo"].to_numpy()
        cols[f"{name} high"] = bt[f"{CI_KEY[col]}_hi"].to_numpy()
    return pd.DataFrame(cols)


def types_note(res, truth):
    """The cell types behind the counts, from the data. Step 07 writes a row for every cell type of a replicate, with
    zero counts for a type the generator left out (at 1000 and 2000 cells per donor the rarest types fall below ten
    cells per donor), so the means per cell type are over all of them, an absent type counting zero. Returns the
    number of types the means are over, a sentence naming the levels where fewer were analysed, as in 'At 1000 and
    2000 cells per donor, 12 and 14 of them are analysed and the others count as zero.', and the number analysed per
    (axis title, level)."""
    n, over = {}, set()
    for a in res.values():
        for lev, tag in zip(a["levels"], a["tags"]):
            bt = base_table(tag, truth)
            over.add(int(round(float((bt.combines / bt.replicates).max()))))
            n[(a["title"], lev)] = int(round(float((bt.analysed / bt.replicates).max())))
    if len(over) != 1:
        raise SystemExit(f"the counts are means over different numbers of cell types: {sorted(over)}")
    top = over.pop()
    fewer = [(k, v) for k, v in n.items() if v < top]
    if not fewer:
        return top, "", n
    axes_ = {k[0] for k, _ in fewer}
    unit = " cells per donor" if axes_ == {"Cells per donor"} else ""
    sentence = (f" At {listing([k[1] for k, _ in fewer])}{unit}, {listing([str(v) for _, v in fewer])} of them are "
                "analysed and the others count as zero.")
    return top, sentence, n


def write_supp(res, tdir, truth="HS_A"):
    """Supplementary Table S1 (HS_A) or S2 (HS_B): the base configuration method by method, and every
    level of every axis, written from the results for the reason Table 3 is. Every value is written unrounded, so it is
    rounded once, where it is shown. Every rate and the MCC have a 95% interval from the mean
    confusion matrix. Returns the base table and, per (axis, level), the method table behind the All
    levels sheet (indexed by the shown method name), for the manuscript's numbers."""
    num = 1 if truth == "HS_A" else 2
    bs = base_table(truth=truth)
    nover, fewer_text, ntypes = types_note(res, truth)
    ci_text = ("95% confidence intervals are computed from those counts, the Agresti-Coull interval for the rates and "
               "the delta method on the multinomial for the MCC")
    # the legends; "the twelve methods and the merged analysis", never "thirteen"
    if truth == "HS_A":
        note = ("Supplementary Table S1. Performance of the twelve methods and the merged analysis at the base "
                "configuration under HS_A. Counts are means per cell type and replicate over the genes tested "
                "by at least one method, over the "
                f"{nover} cell types. {ci_text}. DE genes are positives and cohort-specific and null genes are negatives. "
                "The false-positive rate is over null genes only. Rows are ordered by MCC. The sheet All levels gives "
                "every level of every parameter.")
    else:
        note = ("Supplementary Table S2. Performance of the twelve methods and the merged analysis at the base "
                "configuration under HS_B. Counts are means per cell type and replicate over the genes tested "
                "by at least one method, over the "
                f"{nover} cell types. {ci_text}. Genes DE in at least one cohort are positives and null genes are "
                "negatives. Rows are ordered by MCC. The sheet All levels gives every level of every parameter.")
    base = with_ci_columns(bs, {"Method": bs.method.map(shown).to_numpy()})
    rows, levels = [], {}
    for ax, a in res.items():
        for lev, tag in zip(a["levels"], a["tags"]):
            x = base_table(tag, truth).assign(method=lambda d: d.method.map(shown))
            x = x.sort_values(["mcc", "method"], ascending=[False, True])
            rk = rankdata(-x.mcc.to_numpy(), method="min")
            ts = a["ts"][lev]["set"]
            levels[(ax, lev)] = x.assign(rank=rk.astype(int), top=[m in ts for m in x.method]).set_index("method")
            t = with_ci_columns(x, {"Parameter": a["title"], "Level": show_level(ax, lev),
                                    "Method": x.method.to_numpy()})
            t["Cohort-specific called"] = x.cohort_specific_rate.to_numpy()
            t["Rank"] = rk.astype(int)
            t["Top set"] = ["yes" if m in ts else "no" for m in x.method]
            rows.append(t)
    allrows = pd.concat(rows, ignore_index=True)
    log(f"{'S1' if num == 1 else 'S2'}: cell types per configuration: "
        + ", ".join(f"{k[0]} {k[1]} {v}" for k, v in ntypes.items() if v != nover) + f"; others {nover}")
    under = " under HS_B" if truth == "HS_B" else ""
    classes = ("DE genes are positives and cohort-specific and null genes are negatives" if truth == "HS_A" else
               "Genes DE in at least one cohort are positives and null genes are negatives")
    header = [f"Supplementary Table S{num}, all levels. Performance of the twelve methods and the merged analysis. One "
              f"row per level of a parameter and method. {classes}. "
              "Columns:",
              "Parameter: the parameter varied, in the order of Figure 2 and Table 3.",
              "Level: the value of the parameter, for Case-control imbalance the range of the cohorts' proportions of "
              "cases. The base configuration appears once for every parameter.",
              "Method: one of the twelve methods or Merged, the merged analysis.",
              f"TP, TN, FP, FN: means per cell type and replicate over the genes tested by at least one method, over "
              f"the {nover} cell types.{fewer_text}",
              f"MCC: Matthews correlation coefficient{under}, from the counts summed over the cell types and the 30 "
              "replicates. Low, high: its 95% confidence interval, by the delta method on the multinomial, from those "
              "mean counts.",
              "Sensitivity, Specificity, Precision: from those counts, each with its 95% Agresti-Coull interval (low, "
              "high). Precision is blank where the method called no gene.",
              "FPR: false-positive rate over null genes" + (" only" if truth == "HS_A" else "")
              + ", with its 95% Agresti-Coull interval.",
              "Cohort-specific called: share of the cohort-specific genes called.",
              "Rank: rank by MCC at that level among the twelve methods and Merged, 1 being the best.",
              "Top set: the method with the highest MCC and every method whose paired two-sided t-test against it, on "
              f"the MCC of each of the 30 replicates, has a Holm-adjusted p of at least 0.05{under}."]
    f = tdir / f"Supplementary_Table_S{num}.xlsx"
    with pd.ExcelWriter(f, engine="openpyxl") as xl:
        pd.DataFrame([[note]]).to_excel(xl, sheet_name="Base", index=False, header=False, startrow=0)
        base.to_excel(xl, sheet_name="Base", index=False, startrow=2)
        pd.DataFrame({"x": header}).to_excel(xl, sheet_name="All levels", index=False, header=False)
        allrows.to_excel(xl, sheet_name="All levels", index=False, startrow=len(header) + 1)
        _format_s1(xl, base, allrows, len(header) + 2)
    log(f"wrote {f.name}: Base ({len(base)} rows), All levels ({len(allrows)} rows over "
        f"{len(allrows[['Parameter', 'Level']].drop_duplicates())} parameter levels)")
    return bs, levels


# number formats and widths of the table columns, by name (the low and high limits take their rate's format)
S1_FORMATS = {"TP": "0", "TN": "0", "FP": "0", "FN": "0", "MCC": "0.000", "Cohort-specific called": "0.000",
              **{n: f for n, _, f in CI_COLS if n != "MCC"}}
S1_WIDTHS = {"Parameter": 28, "Level": 7, "Method": 11, "Cohort-specific called": 12, "Rank": 6, "Top set": 8}


def _format_s1(xl, base, allrows, head_row):
    """Column widths, bold headers, number formats and a frozen pane, by column name."""
    from openpyxl.styles import Alignment, Font
    from openpyxl.utils import get_column_letter

    def fmt_of(name, all_levels=False):
        key = name.rsplit(" ", 1)[0] if name.endswith((" low", " high")) else name
        return "0.0000" if all_levels and key == "MCC" else S1_FORMATS.get(key)      # four decimals where it is ranked

    def width_of(name):
        return S1_WIDTHS.get(name, 12 if name.endswith((" low", " high")) and len(name) > 12 else 10)

    b = xl.book["Base"]
    b.merge_cells(start_row=1, start_column=1, end_row=1, end_column=len(base.columns))
    b.cell(row=1, column=1).alignment = Alignment(wrap_text=True, vertical="top")
    b.row_dimensions[1].height = 60   # the legend, about four wrapped lines over every column
    for c, name in enumerate(base.columns, start=1):
        b.cell(row=3, column=c).font = Font(bold=True)
        b.column_dimensions[get_column_letter(c)].width = width_of(name)
        f = fmt_of(name)
        if f:
            for r in range(4, 4 + len(base)):
                b.cell(row=r, column=c).number_format = f
    a = xl.book["All levels"]
    for c, name in enumerate(allrows.columns, start=1):
        a.cell(row=head_row, column=c).font = Font(bold=True)
        a.column_dimensions[get_column_letter(c)].width = width_of(name)
        f = fmt_of(name, all_levels=True)
        if f:
            for r in range(head_row + 1, head_row + 1 + len(allrows)):
                a.cell(row=r, column=c).number_format = f
    a.freeze_panes = a.cell(row=head_row + 1, column=1)


# ---- Figure 2 --------------------------------------------------------------------------------------------------
YLIM = (0.25, 1.0)         # every MCC lies inside it except a few far below, drawn as triangles at the floor
# the base level of each panel's parameter: a thin light-grey vertical line, grey80 at 0.4 pt, behind
# every series, label and triangle
BASE_LINE_COLOR, BASE_LINE_PT = "#cccccc", 0.4
LEFT_PAD, DATA_FRAC, LAB_GAP = 0.03, 0.71, 0.10
# the triangle marking a value below the axis: its marker size and edge, in points; triangles that share a level are
# set side by side, TRI_GAP_PT apart, so their centres are a triangle's drawn width (size plus edge) plus the gap apart
TRI_SIZE_PT, TRI_EDGE_PT, TRI_GAP_PT = 1.2, 0.28, 0.3
TRI_STEP_PT = TRI_SIZE_PT + TRI_EDGE_PT + TRI_GAP_PT
# Supplementary Figure S1 (HS_B) is drawn at the size it has in the supplement, included at 100%: the text width
# (2.2 cm margins) and the height left on a page by the "Supplementary Figures" heading, the caption and the alt text,
# measured by compiling the supplement with a placeholder of that size. Its labels are at the minimum size,
# 6 pt, spaced one label height apart, so that 13 end labels fit.
# The size is in TeX points (1/72.27 inch, as LaTeX reports \textwidth), not PostScript points (1/72 inch):
# divided by 72 it would come out 1.83 pt wider than the text.
SUPP_FIG_PT = (489.1, 470.0)
# Supplementary Figure S2, four panels: the same text width and included at 100% too, at a height that leaves room for
# the caption and the alt text on its page. The line of panels a and c, at the level of the adjusted p-value at which
# genes are called, is darker than Figure 2's base-level line, since it marks something else
SUPP_SCATTER_PT = (489.1, 400.0)
CALL_LEVEL, CALL_LINE_COLOR, CALL_LINE_PT = 0.05, "#808080", 0.5


def spread_labels(y, gap, lo=YLIM[0], hi=YLIM[1]):
    """Push label positions apart to at least `gap`, keeping their order and staying inside [lo, hi]. Deterministic,
    unlike repulsion, which leaves the top labels welded together where the series converge."""
    y = np.asarray(y, dtype=float)
    o = np.argsort(-y)
    ys = y[o].copy()
    for i in range(1, len(ys)):
        if ys[i - 1] - ys[i] < gap:
            ys[i] = ys[i - 1] - gap
    if len(ys) and ys[-1] < lo:
        ys[-1] = lo
        for i in range(len(ys) - 2, -1, -1):
            if ys[i] - ys[i + 1] < gap:
                ys[i] = ys[i + 1] + gap
    if len(ys) and ys[0] > hi:
        ys -= ys[0] - hi
    out = np.empty_like(ys)
    out[o] = ys
    return out


def panel_data(a):
    """One panel's series: every method's MCC at every level under the panel's truth definition, from the summed counts
    (config_mcc), the merged analysis among them. x is the level's position, 0 to the number of levels less one: the
    levels sit at equal spacing, so no two ticks run together."""
    return pd.DataFrame([dict(method=m, mcc=v, x=i) for i, tag in enumerate(a["tags"])
                         for m, v in config_mcc(tag, a["truth"]).items()])


def tex_inches(size_pt):
    """A (width, height) in TeX points, 1/72.27 inch as LaTeX reports sizes, in inches for matplotlib's figsize."""
    return (size_pt[0] / 72.27, size_pt[1] / 72.27)


@contextlib.contextmanager
def scripts_at(factor):
    """Draw mathtext sub- and superscripts at `factor` of the text size instead of matplotlib's fixed 0.7, which puts
    the 2 of |log$_2$FC| in a 7 pt axis label and the exponent of a 7 pt log tick label at 4.9 pt, below the 6 pt
    minimum size; the figures use 6/7. The factor is matplotlib's private
    _mathtext.SHRINK_FACTOR (read when a formula is laid out, at savefig), restored on exit; the parse cache is cleared
    on entry and exit so that no layout made at the other factor is reused."""
    import matplotlib._mathtext as mtx
    import matplotlib.mathtext as mt
    old = mtx.SHRINK_FACTOR
    mt.MathTextParser._parse_cached.cache_clear()
    mtx.SHRINK_FACTOR = factor
    try:
        yield
    finally:
        mtx.SHRINK_FACTOR = old
        mt.MathTextParser._parse_cached.cache_clear()


def figure2(res, fdir, fname="fig2_simulation.pdf", size_pt=FIG2_PT, label_pt=MIN_SIZE):
    """Figure 2: one panel per axis, in the order of `res`, at size_pt (width, height in TeX points, its size on the
    page) with end labels of label_pt points spaced for that size. The same function draws the HS_B supplementary
    figure, from axis_results under HS_B put in Figure 2's panel order, at SUPP_FIG_PT. The MCC of the
    counts summed over the cell types and the replicates is drawn without error or interval bars; the intervals are in
    Supplementary Tables S1 and S2."""
    truth = next(iter(res.values()))["truth"]
    ncol = 3
    nrow = int(np.ceil(len(res) / ncol))
    figsize = tex_inches(size_pt)
    adjust = dict(left=0.075, right=0.995, top=0.95, bottom=0.065, wspace=0.42, hspace=0.62)
    axes_h = figsize[1] * 72 * (adjust["top"] - adjust["bottom"]) / (nrow + (nrow - 1) * adjust["hspace"])
    gap = label_pt / axes_h * (YLIM[1] - YLIM[0])          # one label's height, in data units
    # each panel's data area is narrowed so that its widest end label ends inside the panel, not past the figure's
    # right edge (at 6 pt "AWFisher" is wider than the label slot of DATA_FRAC)
    axes_w = figsize[0] * 72 * (adjust["right"] - adjust["left"]) / (ncol + (ncol - 1) * adjust["wspace"])
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath
    label_w = lambda names: max(TextPath((0, 0), n, size=label_pt, prop=FontProperties()).get_extents().width
                                for n in names) + 1.0
    fig, axes = plt.subplots(nrow, ncol, figsize=figsize)
    axes = np.atleast_2d(axes)
    letters = [chr(ord("a") + i) for i in range(len(res))]
    notes = []
    for i, (name, a) in enumerate(res.items()):
        ax = axes[i // ncol][i % ncol]
        d = panel_data(a)
        dfrac = a["dfrac"] or DATA_FRAC
        lgap = a["labgap"] or LAB_GAP
        dfrac = min(dfrac, 1 - LEFT_PAD - lgap - label_w(d.method.unique()) / axes_w)
        t0, t1 = 0, len(a["levels"]) - 1          # the levels at equal spacing, positions 0 to n - 1
        span = (t1 - t0) / dfrac
        xlim = (t0 - LEFT_PAD * span, t0 - LEFT_PAD * span + span)
        xcol = t1 + lgap * span
        floor_n = {}
        # values below the axis that share a level: their triangles are set side by side, symmetrically about it,
        # TRI_STEP_PT apart (for two, half a triangle's width plus half the gap to each side), so that each is seen,
        # by method name from left to right
        tri_dx = {}
        for x_, grp in d[d.mcc < YLIM[0]].sort_values("method").groupby("x"):
            for j_, m_ in enumerate(grp.method):          # j_, not i: i is the panel's index
                tri_dx[(m_, x_)] = (j_ - (len(grp) - 1) / 2) * TRI_STEP_PT * span / axes_w
        for m, g in d.groupby("method", observed=True):
            g = g.sort_values("x")
            col = METHOD_COLORS.get(m, "grey40")
            low = g.mcc < YLIM[0]
            hi = g[~low]
            # one line through the values in range and, for a value below the axis, through its own triangle on the
            # edge, so that the line leaves the panel there; broken between two values below the axis. Markers on the
            # values in range
            px, py = [], []
            for k_, (x_, y_) in enumerate(zip(g.x.to_numpy(float), g.mcc.to_numpy(float))):
                if y_ < YLIM[0]:
                    if py and py[-1] == YLIM[0] and k_ and g.mcc.iloc[k_ - 1] < YLIM[0]:
                        px.append(np.nan); py.append(np.nan)     # two values below the axis: nothing between them
                    x_, y_ = x_ + tri_dx[(m, x_)], YLIM[0]
                px.append(x_); py.append(y_)
            ax.plot(px, py, color=col, linewidth=0.35, zorder=2)
            if len(hi):
                ax.plot(hi.x, hi.mcc, "o", color=col, markersize=1.2, markerfacecolor=col, markeredgewidth=0.28,
                        zorder=2)
            for _, r in g[low].iterrows():    # a value below the axis: a triangle on its edge, and the value beside it
                ax.plot([r.x + tri_dx[(m, r.x)]], [YLIM[0]], marker="v", color=col, markerfacecolor=col, markersize=TRI_SIZE_PT,
                        markeredgewidth=TRI_EDGE_PT, linestyle="none", zorder=3, clip_on=False)
                k = floor_n.get(r.x, 0)                          # values at one level stacked
                floor_n[r.x] = k + 1
                ax.annotate("0" if r.mcc == 0 else f"{r.mcc:.3f}", (r.x, YLIM[0] + k * gap), xytext=(7, 1.5),
                            textcoords="offset points", fontsize=label_pt, color=col, ha="left", va="bottom")
        lab = d[d.x == max(d.x)][["method", "mcc"]].copy()
        lab["ylab"] = spread_labels(lab.mcc.to_numpy(), gap=gap)
        for _, r in lab.iterrows():
            col = METHOD_COLORS.get(r.method, "grey40")
            ax.plot([max(d.x), xcol], [r.mcc, r.ylab], linestyle=":", linewidth=0.2, color=col, zorder=1)
            ax.text(xcol, r.ylab, r.method, fontsize=label_pt, color=col, ha="left", va="center")
        # the base level: the level run under the base configuration (BASE_TAG, configurations.tsv), at its position
        # among the axis's levels, a line from the bottom to the top of the panel at the lowest z-order
        ax.axvline(a["tags"].index(BASE_TAG), color=BASE_LINE_COLOR, linewidth=BASE_LINE_PT, zorder=0)
        ax.set_xlim(*xlim)
        ax.set_ylim(*YLIM)
        ax.set_xticks(range(len(a["levels"])))
        ax.set_xticklabels([show_level(name, str(l), figure=True) for l in a["levels"]], rotation=0)
        ax.set_yticks(np.arange(0.25, 1.01, 0.25))
        ax.set_xlabel(a["xlab"])
        ax.set_ylabel("MCC" if i % ncol == 0 else None)
        ax.set_title(a["panel"], fontweight="bold")
        ax.grid(axis="y", color="#ebebeb", linewidth=0.25)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#4d4d4d")
        ax.tick_params(colors="#404040", labelcolor="#404040")
        ax.text(-0.17, 1.12, letters[i], transform=ax.transAxes, fontsize=LABEL_SIZE, fontweight="bold")
        notes.append((letters[i], name, d))
    for j in range(len(res), nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")
    fig.subplots_adjust(**adjust)
    f = fdir / fname
    with scripts_at(MIN_SIZE / BASE_SIZE):
        fig.savefig(f, format="pdf", bbox_inches=None, facecolor="white")
    plt.close(fig)
    log(f"metric: MCC under {truth}, of the counts summed over the replicates; negatives are "
        + ("cohort-specific and null genes" if truth == "HS_A" else "null genes only, cohort-specific genes positives")
        + f"; base configuration {BASE_TAG}")
    for letter, name, d in notes:
        log(f"  panel {letter}  {name:<18s} series {d.method.nunique():2d}")
    log(f"wrote {fname} ({len(res)} panels)")


# ---- the real data: interferon recovery and the methods' agreement ---------------------------------------------
def place_labels(fig, ax, xy, sizes, r, line=None):
    """One label per point of `xy` (display units): the lower-left corner of each, beside its point, so that no label
    touches a point (radius r), another label, the vertical line `line` (x0, x1) or the edge of the axes, and every
    label is nearer to its own point than to any other. sizes holds the labels' widths and heights. The places tried
    are twelve set positions around the point at six distances and, at a higher cost, every half point up to 8 points
    from the point's edge. Among the placements that meet the conditions, the one with the lowest total cost is taken:
    a label on its point's side of the line first, then clearly nearer to its own point, then near it, then to its
    right, its left, above or below it, then at a corner. Deterministic; the step stops when no placement meets them."""
    unit = fig.dpi / 72                       # one point, in display units
    frame = ax.get_window_extent()
    pts = np.asarray(xy, dtype=float)
    blocks = [(x - r, y - r, x + r, y + r) for x, y in xy] + ([(line[0], frame.y0, line[1], frame.y1)] if line else [])

    def hits(c, b):
        """Which of the boxes c (rows x0, y0, x1, y1) overlap the box b."""
        return (c[:, 0] < b[2]) & (b[0] < c[:, 2]) & (c[:, 1] < b[3]) & (b[1] < c[:, 3])

    cands = []                                # per label: the boxes, with one point of clearance, and their costs
    for k, ((x, y), (w, h)) in enumerate(zip(xy, sizes)):
        at, cost = [], []
        for near, gap in enumerate((2, 3, 4, 5, 6, 8)):
            g = r + gap * unit
            places = [(x + g, y - h / 2), (x - g - w, y - h / 2), (x - w / 2, y + g), (x - w / 2, y - g - h),
                      (x + g, y + g / 2), (x + g, y - g / 2 - h), (x - g - w, y + g / 2), (x - g - w, y - g / 2 - h),
                      (x, y + g), (x - w, y + g), (x, y - g - h), (x - w, y - g - h)]
            at += places
            cost += [10 * near + side for side in range(len(places))]
        n_set, far = len(at), r + 8 * unit
        at += [(x + dx, y + dy) for dx in np.arange(-w - far, far, unit / 2)
               for dy in np.arange(-h - far, far, unit / 2)]
        at = np.array(at)
        box = np.column_stack([at, at + (w, h)])
        dist = np.array([np.hypot(np.maximum(np.maximum(box[:, 0] - q[0], q[0] - box[:, 2]), 0),
                                  np.maximum(np.maximum(box[:, 1] - q[1], q[1] - box[:, 3]), 0)) for q in pts])
        own, other = dist[k], np.delete(dist, k, axis=0).min(axis=0)
        cost = np.concatenate([cost, 60 + 10 * (own[n_set:] - r) / unit])
        cost = cost + 20 * np.clip(1 - (other - own) / unit, 0, 1)         # less than a point nearer than to another
        if line:
            cost = cost + 1000 * ((at[:, 0] + w / 2 > line[0]) != (x > line[0]))
        box = box + np.array([-unit, -unit, unit, unit])
        ok = ((box[:, 0] > frame.x0) & (box[:, 2] < frame.x1) & (box[:, 1] > frame.y0) & (box[:, 3] < frame.y1)
              & (own < other) & ((np.arange(len(at)) < n_set) | (own <= far)))
        for b in blocks:
            ok &= ~hits(box, b)
        o = np.argsort(cost[ok], kind="stable")
        cands.append((box[ok][o], cost[ok][o]))
    best = [np.inf, None]

    def place(left, total, placed):
        """Extend `placed` with the labels of `left`, {label: (boxes, costs)} still free, the cheapest first; a branch
        stops when a label has no place or when the least the remaining labels can cost reaches the best total."""
        if any(not len(c) for _, c in left.values()) or total + sum(c[0] for _, c in left.values()) >= best[0]:
            return
        if not left:
            best[:] = [total, dict(placed)]
            return
        k = min(left, key=lambda n: len(left[n][1]))                       # the most constrained label first
        others = sum(c[0] for n, (_, c) in left.items() if n != k)
        for b, c in zip(*left[k]):
            if total + c + others >= best[0]:
                break
            rest = {}
            for n, (bs_, cs_) in left.items():
                if n != k:
                    free = ~hits(bs_, b)
                    rest[n] = (bs_[free], cs_[free])
            placed[k] = b
            place(rest, total + c, placed)
            del placed[k]
    place(dict(enumerate(cands)), 0.0, {})
    if best[1] is None:
        raise SystemExit("place_labels: no placement of the labels without an overlap, each nearest to its own point")
    return [(best[1][k][0] + unit, best[1][k][1] + unit) for k in range(len(xy))]


def scatter_panel(fig, ax, d, xcol, vline=None):
    """One panel of Supplementary Figure S2: a point per method, its sensitivity against column `xcol` of d, with the
    method's name beside it in the method's colour. Methods that coincide share a point in their two colours and a
    label. The axes' limits must be set. vline is the x of a vertical line, which no label touches. Returns the names
    that share each point."""
    groups = []
    d = d.sort_values("method")                  # so that methods at one point are in the same order in every panel
    for x, y, name in zip(d[xcol], d.sens, d.method):
        for g in groups:
            if np.allclose(g[0], (x, y), rtol=0, atol=1e-9):
                g[1].append(name)
                break
        else:
            groups.append(((x, y), [name]))
    size = 4.0                                                         # the marker's diameter, in points
    for (x, y), names in groups:
        col = [METHOD_COLORS[m] for m in names]
        ax.plot([x], [y], marker="o", markersize=size, markeredgewidth=0, linestyle="none", markerfacecolor=col[0],
                **(dict(fillstyle="left", markerfacecoloralt=col[1]) if len(col) == 2 else {}), zorder=3)
    line = None
    if vline is not None:
        ax.axvline(vline, color=CALL_LINE_COLOR, linewidth=CALL_LINE_PT, zorder=1)
        at, half = ax.transData.transform((vline, 0))[0], CALL_LINE_PT / 2 * fig.dpi / 72
        line = (at - half, at + half)
    # a label is its names one after another, each in its own colour, so its size is the sum of theirs
    rend = fig.canvas.get_renderer()
    pieces, sizes = [], []
    for _, names in groups:
        t = [(m + (", " if k < len(names) - 1 else ""), METHOD_COLORS[m]) for k, m in enumerate(names)]
        ext = []
        for text, _ in t:
            # measured between two bars, since a trailing space has no extent of its own
            a, b = (fig.text(0, 0, s_, fontsize=MIN_SIZE) for s_ in (f"|{text}|", "||"))
            ext.append(a.get_window_extent(rend).width - b.get_window_extent(rend).width)
            a.remove()
            b.remove()
        a = fig.text(0, 0, "Ag", fontsize=MIN_SIZE)
        h = a.get_window_extent(rend).height
        a.remove()
        pieces.append(list(zip(t, ext)))
        sizes.append((sum(ext), h))
    xy = [tuple(ax.transData.transform(g[0])) for g in groups]
    inv = ax.transData.inverted()
    corners = place_labels(fig, ax, xy, sizes, size / 2 * fig.dpi / 72, line)
    for (x0, y0), (_, h), ps in zip(corners, sizes, pieces):
        for (text, col), w in ps:
            ax.text(*inv.transform((x0, y0 + h / 2)), text, fontsize=MIN_SIZE, color=col, ha="left",
                    va="center_baseline", zorder=4)
            x0 += w
    return [g[1] for g in groups]


def observed_fdr(bt):
    """The observed false discovery rate of each row of base_table(): the proportion of the genes called that are
    negatives, 1 - precision, from the counts summed over the replicates and the cell types."""
    return 1 - bt.prec


def figure_sensitivity(bs, bs_b, fdir, fname="figS_base_sensitivity.pdf"):
    """Supplementary Figure S2: each method and the merged analysis at the base configuration, its sensitivity under
    HS_A (top row) and HS_B (bottom row) against (left) the observed false discovery rate under the same hypothesis
    setting, with a line at the level of the adjusted p-value at which genes are called, and (right) the proportion
    of the cohort-specific genes it called, the same under both. The values are those of Supplementary Tables S1 and S2
    (bs and bs_b, base_table() under HS_A and HS_B), from the counts summed over the replicates and the cell types.
    A labelled grid: a header over each column and a label beside each row in place of a title per panel. The four
    panels share their y axis and the panels of a column their x axis, whose label and tick labels are below the
    column. Stouffer and wStouffer coincide, since the cohorts are of equal size."""
    tabs = [("DE in all cohorts (HS$_{\\mathbf{A}}$)", bs), ("DE in at least one cohort (HS$_{\\mathbf{B}}$)", bs_b)]
    tabs = [(label, t.assign(method=t.method.map(shown), fdr=observed_fdr(t))) for label, t in tabs]
    cols = [("fdr", "False discovery rate", "false positives / genes called", CALL_LEVEL),
            ("cohort_specific_rate", "Cohort-specific genes called",
             "cohort-specific genes called / cohort-specific genes", None)]
    fig, axes = plt.subplots(2, 2, figsize=tex_inches(SUPP_SCATTER_PT), sharex="col", sharey=True)
    fig.subplots_adjust(left=0.12, right=0.985, top=0.94, bottom=0.085, wspace=0.12, hspace=0.16)
    sens = pd.concat([t.sens for _, t in tabs])
    pad = 0.07 * (sens.max() - sens.min())
    axes[0, 0].set_ylim(sens.min() - pad, sens.max() + pad)
    for i, (label, _) in enumerate(tabs):
        for j, (col, header, xlab, _) in enumerate(cols):
            ax = axes[i, j]
            ax.grid(color="#ebebeb", linewidth=0.25)
            ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            for sp in ("left", "bottom"):
                ax.spines[sp].set_color("#4d4d4d")
            ax.tick_params(colors="#404040", labelcolor="#404040")
            if i == 0:
                top = max(t[col].max() for _, t in tabs)
                ax.set_xlim(-0.06 * top, 1.18 * top)
                ax.set_title(header, fontweight="bold")
            else:
                ax.set_xlabel(xlab)
            if j == 0:
                ax.set_ylabel("sensitivity")
                at = ax.get_position()
                fig.text(0.014, (at.y0 + at.y1) / 2, label, rotation=90, ha="center", va="center", fontsize=BASE_SIZE,
                         fontweight="bold")
            ax.text(-0.17 if j == 0 else -0.06, 1.04, "abcd"[2 * i + j], transform=ax.transAxes, fontsize=LABEL_SIZE,
                    fontweight="bold")
    with scripts_at(MIN_SIZE / BASE_SIZE):
        fig.canvas.draw()                                              # the limits and places the labels depend on
        for i, (_, d) in enumerate(tabs):
            for j, (col, _, _, vline) in enumerate(cols):
                points = scatter_panel(fig, axes[i, j], d, col, vline)
                log(f"{fname}, panel {'abcd'[2 * i + j]}: {len(d)} methods at {len(points)} points; shared: "
                    + "; ".join(", ".join(p) for p in points if len(p) > 1))
        fig.savefig(fdir / fname, format="pdf", bbox_inches=None, facecolor="white")
    plt.close(fig)


def read_methods():
    """Step 05's per-method results on the real data: one row per method, cell type and gene."""
    if not METHODS_FILE.exists():
        raise FileNotFoundError(f"missing input: {METHODS_FILE} (step 05 has not run)")
    d = pd.read_csv(METHODS_FILE, sep="\t", keep_default_na=False,
                    na_values=[""], dtype={"method": str, "cell_type": str, "variable": str})
    d["method"] = d.method.map(shown)
    return d


def ifn_genes():
    for line in GMT.read_text().splitlines():
        f = line.split("\t")
        if f[0] == IFN_SET:
            return set(f[2:])
    raise SystemExit(f"{IFN_SET} is not in {GMT}")


# Table 1's cohorts by macro name (a LaTeX macro name takes no digits)
COHORT_MACRO = {"Perez": "Perez", "GSE135779_paediatric": "Paediatric", "GSE135779_adult": "Adult",
                "GSE298578": "Balasubramanian"}


def cohort_numbers(cell_types):
    """Table 1 and the real-data counts the Methods quote, from step 02's joint object and step 03's labels: per cohort
    the cells assigned one of the cell types the methods combined (cell_types, step 05's) and the donors with at least
    one such cell, cases and controls; their totals; the number of those cell types and of all annotated cell
    types; and the genes of the joint object, those measured in every cohort (step 02)."""
    import anndata as ad
    import h5py
    with h5py.File(RUN / "joint.h5ad", "r") as f:
        obs = f["obs"]
        idx = ad.io.read_elem(obs[obs.attrs["_index"]])
        cols = {c: np.asarray(ad.io.read_elem(obs[c])).astype(str) for c in ("dataset", "donor_id", "condition")}
        n_genes = len(ad.io.read_elem(f["var"][f["var"].attrs["_index"]]))
    cells = pd.DataFrame(cols, index=pd.Index(idx, dtype=str))
    lab = pd.read_csv(RUN / "03_annotation" / "cells_manual_annotation.tsv.gz", sep="\t", index_col=0,
                      usecols=[0, 1]).iloc[:, 0]
    cells["cell_type"] = lab.reindex(cells.index).to_numpy()
    cells = cells[cells.cell_type.isin(set(cell_types)) & cells.condition.isin(["SLE", "control"])]
    num, tot = {}, dict(Cells=0, Cases=0, Controls=0)
    for ds, name in COHORT_MACRO.items():
        x = cells[cells.dataset == ds]
        if not len(x):
            raise SystemExit(f"cohort_numbers: no analysed cell of {ds}")
        donors = x.drop_duplicates("donor_id")
        v = dict(Cells=len(x), Cases=int((donors.condition == "SLE").sum()), Controls=int((donors.condition == "control").sum()))
        for k, n in v.items():
            num[f"{k}{name}"] = str(n); tot[k] += n
    num.update({f"{k}Total": str(n) for k, n in tot.items()})
    # the ages of the paediatric cohort's donors (Methods), from its GEO sample sheet, over the donors analysed
    sheet = pd.read_csv(PIPELINE_DIR / "inputs" / "GSE135779_paediatric_samples.tsv", sep="\t")
    sheet["donor_id"] = sheet.title.str.split().str[0]
    seen = set(cells.loc[cells.dataset == "GSE135779_paediatric", "donor_id"])
    ages = sheet.loc[sheet.donor_id.isin(seen), "age"].astype(float)
    if len(ages) != len(seen):
        raise SystemExit(f"cohort_numbers: {len(seen)} paediatric donors analysed, {len(ages)} with an age in the sheet")
    num["AgePaediatricMin"], num["AgePaediatricMax"] = half_up(ages.min(), 0), half_up(ages.max(), 0)
    num["DonorsTotal"] = str(tot["Cases"] + tot["Controls"])
    prop = [int(num[f"Cases{m}"]) / (int(num[f"Cases{m}"]) + int(num[f"Controls{m}"])) for m in COHORT_MACRO.values()]
    num["CaseProportionLow"], num["CaseProportionHigh"] = f"{min(prop):.2f}", f"{max(prop):.2f}"   # cases over donors
    num["CellTypesCombined"] = str(len(set(cell_types)))
    num["CellTypesAnnotated"] = str(lab[~lab.isin(EXCLUDED_LABELS)].dropna().nunique())  # step 03's cell types, without
    # the labels left out of every later step (config.EXCLUDED_LABELS: low quality, platelets, unassigned)
    num["SharedGenes"] = str(n_genes)
    return num


def solve_numbers():
    """The similarity-scale solve of the base configuration (step 06, solve): the measured between-donor SD it was
    solved against, the measured median depth it was run at and the solved scale, as step 06 wrote them."""
    s = pd.read_csv(RUN / "06_simulation_parameters" / "splatpop_similarity.tsv", sep="\t").iloc[0]
    return {"SweepDonorSdTarget": f"{float(s.sd_target):.3f}", "SweepSolveDepth": str(int(s.depth)),
            "SweepSimilarityScale": f"{float(s.similarity_scale):g}"}


def half_up(x, digits):
    """x rounded half up to the given decimals (9326.5 -> 9327, where Python's round gives 9326)."""
    from decimal import Decimal, ROUND_HALF_UP
    return str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP))


def measured_numbers():
    """The properties of the lupus cohorts that step 06 measured (measure, on step 04's limma-voom fits) and the
    manuscript quotes: Table 1's "Measured in lupus" column (cohorts, donors per cohort, the cohort-size imbalance,
    cells per donor, depth, batch effect, the case proportions, between-donor SD and tau) and the correlation of the
    batch effect between a cohort's cell types (Methods), at the precision the text gives them."""
    d = RUN / "06_simulation_parameters"
    m = pd.concat([pd.read_csv(d / f, sep="\t") for f in ("real_data_properties_lupus.tsv", "celltype_structure_lupus.tsv")])
    m["value"] = m.value.astype(float)

    def get(prop, stat=None):
        x = m[(m.property == prop) & ((m.stat == stat) if stat else True)]
        if x.empty:
            raise SystemExit(f"no {prop} ({stat}) in {d}: run step 06 measure")
        return x
    cases = get("donors_cases").set_index("cohort").value
    ctrls = get("donors_controls").set_index("cohort").value
    total = cases + ctrls          # donors per cohort
    cells = get("cells_per_donor_combined_types", "median").value
    depth = get("median_umi_depth").value
    batch = get("batch_effect_sd", "reproducible").value
    dsd = get("between_donor_sd_log2cpm_expressed", "median")
    dsd = dsd[~dsd.cohort.isin(["all", "median", "min", "max"])].value
    tau = get("tau_lfc_top5_pooled").value
    num = {"SweepCohortsLupus": str(len(cases)),
           "SweepDonorsMedian": half_up(total.median(), 0), "SweepDonorsMin": half_up(total.min(), 0),
           "SweepDonorsMax": half_up(total.max(), 0),
           "SweepImbalanceLupus": half_up(total.max() / total.min(), 0),            # largest:smallest cohort, ":1"
           "SweepCellsPerDonorMedian": half_up(cells.median(), 0), "SweepCellsPerDonorMin": half_up(cells.min(), 0),
           "SweepCellsPerDonorMax": half_up(cells.max(), 0),
           "SweepDepthMin": half_up(depth.min(), 0), "SweepDepthMax": half_up(depth.max(), 0),
           "SweepBatchSdMedian": half_up(batch.median(), 3), "SweepBatchSdMin": half_up(batch.min(), 3),
           "SweepBatchSdMax": half_up(batch.max(), 3),
           "SweepDonorSdMin": half_up(dsd.min(), 3), "SweepDonorSdMax": half_up(dsd.max(), 3),
           "SweepTauMedian": half_up(tau.median(), 3), "SweepTauMin": half_up(tau.min(), 3),
           "SweepTauMax": half_up(tau.max(), 3),
           "SweepBatchCorrelation": half_up(get("batch_effect_type_correlation", "pairs").value.iloc[0], 2)}
    for ds, name in COHORT_MACRO.items():                                         # case proportion of each cohort
        num[f"SweepCaseProportion{name}"] = half_up(cases[ds] / total[ds], 2)
    return num


def design_numbers():
    """The levels of the donors per cohort axis, for Table 1 and the text, from configurations.tsv. Named by position:
    Lowest, Second, Third, Base, Fifth, Sixth, Highest; Levels lists them all. SweepImbalanceDonorsTotal is the base
    configuration's total of donors (cohorts times donors per cohort), at which the cohort-size imbalance axis
    redistributes them."""
    lv = [int(l) for l in AXES["donors per cohort"]["lv"]]
    if len(lv) != 7:
        raise SystemExit(f"the donors axis has {len(lv)} levels; design_numbers() names seven")
    base = int(AXIS_STYLE["donors per cohort"]["base"])
    if lv[3] != base:
        raise SystemExit(f"the donors axis's fourth level {lv[3]} is not its base {base}")
    names = ["Lowest", "Second", "Third", "Base", "Fifth", "Sixth", "Highest"]
    num = {f"SweepDonorsCohort{n}": str(v) for n, v in zip(names, lv)}
    num["SweepDonorsCohortLevels"] = ", ".join(str(v) for v in lv)
    num["SweepImbalanceDonorsTotal"] = str(int(AXIS_STYLE["number of cohorts"]["base"]) * base)
    return num


def application(d):
    """Interferon recovery, the methods' agreement and Kendall's W, on step 05's results. The ranked lists are
    compared on log_p, the quantity genes are ranked by, not on the raw p, which underflows to 0 for the strongest
    genes of FEM, REM and Fisher and would tie them."""
    ifn = ifn_genes()
    rows, sig_sets, ranked, tested = [], {}, {}, {}
    for ct, x in d.groupby("cell_type", observed=True):
        genes_ct = set(x.variable[x.method == x.method.iloc[0]])
        ig = sorted(ifn & genes_ct)
        wide_lp = x.pivot_table(index="variable", columns="method", values="log_p")
        for m, g in x.groupby("method", observed=True):
            f = g.set_index("variable").adj_p_value
            rows.append(dict(cell_type=ct, method=m, n_ifn=len(ig),
                             n_sig=int((f.reindex(ig) < PADJ).sum()),
                             n_de_all=int((f < PADJ).sum()), k_cohorts=int(g.k.max())))
            sig_sets.setdefault(ct, {})[m] = set(f.index[f < PADJ])
            tested.setdefault(ct, {})[m] = int(f.notna().sum())
        ranked[ct] = wide_lp
    counts = pd.DataFrame(rows)
    methods = sorted(d.method.unique())
    # the cell-type-averaged agreement matrices: Spearman between the ranked lists, and the Jaccard overlap of the
    # significant sets. Both are drawn, as panels c and b of Figure 4, and quoted in the text
    S = pd.DataFrame(0.0, index=methods, columns=methods)
    J = pd.DataFrame(0.0, index=methods, columns=methods)
    NS = pd.DataFrame(0, index=methods, columns=methods)
    for ct, w in ranked.items():
        w = w[[m for m in methods if m in w.columns]].dropna()
        rho = w.corr(method="spearman")
        for a in rho.index:
            for b in rho.columns:
                if np.isfinite(rho.loc[a, b]):
                    S.loc[a, b] += rho.loc[a, b]; NS.loc[a, b] += 1
        for a in methods:
            for b in methods:
                u = len(sig_sets[ct][a] | sig_sets[ct][b])
                J.loc[a, b] += len(sig_sets[ct][a] & sig_sets[ct][b]) / u if u else 0.0
    S, J = S / NS.replace(0, 1), J / max(len(ranked), 1)
    M = counts.pivot_table(index="method", columns="cell_type", values="n_sig", aggfunc="sum").fillna(0)
    M = M.loc[:, M.sum() > 0]
    # Kendall's W of the methods' orderings by detections across the cell types, ties averaged, no tie correction
    rk = np.apply_along_axis(lambda v: rankdata(-v), 0, M.to_numpy())
    nM, nT = rk.shape
    kw = 12 * ((rk.sum(axis=1) - nT * (nM + 1) / 2) ** 2).sum() / (nT ** 2 * (nM ** 3 - nM))
    return dict(counts=counts, matrix=M, spearman=S, jaccard=J, kendall_w=float(kw),
                n_sig_total=d[d.adj_p_value < PADJ].groupby("method", observed=True).size(),
                tested=tested, n_cell_types=int(M.shape[1]))


def clustered_order(S):
    """hclust on 1 - Spearman, average linkage, rotated so that the most closely agreeing block reads first: at every
    node the child whose members agree most is put first, and a single method, which has no agreement of its own,
    last. Rotation only swaps a node's children, so the clusters and the tree are unchanged."""
    labels = list(S.index)
    dist = 1 - S.to_numpy()
    np.fill_diagonal(dist, 0.0)
    Z = linkage(squareform((dist + dist.T) / 2, checks=False), method="average")
    n = len(labels)

    def node(idx):   # scipy's index: < n is a leaf, >= n is the (idx - n)-th merge
        return -int(idx) - 1 if idx < n else int(idx) - n

    def mem(i):
        if i < 0:
            return [-i - 1]
        return mem(node(Z[i, 0])) + mem(node(Z[i, 1]))

    def tight(i):
        g = mem(i)
        if len(g) < 2:
            return -np.inf
        x = S.to_numpy()[np.ix_(g, g)]
        return float(x[np.triu_indices_from(x, 1)].mean())

    def walk(i):
        if i < 0:
            return [-i - 1]
        a, b = node(Z[i, 0]), node(Z[i, 1])
        if tight(b) > tight(a):
            a, b = b, a
        return walk(a) + walk(b)

    order = [labels[i] for i in walk(len(Z) - 1)]
    return order, Z


def vector_heatmap(ax, A, **kw):
    """A matrix drawn as imshow lays it out (cell i, j centred on (j, i), the first row at the top, limits half a cell
    beyond the outer centres, aspect free) but as vector rectangles, so that Figures 3 and 4 are vector PDFs with no
    raster image, for the journal's figure files. A missing value draws nothing, as in imshow."""
    nr, nc = A.shape
    im = ax.pcolormesh(np.arange(nc + 1) - 0.5, np.arange(nr + 1) - 0.5, np.ma.masked_invalid(A), shading="flat",
                       linewidth=0, antialiased=False, **kw)
    ax.set_xlim(-0.5, nc - 0.5)
    ax.set_ylim(nr - 0.5, -0.5)
    return im


def fit_height(fig, pad_pt=2.0):
    """Trim a figure's height to its content, keeping its width and every artist's absolute size and place: the
    height becomes the vertical extent of everything drawn (fig.get_tightbbox) plus pad_pt above and below, and each
    axes is moved by the same amount, so the band left empty below the lowest label disappears."""
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    w, h = fig.get_size_inches()
    pad = pad_pt / 72.0
    lo, hi = bb.y0 - pad, bb.y1 + pad
    new_h = hi - lo
    for a in fig.axes:
        p = a.get_position()
        a.set_position([p.x0, (p.y0 * h - lo) / new_h, p.width, p.height * h / new_h])
    fig.set_size_inches(w, new_h)


def figure3(app, fdir):
    """The lupus blood application: the interferon genes each method detects in each cell type. Rows are the methods
    by row total, columns the cell types by column total, all-zero columns dropped. The row labels wear each method's
    colour, the merged analysis black, so a method can be followed across the figures; the fill is a count ramp."""
    M = app["matrix"]
    M = M.loc[M.sum(axis=1).sort_values(ascending=False).index, M.sum().sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=tex_inches(FIG3_PT))
    im = vector_heatmap(ax, M.to_numpy(), cmap=SEQ_CMAP, vmin=0, vmax=M.to_numpy().max())
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.to_numpy()[i, j]
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=MIN_SIZE,
                    color="white" if v > M.to_numpy().max() * 0.55 else "#333333")
    ax.set_xticks(range(M.shape[1]))
    ax.set_xticklabels(M.columns, rotation=45, ha="right", fontsize=MIN_SIZE)
    ax.set_yticks(range(M.shape[0]))
    ax.set_yticklabels(M.index, fontsize=MIN_SIZE, fontweight="bold")
    for lab in ax.get_yticklabels():
        lab.set_color(METHOD_COLORS.get(lab.get_text(), "black"))
    ax.set_xticks(np.arange(-0.5, M.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, M.shape[0], 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.25)
    ax.tick_params(which="minor", length=0)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Interferon-α response genes detected", fontweight="bold", pad=4)
    cb = fig.colorbar(im, ax=ax, fraction=0.018, pad=0.012)
    cb.solids.set_rasterized(False)  # matplotlib rasterises a colour bar of 50 or more steps; kept vector
    # the steps of a vector colour bar are separate quads, and a PDF viewer's anti-aliasing leaves hairlines between
    # them; an edge in each step's own colour closes the gaps, so the bar is smooth, as Figure 4's
    cb.solids.set_edgecolor("face")
    cb.solids.set_linewidth(0.2)
    cb.ax.set_title("genes", fontsize=MIN_SIZE, pad=3)   # the measure only; the panel title names what it shows
    cb.ax.tick_params(labelsize=MIN_SIZE, length=1.5, width=0.3)
    cb.outline.set_linewidth(0.3)
    fig.subplots_adjust(left=0.135, right=0.945, top=0.90, bottom=0.33)
    fit_height(fig)                     # the figure ends just below the longest tick label
    log(f"  Figure 3: {fig.get_size_inches()[1] * 72.27:.3f} TeX pt high (was {FIG3_PT[1]})")
    fig.savefig(fdir / "fig3_blood_k5.pdf", format="pdf", facecolor="white")
    plt.close(fig)
    log(f"wrote fig3_blood_k5.pdf: {M.shape[0]} methods x {M.shape[1]} cell types, largest cell {M.to_numpy().max():.0f}")
    log("  row totals: " + ", ".join(f"{m} {int(v)}" for m, v in M.sum(axis=1).items()))


def _rounded_bar(ax, xc, width, top, color, radius_pt=1.5, linewidth=0.3):
    """One bar of Figure 4a as a PathPatch from the bottom of the y axis to `top`: the two top corners rounded with
    a radius of `radius_pt` points, the bottom corners square on the axis, a thin black outline. The outline is drawn
    in display space and taken back to data coordinates, so the corners are true quarter circles on the log axis and
    the same at every bar height; call it after the axes' position and limits are final."""
    to_px = ax.transData.transform
    (x0, yb), (x1, yt) = to_px([(xc - width / 2, ax.get_ylim()[0]), (xc + width / 2, top)])
    r = min(radius_pt * ax.figure.dpi / 72, (x1 - x0) / 2, yt - yb)
    k = 0.5523 * r                       # cubic Bézier handle for a quarter circle
    verts = [(x0, yb), (x0, yt - r), (x0, yt - r + k), (x0 + r - k, yt), (x0 + r, yt), (x1 - r, yt),
             (x1 - r + k, yt), (x1, yt - r + k), (x1, yt - r), (x1, yb), (x0, yb)]
    codes = [MplPath.MOVETO, MplPath.LINETO] + [MplPath.CURVE4] * 3 + [MplPath.LINETO] + [MplPath.CURVE4] * 3 \
        + [MplPath.LINETO, MplPath.CLOSEPOLY]
    path = MplPath(ax.transData.inverted().transform(verts), codes)
    ax.add_patch(PathPatch(path, facecolor=color, edgecolor="black", linewidth=linewidth, joinstyle="miter"))


def _agreement_heatmap(ax, M, order, cmap, lo, hi, norm=None, values=True, xlabels=True):
    """One pairwise agreement matrix, rows and columns in `order`, the diagonal left blank, cell values printed in
    the house style and the white hairline grid between cells."""
    n = len(order)
    A = M.loc[order, order].to_numpy()
    im = vector_heatmap(ax, A, cmap=cmap, norm=norm, vmin=None if norm else lo, vmax=None if norm else hi)
    if values:
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                v = A[i, j]
                ax.text(j, i, f"{v:.2f}".replace("0.", ".").replace("-", "−"), ha="center", va="center",
                        fontsize=MIN_SIZE, color="white" if v > lo + 0.62 * (hi - lo) else "#404040")
    ax.set_xticks(range(n))
    ax.set_xticklabels(order if xlabels else [""] * n, rotation=45, ha="right", fontsize=MIN_SIZE,
                       fontweight="bold")
    ax.set_yticks(range(n))
    ax.set_yticklabels(order, fontsize=MIN_SIZE, fontweight="bold")
    for labs in (ax.get_xticklabels(), ax.get_yticklabels()):
        for lab in labs:
            lab.set_color(METHOD_COLORS.get(lab.get_text(), "black"))
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.2)
    ax.tick_params(which="minor", length=0)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    return im


def figure4(app, fdir):
    """Figure 4, three panels: panel a the number of significant genes per method, summed
    over the cell types, across the full width with the methods on the x axis, a log scale and the merged analysis in
    black; panel b the pairwise Jaccard index of the significant gene sets at BH < 0.05, on a sequential scale from 0
    to 1 and without a tree of its own; panel c the pairwise Spearman correlation of the ranked lists, with its
    clustering tree seated on the matrix. All three take the order of c's tree, so a bar of a, a row of b and a row of
    c are the same method. Kendall's W goes in the caption, from manuscript_numbers.tex.
    The axes are placed by hand rather than by a grid: the two matrices have to be exactly square and the tree has to
    share the Spearman matrix's x axis to the point, or its leaves do not stand over their columns."""
    S, J = app["spearman"], app["jaccard"]
    order, Z = clustered_order(S)
    n = len(order)
    counts = app["n_sig_total"].reindex(order).fillna(0)
    FIG_W, FIG_H = tex_inches(FIG4_PT)
    LEFT, RIGHT = 0.075, 0.985
    # the gap between the matrices holds c's row labels: the widest, bold at MIN_SIZE, plus the tick pad and 6 pt
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath
    lab_w = max(TextPath((0, 0), m, size=MIN_SIZE, prop=FontProperties(weight="bold")).get_extents().width
                for m in order)
    GAP = (lab_w + plt.rcParams["ytick.major.pad"] + 6) / (FIG_W * 72)
    w = (RIGHT - LEFT - GAP) / 2                      # the width of one matrix, in figure fractions
    h = w * FIG_W / FIG_H                             # the same length in height fractions: a square box
    HM_Y, TREE_H, CBAR_Y = 0.135, 0.058, 0.068
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    # --- a: significant genes per method, the full width, in the order of c's tree ---
    axa = fig.add_axes([LEFT + 0.025, 0.745, RIGHT - LEFT - 0.025, 0.185])
    x = np.arange(n)
    axa.set_yscale("log")
    axa.set_ylim(max(1, counts.min() * 0.55), counts.max() * 3.0)
    axa.set_xlim(-0.7, n - 0.3)
    for xi, m in zip(x, order):           # the limits are final here, as _rounded_bar needs
        _rounded_bar(axa, xi, 0.72, counts[m], METHOD_COLORS.get(m, "grey"))
    for xi, m in zip(x, order):
        v = counts[m]
        axa.text(xi, v * 1.12, f"{int(v):,}", ha="center", va="bottom", fontsize=MIN_SIZE,
                 color=METHOD_COLORS.get(m, "black"))
    axa.set_xticks(x)
    axa.set_xticklabels(order, rotation=45, ha="right", fontsize=MIN_SIZE, fontweight="bold")
    axa.set_ylabel("genes")   # the measure only; BH < 0.05, summed over the cell types: in the caption
    axa.set_title("Genes called", fontweight="bold", pad=3)
    axa.grid(axis="y", color="#ebebeb", linewidth=0.25)
    axa.set_axisbelow(True)
    for sp in ("top", "right"):
        axa.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        axa.spines[sp].set_color("#4d4d4d")
    axa.tick_params(length=0, colors="#404040", labelcolor="#404040")
    # after tick_params, which would otherwise repaint them: the method labels wear their method's colour here as
    # they do in b and c, from the same lookup, with the merged analysis in black
    for lab in axa.get_xticklabels():
        lab.set_color(METHOD_COLORS.get(lab.get_text(), "black"))
    axa.text(-0.075, 1.1, "a", transform=axa.transAxes, fontsize=LABEL_SIZE, fontweight="bold")
    # --- b: the Jaccard matrix, in c's order and with no tree of its own ---
    axb = fig.add_axes([LEFT, HM_Y, w, h])
    imb = _agreement_heatmap(axb, J, order, SEQ_CMAP, 0.0, 1.0)
    top = 1 + TREE_H / h          # the top of c's tree, in the fraction of a matrix's height
    axb.set_title("Overlap of the genes called", fontweight="bold", y=top, pad=3)
    axb.text(-0.17, top + 0.04, "b", transform=axb.transAxes, fontsize=LABEL_SIZE, fontweight="bold")
    # --- c: the Spearman matrix, with its tree standing on it ---
    axc = fig.add_axes([LEFT + w + GAP, HM_Y, w, h])
    M = S.loc[order, order].to_numpy()
    # The scale follows the data: where a pair ranks genes in opposite orders the ramp diverges about zero, from
    # min(-0.2, the lowest value) to 1, so no agreement is its own colour; where every pair agrees to some degree, as on
    # these cohorts, a diverging ramp would spend half its range on values that never occur and leave the panel one
    # flat colour, so the ramp is the sequential one over the values present.
    off = float(np.nanmin(M[~np.eye(n, dtype=bool)]))
    diverging = off < 0
    lo = min(-0.2, off) if diverging else float(np.floor(off * 20) / 20)
    imc = _agreement_heatmap(axc, S, order, DIV_CMAP if diverging else SEQ_CMAP, lo, 1.0,
                             norm=TwoSlopeNorm(vmin=lo, vcenter=0.0, vmax=1.0) if diverging else None)
    # the tree takes the matrix's x extent exactly and sits on its top edge, so each leaf stands over its column
    axt = fig.add_axes([LEFT + w + GAP, HM_Y + h, w, TREE_H])
    _dendrogram(axt, Z, order, S)
    axt.set_title("Ranked-list agreement", fontweight="bold", pad=3)
    axc.text(-0.17, top + 0.04, "c", transform=axc.transAxes, fontsize=LABEL_SIZE, fontweight="bold")
    # --- the colour bars, one under each matrix ---
    for ax, mapp, lab, ticks in ((axb, imb, "Jaccard", [0, 0.5, 1]), (axc, imc, "Spearman ρ", None)):
        pos = ax.get_position()
        cw = w * 0.36
        cax = fig.add_axes([pos.x0 + (pos.width - cw) / 2, CBAR_Y, cw, 0.009])
        cb = fig.colorbar(mapp, cax=cax, orientation="horizontal", **({"ticks": ticks} if ticks else {}))
        cb.solids.set_rasterized(False)  # kept vector, as Figure 3's
        cb.ax.tick_params(labelsize=MIN_SIZE, length=1.5, width=0.3, pad=1, colors="#404040")
        cb.outline.set_linewidth(0.3)
        # the name beside the bar, not under it: under it the text leaves the figure
        cax.text(1.06, 0.5, lab, transform=cax.transAxes, va="center", ha="left", fontsize=MIN_SIZE,
                 color="#404040")
    with scripts_at(MIN_SIZE / BASE_SIZE):                  # the exponents of the log axis's 10^3, 10^4
        fig.savefig(fdir / "fig4_concordance.pdf", format="pdf", facecolor="white")
    plt.close(fig)
    log("wrote fig4_concordance.pdf; clustered order: " + " ".join(order))
    ut = S.to_numpy()[np.triu_indices(n, 1)]
    log(f"  mean pairwise rank correlation {ut.mean():.3f} over {n} methods; "
        f"near-duplicate pairs (rho >= 0.88): " + ", ".join(
            f"{order[i]}-{order[j]} {S.loc[order[i], order[j]]:.2f}"
            for i in range(n) for j in range(i + 1, n) if S.loc[order[i], order[j]] >= 0.88))
    return order


def _dendrogram(ax, Z, order, S):
    """The tree as segments, leaves at 0..n-1 in the matrix's column order."""
    labels = list(S.index)
    n = len(labels)
    pos = {labels.index(m): k for k, m in enumerate(order)}
    nx = {}
    for k, (a, b, h, _) in enumerate(Z):
        xa = pos[int(a)] if a < n else nx[int(a) - n][0]
        xb = pos[int(b)] if b < n else nx[int(b) - n][0]
        ha = 0.0 if a < n else nx[int(a) - n][1]
        hb = 0.0 if b < n else nx[int(b) - n][1]
        ax.plot([xa, xa, xb, xb], [ha, h, h, hb], color="#4d4d4d", linewidth=0.3, solid_joinstyle="miter")
        nx[k] = ((xa + xb) / 2, h)
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(0, max(Z[:, 2]) * 1.04)
    ax.axis("off")


# ---- the numbers the manuscript quotes -------------------------------------------------------------------------
SWEEP_MACRO_PREFIXES = ("Base", "Sweep", "TopSet")   # the sweep's macros; every other macro is the application's


def macro_stage(name):
    """The stage of step 08 that writes a macro (its name without \\num): sweep or application."""
    return "sweep" if name.startswith(SWEEP_MACRO_PREFIXES) else "application"


# ---- the Results' numbers ---------------------------------------------------------------------------------------
# Every number the running text of the Results quotes, computed from the outputs it describes:
# the per-level method tables behind Supplementary Table S1 (write_supp), the top sets under HS_A and HS_B, Table 3's
# best range and widest gap, the shard results (the false positives split by class; the genes every method tested), the
# interferon counts and the significant sets. Counts the text spells out are written as words.
WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
         "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"]
ORDINALS = ["zeroth", "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth",
            "eleventh", "twelfth", "thirteenth"]


def listing(names):
    """A list in the house style: commas, no Oxford comma."""
    names = list(names)
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def distinct_levels(res):
    """(axis, level) pairs with one pair per configuration: the base configuration, BASE_TAG, is a level of
    every axis but is counted once, under the first axis that has it, so every count of levels or configurations counts
    each distinct configuration once. The figures and tables still show the base on every axis."""
    seen, out = set(), []
    for ax, a in res.items():
        for lev, tag in zip(a["levels"], a["tags"]):
            if tag not in seen:
                seen.add(tag); out.append((ax, lev))
    return out


def name_list(names):
    """Methods as running text: "a", "a and b" or "a, b and c", the merged analysis last, and "none" when empty."""
    names = [m for m in names if m != MERGED] + ["the merged analysis"] * (MERGED in names)
    return " and ".join(x for x in (", ".join(names[:-1]), names[-1]) if x) if names else "none"


def sweep_numbers(res, lv, res_b, bs, bs_b):
    """The Results' numbers from the simulation: res and res_b, axis_results under HS_A and HS_B; lv, write_supp's
    method table per (axis, level) under HS_A; bs and bs_b, base_table() under HS_A and HS_B. Macro names
    start with Sweep, so they belong to the sweep stage."""
    f3, f2 = (lambda v: f"{v:.3f}"), (lambda v: f"{v:.2f}")
    i = lambda v: str(int(round(float(v))))  # noqa: E731
    best_mcc = lambda ax, l: res[ax]["ts"][l]["best_mcc"]  # noqa: E731
    best = lambda ax, l: res[ax]["ts"][l]["best"]  # noqa: E731
    meta = lambda ax, l: lv[(ax, l)].drop(index=MERGED)["mcc"].max()  # noqa: E731
    allv = distinct_levels(res)          # each configuration once, the base among them
    base = lv[("batch effect", AXIS_STYLE["batch effect"]["base"])]
    n = {}
    # Determinants of performance
    for key, ax, l in [("DonorsFour", "donors per cohort", "4"), ("DonorsFourHundred", "donors per cohort", "400"),
                       ("EffectHalf", "median effect size", "0.5"), ("EffectTwo", "median effect size", "2"),
                       ("CohortsTwo", "number of cohorts", "2"), ("CohortsTwenty", "number of cohorts", "20"),
                       ("DonorSdLow", "between-donor SD", "0.25"), ("DonorSdHigh", "between-donor SD", "0.75")]:
        n[f"SweepBest{key}"] = f3(best_mcc(ax, l))
    four_donors = {f2(lv[("donors per cohort", "4")].loc[m, "mcc"]) for m in ("FEM", "REM")}
    if len(four_donors) != 1:   # the text gives one value for both
        raise SystemExit(f"FEM and REM have different MCCs with 4 donors per cohort: {sorted(four_donors)}")
    n["SweepMccFEMREMDonorsFour"] = four_donors.pop()
    rng = {ax: a["best_range"][1] - a["best_range"][0] for ax, a in res.items()}
    n["SweepRangeCohortSpecific"] = f3(rng["proportion of cohort-specific genes"])
    n["SweepAxesNarrowWords"] = WORDS[sum(v < 0.05 for v in rng.values())]
    dmax = {ax: a["delta_max"] for ax, a in res.items()}
    n["SweepDeltaMin"] = f3(min(dmax.values()))
    n["SweepDeltaDonors"] = f3(dmax["donors per cohort"])
    n["SweepDeltaCase"] = f3(dmax["case-control imbalance"])
    # Ranking of the methods
    n["SweepBestrOP"] = str(sum(best(*k) == "rOP" for k in allv))
    n["SweepWholeAxisrOPWords"] = WORDS[sum(all("rOP" in a["ts"][l]["set"] for l in a["levels"]) for a in res.values())]
    four = ["FEM", "logit", "AWFisher", "minP"]
    n["SweepCohortSpecificRateFourLow"] = f2(base.loc[four, "cohort_specific_rate"].min())
    n["SweepCohortSpecificRateFourHigh"] = f2(base.loc[four, "cohort_specific_rate"].max())
    n["SweepCohortSpecificRaterOP"] = f3(base.loc["rOP", "cohort_specific_rate"])
    # the Discussion's methods that a single strong cohort can dominate
    seven = ["FEM", "Fisher", "Stouffer", "wStouffer", "logit", "AWFisher", "minP"]
    n["SweepCohortSpecificRateSevenLow"] = f2(base.loc[seven, "cohort_specific_rate"].min())
    n["SweepCohortSpecificRateSevenHigh"] = f2(base.loc[seven, "cohort_specific_rate"].max())
    # the merged analysis and cohort-specific genes: its rate at the base, at the two decimals of the
    # methods that call many of them, and its MCC and rOP's with no cohort-specific genes
    n["SweepCohortSpecificRateMerged"] = f2(base.loc[MERGED, "cohort_specific_rate"])
    n["SweepMccMergedNoCohortSpecific"] = f3(lv[("proportion of cohort-specific genes", "0")].loc[MERGED, "mcc"])
    n["SweepMccrOPNoCohortSpecific"] = f3(lv[("proportion of cohort-specific genes", "0")].loc["rOP", "mcc"])
    # the largest false-positive rate on null genes at the base, rounded up to three decimals, since the caption of
    # Supplementary Figure S2 says that every rate is below it
    n["SweepNullRateBound"] = f3(np.floor(base.fpr_null.max() * 1000 + 1) / 1000)
    # Supplementary Figure S2's alt text: the methods whose observed FDR at the base is below the level at which genes
    # are called, and the others, each from the lowest to the highest FDR
    for key, t in (("Hsa", bs), ("Hsb", bs_b)):
        fdr = observed_fdr(t).set_axis(t.method.map(shown)).sort_index()          # methods with one FDR by name
        fdr = fdr.iloc[np.argsort(fdr.round(9).to_numpy(), kind="stable")]
        n[f"SweepFdrBelow{key}"] = name_list(list(fdr.index[fdr < CALL_LEVEL]))
        n[f"SweepFdrAbove{key}"] = name_list(list(fdr.index[fdr >= CALL_LEVEL]))
    n["SweepSensFourLow"], n["SweepSensFourHigh"] = f2(base.loc[four, "sens"].min()), f2(base.loc[four, "sens"].max())
    n["SweepSensrOP"] = f2(base.loc["rOP", "sens"])
    n["SweepMccFEMCohortSpecificHigh"] = f3(lv[("proportion of cohort-specific genes", "0.75")].loc["FEM", "mcc"])
    n["SweepSensSR"], n["SweepSensPR"] = f2(base.loc["SR", "sens"]), f2(base.loc["PR", "sens"])
    tba = base_table(BASE_TAG, universe="tested_by_all").assign(method=lambda d: d.method.map(shown)).set_index("method")
    n["SweepSensTestedSR"], n["SweepSensTestedPR"], n["SweepSensTestedrOP"] = (f2(tba.loc[m, "sens"])
                                                                                for m in ("SR", "PR", "rOP"))
    last = pd.Series([lv[k]["mcc"].idxmin() for k in allv]).value_counts()
    for m in ("SR", "minP", "PR"):
        n[f"SweepLast{m}"] = str(int(last.get(m, 0)))
    leaders_b = pd.Series([res_b[ax]["ts"][l]["best"] for ax, l in distinct_levels(res_b)]).value_counts()
    n["SweepHsbBestAWFisher"], n["SweepHsbBestFisher"] = str(int(leaders_b.get("AWFisher", 0))), \
        str(int(leaders_b.get("Fisher", 0)))
    # Configurations favouring other methods
    out = [k for k in allv if "rOP" not in res[k[0]]["ts"][k[1]]["set"]]
    other = [k for k in out if best(*k) != MERGED]
    n["SweepOutsiderOP"] = str(len(out))
    n["SweepOutsideMergedWords"], n["SweepOutsideOtherWords"] = WORDS[len(out) - len(other)], WORDS[len(other)]
    gaps = [res[ax]["ts"][l]["mcc"][best(ax, l)] - res[ax]["ts"][l]["mcc"]["rOP"] for ax, l in other]
    n["SweepOutsideGapLow"], n["SweepOutsideGapHigh"] = f3(min(gaps)), f3(max(gaps))
    fewer = [k for k in other if lv[k].loc[best(*k), "sens"] < lv[k].loc["rOP", "sens"]]   # won on false positives
    n["SweepFewerFPWords"], n["SweepMoreDEWords"] = WORDS[len(fewer)], WORDS[len(other) - len(fewer)]
    rem = [k for k in other if best(*k) == "REM"]
    n["SweepCohortSpecificRateREM"] = f3(max(lv[k].loc["REM", "cohort_specific_rate"] for k in rem))
    n["SweepCohortSpecificRaterOPREMLow"] = f3(min(lv[k].loc["rOP", "cohort_specific_rate"] for k in rem))
    n["SweepCohortSpecificRaterOPREMHigh"] = f3(max(lv[k].loc["rOP", "cohort_specific_rate"] for k in rem))
    k2 = lv[("number of cohorts", "2")]
    n["SweepCohortSpecificRaterOPTwoCohorts"] = f2(k2.loc["rOP", "cohort_specific_rate"])
    n["SweepCohortSpecificRatemaxPTwoCohorts"] = f3(k2.loc["maxP", "cohort_specific_rate"])
    for key, ax, l, m in [("FisherNoCohortSpecific", "proportion of cohort-specific genes", "0", "Fisher"),
                          ("StoufferFour", "donors per cohort", "4", "Stouffer"),
                          ("StoufferTen", "donors per cohort", "10", "Stouffer"),
                          ("maxPEffectTwo", "median effect size", "2", "maxP"),
                          ("maxPEffectThree", "median effect size", "3", "maxP")]:
        n[f"SweepSens{key}"] = f2(lv[(ax, l)].loc[m, "sens"])
        n[f"SweepSensrOP{key}"] = f2(lv[(ax, l)].loc["rOP", "sens"])
    # Meta-analysis versus merged analysis
    n["SweepMergedBestWords"] = WORDS[sum(best(*k) == MERGED for k in allv)]
    n["SweepMergedBelow"] = str(sum(lv[k].loc[MERGED, "mcc"] < meta(*k) for k in allv))
    cp = [("case-control imbalance", l) for l in ("0.5", "0.6", "0.7", "0.8")]
    n["SweepMergedCaseLow"], n["SweepMergedCaseHigh"] = (f3(lv[k].loc[MERGED, "mcc"]) for k in (cp[0], cp[-1]))
    n["SweepMergedCaseSens"] = f2(np.median([lv[k].loc[MERGED, "sens"] for k in cp]))
    n["SweepMergedCaseFPLow"], n["SweepMergedCaseFPHigh"] = i(lv[cp[0]].loc[MERGED, "fp"]), i(lv[cp[-1]].loc[MERGED, "fp"])
    n["SweepMergedCaseNullFP"] = i(lv[cp[-1]].loc[MERGED, "fp_null"])
    n["SweeprOPCaseFP"] = i(np.median([lv[k].loc["rOP", "fp"] for k in cp]))
    dn = [("donors per cohort", l) for l in ("100", "200", "400")]
    for key, k in zip(("Hundred", "TwoHundred", "FourHundred"), dn):
        n[f"SweepMergedDonors{key}"] = f3(lv[k].loc[MERGED, "mcc"])
        n[f"SweepMergedNullFPDonors{key}"] = i(lv[k].loc[MERGED, "fp_null"])
    # null false positives of the merged analysis: at the lowest batch effect, and the most over the axis
    bel = res["batch effect"]["levels"]
    n["SweepMergedNullFPBatchLow"] = i(lv[("batch effect", bel[0])].loc[MERGED, "fp_null"])
    n["SweepMergedNullFPBatchMax"] = i(max(lv[("batch effect", l)].loc[MERGED, "fp_null"] for l in bel))
    n["SweepBestMetaDonorsLow"] = f3(min(meta(*k) for k in dn))
    n["SweepBestMetaDonorsHigh"] = f3(max(meta(*k) for k in dn))
    n["SweepMergedLastWords"] = WORDS[sum(lv[k]["mcc"].idxmin() == MERGED for k in cp[2:] + dn)]
    return n


def app_numbers(app):
    """The Results' numbers from the lupus cohorts: the interferon totals and their spread over the cell types, the
    merged analysis's rank as a word, the significant-set sizes, and the five methods that called fewest interferon
    genes set against the share of cohort-specific genes each called at the base configuration of the simulation
    (base_table, which reads the sweep's base shard)."""
    n = {}
    M = app["matrix"]
    tot = M.sum(axis=1).sort_values(ascending=False)
    n["IfnMax"], n["IfnMaxMethod"] = str(int(tot.iloc[0])), tot.index[0]
    n["IfnMin"], n["IfnMinMethod"] = str(int(tot.iloc[-1])), tot.index[-1]
    n["IfnRatio"] = f"{tot.iloc[0] / tot.iloc[-1]:.1f}"
    share = M.sum(axis=0) / M.to_numpy().sum()
    top = share.idxmax()
    n["IfnTopCellType"], n["IfnTopShare"] = top[0].lower() + top[1:], f"{100 * share.max():.0f}"
    n["MergedIfnRankWord"] = ORDINALS[list(tot.index).index(MERGED) + 1]
    rate = base_table(BASE_TAG).assign(method=lambda d: d.method.map(shown)).set_index("method").cohort_specific_rate
    k = max(j for j in range(1, len(tot)) if set(tot.index[-j:]) == set(rate.reindex(tot.index).nsmallest(j).index))
    n["IfnFewestWords"], n["IfnFewestMethods"] = WORDS[k], listing(tot.index[-k:])
    sizes = app["n_sig_total"]
    n["SetSizeMin"], n["SetSizeMinMethod"] = str(int(sizes.min())), sizes.idxmin()
    n["IfnSetSize"] = str(len(ifn_genes()))                       # the Hallmark set's genes, from the GMT
    n["IfnGenesTestableLow"], n["IfnGenesTestableHigh"] = str(int(app["counts"].n_ifn.min())), str(int(app["counts"].n_ifn.max()))
    return n


def write_numbers(ndir, res, bs, app, order, ran=("sweep", "application"), extra=None):
    """Every number the manuscript quotes from the benchmark, as LaTeX macros it can input, so that none is typed by
    hand. `ran` names the stages this run computed: only their macros are rewritten, and the other stage's are kept
    from the manuscript_numbers.tsv already in `ndir`, so a run of one stage alone leaves the other stage's numbers in
    place."""
    num = {}
    if app is not None:
        S, J = app["spearman"], app["jaccard"]
        n = len(S)
        ut = lambda X: float(X.to_numpy()[np.triu_indices(n, 1)].mean())  # noqa: E731
        tot = app["n_sig_total"]
        ifn_tot = app["matrix"].sum(axis=1).sort_values(ascending=False)
        rank_merged = int(list(ifn_tot.index).index(MERGED) + 1) if MERGED in ifn_tot.index else -1
        num.update({
            "KendallW": f"{app['kendall_w']:.2f}",
            "KendallWMethods": str(len(app["matrix"])),
            "KendallWCellTypes": str(app["n_cell_types"]),
            "MergedIfnDetected": f"{int(ifn_tot.get(MERGED, 0))}",
            "MergedIfnRank": str(rank_merged),
            "MeanRankCorrelation": f"{ut(S):.3f}",
            "MeanOverlap": f"{ut(J):.3f}",
            "AgreementMethods": str(n),
            "MergedGenesCalled": f"{int(tot.get(MERGED, 0))}",
            "MergedFemAgreement": f"{S.loc[MERGED, 'FEM']:.2f}" if MERGED in S.index else "NA",
            "IfnGenesTestable": f"{int(app['counts'].n_ifn.min())}-{int(app['counts'].n_ifn.max())}",
            "ClusteredOrder": ", ".join(order or []),
        })
    if res:
        base = bs.assign(method=bs.method.map(shown)).set_index("method")
        best12 = base.drop(index=[MERGED], errors="ignore").mcc.idxmax()
        num.update({
            "BaseBestMethod": shown(base.mcc.idxmax()),
            "BaseBestMcc": f"{base.mcc.max():.3f}",
            "BaseMergedMcc": f"{base.mcc.get(MERGED, np.nan):.3f}",
            "BaseBestTwelveMethod": best12,
            "BaseBestTwelveMcc": f"{base.mcc[best12]:.3f}",
            "SweepAxes": str(len(res)),
            "SweepLevels": str(len(distinct_levels(res))),    # distinct configurations, the base once
        })
        allsets = [res[ax]["ts"][l]["set"] for ax, l in distinct_levels(res)]   # each configuration once
        memb = {m: sum(m in s for s in allsets) for m in sorted({m for s in allsets for m in s})}
        for m, c in sorted(memb.items(), key=lambda kv: -kv[1]):
            num[f"TopSet{m.replace(' / ', '')}"] = str(c)
        num["TopSetUniversal"] = ", ".join(sorted(set.intersection(*[set(s) for s in allsets]))) or "none"
    num.update(extra or {})   # cohort_numbers() and solve_numbers(), from the stages run
    old_f = ndir / "manuscript_numbers.tsv"
    kept = {}
    if old_f.exists():
        old = pd.read_csv(old_f, sep="\t", dtype=str, keep_default_na=False)
        kept = {m[len("\\num"):]: v for m, v in zip(old.macro, old.value) if macro_stage(m[len("\\num"):]) not in ran}
    # the application's macros first, then the sweep's, as a run of both stages writes them
    num = {k: v for st in ("application", "sweep") for k, v in {**kept, **num}.items() if macro_stage(k) == st}
    if kept:
        log(f"kept {len(kept)} macros of the stage not run ({', '.join(sorted({macro_stage(k) for k in kept}))})")
    lines = [f"% generated by 08_tables_figures.py on {pd.Timestamp.today():%Y-%m-%d} - do not edit"]
    lines += [f"\\newcommand{{\\num{k}}}{{{v}}}" for k, v in num.items()]
    (ndir / "manuscript_numbers.tex").write_text("\n".join(lines) + "\n")
    pd.DataFrame({"macro": [f"\\num{k}" for k in num], "value": list(num.values())}).to_csv(
        ndir / "manuscript_numbers.tsv", sep="\t", index=False)
    log(f"wrote manuscript_numbers.tex and .tsv ({len(num)} numbers)")
    return num


def log_other_best(res):
    """Log the configurations where the best method is not the one with the highest mean MCC over the replicates."""
    ks = [(ax, l) for ax, l in distinct_levels(res) if res[ax]["ts"][l]["best"] != res[ax]["ts"][l]["mean_best"]]
    log(f"{next(iter(res.values()))['truth']}: the highest mean MCC over the replicates is of another method than the "
        f"best in {len(ks)} configurations"
        + "".join(f"; {ax} {l}: best {res[ax]['ts'][l]['best']}, by the mean {res[ax]['ts'][l]['mean_best']}"
                  for ax, l in ks))


def write_topsets(res, ndir, name="topsets.tsv"):
    rows = []
    for ax, a in res.items():
        for lev in a["levels"]:
            o = a["ts"][lev]
            rows.append(dict(axis=a["title"], level=lev, tag=a["tags"][a["levels"].index(lev)], best=o["best"],
                             best_mcc=round(o["best_mcc"], 4), top_set=", ".join(sorted(o["set"])),
                             top_set_size=len(o["set"]), reorder=round(a["reorder"], 4),
                             best_range_lo=round(a["best_range"][0], 4), best_range_hi=round(a["best_range"][1], 4),
                             delta_max=round(a["delta_max"], 4)))
    pd.DataFrame(rows).to_csv(ndir / name, sep="\t", index=False)
    log(f"wrote {name} ({len(rows)} levels)")


def install(fdir, tdir):
    """Copy the figures and tables where the manuscript reads them: manuscript/figures/ and results/tables/.
    REPO comes from config, which reads REPO_ROOT: in a job this file lives in the read-only snapshot, whose parent
    is the snapshots folder and not the checkout. Both
    folders, and manuscript/ itself, are created when missing, as in the Zenodo archive, which has neither."""
    mf = REPO / "manuscript" / "figures"
    rt = REPO / "results" / "tables"
    mf.mkdir(parents=True, exist_ok=True)
    rt.mkdir(parents=True, exist_ok=True)
    for f in sorted(fdir.glob("fig*.pdf")):
        shutil.copy2(f, mf / f.name)
    for f in sorted(tdir.glob("*")):
        shutil.copy2(f, rt / f.name)
    shutil.copy2(fdir.parent / "manuscript_numbers.tex", REPO / "manuscript" / "manuscript_numbers.tex")
    log(f"installed the figures into {mf} and the tables into {rt}, and manuscript_numbers.tex into manuscript/")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    flags = {a for a in sys.argv[1:] if a.startswith("--")}
    stage = args[0] if args else "all"
    if stage not in ("sweep", "application", "all"):
        raise SystemExit("usage: 08_tables_figures.py [sweep|application|all] [--install]")
    fdir, tdir = OUT / "figures", OUT / "tables"
    for d in (fdir, tdir):
        d.mkdir(parents=True, exist_ok=True)
    res, bs, app, order = {}, None, None, None
    if stage in ("sweep", "all"):
        res = axis_results(AXES)
        if res:
            log(f"{len(res)} axes, in panel order (the reorder statistic, lowest first): "
                + ", ".join(f"{k} {a['reorder']:.3f}" for k, a in res.items()))
            for ax, a in res.items():
                for lev in a["levels"]:
                    o = a["ts"][lev]
                    log(f"  {ax:<18s} {lev:<6s} best {o['best']:<10s} {o['best_mcc']:.3f}  "
                        f"top set ({len(o['set'])}): {', '.join(sorted(o['set']))}")
            log_other_best(res)
            write_topsets(res, OUT)
            write_table3(res, tdir)
            bs, lv = write_supp(res, tdir)
            figure2(res, fdir)
            # HS_B: the same functions under the other truth, the axes put in Figure 2's panel order so the two
            # figures compare panel by panel: the supplementary figure, the top sets and Supplementary Table S2, and
            # the two leader counts the Results quote
            res_b = axis_results({k: AXES[k] for k in res}, truth="HS_B")
            res_b = {k: res_b[k] for k in res}
            log_other_best(res_b)
            write_topsets(res_b, tdir, name="topsets_hsb.tsv")
            bs_b, _ = write_supp(res_b, tdir, truth="HS_B")
            figure_sensitivity(bs, bs_b, fdir)
            figure2(res_b, fdir, fname="figS_hsb_simulation.pdf", size_pt=SUPP_FIG_PT)
            results_numbers = sweep_numbers(res, lv, res_b, bs, bs_b)
    if stage in ("application", "all"):
        d = read_methods()
        app = application(d)
        app["counts"].to_csv(OUT / "application_ifn_counts.tsv", sep="\t", index=False)
        pd.concat([app["spearman"].stack().rename("spearman"), app["jaccard"].stack().rename("jaccard")],
                  axis=1).reset_index(names=["method_1", "method_2"]).to_csv(
            OUT / "application_agreement.tsv", sep="\t", index=False)
        log(f"application: {d.cell_type.nunique()} cell types, {d.method.nunique()} methods, "
            f"Kendall's W {app['kendall_w']:.2f} over {app['n_cell_types']} cell types with a detection")
        figure3(app, fdir)
        order = figure4(app, fdir)
    extra = {}
    if res:
        extra.update(solve_numbers())
        extra.update(measured_numbers())
        extra.update(design_numbers())
        extra.update(results_numbers)
    if app is not None:
        extra.update(cohort_numbers(sorted(d.cell_type.unique())))
        extra.update(app_numbers(app))
    write_numbers(OUT, res, bs, app, order, ran=("sweep", "application") if stage == "all" else (stage,), extra=extra)
    if "--install" in flags:
        if OUT_NAME != "08_tables_figures":
            raise SystemExit(f"--install installs only from 08_tables_figures, not from {OUT_NAME}")
        install(fdir, tdir)
    log("done")


if __name__ == "__main__":
    main()
