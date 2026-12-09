# Step 01: quality control -> ambient RNA correction -> doublet detection, per dataset.
#   - QC: per-cell metrics (scanpy calculate_qc_metrics), MAD outlier flags per sample over all its libraries;
#   - ambient RNA: DecontX (Yang et al. 2020) per 10x library on its QC-passed cells, with the library's empty droplets
#     as background where raw droplets exist;
#   - doublets: scDblFinder per library with an explicit expected doublet rate; doublets are left in and marked
#     (class and score), and removed at clustering, before integration. An scDblFinder training failure, which
#     scDblFinder reports only as a warning, stops the step.
# The gene filter is not applied here but once on the merged data (step 02).
# Usage: python 01_quality_control.py <dataset> [--stage qc | library [i] | merge]
#   (no --stage: all three in one process; stages: see the driver below)
#   PIPELINE_OUT: the output root; REF_DIR: the folder of 10x Genomics' refdata-gex-GRCh38-2024-A reference
# Input: $PIPELINE_OUT/input/<dataset>/libraries.tsv and the per-library files it lists (step 00);
#   pipeline_py/inputs/datasets.tsv (doublet design of the dataset)
# Output: $PIPELINE_OUT/py/datasets/<dataset>/01_quality_control/: cells.tsv (every labelled cell,
#   its metrics and the outcome of each filter), libraries.tsv, samples/<sample>.h5ad (QC-passed cells, doublets
#   included and marked), plots/<sample>.pdf

from typing import Literal

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import seaborn as sns
from rpy2.robjects import numpy2ri
from rpy2.robjects.conversion import localconverter
from scipy.sparse import csc_matrix
from scipy.special import logit
from scipy.stats import median_abs_deviation

import sys
from config import DATASETS, DBL_RATE_PER_1K, INPUT_ROOT, REF_DIR, dataset_dir, log
from config import from_r  # arrays copied out of R (config.from_r)

# Suppress verbose logging from Scanpy
sc.settings.verbosity = 0

# Set figure parameters for clean, minimal plots
sc.set_figure_params(dpi=80, facecolor="white", frameon=False)

import logging

import rpy2.rinterface_lib.callbacks as rcb
import rpy2.robjects as ro
from rpy2.robjects import pandas2ri

rcb.logger.setLevel(logging.ERROR)

# R packages for ambient RNA correction (DecontX) and doublet detection (scDblFinder)
ro.r("suppressMessages({library(decontX); library(SingleCellExperiment)})")

ro.r("suppressMessages({library(scater); library(scDblFinder); library(SingleCellExperiment); library(BiocParallel)})")


def mad_thresholds(values: pd.Series, nmads: float) -> tuple[float, float]:
    """Thresholds `nmads` median absolute deviations below and above the median of `values`."""
    median, mad = np.median(values), median_abs_deviation(values)
    return median - nmads * mad, median + nmads * mad


def is_outlier(
    adata: ad.AnnData,
    metric: str,
    nmads: float,
    side: Literal["both", "upper"] = "both",
) -> pd.Series:
    """Flag the cells beyond the MAD thresholds of `metric`, on both sides or only above."""
    values = adata.obs[metric]
    lower, upper = mad_thresholds(values, nmads)
    return values > upper if side == "upper" else (values < lower) | (values > upper)


def qc_metrics(adata):  # per-cell metrics, computed per library: each cell's values depend only on its own counts
    # mitochondrial genes
    adata.var["mt"] = adata.var_names.str.startswith("MT-")
    # ribosomal genes
    adata.var["ribo"] = adata.var_names.str.startswith(("RPS", "RPL"))
    # hemoglobin genes.
    adata.var["hb"] = adata.var_names.str.contains(r"^HB[ABDEGMQZ]\d*(?!\w)")
    sc.pp.calculate_qc_metrics(
        adata, qc_vars=["mt", "ribo", "hb"], inplace=True, percent_top=[20], log1p=True
    )
    # the metric plots run per sample in qc_flags, where the sample's cells are together
    # mitochondrial fraction on the logit scale, with a pseudocount
    mt_fraction = (adata.obs["total_counts_mt"] + 1) / (adata.obs["total_counts"] + 2)
    adata.obs["logit_mt_fraction"] = logit(mt_fraction)
    return adata


def qc_flags(adata, pdf):  # MAD thresholds per sample; only adata.obs is read
    # pdf: the sample's PdfPages, which receives every plot of the sample
    # distributions of the QC metrics
    p1 = sns.displot(adata.obs["total_counts"], bins=100, kde=False)
    pdf.savefig(p1.figure); plt.close(p1.figure)
    p2 = sc.pl.violin(adata, "pct_counts_mt", show=False)
    pdf.savefig(plt.gcf()); plt.close("all")
    p3 = sc.pl.scatter(adata, "total_counts", "n_genes_by_counts", color="pct_counts_mt", show=False)
    pdf.savefig(plt.gcf()); plt.close("all")
    # metric: (number of MADs, side flagged)
    qc_filters = {
        "log1p_total_counts": (5, "both"),
        "log1p_n_genes_by_counts": (5, "both"),
        "pct_counts_in_top_20_genes": (5, "both"),
        "logit_mt_fraction": (3, "upper"),
    }

    flags = {
        metric: is_outlier(adata, metric, nmads, side)
        for metric, (nmads, side) in qc_filters.items()
    }
    adata.obs["outlier"] = (
        flags["log1p_total_counts"]
        | flags["log1p_n_genes_by_counts"]
        | flags["pct_counts_in_top_20_genes"]
    )
    adata.obs["mt_outlier"] = flags["logit_mt_fraction"] & (adata.obs["pct_counts_mt"] > 8)
    for metric, flag in flags.items():  # keep each flag for the per-filter report
        adata.obs[f"flag_{metric}"] = flag
    # histogram of each metric with its thresholds (dashed: the 8% mitochondrial floor)
    fig, axes = plt.subplots(1, len(qc_filters), figsize=(16, 3.5))
    for ax, (metric, (nmads, side)) in zip(axes, qc_filters.items(), strict=True):
        sns.histplot(adata.obs[metric], bins=100, ax=ax)
        lower, upper = mad_thresholds(adata.obs[metric], nmads)
        for threshold in [upper] if side == "upper" else [lower, upper]:
            ax.axvline(threshold, color="red")
    axes[-1].axvline(logit(0.08), color="red", linestyle="--")
    plt.tight_layout()
    pdf.savefig(fig); plt.close(fig)
    log(f"Total number of cells: {adata.n_obs}")
    record = adata.obs.copy()  # keep the metrics of all cells for the report
    adata = adata[(~adata.obs.outlier) & (~adata.obs.mt_outlier)].copy()

    log(f"Number of cells after filtering of low quality cells: {adata.n_obs}")
    # the QC-passed cells
    p1 = sc.pl.scatter(adata, "total_counts", "n_genes_by_counts", color="pct_counts_mt", show=False)
    pdf.savefig(plt.gcf()); plt.close("all")
    return adata, record


def ambient(adata, data_tod):  # run once per 10x library (ambient RNA is shared by the library's samples)
    # clusters for DecontX, from a normalised, log-transformed copy
    adata_pp = adata.copy()
    sc.pp.normalize_total(adata_pp, target_sum=1e4)
    sc.pp.log1p(adata_pp)
    sc.pp.pca(adata_pp, random_state=0)  # scanpy's default seed, written out
    sc.pp.neighbors(adata_pp, random_state=0)
    sc.tl.leiden(
        adata_pp, key_added="soupx_groups", flavor="igraph", n_iterations=2, directed=False,
        random_state=0,
    )

    # the clusters, passed to DecontX as z
    adata.obs["soupx_groups"] = adata_pp.obs["soupx_groups"]
    del adata_pp
    cells = adata.obs_names
    genes = adata.var_names
    data = adata.X.T
    # the raw droplets come from the library's raw_feature_bc_matrix.h5 (data_tod argument)
    data_csc = data.tocsc()

    # Extract sparse components and cast to correct types
    x = data_csc.data.astype(np.float64)
    i = data_csc.indices.astype(np.int32)
    p = data_csc.indptr.astype(np.int32)
    dims = np.array(data_csc.shape, dtype=np.int32)

    with localconverter(ro.default_converter + pandas2ri.converter + numpy2ri.converter):
        ro.globalenv["x"] = x
        ro.globalenv["i"] = i
        ro.globalenv["p"] = p
        ro.globalenv["dims"] = dims

        ro.globalenv["genes"] = np.array(genes)
        ro.globalenv["cells"] = np.array(cells)
        ro.globalenv["soupx_groups"] = adata.obs["soupx_groups"].to_numpy()
        # the raw droplets are already subset to the cells' genes, so their names are not passed
        ro.globalenv["has_tod"] = data_tod is not None  # deposited matrices have no raw droplets
        if data_tod is not None:
            data_tod_csc = data_tod.tocsc()
            ro.globalenv["x_tod"] = data_tod_csc.data.astype(np.float64)
            ro.globalenv["i_tod"] = data_tod_csc.indices.astype(np.int32)
            ro.globalenv["p_tod"] = data_tod_csc.indptr.astype(np.int32)
            ro.globalenv["dims_tod"] = np.array(data_tod_csc.shape, dtype=np.int32)
    # DecontX in R, with the clusters above (z), the empty droplets as background where present, and seed 12345
    ro.r("""
library(Matrix)

# Manually coerce types to avoid "array" class errors
x <- as.numeric(x)
i <- as.integer(i)
p <- as.integer(p)
dims <- as.integer(dims)

# CHANGED: x_tod/i_tod/p_tod/dims_tod coerced below, only when raw droplets exist

# Reconstruct sparse matrices
data <- new("dgCMatrix",
            Dim = dims,
            x = x,
            i = i,
            p = p)

# Assign row and column names
rownames(data) <- genes
colnames(data) <- cells
# CHANGED: data_tod built in the DecontX block below; its names are not needed by DecontX

# CHANGED: DecontX instead of SoupX, with the notebook's clusters (z) and seed 12345
bg <- NULL
if (has_tod) {
  bg <- SingleCellExperiment(list(counts = new("dgCMatrix", Dim = as.integer(dims_tod), x = as.numeric(x_tod),
                                               i = as.integer(i_tod), p = as.integer(p_tod))))
}
sce <- decontX(SingleCellExperiment(list(counts = data)), z = soupx_groups, background = bg, seed = 12345)
out <- as(round(decontXcounts(sce)), "CsparseMatrix")  # CHANGED: rounding as SoupX adjustCounts(roundToInt = TRUE)
contamination <- sce$decontX_contamination
""")
    with localconverter(ro.default_converter + pandas2ri.converter + numpy2ri.converter):
        out_py = ro.conversion.rpy2py(ro.globalenv["out"])
        contamination = from_r(ro.globalenv["contamination"])  # DecontX's per-cell contamination estimate

    x = from_r(out_py.slots["x"])
    i = from_r(out_py.slots["i"])
    p = from_r(out_py.slots["p"])
    shape = tuple(out_py.slots["Dim"])

    out_matrix = csc_matrix((x, i, p), shape=shape)
    # raw counts kept in a layer; the corrected counts become X
    adata.layers["counts"] = adata.X.copy()
    adata.layers["decontX_counts"] = out_matrix.T.tocsr()
    adata.X = adata.layers["decontX_counts"]
    adata.obs["decontX_contamination"] = contamination
    return adata


# The gene filter (sc.pp.filter_genes(adata, min_cells=20)) is not applied per sample here but
# once on the merged data: joining samples with different gene sets would replace real
# counts with zeros, and scDblFinder selects its own features from the library's cells.


def doublets(adata, dbr):  # run once per 10x library; dbr, the expected doublet rate
    data_mat = adata.X.T
    data_mat = adata.X.T.tocsc()

    x = data_mat.data.astype(np.float64)
    i = data_mat.indices.astype(np.int32)
    p = data_mat.indptr.astype(np.int32)
    dims = np.array(data_mat.shape, dtype=np.int32)

    with localconverter(ro.default_converter + numpy2ri.converter):
        ro.globalenv["x"] = x
        ro.globalenv["i"] = i
        ro.globalenv["p"] = p
        ro.globalenv["dims"] = dims
        ro.globalenv["dbr"] = dbr  # explicit expected doublet rate
    # scDblFinder in R, seed 123
    ro.r("""
x <- as.numeric(x)
i <- as.integer(i)
p <- as.integer(p)
dims <- as.integer(dims)

data_mat <- new("dgCMatrix", Dim = dims, x = x, i = i, p = p)

set.seed(123)
# CHANGED (sc-meta-analysis): scDblFinder reports a failed xgboost training iteration only as a
# warning ("A training iteration failed with the error: ...") and still returns classes; here it stops the step
sce <- withCallingHandlers(
  scDblFinder(SingleCellExperiment(list(counts = data_mat)), dbr = dbr),  # CHANGED: dbr passed
  warning = function(w) if (grepl("training iteration failed", conditionMessage(w), fixed = TRUE))
    stop("scDblFinder training failed: ", conditionMessage(w)))

doublet_score <- sce$scDblFinder.score
doublet_class <- sce$scDblFinder.class
""")
    doublet_score = from_r(ro.globalenv["doublet_score"])
    doublet_class = from_r(ro.r("as.character(doublet_class)"))
    adata.obs["scDblFinder_score"] = doublet_score
    adata.obs["scDblFinder_class"] = doublet_class
    log(adata.obs.scDblFinder_class.value_counts().to_dict())
    return adata


# Driver: the steps above run over the dataset's samples and libraries in three stages:
#   python 01_quality_control.py <dataset> --stage qc           A: per-cell metrics, MAD flags per sample
#   python 01_quality_control.py <dataset> --stage library [i]  B: library i (default SLURM_ARRAY_TASK_ID):
#                                                               DecontX, expected doublet rate and check, scDblFinder
#   python 01_quality_control.py <dataset> --stage merge        C: cells.tsv, libraries.tsv, samples/*.h5ad
#   python 01_quality_control.py <dataset>                      A, B for every library, C, in one process
# QC needs a sample's cells from every library it was sequenced in (a Perez sample spans 2-16 libraries),
# so the per-sample thresholds are stage A. Stage files go to out/stages/ and are removed after a successful merge.
import json  # stage bookkeeping
import os
import shutil

ds = sys.argv[1]
stage = sys.argv[sys.argv.index("--stage") + 1] if "--stage" in sys.argv else "all"
# doublet design of the dataset (datasets.tsv): single (one donor per library or per deposited sample) or
# pooled_cleared (pooled libraries whose cross-donor doublets the authors removed)
mode = DATASETS.set_index("dataset").doublets[ds]
if mode not in ("single", "pooled_cleared"):
    sys.exit(f"{ds}: doublet design '{mode}' is not covered, single or pooled_cleared (pipeline_py/inputs/datasets.tsv)")
libs = pd.read_csv(INPUT_ROOT / ds / "libraries.tsv", sep="\t", dtype=str, keep_default_na=False)
_ref = pd.read_csv(REF_DIR / "genes" / "genes.gtf.gz", sep="\t", comment="#", header=None, usecols=[2, 8], dtype=str)
_ref = _ref[_ref[2] == "gene"][8]  # GRCh38-2024-A genes in GTF order, which is Cell Ranger's feature order
REF_NAMES = pd.Series(ad.utils.make_index_unique(pd.Index(_ref.str.extract(r'gene_name "([^"]+)"')[0])).values,
                      index=_ref.str.extract(r'gene_id "([^"]+)"')[0].values)  # unique name of every reference gene
out = dataset_dir(ds, "01_quality_control")
(out / "samples").mkdir(parents=True, exist_ok=True)
st = out / "stages"  # intermediate files of the staged run
QC_VAR = ["n_cells_by_counts", "mean_counts", "log1p_mean_counts", "pct_dropout_by_counts", "total_counts",
          "log1p_total_counts"]  # gene-level columns of calculate_qc_metrics, which differ between samples


def read_library(L):  # the library's filtered matrix, cells with a donor label
    a = sc.read_10x_h5(L.filtered_h5)
    a.var_names = REF_NAMES[a.var.gene_ids].values  # names made unique over the whole reference, so that a
    # dataset holding only some reference genes (deposited route) names them as the other datasets do; equal to
    # var_names_make_unique() for a Cell Ranger library (full reference list)
    labelled = pd.read_csv(L.cells_tsv, sep="\t", dtype=str).set_index("barcode")
    a = a[a.obs_names.isin(labelled.index)].copy()
    a.obs = a.obs.join(labelled[["sample_id", "donor_id"]])
    a.obs["library"] = L.library
    a.obs_names = L.library + "_" + a.obs_names
    return a


def ambient_library(L, a):  # ambient RNA correction of one library, on its QC-passed cells, raw droplets as background
    data_tod = None
    if L.raw_h5:
        raw = sc.read_10x_h5(L.raw_h5)
        raw.var_names_make_unique()
        called = sc.read_10x_h5(L.filtered_h5).obs_names
        raw = raw[(~raw.obs_names.isin(called)) & (np.asarray(raw.X.sum(axis=1)).ravel() > 0)]  # empty droplets
        data_tod = raw[:, a.var_names].X.T
    a = ambient(a, data_tod)
    log(f"{L.library}: DecontX on {a.n_obs} cells, background {'none' if data_tod is None else data_tod.shape[1]}")
    return a


def doublets_library(L, a, lab, record):  # doublets of one library, on its QC-passed, corrected cells with all genes
    empty = np.asarray(a.X.sum(axis=1)).ravel() == 0  # cells emptied by ambient correction
    record.loc[a.obs_names[empty], "empty_after_ambient"] = True
    a = a[~empty].copy()
    n_called = float(L.n_called)
    # expected doublet rate from the called-cell count; in a pooled_cleared library only same-donor doublets remain,
    # a fraction sum(p_donor^2) of them. The check compares the unlabelled fraction with the predicted cross-donor rate.
    prop = lab.donor_id.value_counts(normalize=True)
    same_donor = float((prop ** 2).sum())
    total_rate = DBL_RATE_PER_1K * n_called / 1000
    dbr = total_rate * same_donor if mode == "pooled_cleared" else total_rate
    a = doublets(a, dbr)
    record.loc[a.obs_names, "scDblFinder_score"] = a.obs.scDblFinder_score
    record.loc[a.obs_names, "scDblFinder_class"] = a.obs.scDblFinder_class
    unlabelled = 1 - len(lab) / n_called
    cross = total_rate * (1 - same_donor) if mode == "pooled_cleared" else np.nan
    row = {"library": L.library, "mode": mode, "n_called": n_called, "n_called_source": L.n_called_source,
           "n_donors": len(prop), "sum_sq_donor_prop": round(same_donor, 4), "dbr_used": round(dbr, 4),
           "n_empty_after_ambient": int(empty.sum()), "n_doublets": int((a.obs.scDblFinder_class == "doublet").sum()),
           "unlabelled_fraction": round(unlabelled, 4), "predicted_cross_donor": round(cross, 4),
           "check": ("ok" if unlabelled >= cross else "FLAG") if mode == "pooled_cleared" else "n/a"}
    return a, row  # doublets left in, marked


def write_outputs(record, lib_rows, final):  # every labelled cell with each filter's outcome; one h5ad per sample
    pd.DataFrame(lib_rows).to_csv(out / "libraries.tsv", sep="\t", index=False)
    record["kept"] = record.scDblFinder_class.isin(["singlet", "doublet"])  # QC-passed, not emptied; doublets kept
    cols = ["library", "sample_id", "donor_id", "total_counts", "n_genes_by_counts", "pct_counts_in_top_20_genes",
            "pct_counts_mt", "logit_mt_fraction", "pct_counts_ribo", "pct_counts_hb", "flag_log1p_total_counts",
            "flag_log1p_n_genes_by_counts", "flag_pct_counts_in_top_20_genes", "flag_logit_mt_fraction", "outlier",
            "mt_outlier", "decontX_contamination", "empty_after_ambient", "scDblFinder_score", "scDblFinder_class", "kept"]
    record[cols].rename_axis("cell_id").to_csv(out / "cells.tsv", sep="\t")
    res = ad.concat(final, merge="same")
    for smp, idx in res.obs.groupby("sample_id", observed=True).indices.items():
        res[idx].copy().write_h5ad(out / "samples" / f"{smp}.h5ad")
    log(f"{ds}: {len(record)} labelled cells; QC removed {int((record.outlier | record.mt_outlier).sum())}, "
        f"empty after ambient {int(record.empty_after_ambient.sum())}; {int(record.kept.sum())} kept, of them "
        f"{int((record.scDblFinder_class == 'doublet').sum())} doublets, left in and marked")


def new_record_columns(record):  # columns filled by the doublet step
    record["empty_after_ambient"] = False
    record["scDblFinder_score"] = np.nan
    record["scDblFinder_class"] = ""
    return record


def stage_qc():  # A. per-cell metrics library by library, then the MAD flags per sample over all its libraries
    shutil.rmtree(st, ignore_errors=True)  # a new run never mixes with an earlier run's stage files
    st.mkdir()
    obs = []
    for _, L in libs.iterrows():
        obs.append(qc_metrics(read_library(L)).obs)
        log(f"{L.library}: QC metrics of {len(obs[-1])} labelled cells")
    obs = pd.concat(obs)
    log(f"{ds}: {len(obs)} labelled cells in {len(libs)} libraries")
    from matplotlib.backends.backend_pdf import PdfPages  # one PDF of QC plots per sample
    (out / "plots").mkdir(exist_ok=True)
    records = []
    for smp, idx in obs.groupby("sample_id", observed=True).indices.items():
        with PdfPages(out / "plots" / f"{smp}.pdf") as pdf:
            records.append(qc_flags(ad.AnnData(obs=obs.iloc[idx].copy()), pdf)[1])
    record = pd.concat(records)  # record order: samples in groupby order, then library and barcode order
    record.to_pickle(st / "qc_record.pkl")  # pickle keeps dtypes and exact values
    (st / "qc.done").write_text(json.dumps({"n_cells": len(record), "n_libraries": len(libs)}))


def stage_library(i):  # B. one library: ambient RNA correction and doublets
    L = libs.iloc[i]
    if not (st / "qc.done").exists():
        sys.exit(f"{ds}: stage A (qc) has not finished")
    rec_all = pd.read_pickle(st / "qc_record.pkl")
    record = rec_all[rec_all.library == L.library].copy()  # this library's cells in record order
    a = read_library(L)[record.index].copy()
    a = qc_metrics(a)  # var flags (mt, ribo, hb); per-cell values equal stage A's
    a.var = a.var.drop(columns=QC_VAR)  # gene-level QC columns differ between samples; not kept
    a.obs = record.loc[a.obs_names].copy()
    a = a[(~a.obs.outlier) & (~a.obs.mt_outlier)].copy()
    a = ambient_library(L, a)
    record = record.join(a.obs[["decontX_contamination"]])
    labelled = record.copy()
    record = new_record_columns(record)
    a, row = doublets_library(L, a, labelled, record)
    d = st / "libraries"
    d.mkdir(parents=True, exist_ok=True)
    record.to_pickle(d / f"{L.library}.record.pkl")
    pd.to_pickle(row, d / f"{L.library}.row.pkl")  # the libraries.tsv row as a dict (types kept)
    a.write_h5ad(d / f"{L.library}.singlets.h5ad", convert_strings_to_categoricals=False)  # obs as in memory
    (d / f"{L.library}.done").write_text(json.dumps({"n_record": len(record), "n_singlets": a.n_obs}))  # written last
    log(f"{L.library}: stage B done, {len(record)} labelled cells, {a.n_obs} written (doublets included)")


def stage_merge():  # C. refuses to run unless every library's stage B output is present and complete
    d = st / "libraries"
    missing = []
    for _, L in libs.iterrows():
        done = d / f"{L.library}.done"
        files = [d / f"{L.library}.{x}" for x in ("record.pkl", "row.pkl", "singlets.h5ad")]
        absent = [f.name for f in [done] + files if not f.exists()]
        if absent:
            missing.append(f"{L.library}: missing {', '.join(absent)}")
            continue
        n = json.loads(done.read_text())
        if len(pd.read_pickle(files[0])) != n["n_record"] or ad.read_h5ad(files[2], backed="r").n_obs != n["n_singlets"]:
            missing.append(f"{L.library}: outputs do not match its .done counts")
    if missing:
        sys.exit(f"{ds}: merge refused, {len(missing)} problem(s): " + "; ".join(missing[:20]))
    rec_all = pd.read_pickle(st / "qc_record.pkl")
    record = pd.concat([pd.read_pickle(d / f"{L.library}.record.pkl") for _, L in libs.iterrows()])
    if len(record) != len(rec_all) or not record.index.isin(rec_all.index).all():
        sys.exit(f"{ds}: merge refused, library records do not cover stage A's cells")
    record = record.loc[rec_all.index]  # stage A's row order
    lib_rows = [pd.read_pickle(d / f"{L.library}.row.pkl") for _, L in libs.iterrows()]
    final = [ad.read_h5ad(d / f"{L.library}.singlets.h5ad") for _, L in libs.iterrows()]
    write_outputs(record, lib_rows, final)
    shutil.rmtree(st)  # stage files duplicate the outputs; removed once the merge has written them
    log(f"{ds}: stage files removed")


if stage == "all":
    stage_qc()
    for i in range(len(libs)):
        stage_library(i)
    stage_merge()
elif stage == "qc":
    stage_qc()
elif stage == "library":
    k = sys.argv.index("--stage") + 2
    stage_library(int(sys.argv[k]) if len(sys.argv) > k else int(os.environ["SLURM_ARRAY_TASK_ID"]))
elif stage == "merge":
    stage_merge()
else:
    sys.exit(f"unknown stage {stage}")
