# Per-cohort differential expression and the merged analysis: the input of the twelve meta-analysis methods and of the
# merged reference.
# Ported from sc-best-practices (book commit dd6eb86, 2026-10-19):
#   jupyter-book/conditions/differential_gene_expression.ipynb, setup cells 9-10 and cells 26-64 (pseudobulking,
#   variability exploration, feature selection, PyDESeq2 for one cell type), with limma-voom in place of PyDESeq2.
# The notebook's code cells are copied in order; every changed line carries a "# CHANGED:" comment with the reason.
# Plots are written to files instead of displayed. Cells 26-64 live in de_core.py, shared with the simulation.
# Copied from the autoimmune atlas's step of one fit per cohort, with the diagnostic cells (30, 34, 38-43, 49, 56, 61,
# 64) as pipeline_py/04_differential_expression.py of github.com/Davidn1095/sle-sjd-atlas ports them. Changes are marked
# CHANGED (sc-meta-analysis):
#   - the book's diagnostics restored, per cohort, cell type and the merged fit;
#   - the atlas's own fixed-effect meta-analysis removed: the twelve methods replace it;
#   - the merged analysis added: every donor of a cell type in one fit, ~ sex + condition, with its own filters as each
#     cohort's, filter_samples, filter_by_expr with the condition and filter_by_prop.
# Each cohort is fitted alone, SLE against its own controls, with the design ~ batch + sex + condition minus the terms
# that have one level in the cohort and cell type (batch remains in the two cohorts with a known batch of each sample,
# config.batch_of: Perez and the paediatric cohort of GSE135779).
# Usage: python 04_percohort_de.py   (ATLAS_RUN=<folder of 02_integration.py>, default 02_integration; DE_DIR, default
#        04_percohort_de; after step 03)
#        SAVE_PSEUDOBULK=<folder>: also writes each cohort's pseudobulk profiles, as they enter the fits (before
#        filter_samples), of the cell types fitted in at least two cohorts (the combined ones), to
#        <folder>/pb_<dataset>.h5ad (gzip), with each profile's donor metadata (dataset, condition, sex, batch, cells
#        and counts); FROM_PSEUDOBULK=<folder>: reads those files in place of joint.h5ad and step 03's labels, and runs
#        the per-cohort fits and the merged analysis from them (the test data)
# Input: $PIPELINE_OUT/py/joint/<ATLAS_RUN>/joint.h5ad (layer "counts"; obs donor_id, sample_id, dataset, condition,
#        inferred_sex), 03_annotation/cells_manual_annotation.tsv.gz
# Output: $PIPELINE_OUT/py/joint/<ATLAS_RUN>/<DE_DIR>/
#   de_<dataset>.tsv.gz   limma-voom results per cell type (variable, ave_expr, log_fc, lfcSE, stat (the moderated t),
#                         df_total, p_value, adj_p_value, stdev_unscaled), with the design and the donors of each
#                         condition after filter_samples
#   de_merged.tsv.gz      the same for the merged fit
#   fits.tsv              one row per cohort (or merged) and cell type: fitted or skipped and why, design, donors,
#                         genes after each filter, the smallest condition group
#   figures/<dataset or merged>/   the book's diagnostics (cells 30, 34, 38-43; per cell type 49; cells 56, 61 and 64
#                                  are PyDESeq2's plots and have no limma counterpart here)

# --- cell 9 ---
import warnings

warnings.filterwarnings("ignore")

# --- cell 10 ---
import os  # CHANGED: run folder

import anndata as ad  # CHANGED: only the counts layer and the cell table are read
import h5py  # CHANGED: as above
import numpy as np
import pandas as pd

from config import DATASETS, OUT_ROOT, batch_of, excluded_labels, log  # CHANGED: pipeline paths; labels left out; batch
import de_core  # CHANGED (sc-meta-analysis): the per-cohort and merged code, shared with the simulation

# CHANGED: lamindb (ln.connect, ln.track) removed

run = OUT_ROOT / "joint" / os.environ.get("ATLAS_RUN", "02_integration")  # CHANGED (sc-meta-analysis): joint output of step 02
out = run / os.environ.get("DE_DIR", "04_percohort_de")  # CHANGED: pipeline output; DE_DIR names another folder
out.mkdir(parents=True, exist_ok=True)  # CHANGED: as above
CASE = "SLE"  # CHANGED (sc-meta-analysis): every cohort is SLE against its own controls
SAVE = os.environ.get("SAVE_PSEUDOBULK", "")  # CHANGED (sc-meta-analysis): the test data
FROM = os.environ.get("FROM_PSEUDOBULK", "")  # CHANGED: as above
if SAVE and FROM:
    raise SystemExit("SAVE_PSEUDOBULK and FROM_PSEUDOBULK exclude each other")


# --- cells 14-23 (data loading and cell/gene filtering of the notebook's dataset) replaced ---
# CHANGED: the counts of step 02's joint object (layer "counts": DecontX-corrected, rounded) with the manual cell-type
# labels of step 03; cells without a label, or labelled low quality, platelets or unassigned, are not used.
# QC and gene filtering were done in steps 01 and 02.
if not FROM:  # CHANGED (sc-meta-analysis): from step 02's object, or from saved profiles below
    with h5py.File(run / "joint.h5ad", "r") as f:  # CHANGED: only the cell table, the gene table and the counts are read
        adata = ad.AnnData(obs=ad.io.read_elem(f["obs"]), var=ad.io.read_elem(f["var"]))  # CHANGED: as above
        adata.layers["counts"] = ad.io.read_elem(f["layers/counts"])  # CHANGED: as above
    labels = pd.read_csv(run / "03_annotation" / "cells_manual_annotation.tsv.gz", sep="\t", index_col=0)  # CHANGED: as above
    adata.obs["cell_type"] = labels["manual_celltype_annotation"].reindex(adata.obs_names)  # CHANGED: as above
    adata = adata[adata.obs["cell_type"].notna() & ~excluded_labels(adata.obs)].copy()  # CHANGED: as above
    adata.obs["sex"] = adata.obs["inferred_sex"].astype(str)  # CHANGED: inferred sex as the design covariate
    adata.obs["batch"] = batch_of(adata.obs).values  # CHANGED: the known batch of the sample, else the dataset
    log(f"{adata.n_obs} labelled cells, {adata.obs['cell_type'].nunique()} cell types")  # CHANGED: log

fits, profiles, kept = [], [], {}  # CHANGED (sc-meta-analysis): fit records; cohort pseudobulks for the merged fit, and the cell types each cohort fitted
raw = {}  # CHANGED (sc-meta-analysis): each cohort's profiles before the fits, for SAVE_PSEUDOBULK
for dataset in DATASETS["dataset"]:  # CHANGED: one fit per cohort, SLE against its own controls
    if FROM:  # CHANGED (sc-meta-analysis): the profiles SAVE_PSEUDOBULK wrote
        adata_pb = ad.read_h5ad(os.path.join(FROM, f"pb_{dataset}.h5ad"))
        log(f"{dataset}: {adata_pb.n_obs} pseudobulk profiles from {FROM}")
    else:
        sub = adata[(adata.obs["dataset"] == dataset) & adata.obs["condition"].isin([CASE, "control"])].copy()  # CHANGED: as above
        log(f"{dataset}: {sub.n_obs} cells, {sub.obs['donor_id'].nunique()} donors")  # CHANGED: log
        adata_pb = de_core.pseudobulk(sub)  # CHANGED (sc-meta-analysis): cells 26 and 28 (de_core.py)
        del sub  # CHANGED: memory
        if SAVE:
            raw[dataset] = adata_pb.copy()  # cohort_fits filters and transforms adata_pb in place
    res_ds = de_core.cohort_fits(adata_pb, dataset, CASE, out / "figures" / dataset, fits, profiles, kept)  # CHANGED: cells 30-64 (de_core.py)
    if res_ds is not None:  # CHANGED: all cell types of the cohort together
        res_ds.to_csv(out / f"de_{dataset}.tsv.gz", sep="\t", index=False)
if not FROM:
    del adata  # CHANGED: memory

# CHANGED (sc-meta-analysis): the merged analysis (de_core.merged_fits)
res_merged = de_core.merged_fits(profiles, kept, list(DATASETS["dataset"]), CASE, out / "figures" / "merged", fits)
if res_merged is not None:
    res_merged.to_csv(out / "de_merged.tsv.gz", sep="\t", index=False)
pd.DataFrame(fits).to_csv(out / "fits.tsv", sep="\t", index=False)
if SAVE:  # CHANGED (sc-meta-analysis): the cell types fitted in at least two cohorts, the ones the methods combine
    os.makedirs(SAVE, exist_ok=True)
    n_coh = pd.Series([ct for (_, ct) in kept]).value_counts()
    combined = set(n_coh.index[n_coh >= 2])
    for dataset, a in raw.items():
        a = a[a.obs["cell_type"].isin(combined)].copy()
        a.write_h5ad(os.path.join(SAVE, f"pb_{dataset}.h5ad"), compression="gzip")
        log(f"saved {a.n_obs} pseudobulk profiles of {dataset}, {a.obs['cell_type'].nunique()} cell types -> {SAVE}")
log("done")  # CHANGED: log
