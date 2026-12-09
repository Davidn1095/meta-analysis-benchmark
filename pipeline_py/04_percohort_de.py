# Step 04: per-cohort differential expression and the merged analysis, the input of the twelve meta-analysis methods
# and of the merged reference (step 05).
# Pseudobulk per donor and cell type, variability exploration, feature selection and limma-voom per cell type; the
# code lives in lib/de_core.py, shared with the simulation, and its diagnostic plots are written to files.
# Each cohort is fitted alone, SLE against its own controls, with the design ~ batch + sex + condition minus the terms
# that have one level in the cohort and cell type (batch remains in the two cohorts with a known batch of each sample,
# config.batch_of: Perez and the paediatric cohort of GSE135779).
# The merged analysis puts every donor of a cell type in one fit, ~ sex + condition, with its own filters as each
# cohort's: filter_samples, filter_by_expr with the condition and filter_by_prop.
# Usage: python 04_percohort_de.py   (after step 03)
#        PIPELINE_OUT: the output root; ATLAS_RUN: the folder of step 02's output, default 02_integration; DE_DIR: the
#        output folder of this step, default 04_percohort_de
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
#   figures/<dataset or merged>/   diagnostic plots: PCA of the pseudobulk profiles and its covariates, filter_samples,
#                                  cell-type counts; per cell type filter_by_expr and filter_by_prop

import warnings

warnings.filterwarnings("ignore")

import os

import anndata as ad
import h5py  # only the counts layer and the cell table are read
import numpy as np
import pandas as pd

from config import DATASETS, OUT_ROOT, batch_of, excluded_labels, log
import de_core  # the per-cohort and merged code, shared with the simulation

run = OUT_ROOT / "joint" / os.environ.get("ATLAS_RUN", "02_integration")  # joint output of step 02
out = run / os.environ.get("DE_DIR", "04_percohort_de")  # DE_DIR names another output folder
out.mkdir(parents=True, exist_ok=True)
CASE = "SLE"  # every cohort is SLE against its own controls
SAVE = os.environ.get("SAVE_PSEUDOBULK", "")  # the test data (see the header)
FROM = os.environ.get("FROM_PSEUDOBULK", "")
if SAVE and FROM:
    raise SystemExit("SAVE_PSEUDOBULK and FROM_PSEUDOBULK exclude each other")


# The counts of step 02's joint object (layer "counts": DecontX-corrected, rounded) with the manual cell-type
# labels of step 03; cells without a label, or labelled low quality, platelets or unassigned, are not used.
# QC and gene filtering were done in steps 01 and 02.
if not FROM:  # from step 02's object, or from saved profiles below
    with h5py.File(run / "joint.h5ad", "r") as f:  # only the cell table, the gene table and the counts are read
        adata = ad.AnnData(obs=ad.io.read_elem(f["obs"]), var=ad.io.read_elem(f["var"]))
        adata.layers["counts"] = ad.io.read_elem(f["layers/counts"])
    labels = pd.read_csv(run / "03_annotation" / "cells_manual_annotation.tsv.gz", sep="\t", index_col=0)
    adata.obs["cell_type"] = labels["manual_celltype_annotation"].reindex(adata.obs_names)
    adata = adata[adata.obs["cell_type"].notna() & ~excluded_labels(adata.obs)].copy()
    adata.obs["sex"] = adata.obs["inferred_sex"].astype(str)  # inferred sex as the design covariate
    adata.obs["batch"] = batch_of(adata.obs).values  # the known batch of the sample, else the dataset
    log(f"{adata.n_obs} labelled cells, {adata.obs['cell_type'].nunique()} cell types")

# fit records; cohort pseudobulks for the merged fit; the cell types each cohort fitted
fits, profiles, kept = [], [], {}
raw = {}  # each cohort's profiles before the fits, for SAVE_PSEUDOBULK
for dataset in DATASETS["dataset"]:  # one fit per cohort, SLE against its own controls
    if FROM:  # the profiles SAVE_PSEUDOBULK wrote
        adata_pb = ad.read_h5ad(os.path.join(FROM, f"pb_{dataset}.h5ad"))
        log(f"{dataset}: {adata_pb.n_obs} pseudobulk profiles from {FROM}")
    else:
        sub = adata[(adata.obs["dataset"] == dataset) & adata.obs["condition"].isin([CASE, "control"])].copy()
        log(f"{dataset}: {sub.n_obs} cells, {sub.obs['donor_id'].nunique()} donors")
        adata_pb = de_core.pseudobulk(sub)  # one profile per donor and cell type
        del sub  # memory
        if SAVE:
            raw[dataset] = adata_pb.copy()  # cohort_fits filters and transforms adata_pb in place
    # filters, diagnostics and limma-voom per cell type
    res_ds = de_core.cohort_fits(adata_pb, dataset, CASE, out / "figures" / dataset, fits, profiles, kept)
    if res_ds is not None:  # all cell types of the cohort together
        res_ds.to_csv(out / f"de_{dataset}.tsv.gz", sep="\t", index=False)
if not FROM:
    del adata  # memory

# the merged analysis (de_core.merged_fits)
res_merged = de_core.merged_fits(profiles, kept, list(DATASETS["dataset"]), CASE, out / "figures" / "merged", fits)
if res_merged is not None:
    res_merged.to_csv(out / "de_merged.tsv.gz", sep="\t", index=False)
pd.DataFrame(fits).to_csv(out / "fits.tsv", sep="\t", index=False)
if SAVE:  # the cell types fitted in at least two cohorts, the ones the methods combine
    os.makedirs(SAVE, exist_ok=True)
    n_coh = pd.Series([ct for (_, ct) in kept]).value_counts()
    combined = set(n_coh.index[n_coh >= 2])
    for dataset, a in raw.items():
        a = a[a.obs["cell_type"].isin(combined)].copy()
        a.write_h5ad(os.path.join(SAVE, f"pb_{dataset}.h5ad"), compression="gzip")
        log(f"saved {a.n_obs} pseudobulk profiles of {dataset}, {a.obs['cell_type'].nunique()} cell types -> {SAVE}")
log("done")
