# Integration check: scIB metrics of the scVI latent space against the unintegrated representation, batch the 10x
# library (the integration batch), labels the final cell types. A check only: its result is not used by any later step.
# Ported from sc-best-practices (book commit dd6eb86, 2026-10-19): jupyter-book/cellular_structure/integration.ipynb
# (last changed d3c6e8a, 2026-09-29), section "Benchmarking your own integration", cells 111-125. The book computes
# scib.metrics.metrics_fast for each integration and keeps five metrics (cell 115): ASW_label, ASW_label/batch,
# PCR_batch, isolated_label_silhouette and graph_conn; Batch = mean of ASW_label/batch, PCR_batch and graph_conn, Bio =
# mean of ASW_label and isolated_label_silhouette, Overall = 0.4 Batch + 0.6 Bio (cells 121, 125). scib is not in the
# image: the same five metrics are computed with their scib-metrics functions (0.6.1, in the image), called directly.
# Every changed line carries a "# CHANGED:" comment with the reason.
# Copied from the autoimmune atlas. Changes are marked CHANGED (sc-meta-analysis):
#   - the summary scores are computed as the book does, min-max scaled over the representations (cells 119-125), and
#     also on the raw metrics, since with two representations the scaling gives only 0 and 1;
#   - a random sample of the labelled cells, as the atlas.
# Usage: python 02b_integration_metrics.py   (ATLAS_RUN=<folder of 02_integration.py>, default 02_integration; after
#        step 03, which gives the labels)
# Input: $PIPELINE_OUT/py/joint/<ATLAS_RUN>/joint.h5ad (obs library, dataset; obsm X_pca, X_scVI),
#        03_annotation/cells_manual_annotation.tsv.gz
# Output: $PIPELINE_OUT/py/joint/<ATLAS_RUN>/02b_integration_metrics/: metrics.tsv (the five metrics and Batch, Bio,
#         Overall, one row per representation), metrics_scaled.tsv (the same, min-max scaled as the book), sample.tsv
#         (the cells of the sample, with batch and label)
import os
import time

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scib_metrics  # CHANGED: scib-metrics instead of scib (not in the image)
from scib_metrics.nearest_neighbors import pynndescent

from config import OUT_ROOT, excluded_labels, log

run = OUT_ROOT / "joint" / os.environ.get("ATLAS_RUN", "02_integration")  # CHANGED (sc-meta-analysis): joint output of step 02
out = run / "02b_integration_metrics"
out.mkdir(parents=True, exist_ok=True)
N = 200_000  # cells in the sample
n_jobs = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))

# CHANGED: inputs read from the run (the book has adata, adata_hvg, adata_scvi and the keys in memory). Unintegrated:
# the book passes adata_hvg with metrics_fast's default embed "X_pca", the PCA of the unintegrated HVG data; step 02
# ports the same cells (highly_variable_genes, tl.pca on the unintegrated data), so its X_pca is that representation.
# Labels are the final cell types (the book's cell-type labels), the cells excluded at annotation left out; the batch is
# the integration batch
with h5py.File(run / "joint.h5ad", "r") as f:  # CHANGED (sc-meta-analysis): step 02's joint object
    obs = ad.io.read_elem(f["obs"])[["library", "dataset"]].copy()
    emb = {k: f["obsm"][k][:] for k in ("X_pca", "X_scVI")}
labels = pd.read_csv(run / "03_annotation" / "cells_manual_annotation.tsv.gz", sep="\t", index_col=0)
obs["cell_type"] = labels["manual_celltype_annotation"].reindex(obs.index)
keep = (obs.cell_type.notna() & ~excluded_labels(obs)).values
# CHANGED: a random sample of the cells (seed 42): the silhouette scores take time quadratic in the cells, which the
# book's example (a few thousand cells) does not meet. CHANGED (sc-meta-analysis): kept from the atlas; on
# 4 CPUs one silhouette over all 1.62 M labelled cells would take about 3.6 h on X_scVI and 12 h on X_pca
# (measured: 50 s and 165 s at 100,000 cells, time growing with the square of the cells)
rng = np.random.default_rng(42)
idx = np.sort(rng.choice(np.flatnonzero(keep), size=min(N, int(keep.sum())), replace=False))
smp = obs.iloc[idx].astype(str)
smp.rename_axis("cell_id").to_csv(out / "sample.tsv", sep="\t")
lab, bat = pd.factorize(smp.cell_type)[0], pd.factorize(smp.library)[0]  # integer codes, as scib-metrics takes them
reps = {"Unintegrated": emb["X_pca"][idx], "scVI": emb["X_scVI"][idx]}
log(f"sample: {len(smp)} of {int(keep.sum())} labelled cells, {smp.library.nunique()} libraries, "
    f"{smp.cell_type.nunique()} cell types; Unintegrated X_pca {reps['Unintegrated'].shape[1]} dims, "
    f"scVI {reps['scVI'].shape[1]} dims")

# --- cell 111, the five metrics of cell 115 ---
rows = {}
for name, X in reps.items():
    t0 = time.time()
    r = {}
    r["ASW_label"] = scib_metrics.silhouette_label(X, lab)  # scib silhouette, rescaled to [0, 1]
    r["ASW_label/batch"] = scib_metrics.silhouette_batch(X, lab, bat)  # scib silhouette_batch
    # CHANGED: scib's pcr_comparison takes the PCA of the full unintegrated matrix as the pre-integration data; the stored
    # 50-component PCA of the unintegrated data is used instead (200,000 cells by 23,616 genes do not fit dense;
    # CHANGED (sc-meta-analysis): 22,193 genes here)
    r["PCR_batch"] = scib_metrics.pcr_comparison(reps["Unintegrated"], X, bat, scale=True)
    r["isolated_label_silhouette"] = scib_metrics.isolated_labels(X, lab, bat)  # silhouette-based, as scib's
    # CHANGED: scib's metrics recompute the neighbour graph on the embedding with 15 neighbours; here pynndescent, 15
    r["graph_conn"] = scib_metrics.graph_connectivity(pynndescent(X, n_neighbors=15, random_state=0, n_jobs=n_jobs), lab)
    rows[name] = {k: float(v) for k, v in r.items()}
    log(f"{name}: {time.time() - t0:.0f} s, " + ", ".join(f"{k} {v:.3f}" for k, v in rows[name].items()))
metrics = pd.DataFrame(rows).T


def summary(m):  # CHANGED (sc-meta-analysis): cells 121 and 125 as a function, applied to scaled and raw metrics
    # --- cells 121, 125: Batch, Bio, Overall ---
    m["Batch"] = m[["ASW_label/batch", "PCR_batch", "graph_conn"]].mean(axis=1)
    m["Bio"] = m[["ASW_label", "isolated_label_silhouette"]].mean(axis=1)
    m["Overall"] = 0.4 * m["Batch"] + 0.6 * m["Bio"]
    return m


# --- cell 119 ---
metrics_scaled = (metrics - metrics.min()) / (metrics.max() - metrics.min())  # CHANGED (sc-meta-analysis): back to the book
metrics_scaled = summary(metrics_scaled)
# CHANGED: also on the unscaled metrics; the book min-max scales each metric over its five methods first, which over two
# representations gives only 0 and 1
metrics = summary(metrics)
metrics.rename_axis("representation").to_csv(out / "metrics.tsv", sep="\t", float_format="%.4f")
metrics_scaled.rename_axis("representation").to_csv(out / "metrics_scaled.tsv", sep="\t", float_format="%.4f")
log("raw\n" + metrics.round(4).to_string())
log("min-max scaled (book)\n" + metrics_scaled.round(4).to_string())
