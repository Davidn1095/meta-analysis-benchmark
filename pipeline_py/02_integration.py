# Step 02 of the Python pipeline: sex inference and gene exclusion -> merge samples -> gene filter on the merged atlas
# -> normalisation -> HVG + scVI with the 10x library as batch, neighbours -> Leiden.
# Ported from sc-best-practices (book commit dd6eb86, 2026-10-19):
#   jupyter-book/cellular_structure/integration.ipynb (last changed d3c6e8a, 2026-09-29), cells 11-67 (scVI part);
#   jupyter-book/cellular_structure/clustering.ipynb (last changed 893f34f, 2026-09-29), cells 12 and 15.
# The notebooks' code cells are copied in order; every changed line carries a "# CHANGED:" comment with the reason.
# Display cells are left out, as marked (the atlas also left out the plot cells). The book has no code for sex inference or
# gene exclusion: that part is new and marked as such.
# Copied from the autoimmune atlas, github.com/Davidn1095/sle-sjd-atlas, its pipeline_py/02_integration.py. Changes are
# marked CHANGED (sc-meta-analysis):
#   - doublets are removed as the clustering notebook does (cell 8, scDblFinder_class == "singlet"), after the
#     merged gene filter, which the book runs with doublets in (quality_control cell 53), and before integration;
#   - the book's normalisation, feature-selection and dimensionality-reduction notebooks run as diagnostics on a random
#     subsample of 100,000 cells (seed 0) taken before doublet removal, as in the book's order; the subsample is
#     written for step 03's dendrogram;
#   - the plot cells are restored (integration 34, 40, 69; clustering 17), as in step 01;
#   - the disease column is dropped;
#   - the reference gene table is built here from the Cell Ranger GTF (the atlas read a file written outside its pipeline);
#   - four stages, so that the GPU job runs scVI only.
# Usage: python 02_integration.py [merge | diagnostics | scvi | cluster]   (no stage: all four in one process)
#   merge (CPU): merge, gene filter, diagnostics subsample, doublet removal, normalisation, unintegrated PCA and UMAP, HVG
#   diagnostics (CPU, after merge): the book's normalisation, feature-selection and dimensionality-reduction cells
#   scvi (GPU, after merge): scVI training and latent space
#   cluster (CPU, after scvi): neighbours and UMAP on the latent space, Leiden; writes joint.h5ad, removes the stage files
#   (ATLAS_RUN=<folder>, default 02_integration: the output folder)
#   REF_DIR: the folder of 10x Genomics' refdata-gex-GRCh38-2024-A reference
# Output: $PIPELINE_OUT/py/joint/02_integration/: joint.h5ad (all kept genes; layers counts and logcounts; obsm X_pca,
#   X_umap_unintegrated, X_scVI, X_umap; leiden clusterings), scvi_model/, scvi_history.tsv, donor_sex.tsv,
#   confounding.tsv, excluded_genes.tsv, genes.tsv, markers_unshared.h5ad (curated markers not measured by every
#   dataset, for 03), curated_markers_status.tsv, plots/ (unintegrated.pdf, integrated.pdf),
#   diagnostics/ (plots.pdf, neighbor_preservation.tsv, subsample.h5ad)

# --- integration cell 11 ---
import warnings

# This looks for any warning containing this specific text
warnings.filterwarnings("ignore", message=".*encoding metadata.*")
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.simplefilter(action="ignore", category=FutureWarning)
warnings.filterwarnings(
    "ignore", message=".*The default of observed=False is deprecated.*"
)

# --- integration cell 13 ---
# Python packages
# CHANGED: anndata2ri, bbknn, lamindb and scib not imported: no R calls here, scVI is the method, no lamindb,
# scIB metrics run in a later step
import anndata as ad  # CHANGED: needed to read and merge the per-sample files of step 01
import matplotlib.pyplot as plt  # noqa: F401
import numpy as np
import pandas as pd
import scanpy as sc
import scvi

import scipy.sparse as sp  # CHANGED: markers kept apart
from config import DATASETS, INPUT_ROOT, OUT_ROOT, REF_DIR, curated_markers, dataset_dir, log  # CHANGED: pipeline paths
from config import from_r  # CHANGED (sc-meta-analysis): arrays copied out of R (config.from_r)
import os  # CHANGED: optional subset and output folder, for code tests
import sys  # CHANGED (sc-meta-analysis): stage given on the command line
import seaborn as sns  # CHANGED (sc-meta-analysis): plot cells restored (normalisation notebook and library colours)
from matplotlib.backends.backend_pdf import PdfPages  # CHANGED (sc-meta-analysis): plots written to PDF files

# CHANGED: %load_ext rpy2.ipython, anndata2ri.set_ipython_converter(), ln.connect, ln.track removed (not used here)
# --- integration cell 15 (%%R library(Seurat)) left out: not used ---

scvi.settings.seed = 0  # CHANGED: the book sets no seed (scvi-tools default None); seed 0 for reproducibility
out = OUT_ROOT / "joint" / os.environ.get("ATLAS_RUN", "02_integration")  # CHANGED (sc-meta-analysis): joint output of the four cohorts
st = out / "stages"  # CHANGED (sc-meta-analysis): files passed between stages, removed by the stage that last reads them
for d in (out, st, out / "plots"):
    d.mkdir(parents=True, exist_ok=True)
batch_key = "library"  # integration cell 19, set here because every stage uses it; see stage_merge
N_DIAG = 100_000  # CHANGED (sc-meta-analysis): diagnostics subsample size


def page(pdf, fig=None):  # CHANGED (sc-meta-analysis): plt.show() -> one page of the stage's PDF
    pdf.savefig(fig or plt.gcf(), bbox_inches="tight")
    plt.close("all")


def library_palette(adata):  # CHANGED (sc-meta-analysis): one colour per library (scanpy greys out more than 102 categories)
    return sns.color_palette("husl", adata.obs[batch_key].nunique())


def reference_genes():
    """CHANGED (sc-meta-analysis): reference genes of GRCh38-2024-A with chromosome and position, read from the Cell Ranger
    GTF (gene records; the atlas read a table written outside its pipeline)."""
    g = pd.read_csv(REF_DIR / "genes" / "genes.gtf.gz", sep="\t", comment="#", header=None, usecols=[0, 2, 3, 4, 8],
                    dtype={0: str, 2: str, 3: np.int64, 4: np.int64, 8: str})
    g = g[g[2] == "gene"]
    return pd.DataFrame({"gene_id": g[8].str.extract(r'gene_id "([^"]+)"')[0].values,
                         "gene_name": g[8].str.extract(r'gene_name "([^"]+)"')[0].values,
                         "chrom": g[0].values, "start": g[3].values, "end": g[4].values})


def stage_merge():  # CHANGED (sc-meta-analysis): A. CPU; the atlas's code up to integration cell 42
    # ===== not in the book: sex inference, then gene exclusion, and the merge of the samples =====
    genes = reference_genes()  # CHANGED (sc-meta-analysis): see reference_genes
    PAR_Y = [(10001, 2781479), (56887903, 57217415)]  # GRCh38 pseudoautosomal regions of chrY
    in_par = np.zeros(len(genes), bool)
    for s, e in PAR_Y:
        in_par |= (genes.start >= s).values & (genes.end <= e).values
    RED_CELL = ["HBA1", "HBA2", "HBB", "HBD", "HBG1", "HBG2", "HBE1", "HBZ", "HBM", "HBQ1", "SLC4A1", "ALAS2", "AHSP", "CA1"]
    # sex-chromosome genes (XIST, TSIX, non-PAR chrY) stay in the matrix: sex enters the differential-expression
    # design instead (~ dataset + sex + condition)
    group = pd.Series(np.select(
        [genes.chrom.eq("chrM").values, genes.gene_name.isin(RED_CELL).values],
        ["mitochondrial", "red_cell"], default=""), index=genes.gene_id.values)
    y_ids = set(genes.gene_id[(genes.chrom == "chrY").values & ~in_par])
    xist_id = genes.gene_id[genes.gene_name == "XIST"].iloc[0]

    parts, sex_rows = [], []
    for ds in DATASETS.dataset:
        d = dataset_dir(ds, "01_quality_control") / "samples"
        if not d.exists() or not any(d.glob("*.h5ad")):
            log(f"{ds}: no step-01 output, skipped")
            continue
        a = ad.concat([ad.read_h5ad(f) for f in sorted(d.glob("*.h5ad"))], merge="same")
        a.obs["dataset"] = ds
        a.obs_names = ds + ":" + a.obs_names
        lib = a.obs["library"].astype(str)
        if a.obs["library"].isna().any() or lib.isin(["", "nan", "None"]).any():  # the integration batch
            raise SystemExit(f"{ds}: {int((a.obs['library'].isna() | lib.isin(['', 'nan', 'None'])).sum())} cells without a library ID")
        a.obs["library"] = ds + ":" + lib  # unique across datasets
        donors = pd.read_csv(INPUT_ROOT / ds / "donors.tsv", sep="\t", dtype=str)
        a.obs["condition"] = a.obs.sample_id.map(donors.drop_duplicates("sample_id").set_index("sample_id").condition).values
        # CHANGED (sc-meta-analysis): no disease column (one disease here)
        if ds == "Perez":  # one sample per donor: the first visit
            s = donors[["donor_id", "sample_id", "disease_state", "processing_cohort"]].copy()
            s["rank"] = s.processing_cohort.astype(float) * 10 + s.disease_state.map({"managed": 1, "flare": 2, "treated": 3, "na": 4})
            first = s.loc[s.groupby("donor_id")["rank"].idxmin(), "sample_id"]
            log(f"Perez first visit only: {len(s) - len(first)} later samples dropped")
            a = a[a.obs.sample_id.isin(first).values].copy()
        # sex inference: per donor, XIST and non-PAR chrY genes in counts per million of the corrected counts;
        # female if XIST CPM exceeds chrY CPM
        gid = a.var.gene_ids.values
        X = a.X.tocsr()
        tot = np.asarray(X.sum(1)).ravel()
        xs = np.asarray(X[:, gid == xist_id].sum(1)).ravel()
        ys = np.asarray(X[:, np.isin(gid, list(y_ids))].sum(1)).ravel()
        per = pd.DataFrame({"donor_id": a.obs.donor_id.values, "condition": a.obs.condition.values, "total": tot, "xist": xs, "y": ys})
        per = per.groupby(["donor_id", "condition"], observed=True)[["total", "xist", "y"]].sum().reset_index()
        per["XIST_CPM"] = 1e6 * per.xist / per.total
        per["chrY_CPM"] = 1e6 * per.y / per.total
        per["inferred_sex"] = np.where(per.XIST_CPM > per.chrY_CPM, "female", "male")
        per.insert(0, "dataset", ds)
        sex_rows.append(per)
        a.obs["inferred_sex"] = a.obs.donor_id.map(per.set_index("donor_id").inferred_sex).values
        # gene exclusion: red-cell and mitochondrial genes, after sex inference
        a = a[:, group.reindex(gid).fillna("").values == ""].copy()
        a.X = a.layers["decontX_counts"]  # the ambient-corrected counts are the counts of every later step
        del a.layers["decontX_counts"]
        parts.append(a)
        log(f"{ds}: {a.n_obs} cells, {per.shape[0]} donors ({(per.inferred_sex == 'female').sum()} female), "
            f"{int((a.obs.scDblFinder_class == 'doublet').sum())} of the cells marked as doublets")  # CHANGED (sc-meta-analysis): doublets still in

    sex = pd.concat(sex_rows)
    sex.round(2).to_csv(out / "donor_sex.tsv", sep="\t", index=False)
    conf = sex.groupby(["dataset", "condition", "inferred_sex"]).size().unstack(fill_value=0).reset_index()
    conf.to_csv(out / "confounding.tsv", sep="\t", index=False)  # confounding check (donor sex)
    pd.DataFrame({"gene_id": group.index, "group": group.values}).query("group != ''").merge(
        genes[["gene_id", "gene_name"]]).to_csv(out / "excluded_genes.tsv", sep="\t", index=False)
    # the atlas keeps the genes shared by all datasets (inner join below). Curated markers that some
    # dataset did not measure (e.g. IGHM, IGKC, TRDC: the GSE135779 deposit is hg19 without immunoglobulin and T-cell receptor
    # constant genes) are kept apart for annotation (03), with a record of which dataset measured each; unmeasured is not zero
    shared = set.intersection(*[set(a.var_names) for a in parts])
    measured_any = set.union(*[set(a.var_names) for a in parts])
    extra = sorted({m for v in curated_markers()[1].values() for m in v} & (measured_any - shared))
    xparts = []
    for a in parts:
        have = [g for g in extra if g in a.var_names]
        idx = {g: i for i, g in enumerate(have)}
        sub = a[:, have].X.tocsc() if have else sp.csc_matrix((a.n_obs, 0))
        cols = [sub[:, idx[g]] if g in idx else sp.csc_matrix((a.n_obs, 1)) for g in extra]
        x = ad.AnnData(X=sp.hstack(cols).tocsr() if extra else sp.csr_matrix((a.n_obs, 0)),
                       obs=pd.DataFrame({"dataset": a.obs["dataset"].values}, index=a.obs_names),
                       var=pd.DataFrame({f"measured_{a.obs['dataset'].iloc[0]}": [g in idx for g in extra]}, index=extra))
        xparts.append(x)
    markers_extra = ad.concat(xparts, merge="first")  # one var column per dataset: measured or not
    del xparts
    log(f"genes: {len(shared)} shared by all datasets, {len(measured_any)} measured by any; curated markers outside the shared "
        f"genes, kept for annotation: {len(extra)} ({', '.join(extra)})")
    adata_raw = ad.concat(parts, merge="same")  # one AnnData with all samples (anndata concat, as integration md 30 says)  # CHANGED: inner join = shared genes
    if not adata_raw.obs_names.equals(markers_extra.obs_names):  # CHANGED: the two objects must hold the same cells in the same order
        raise SystemExit("marker genes outside the shared set: cell order differs from the atlas")
    del parts
    adata_raw.layers["counts"] = adata_raw.X.copy()  # the corrected counts
    # ===== end of the part not in the book =====

    # --- integration cell 17 ---
    # CHANGED: the dataset is the merged atlas above, not the lamindb artifact
    adata_raw.layers["logcounts"] = adata_raw.X
    # --- integration cell 19 ---
    # CHANGED: no label_key: cell types are assigned after clustering
    # batch_key = "library": set at the top (every stage uses it)  # CHANGED: the 10x library (capture) as batch (the book uses the sample, the same unit where a library holds one donor)
    # --- integration cell 21 (value_counts display) left out ---
    # --- integration cell 23 ---
    # CHANGED: all batches kept (the book keeps three to save time)
    adata = adata_raw
    del adata_raw
    # --- integration cell 25 (feature_types display) left out ---
    # --- integration cell 27 ---
    # CHANGED: gene expression only already; no feature_types subset
    sc.pp.filter_genes(adata, min_cells=20)  # CHANGED: min_cells=20 (on the merged atlas; the book uses 1 here)  # CHANGED (sc-meta-analysis): doublets still in, as in the book (quality_control cell 53 runs before doublet detection)
    # CHANGED: cells with no counts in the atlas genes are dropped (no size factor; all their counts are in
    # excluded or unshared genes), with the same cells of the markers kept apart; scanpy's filter, in place
    empty = np.asarray(adata.X.sum(axis=1)).ravel() == 0
    log("cells with no counts in the atlas genes, dropped: " + (", ".join(
        f"{k} {v}" for k, v in adata.obs.dataset[empty].value_counts().items() if v) if empty.any() else "none"))
    sc.pp.filter_cells(adata, min_counts=1)
    markers_extra = markers_extra[~empty].copy()
    if not adata.obs_names.equals(markers_extra.obs_names):
        raise SystemExit("markers kept apart: cell order differs from the atlas after dropping empty cells")
    # CHANGED: the same filter for the markers kept apart; a dataset that did not measure a gene has no
    # entries for it, so only cells of the datasets that measured it are counted
    extra_n = pd.Series(np.asarray((markers_extra.X > 0).sum(axis=0)).ravel(), index=markers_extra.var_names)
    markers_extra = markers_extra[:, (extra_n >= 20).values].copy()
    # CHANGED: why each curated marker is or is not available for annotation (03 reads this table)
    cur = sorted({m for v in curated_markers()[1].values() for m in v})
    excl = set(genes.gene_name[(group.reindex(genes.gene_id).fillna("") != "").values])
    status = pd.Series(
        ["in_atlas" if m in adata.var_names else
         "kept_apart" if m in markers_extra.var_names else
         "red_cell_or_mitochondrial_gene" if m in excl else
         "under_20_cells" if m in measured_any else "not_measured" for m in cur], index=cur, name="status")
    status.rename_axis("gene").to_csv(out / "curated_markers_status.tsv", sep="\t")
    log("curated markers: " + "; ".join(f"{k} {v}" for k, v in status.value_counts().items()) +
        "; under 20 cells: " + ", ".join(status.index[status == "under_20_cells"]) +
        "; excluded (red-cell or mitochondrial): " +
        ", ".join(status.index[status == "red_cell_or_mitochondrial_gene"]) +
        "; not measured: " + ", ".join(status.index[status == "not_measured"]))
    adata.var.to_csv(out / "genes.tsv", sep="\t")  # CHANGED: record of the genes kept

    # CHANGED (sc-meta-analysis): diagnostics subsample: N_DIAG random cells (seed 0)
    # of the merged, gene-filtered object with the doublets still in, the input of the book's normalisation notebook
    # (quality_control output); the corrected counts as X
    pick = np.sort(np.random.default_rng(0).choice(adata.n_obs, min(N_DIAG, adata.n_obs), replace=False))
    ad.AnnData(X=adata.layers["counts"][pick], obs=adata.obs.iloc[pick].copy(), var=adata.var.copy()).write_h5ad(st / "diagnostics_input.h5ad")
    log(f"diagnostics subsample: {len(pick)} cells, {int((adata.obs.scDblFinder_class.values[pick] == 'doublet').sum())} of them doublets")

    # --- clustering cell 8 (first two lines; the rest of the cell is replaced by the integration cells below) ---
    # CHANGED (sc-meta-analysis): the doublets are removed here, before integration, with the same cells of the
    # markers kept apart
    singlet = (adata.obs["scDblFinder_class"] == "singlet").values
    log("doublets removed: " + ", ".join(f"{k} {v}" for k, v in adata.obs.dataset[~singlet].value_counts().items()) +
        f"; {int(singlet.sum())} cells left")
    adata = adata[singlet].copy()
    markers_extra = markers_extra[singlet].copy()

    # --- integration cell 29 ---
    adata.X = adata.layers["counts"].copy()
    lib_size = np.asarray(adata.X.sum(axis=1)).ravel()  # CHANGED: each cell's counts over the atlas genes, for the markers kept apart
    sc.pp.normalize_total(adata)
    sc.pp.log1p(adata)
    adata.layers["logcounts"] = adata.X.copy()
    # CHANGED: the markers kept apart are normalised with each cell's atlas size factor (normalize_total's default
    # target, the median library size), so their values are on the scale of the atlas genes; then log1p
    scale = np.median(lib_size[lib_size > 0]) / lib_size
    markers_extra.layers["counts"] = markers_extra.X.copy()
    markers_extra.X = sp.csr_matrix(markers_extra.X.multiply(scale[:, None]))
    markers_extra.X.data = np.log1p(markers_extra.X.data)
    measured = markers_extra.var.filter(like="measured_").fillna(False).astype(bool)
    markers_extra.var = measured.assign(n_datasets=measured.sum(1).values)
    markers_extra.uns["datasets"] = sorted(c.removeprefix("measured_") for c in measured.columns)
    markers_extra.write_h5ad(out / "markers_unshared.h5ad")
    log(f"markers outside the shared genes: {markers_extra.n_vars} written with the datasets that measured each")
    # --- integration cell 32 ---
    sc.pp.highly_variable_genes(adata)
    sc.tl.pca(adata, random_state=0)  # CHANGED: scanpy default random_state=0 written out (seed)
    sc.pp.neighbors(adata, random_state=0)  # CHANGED: scanpy default random_state=0 written out (seed)
    sc.tl.umap(adata, random_state=0)  # CHANGED: scanpy default random_state=0 written out (seed)
    adata.obsm["X_umap_unintegrated"] = adata.obsm["X_umap"]  # CHANGED: kept, the scVI UMAP below overwrites X_umap
    with PdfPages(out / "plots" / "unintegrated.pdf") as pdf:  # CHANGED (sc-meta-analysis): plot cells restored
        # --- integration cell 34 ---
        # CHANGED (sc-meta-analysis): no labels yet (cell types come in step 03), so coloured by dataset, then by library
        # (the batch) with one colour per library and no legend; the book's three custom batch colours are for its three
        # batches
        sc.pl.umap(adata, color="dataset", show=False)
        page(pdf)
        sc.pl.umap(adata, color=batch_key, palette=library_palette(adata), legend_loc=None, show=False)
        page(pdf)
        # --- integration cell 38 ---
        sc.pp.highly_variable_genes(
            adata, n_top_genes=2000, flavor="cell_ranger", batch_key=batch_key
        )
        adata.var.to_csv(out / "genes.tsv", sep="\t")  # CHANGED: display of adata.var replaced by a file
        # --- integration cell 40 ---
        n_batches = adata.var["highly_variable_nbatches"].value_counts()
        ax = n_batches.plot(kind="bar")
        page(pdf)  # CHANGED (sc-meta-analysis): saved to the PDF
        log("HVG by number of batches: " + n_batches.sort_index().to_string().replace("\n", "; "))  # CHANGED (sc-meta-analysis): display -> log
    # --- integration cell 42 ---
    adata_hvg = adata[:, adata.var["highly_variable"]].copy()
    adata_hvg.write_h5ad(st / "hvg.h5ad")  # CHANGED (sc-meta-analysis): input of the scVI stage
    adata.write_h5ad(st / "merged.h5ad")  # CHANGED (sc-meta-analysis): input of the clustering stage
    log(f"merge stage done: {adata.n_obs} cells, {adata.n_vars} genes, {adata_hvg.n_vars} HVGs")


def stage_diagnostics():
    """CHANGED (sc-meta-analysis): D. CPU, after the merge stage. The book's normalization.ipynb, feature_selection.ipynb and
    dimensionality_reduction.ipynb (commit dd6eb86) on the diagnostics subsample: code cells copied in order; plots to
    diagnostics/plots.pdf. Here CHANGED marks changes from the book; the atlas has no such code."""
    import rpy2.robjects as ro
    import rpy2.robjects.packages as rpackages
    from rpy2.robjects import default_converter, numpy2ri, pandas2ri, r
    from rpy2.robjects.conversion import localconverter
    from scipy.sparse import csr_matrix, issparse
    if not (st / "diagnostics_input.h5ad").exists():
        sys.exit("diagnostics refused: no diagnostics_input.h5ad; run the merge stage first")
    dg = out / "diagnostics"
    dg.mkdir(exist_ok=True)
    # BiocParallel's MulticoreParam() (normalization cell 22) starts one worker per core of the node less 2 (50 on the
    # login node, 254 on a bc node); CHANGED: capped at the job's cores
    os.environ["BIOCPARALLEL_WORKER_NUMBER"] = os.environ.get("SLURM_CPUS_PER_TASK", "4")
    # --- normalization cell 4 ---
    # CHANGED: lamindb, %load_ext and rcb.logger.setLevel(logging.ERROR) left out: R messages and warnings stay in the log
    sc.settings.verbosity = 0
    sc.set_figure_params(dpi=80, facecolor="white", frameon=False)
    # --- normalization cell 5 ---
    adata = ad.read_h5ad(st / "diagnostics_input.h5ad")  # CHANGED: the subsample written by the merge stage
    adata.layers["counts"] = adata.X.copy()  # CHANGED: the corrected counts; the book's counts layer holds the uncorrected counts and X the SoupX counts
    # CHANGED: quality_control cell 53 on the cells analysed here, as the book runs it on the cells it normalises: genes of
    # the merged filter detected in fewer than 20 subsample cells are dropped (a gene with no counts gives NaN Pearson residuals)
    sc.pp.filter_genes(adata, min_cells=20)
    log(f"diagnostics: {adata.n_obs} cells, {adata.n_vars} genes")
    pdf = PdfPages(dg / "plots.pdf")
    # --- normalization cell 7 ---
    p1 = sns.histplot(adata.obs["total_counts"], bins=100, kde=False)
    page(pdf)  # CHANGED: plot saved to the PDF
    # --- normalization cell 9 ---
    scales_counts = sc.pp.normalize_total(adata, target_sum=None, inplace=False)
    # log1p transform
    adata.layers["log1p_norm"] = sc.pp.log1p(scales_counts["X"], copy=True)
    # --- normalization cell 11 ---
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    p1 = sns.histplot(adata.obs["total_counts"], bins=100, kde=False, ax=axes[0])
    axes[0].set_title("Total counts")
    p2 = sns.histplot(adata.layers["log1p_norm"].sum(1), bins=100, kde=False, ax=axes[1])
    axes[1].set_title("Shifted logarithm")
    page(pdf, fig)  # CHANGED: plt.show() -> PDF
    # --- normalization cell 14 ---
    ro.r("library(scran); library(BiocParallel)")  # CHANGED: %%R -> ro.r
    # --- normalization cell 16 ---
    # Preliminary clustering for differentiated normalisation
    adata_pp = adata.copy()
    sc.pp.normalize_total(adata_pp)
    sc.pp.log1p(adata_pp)
    sc.pp.pca(adata_pp, n_comps=15)
    sc.pp.neighbors(adata_pp)
    sc.tl.leiden(
        adata_pp, key_added="groups", flavor="igraph", n_iterations=2, directed=False
    )
    # --- normalization cell 18 ---
    # IMPORTANT: scran's computeSumFactors requires raw counts (not normalized or log-transformed).
    # adata_pp.X is log-normalized and used only for clustering, so we pass the original counts here instead.
    data_mat = adata.layers["counts"].T
    # convert to CSC if possible. See https://github.com/MarioniLab/scran/issues/70
    if issparse(data_mat):
        if data_mat.nnz > 2**31 - 1:
            data_mat = data_mat.tocoo()
        else:
            data_mat = data_mat.tocsc()
        # Convert sparse matrix to dense numpy array
        data_mat = data_mat.toarray()

    with localconverter(ro.default_converter + numpy2ri.converter):
        ro.globalenv["data_mat"] = data_mat

    with localconverter(ro.default_converter + pandas2ri.converter):
        ro.globalenv["input_groups"] = adata_pp.obs["groups"]
    # --- normalization cell 20 ---
    del adata_pp
    # --- normalization cell 22 ---
    size_factors = from_r(ro.r(  # CHANGED: %%R -o size_factors -> ro.r; copied, since R frees its memory below
        "sizeFactors(computeSumFactors(SingleCellExperiment(list(counts=data_mat)), clusters = input_groups, "
        "min.mean = 0.1, BPPARAM = MulticoreParam()))"))
    ro.r("rm(data_mat); invisible(gc())")  # CHANGED: the dense copy in R freed (memory)
    del data_mat  # CHANGED: as above
    # --- normalization cell 24 ---
    adata.obs["size_factors"] = size_factors
    scran = adata.X / adata.obs["size_factors"].values[:, None]
    scran_logged = np.log1p(scran)
    adata.layers["scran_normalization"] = csr_matrix(scran_logged)
    del scran, scran_logged  # CHANGED: dense copies freed (memory)
    # --- normalization cell 25 ---
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    p1 = sns.histplot(adata.obs["total_counts"], bins=100, kde=False, ax=axes[0])
    axes[0].set_title("Total counts")
    p2 = sns.histplot(
        adata.layers["scran_normalization"].sum(1), bins=100, kde=False, ax=axes[1]
    )
    axes[1].set_title("log1p with Scran estimated size factors")
    page(pdf, fig)  # CHANGED: plt.show() -> PDF
    # --- normalization cell 27 ---
    analytic_pearson = sc.experimental.pp.normalize_pearson_residuals(adata, inplace=False)
    adata.layers["analytic_pearson_residuals"] = csr_matrix(analytic_pearson["X"])
    del analytic_pearson  # CHANGED: dense copy freed (memory)
    # --- normalization cell 28 ---
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    p1 = sns.histplot(adata.obs["total_counts"], bins=100, kde=False, ax=axes[0])
    axes[0].set_title("Total counts")
    p2 = sns.histplot(
        adata.layers["analytic_pearson_residuals"].sum(1), bins=100, kde=False, ax=axes[1]
    )
    axes[1].set_title("Analytic Pearson residuals")
    page(pdf, fig)  # CHANGED: plt.show() -> PDF
    # --- normalization cell 31 (lamindb save) left out ---
    del adata.layers["analytic_pearson_residuals"]  # CHANGED: dropped here, as clustering cell 8 does (about 30 GB dense-as-sparse)

    # --- feature_selection cell 6 ---
    ro.r("library(scry); library(SingleCellExperiment)")  # CHANGED: %%R -> ro.r
    # --- feature_selection cell 10 ---
    X_sparse = adata.X.T.tocoo()

    Matrix = rpackages.importr("Matrix")

    with localconverter(ro.default_converter + pandas2ri.converter + numpy2ri.converter):
        ro.globalenv["obs"] = adata.obs
        ro.globalenv["var"] = adata.var

    i, j = X_sparse.row, X_sparse.col
    x = X_sparse.data

    ro.globalenv["i"] = ro.IntVector((i + 1).tolist())  # R is 1-indexed
    ro.globalenv["j"] = ro.IntVector((j + 1).tolist())
    ro.globalenv["x"] = ro.FloatVector(x.tolist())

    r("X <- sparseMatrix(i = i, j = j, x = x, dims = c({}, {}))".format(*X_sparse.shape))
    del X_sparse, i, j, x  # CHANGED: copies freed (memory)
    # --- feature_selection cell 12 ---
    ro.r("""
sce <- SingleCellExperiment(
  assays = list(X = X),
  colData = obs,
  rowData = var
)

sce <- devianceFeatureSelection(sce, assay = "X")
""")  # CHANGED: %%R -> ro.r
    # --- feature_selection cell 13 ---
    with localconverter(default_converter + pandas2ri.converter + numpy2ri.converter):
        binomial_deviance = from_r(ro.r("rowData(sce)$binomial_deviance"))  # CHANGED: copied, R frees its memory below
    ro.r("rm(sce, X, i, j, x, obs, var); invisible(gc())")  # CHANGED: R copies freed (memory)
    # --- feature_selection cell 15 ---
    idx = binomial_deviance.argsort()[-4000:]
    mask = np.zeros(adata.var_names.shape, dtype=bool)
    mask[idx] = True

    adata.var["highly_deviant"] = mask
    adata.var["binomial_deviance"] = binomial_deviance
    # --- feature_selection cell 17 ---
    sc.pp.highly_variable_genes(adata, layer="scran_normalization")
    # --- feature_selection cell 19 ---
    ax = sns.scatterplot(
        data=adata.var, x="means", y="dispersions", hue="highly_deviant", s=5
    )
    ax.set_xlim(None, 1.5)
    ax.set_ylim(None, 3)
    page(pdf)  # CHANGED: plt.show() -> PDF
    # --- feature_selection cell 21 (lamindb save) left out ---

    # --- dimensionality_reduction cell 7 ---
    adata.X = adata.layers["scran_normalization"]
    # --- dimensionality_reduction cell 9 ---
    # setting highly variable as highly deviant to use scanpy 'use_highly_variable' argument in sc.pp.pca
    adata.var["highly_variable"] = adata.var["highly_deviant"]
    sc.pp.pca(adata, svd_solver="arpack", mask_var="highly_variable")
    # --- dimensionality_reduction cell 10 ---
    sc.pl.pca(adata, color="total_counts", show=False)  # CHANGED: show=False, saved to the PDF
    page(pdf)
    # --- dimensionality_reduction cell 13 ---
    sc.tl.tsne(adata, use_rep="X_pca")
    # --- dimensionality_reduction cell 14 ---
    sc.pl.tsne(adata, color="total_counts", show=False)  # CHANGED: as above
    page(pdf)
    # --- dimensionality_reduction cell 17 ---
    sc.pp.neighbors(adata)
    sc.tl.umap(adata)
    # --- dimensionality_reduction cell 18 ---
    sc.pl.umap(adata, color="total_counts", show=False)  # CHANGED: as above
    page(pdf)
    # --- dimensionality_reduction cell 21 ---
    # | label: dr-umap-random-init
    sc.tl.umap(adata, init_pos="random", key_added="X_umap_random")
    # --- dimensionality_reduction cell 22 ---
    # | label: dr-umap-initializations
    initializations = {
        "X_umap": "UMAP, spectral initialization",
        "X_umap_random": "UMAP, random initialization",
    }

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for ax, (basis, title) in zip(axes, initializations.items(), strict=True):
        sc.pl.embedding(
            adata,
            basis=basis,
            color="dataset",  # CHANGED: the book's soupx_groups are clusters of its one sample; ours are per library, so the dataset instead
            title=title,
            legend_loc="right margin",  # CHANGED: four datasets, legend beside the plot ("on data" places names at cluster centres)
            ax=ax,
            show=False,
        )
    page(pdf, fig)  # CHANGED: plt.show() -> PDF
    # --- dimensionality_reduction cell 23 ---
    # | label: dr-neighbor-preservation
    embeddings = ad.AnnData(
        obsm={
            key: adata.obsm[key] for key in ["X_pca", "X_tsne", "X_umap", "X_umap_random"]
        }
    )
    reference = adata.obsp["distances"] > 0

    preservation = {}
    for title, kwargs in {
        "PCA, first two components": {"use_rep": "X_pca", "n_pcs": 2},
        "t-SNE, PCA initialization": {"use_rep": "X_tsne"},
        "UMAP, spectral initialization": {"use_rep": "X_umap"},
        "UMAP, random initialization": {"use_rep": "X_umap_random"},
    }.items():
        sc.pp.neighbors(embeddings, **kwargs)
        neighbors = embeddings.obsp["distances"] > 0
        preservation[title] = neighbors.multiply(reference).sum() / reference.sum()
    pres = pd.Series(preservation, name="neighbor preservation").round(2)
    pres.rename_axis("embedding").to_csv(dg / "neighbor_preservation.tsv", sep="\t")  # CHANGED: display -> file and log
    log("neighbour preservation: " + "; ".join(f"{k} {v}" for k, v in pres.items()))
    # --- dimensionality_reduction cell 25 ---
    sc.pl.umap(
        adata,
        color=["total_counts", "pct_counts_mt", "scDblFinder_score", "scDblFinder_class"],
        show=False,  # CHANGED: as above
    )
    page(pdf)
    pdf.close()
    # --- dimensionality_reduction cell 27 (lamindb save) -> file for step 03's dendrogram ---
    adata.write_h5ad(dg / "subsample.h5ad")  # CHANGED
    (st / "diagnostics_input.h5ad").unlink()  # CHANGED (sc-meta-analysis): stage file removed once read
    log(f"diagnostics done: {adata.var.highly_deviant.sum()} highly deviant genes; plots, neighbour preservation and "
        f"subsample written to {dg}")


def stage_scvi():  # CHANGED (sc-meta-analysis): B. GPU, after the merge stage; integration cells 45-64
    if not (st / "hvg.h5ad").exists():
        sys.exit("scvi refused: no hvg.h5ad; run the merge stage first")
    adata_hvg = ad.read_h5ad(st / "hvg.h5ad")  # CHANGED (sc-meta-analysis): integration cell 42's object, from the merge stage
    # --- integration cell 45 ---
    adata_scvi = adata_hvg.copy()
    # --- integration cell 48 ---
    scvi.model.SCVI.setup_anndata(adata_scvi, layer="counts", batch_key=batch_key)
    # --- integration cell 52 ---
    model_scvi = scvi.model.SCVI(adata_scvi)
    log(model_scvi)  # CHANGED: display -> log
    # --- integration cell 54 (view_anndata_setup display) left out ---
    # --- integration cell 58 ---
    max_epochs_scvi = np.min([round((20000 / adata_hvg.n_obs) * 400), 400])  # CHANGED (sc-meta-analysis): adata_hvg, the same cells as adata
    log(f"max_epochs_scvi {max_epochs_scvi}")  # CHANGED: print -> log
    # --- integration cell 60 ---
    # CHANGED: the book's model_scvi.train() uses scvi-tools' epoch rule, which gives 6 epochs for 1.36 M
    # cells while the default KL warm-up spans 400 epochs (KL weight 0.013 at the end). Instead: per-epoch validation on
    # the default 10% split, early stopping on validation ELBO (default patience 45), KL warm-up over 20 epochs and no
    # stopping before epoch 40, so the KL weight is 1 well before training stops; max_epochs 400 (the rule's own cap).
    model_scvi.train(
        max_epochs=400,
        early_stopping=True,
        early_stopping_monitor="elbo_validation",
        early_stopping_warmup_epochs=40,
        check_val_every_n_epoch=1,
        plan_kwargs={"n_epochs_kl_warmup": 20},
    )
    hist = pd.concat(model_scvi.history.values(), axis=1)  # CHANGED: loss curves kept
    hist.index.name = "epoch"
    hist.to_csv(out / "scvi_history.tsv", sep="\t")
    log(f"scVI trained {len(hist)} epochs; final kl_weight {hist.kl_weight.iloc[-1]:.3f}; best elbo_validation "
        f"{hist.elbo_validation.min():.3f} at epoch {int(hist.elbo_validation.astype(float).idxmin()) + 1}")
    model_scvi.save(out / "scvi_model", overwrite=True)  # CHANGED: model kept
    # --- integration cell 64 ---
    adata_scvi.obsm["X_scVI"] = model_scvi.get_latent_representation()
    # CHANGED (sc-meta-analysis): the latent space passed to the clustering stage, with the cell names
    ad.AnnData(obs=pd.DataFrame(index=adata_scvi.obs_names), obsm={"X_scVI": adata_scvi.obsm["X_scVI"]}).write_h5ad(st / "scvi.h5ad")
    log("scvi stage done")


def stage_cluster():  # CHANGED (sc-meta-analysis): C. CPU, after the scVI stage; integration cell 67, clustering cells 12-17
    if not (st / "scvi.h5ad").exists() or not (st / "merged.h5ad").exists():
        sys.exit("cluster refused: scvi.h5ad or merged.h5ad missing; run the merge and scvi stages first")
    adata = ad.read_h5ad(st / "merged.h5ad")
    adata_scvi = adata[:, adata.var["highly_variable"]].copy()  # integration cells 42 and 45 again (adata_scvi = adata_hvg.copy())
    lat = ad.read_h5ad(st / "scvi.h5ad")
    if not lat.obs_names.equals(adata_scvi.obs_names):
        sys.exit("cluster refused: the scVI latent space and the merged object hold different cells")
    adata_scvi.obsm["X_scVI"] = lat.obsm["X_scVI"]
    # --- integration cell 67 ---
    sc.pp.neighbors(adata_scvi, use_rep="X_scVI", random_state=0)  # CHANGED: scanpy default random_state=0 written out (seed)
    sc.tl.umap(adata_scvi, random_state=0)  # CHANGED: scanpy default random_state=0 written out (seed)
    with PdfPages(out / "plots" / "integrated.pdf") as pdf:  # CHANGED (sc-meta-analysis): plot cells restored
        # --- integration cell 69 ---
        # CHANGED (sc-meta-analysis): coloured by dataset, then by library, as cell 34 above
        sc.pl.umap(adata_scvi, color="dataset", show=False)
        page(pdf)
        sc.pl.umap(adata_scvi, color=batch_key, palette=library_palette(adata_scvi), legend_loc=None, show=False)
        page(pdf)
        # --- scANVI, BBKNN, Seurat and benchmarking cells not used ---

        # --- clustering cell 12 ---
        sc.tl.leiden(adata_scvi, flavor="igraph", n_iterations=2, random_state=0)  # CHANGED: adata_scvi; default random_state=0 written out (seed)
        # --- clustering cell 15 ---
        sc.tl.leiden(
            adata_scvi, key_added="leiden_res0_25", resolution=0.25, flavor="igraph", n_iterations=2, random_state=0  # CHANGED: adata_scvi; seed
        )
        sc.tl.leiden(
            adata_scvi, key_added="leiden_res0_5", resolution=0.5, flavor="igraph", n_iterations=2, random_state=0  # CHANGED: adata_scvi; seed
        )
        sc.tl.leiden(
            adata_scvi, key_added="leiden_res1", resolution=1.0, flavor="igraph", n_iterations=2, random_state=0  # CHANGED: adata_scvi; seed
        )
        # --- clustering cell 17 ---
        sc.pl.umap(
            adata_scvi,
            color=["leiden_res0_25", "leiden_res0_5", "leiden_res1"],
            legend_loc="on data",
            show=False,  # CHANGED (sc-meta-analysis): saved to the PDF
        )
        page(pdf)

    # CHANGED: the integrated embedding, UMAP and clusterings are carried to the full-gene object, which is written out
    adata.obsm["X_scVI"] = adata_scvi.obsm["X_scVI"]
    adata.obsm["X_umap"] = adata_scvi.obsm["X_umap"]
    adata.obsp["connectivities"] = adata_scvi.obsp["connectivities"]
    adata.obsp["distances"] = adata_scvi.obsp["distances"]
    adata.uns["neighbors"] = adata_scvi.uns["neighbors"]
    for k in ["leiden", "leiden_res0_25", "leiden_res0_5", "leiden_res1"]:
        adata.obs[k] = adata_scvi.obs[k]
    adata.write_h5ad(out / "joint.h5ad")  # CHANGED (sc-meta-analysis): the file's name
    log(f"joint: {adata.n_obs} cells, {adata.n_vars} genes, {adata.var.highly_variable.sum()} HVGs; "
        f"Leiden clusters: {adata.obs.leiden.nunique()} (res 1), {adata.obs.leiden_res0_5.nunique()} (0.5), {adata.obs.leiden_res0_25.nunique()} (0.25)")
    for f in ("merged.h5ad", "hvg.h5ad", "scvi.h5ad"):  # CHANGED (sc-meta-analysis): stage files duplicate joint.h5ad
        (st / f).unlink()
    log("stage files merged.h5ad, hvg.h5ad and scvi.h5ad removed")


stage = sys.argv[1] if len(sys.argv) > 1 else "all"  # CHANGED (sc-meta-analysis): staged run
if stage == "all":
    stage_merge()
    stage_diagnostics()
    stage_scvi()
    stage_cluster()
elif stage in ("merge", "diagnostics", "scvi", "cluster"):
    {"merge": stage_merge, "diagnostics": stage_diagnostics, "scvi": stage_scvi, "cluster": stage_cluster}[stage]()
else:
    sys.exit(f"unknown stage {stage}")
