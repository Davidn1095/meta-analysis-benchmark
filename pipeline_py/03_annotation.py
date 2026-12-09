# Step 03, cell-type annotation: marker genes and differentially expressed genes per Leiden cluster, CellTypist, and
# the manual cell-type labels per cluster. Plots are written to files.
#   - the dendrograms are computed on X_pca from scran-normalised counts, highly deviant genes and 50 components, on
#     the singlets of step 02's diagnostics subsample (100,000 cells, seed 0);
#   - four stages, so that each job stays short: the two cluster DE runs and CellTypist run in parallel after the
#     clustering stage.
# Usage: python 03_annotation.py [cluster | dea leiden_1 | dea leiden_2 | celltypist]   (no stage: all, in this order)
#        python 03_annotation.py --apply    (only applies the filled-in manual annotation; no recomputation)
#   cluster: Leiden at resolutions 1 and 2, marker dotplots, cluster dendrograms on the subsample representation
#   dea <resolution> (after cluster): Wilcoxon DE per cluster, DE dotplots and tables
#   celltypist (after cluster): CellTypist, fine-label dendrogram, cells table, the manual labels (copied from
#   inputs/manual_annotation.tsv unless 03_annotation/manual_annotation.tsv exists) applied
# Environment variables:
#   ATLAS_RUN: the folder of step 02's output under $PIPELINE_OUT/py/joint/, default 02_integration
#   REF_DIR: the folder of 10x Genomics' refdata-gex-GRCh38-2024-A reference
# The CellTypist models are downloaded once, with internet access: apptainer exec --env
#   CELLTYPIST_FOLDER=$PIPELINE_OUT/reference/celltypist $SC_META_SIF python -c "from celltypist import models;
#   models.download_models(model=['Immune_All_Low.pkl', 'Immune_All_High.pkl'])" (with --bind $SC_META_BIND if set)
# Input: $PIPELINE_OUT/py/joint/<ATLAS_RUN>/joint.h5ad (02_integration.py: scVI neighbours and UMAP, X = log1p of
#   counts normalised by library size, layer "counts"); markers_unshared.h5ad, curated_markers_status.tsv and
#   diagnostics/subsample.h5ad of the same step; pipeline_py/reference/GRCh38-2020-A_features.tsv.gz and the GTF of
#   REF_DIR, to map the CellTypist model genes
# Output: $PIPELINE_OUT/py/joint/<ATLAS_RUN>/03_annotation/
#   cells.tsv.gz                  per cell: leiden_1, leiden_2, CellTypist labels and confidence (coarse, fine), UMAP
#   dea_leiden_{1,2}.tsv.gz, dea_leiden_{1,2}_filtered.tsv.gz   Wilcoxon results per cluster
#   dendrogram_cells_{leiden_1,leiden_2,celltypist_cell_label_fine}.tsv   subsample cells behind each dendrogram branch
#   figures/*.png                 UMAPs, marker dotplots, DE dotplots, dendrograms
#   manual_annotation.tsv         the labels applied (cluster, label, reason): a copy of inputs/manual_annotation.tsv
#                                 unless the file was there; never overwritten
#   cells_manual_annotation.tsv.gz  written by --apply once manual_annotation.tsv has labels
#   stages/                       clusters.tsv.gz and dendrograms.pkl, from the cluster stage to the others

import os
import pickle  # cluster dendrograms passed from the cluster stage to the DE stages
import sys
from pathlib import Path

from config import DEV_ROOT, OUT_ROOT, PIPELINE_DIR, REF_DIR, curated_markers, log

os.environ["CELLTYPIST_FOLDER"] = str(DEV_ROOT / "reference" / "celltypist")  # models stored once, read at import

import celltypist

import matplotlib

matplotlib.use("Agg")  # plots are written to files
import matplotlib.pyplot as plt
import anndata as ad
import scipy.sparse as sp
import numpy as np
import pandas as pd
import scanpy as sc
import seaborn as sns  # noqa: F401
from celltypist import models


# filter out some deprecation and performance warnings that do not affect this code

import warnings

# celltypist switches off all warnings when it is imported, so Python's defaults are restored
warnings.resetwarnings()
for category in (
    DeprecationWarning,
    PendingDeprecationWarning,
    ImportWarning,
    ResourceWarning,
):
    warnings.simplefilter("ignore", category=category)

from numba.core.errors import NumbaDeprecationWarning

warnings.simplefilter("ignore", category=NumbaDeprecationWarning)
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

sc.set_figure_params(figsize=(5, 5))

run = OUT_ROOT / "joint" / os.environ.get("ATLAS_RUN", "02_integration")  # joint output of step 02
out = run / "03_annotation"  # tables and figures
fig = out / "figures"
st = out / "stages"  # files passed from the cluster stage to the others
for d in (fig, st):
    d.mkdir(parents=True, exist_ok=True)
TEMPLATE = out / "manual_annotation.tsv"  # manual labels come from a file filled in by hand
PAPER_LABELS = PIPELINE_DIR / "inputs" / "manual_annotation.tsv"  # the paper's labels
RESOLUTIONS = ["leiden_1", "leiden_2"]  # the two clusterings, shared by the stages


def save(name):  # plot written to a file
    plt.savefig(fig / name, dpi=150, bbox_inches="tight")
    plt.close("all")


def ensure_manual_template():
    # the labels file the stage applies, 03_annotation/manual_annotation.tsv: absent, it is copied from
    # pipeline_py/inputs/manual_annotation.tsv, the paper's labels; present, it is never overwritten. The labels name
    # the Leiden clusters of the paper's run.
    import shutil
    if TEMPLATE.exists():
        log(f"manual annotation: kept the existing {TEMPLATE}")
        return "kept"
    shutil.copyfile(PAPER_LABELS, TEMPLATE)
    log(f"manual annotation: copied the paper's labels, {PAPER_LABELS}, to {TEMPLATE}")
    return "copied"


def apply_manual_annotation():
    # the labels come from manual_annotation.tsv (cluster, label, reason), with clusters written as leiden_1:<id> or
    # leiden_2:<id>. A leiden_2 entry takes precedence over the leiden_1 entry of the same cells, so a resolution-1
    # cluster can be split.
    cells = pd.read_csv(out / "cells.tsv.gz", sep="\t", dtype={"leiden_1": str, "leiden_2": str}, index_col=0)
    t = pd.read_csv(TEMPLATE, sep="\t", dtype=str, keep_default_na=False)
    t = t[t.label.str.strip() != ""]
    if t.empty:
        log(f"{TEMPLATE} has no labels yet; nothing applied")
        return
    res = t.cluster.str.split(":", n=1).str[0]
    bad = sorted(set(res) - {"leiden_1", "leiden_2"})
    if bad:
        sys.exit(f"{TEMPLATE}: clusters must be written as leiden_1:<id> or leiden_2:<id>; found {bad}")
    cl_annotation = {k: dict(zip(t.cluster[res == k].str.split(":", n=1).str[1], t.label[res == k])) for k in ("leiden_1", "leiden_2")}
    manual = cells.leiden_1.map(cl_annotation["leiden_1"])
    fine = cells.leiden_2.map(cl_annotation["leiden_2"])  # resolution-2 entries override, see above
    manual = fine.where(fine.notna(), manual)
    src = np.where(fine.notna(), "leiden_2:" + cells.leiden_2, np.where(manual.notna(), "leiden_1:" + cells.leiden_1, ""))
    o = pd.DataFrame({"manual_celltype_annotation": manual, "cluster": src}, index=cells.index)
    o.to_csv(out / "cells_manual_annotation.tsv.gz", sep="\t")
    log(f"manual annotation applied to {manual.notna().sum()} of {len(o)} cells; unlabelled {manual.isna().sum()}")
    a = sc.AnnData(obs=o.assign(manual_celltype_annotation=o.manual_celltype_annotation.astype("category")))
    a.obsm["X_umap"] = cells[["umap_1", "umap_2"]].to_numpy()
    sc.pl.umap(a, color=["manual_celltype_annotation"], show=False)
    save("umap_manual_celltype_annotation.png")


if "--apply" in sys.argv:  # apply the filled-in manual annotation without recomputing anything
    apply_manual_annotation()
    sys.exit(0)


def load(clusters=True):  # every stage reads step 02's object; the later ones add the clusters
    adata = sc.read_h5ad(run / "joint.h5ad")
    del adata.layers["logcounts"]  # identical to X (memory); X holds log1p of library-size-normalised counts
    log(f"joint: {adata.n_obs} cells, {adata.n_vars} genes")
    if clusters:  # Leiden clusters of the cluster stage, same categories
        cl = pd.read_csv(st / "clusters.tsv.gz", sep="\t", index_col=0, dtype=str)
        if not cl.index.equals(adata.obs_names):
            sys.exit("stages/clusters.tsv.gz: cells differ from joint.h5ad")
        for res in RESOLUTIONS:
            adata.obs[res] = pd.Categorical(cl[res], categories=sorted(cl[res].unique(), key=int))
    return adata


def book_representation(adata):
    # PCA of scran-normalised counts on the highly deviant genes, computed on the singlets of step 02's diagnostics
    # subsample (100,000 random cells, seed 0, drawn before doublet removal; scran normalisation and highly deviant
    # genes of that subsample). The annotation holds singlets only, so the subsample's doublets are dropped here.
    sub = sc.read_h5ad(run / "diagnostics" / "subsample.h5ad")
    singlet = sub.obs_names.isin(adata.obs_names)
    if not np.array_equal(singlet, sub.obs.scDblFinder_class.astype(str).values == "singlet"):
        sys.exit("diagnostics/subsample.h5ad: the cells missing from joint.h5ad are not exactly its doublets")
    sub = sub[singlet].copy()
    log(f"book representation: {sub.n_obs} singlets of the {len(singlet)}-cell diagnostics subsample, {sub.n_vars} genes, "
        f"{int(sub.var.highly_deviant.sum())} highly deviant")
    sub.X = sub.layers["scran_normalization"]
    sub.var["highly_variable"] = sub.var["highly_deviant"]
    sc.tl.pca(sub, n_comps=50, mask_var="highly_variable")
    return sub


def book_dendrogram(sub, labels, groupby):
    # sc.tl.dendrogram on the subsample's representation (its default use_rep resolves to X_pca) with each subsample
    # cell's label from the full data. A label with no subsample cell cannot be placed in the dendrogram, so the step
    # stops and names it.
    sub.obs[groupby] = labels.reindex(sub.obs_names).values
    n = sub.obs[groupby].value_counts().reindex(labels.cat.categories)
    n.rename_axis(groupby).rename("subsample_cells").to_csv(out / f"dendrogram_cells_{groupby}.tsv", sep="\t")
    log(f"dendrogram {groupby}: subsample cells per group from {int(n.min())} to {int(n.max())}")
    if (n == 0).any():
        sys.exit(f"dendrogram {groupby}: no subsample cell in {', '.join(map(str, n.index[n == 0]))}")
    sc.tl.dendrogram(
        sub,
        groupby=groupby,
    )
    return sub.uns[f"dendrogram_{groupby}"]


def stage_cluster():  # Leiden, marker dotplots and the cluster dendrograms
    adata = load(clusters=False)

    # keys: cell types or populations, values: lists of marker genes. The curated markers of the CellTypist
    # Immune_All_Low cell types (CellTypist Pan Immune Atlas v2), grouped below by their Immune_All_High cell type
    markers_table, marker_genes = curated_markers()  # config.curated_markers; two symbols corrected
    high_of_low = dict(zip(markers_table["Low-hierarchy cell types"], markers_table["High-hierarchy cell types"]))

    # curated markers not measured by every dataset (written by 02_integration.py); their values come only from cells
    # of the datasets that measured them, and their labels say how many datasets did
    mx = sc.read_h5ad(run / "markers_unshared.h5ad")
    if not mx.obs_names.equals(adata.obs_names):
        sys.exit("markers_unshared.h5ad: cells differ from the joint object")
    n_ds = len(mx.uns["datasets"])
    mx_label = {g: f"{g} ({int(n)}/{n_ds})" for g, n in mx.var.n_datasets.items()}
    mx_cells = {g: adata.obs["dataset"].isin([d for d in mx.uns["datasets"] if mx.var.loc[g, f"measured_{d}"]]).values for g in mx.var_names}
    log(f"markers outside the shared genes: {', '.join(mx_label.values())}")

    _shared_m = sorted({m for v in marker_genes.values() for m in v} & set(adata.var_names))
    _mcols = {"atlas": (sp.csc_matrix(adata[:, _shared_m].X), {g: i for i, g in enumerate(_shared_m)}),  # all markers
              "apart": (sp.csc_matrix(mx.X), {g: i for i, g in enumerate(mx.var_names)})}

    def dot_tables(res, genes):  # mean (of X, log1p normalised) and fraction expressing per cluster, as sc.pl.dotplot
        """computes them, for a shared gene over all cells and for a marker kept apart over the cells that measured it."""
        groups = adata.obs[res].cat.categories
        color, size = pd.DataFrame(index=groups, dtype=float), pd.DataFrame(index=groups, dtype=float)
        for g in genes:
            src, keep, lab = ("atlas", np.ones(adata.n_obs, bool), g) if g in adata.var_names else ("apart", mx_cells[g], mx_label[g])
            M, col = _mcols[src]
            v = M[:, col[g]].toarray().ravel()[keep]
            c = adata.obs[res].values[keep]
            d = pd.DataFrame({"v": v, "c": c})
            color[lab] = d.groupby("c", observed=False).v.mean().reindex(groups)
            size[lab] = d.assign(e=d.v > 0).groupby("c", observed=False).e.mean().reindex(groups)
        return color, size

    marker_genes_in_data = {}
    for ct, markers in marker_genes.items():
        markers_found = []
        for marker in markers:
            if marker in adata.var.index or marker in mx.var_names:  # or measured by some datasets (kept apart)
                markers_found.append(marker)
        marker_genes_in_data[ct] = markers_found
    status = pd.read_csv(run / "curated_markers_status.tsv", sep="\t", index_col=0).status  # from step 02
    for k in ["red_cell_or_mitochondrial_gene", "under_20_cells", "not_measured"]:  # log, by reason
        log(f"curated markers not used, {k.replace('_', ' ')}: " + ", ".join(status.index[status == k]))

    # X holds the log1p of library-size-normalised counts computed by 02_integration.py, used for the marker plots and
    # the differential expression; the neighbours (on the scVI latent space) and the UMAP of 02_integration.py are used
    # for clustering and plots. The dendrograms use the diagnostics subsample, see book_representation

    # every Immune_All_High cell type is a group, and each group's Immune_All_Low cell types are plotted together
    groups = {}
    for ct, hi in high_of_low.items():
        groups.setdefault(hi, []).append(ct)

    # no UMAP per marker gene: with about 100 cell types this would be several hundred UMAPs; the per-cluster dotplots
    # below carry the same information

    # Leiden at resolutions 1 and 2 (scanpy's default random_state=0 written out)
    sc.tl.leiden(adata, resolution=1, key_added="leiden_1", flavor="igraph", n_iterations=2, random_state=0)
    sc.pl.umap(adata, color="leiden_1", show=False)
    save("umap_leiden_1.png")
    sc.tl.leiden(adata, resolution=2, key_added="leiden_2", flavor="igraph", n_iterations=2, random_state=0)
    sc.pl.umap(adata, color="leiden_2", legend_loc="on data", show=False)
    save("umap_leiden_2.png")
    sc.pl.umap(adata, color="leiden_1", legend_loc="on data", show=False)
    save("umap_leiden_1_on_data.png")
    log(f"Leiden: {adata.obs.leiden_1.nunique()} clusters at resolution 1, {adata.obs.leiden_2.nunique()} at resolution 2")
    adata.obs[RESOLUTIONS].to_csv(st / "clusters.tsv.gz", sep="\t")  # for the later stages

    for res in RESOLUTIONS:  # dotplots per cluster at both resolutions
        for hi, cts in groups.items():  # one dotplot per Immune_All_High cell type
            group_markers = {
                ct: [m for m in ct_markers if m in adata.var.index or m in mx.var_names]  # or kept apart
                for ct, ct_markers in marker_genes.items()
                if ct in cts
            }
            group_markers = {ct: m for ct, m in group_markers.items() if m}  # drop cell types without markers
            if not group_markers:
                continue
            # the equivalent of sc.pl.dotplot(adata, groupby=res, var_names=group_markers, standard_scale="var"), drawn
            # from the tables of dot_tables, so that a marker kept apart uses only the cells that measured it;
            # standard_scale="var" (each gene scaled to 0-1 across clusters) is applied to the colour table as scanpy
            # does. A marker of several cell types is drawn once per cell type, as sc.pl.dotplot does
            genes = list(dict.fromkeys(m for ms in group_markers.values() for m in ms))
            color, size = dot_tables(res, genes)
            color = (color - color.min()) / (color.max() - color.min()).replace(0, 1)
            labelled = {ct: [m if m in adata.var_names else mx_label[m] for m in ms] for ct, ms in group_markers.items()}
            plot = ad.AnnData(X=sp.csr_matrix((adata.n_obs, len(color.columns))), obs=adata.obs[[res]],
                              var=pd.DataFrame(index=color.columns))  # only the clusters and gene labels for the plot
            cols = [m for ms in labelled.values() for m in ms]
            sc.pl.DotPlot(plot, var_names=labelled, groupby=res, dot_color_df=color[cols], dot_size_df=size[cols]).make_figure()
            save(f"dotplot_markers_{res}_{hi.replace(' ', '_').replace('/', '_')}.png")
            tab = pd.concat({"mean_scaled": color, "fraction": size}, axis=1).stack(level=1, future_stack=True)
            tab.rename_axis(["cluster", "gene"]).to_csv(out / f"markers_{res}_{hi.replace(' ', '_').replace('/', '_')}.tsv", sep="\t")

    # the manual cluster labels are applied from manual_annotation.tsv, see apply_manual_annotation

    # cluster dendrograms on the subsample representation (see book_dendrogram), for both resolutions; the DE stages
    # put each result where sc.tl.dendrogram puts it, adata.uns["dendrogram_<resolution>"], before plotting
    sub = book_representation(adata)
    dendrograms = {res: book_dendrogram(sub, adata.obs[res], res) for res in RESOLUTIONS}
    with open(st / "dendrograms.pkl", "wb") as f:
        pickle.dump(dendrograms, f)
    log("cluster stage done")


def stage_dea(res):  # Wilcoxon differential expression per cluster for one resolution
    if res not in RESOLUTIONS:
        sys.exit(f"dea: resolution must be one of {RESOLUTIONS}, not {res!r}")
    adata = load()

    # X stored as CSC instead of CSR, storage format only (same values): the Wilcoxon test takes a few genes at a time
    # over all cells, a column slice that scans the whole CSR matrix each time; nothing after the differential
    # expression reads X
    adata.X = sp.csc_matrix(adata.X)

    # each cluster against the rest
    sc.tl.rank_genes_groups(
        adata, groupby=res, method="wilcoxon", key_added=f"dea_{res}"
    )
    # the dendrogram of sc.tl.dendrogram(adata, groupby=res) was computed by the cluster stage on the subsample
    # representation; its result is put where the call puts it
    with open(st / "dendrograms.pkl", "rb") as f:
        adata.uns[f"dendrogram_{res}"] = pickle.load(f)[res]

    sc.pl.rank_genes_groups_dotplot(
        adata, groupby=res, standard_scale="var", n_genes=5, key=f"dea_{res}", show=False
    )
    save(f"dotplot_dea_{res}.png")
    # genes expressed in at least 20% of the cluster's cells and at most 20% of the other cells
    sc.tl.filter_rank_genes_groups(
        adata,
        min_in_group_fraction=0.2,
        max_out_group_fraction=0.2,
        key=f"dea_{res}",
        key_added=f"dea_{res}_filtered",
    )
    sc.pl.rank_genes_groups_dotplot(
        adata,
        groupby=res,
        standard_scale="var",
        n_genes=5,
        key=f"dea_{res}_filtered",
        show=False,
    )
    save(f"dotplot_dea_{res}_filtered.png")
    for key in (f"dea_{res}", f"dea_{res}_filtered"):  # DE tables written out
        sc.get.rank_genes_groups_df(adata, group=None, key=key).to_csv(out / f"{key}.tsv.gz", sep="\t", index=False)
    log(f"{res}: differential expression done")


def stage_celltypist():  # CellTypist (Immune_All_High and Immune_All_Low), cells table, manual labels, dendrogram
    adata = load()

    adata_celltypist = sc.AnnData(  # counts, cell metadata and the neighbourhood graph only, instead of adata.copy():
        X=adata.layers["counts"].copy(),  # a full copy of the joint object would double its memory. The graph is kept,
        obs=adata.obs[[]].copy(),  # so CellTypist's majority voting over-clusters on it (here the scVI
        var=adata.var[[]].copy(),  # neighbours) instead of building a new one
        obsp={"connectivities": adata.obsp["connectivities"], "distances": adata.obsp["distances"]},
        uns={"neighbors": adata.uns["neighbors"]},
    )  # set adata.X to raw counts
    sc.pp.normalize_total(
        adata_celltypist, target_sum=10**4
    )  # normalise to 10,000 counts per cell
    sc.pp.log1p(adata_celltypist)  # log-transform
    # .X is kept sparse: dense it would take about 126 GB for these data, and CellTypist 1.7.1 accepts sparse input

    # the models are not downloaded here (compute nodes may have no internet access): Immune_All_Low and
    # Immune_All_High (v2, 2022-07-16) are downloaded once into CELLTYPIST_FOLDER, as the header says
    missing = [m for m in ["Immune_All_Low.pkl", "Immune_All_High.pkl"] if not (Path(os.environ["CELLTYPIST_FOLDER"]) / "data" / "models" / m).exists()]
    if missing:
        sys.exit(f"CellTypist models missing in {os.environ['CELLTYPIST_FOLDER']}: {missing}; download them as the header of 03_annotation.py says")

    model_low = models.Model.load(model="Immune_All_Low.pkl")
    model_high = models.Model.load(model="Immune_All_High.pkl")

    def map_model_genes(model):  # the models name genes by older symbols; mapped with the rule of the data
        """Rename the model's genes to the gene names of the data: symbol -> its GRCh38-2020-A Ensembl ID -> the reference
        gene with that ID; otherwise the reference gene whose symbol is the same and unique, if no other model gene
        reached it."""
        gtf = pd.read_csv(REF_DIR / "genes" / "genes.gtf.gz", sep="\t", comment="#", header=None, usecols=[2, 8], dtype=str)
        gtf = gtf[gtf[2] == "gene"][8]
        ref = pd.DataFrame({"gene_id": gtf.str.extract(r'gene_id "([^"]+)"')[0].values,
                            "gene_name": gtf.str.extract(r'gene_name "([^"]+)"')[0].values})
        atlas_name = pd.Series(ad.utils.make_index_unique(pd.Index(ref.gene_name)).values, index=ref.gene_id.values)
        f20 = pd.read_csv(PIPELINE_DIR / "reference" / "GRCh38-2020-A_features.tsv.gz", sep="\t", header=None, dtype=str)
        s20 = f20[f20[1].map(f20[1].value_counts()) == 1].set_index(1)[0]
        s24 = ref[ref.gene_name.map(ref.gene_name.value_counts()) == 1].set_index("gene_name").gene_id
        feat = pd.Series(model.features)
        t = feat.map(s20).where(lambda x: x.isin(atlas_name.index))
        sym = feat.map(s24)
        cand = t.isna() & sym.notna() & ~sym.isin(t.dropna()) & ~sym.duplicated(keep=False)
        t[cand] = sym[cand]
        new = np.where(t.notna(), atlas_name.reindex(t.fillna("")).values, "unmapped:" + feat.values)
        model.classifier.features = new
        log(f"CellTypist genes mapped: {int(t.notna().sum() - cand.sum())} by 2020-A ID, {int(cand.sum())} by symbol, "
            f"{int(t.isna().sum())} unmapped, of {len(feat)}")
        return model

    model_low, model_high = map_model_genes(model_low), map_model_genes(model_high)

    log("Immune_All_High cell types:", len(model_high.cell_types))
    log("Immune_All_Low cell types:", len(model_low.cell_types))

    # coarse labels: Immune_All_High with majority voting
    predictions_high = celltypist.annotate(
        adata_celltypist, model=model_high, majority_voting=True
    )

    predictions_high_adata = predictions_high.to_adata()

    adata.obs["celltypist_cell_label_coarse"] = predictions_high_adata.obs.loc[
        adata.obs.index, "majority_voting"
    ]
    adata.obs["celltypist_conf_score_coarse"] = predictions_high_adata.obs.loc[
        adata.obs.index, "conf_score"
    ]
    del predictions_high, predictions_high_adata  # memory

    # fine labels: Immune_All_Low with majority voting
    predictions_low = celltypist.annotate(
        adata_celltypist, model=model_low, majority_voting=True
    )
    predictions_low_adata = predictions_low.to_adata()
    adata.obs["celltypist_cell_label_fine"] = predictions_low_adata.obs.loc[
        adata.obs.index, "majority_voting"
    ]
    adata.obs["celltypist_conf_score_fine"] = predictions_low_adata.obs.loc[
        adata.obs.index, "conf_score"
    ]
    del predictions_low, predictions_low_adata, adata_celltypist  # memory
    log("CellTypist done")

    sc.pl.umap(
        adata,
        color=["celltypist_cell_label_coarse", "celltypist_conf_score_coarse"],
        frameon=False,
        sort_order=False,
        wspace=1,
        show=False,
    )
    save("umap_celltypist_coarse.png")

    sc.pl.umap(
        adata,
        color=["celltypist_cell_label_fine", "celltypist_conf_score_fine"],
        frameon=False,
        sort_order=False,
        wspace=1,
        show=False,
    )
    save("umap_celltypist_fine.png")

    # The joint object is not written again (about 50 GB); the cell-level annotation is written as a table, with the
    # UMAP for plotting. Written before the dendrogram, so that the labels are kept if the dendrogram stops the stage
    cells = adata.obs[["leiden_1", "leiden_2", "celltypist_cell_label_coarse", "celltypist_conf_score_coarse",
                       "celltypist_cell_label_fine", "celltypist_conf_score_fine"]].copy()
    cells[["umap_1", "umap_2"]] = adata.obsm["X_umap"]
    cells.to_csv(out / "cells.tsv.gz", sep="\t")

    ensure_manual_template()  # the manual labels, the paper's unless a file is already there
    apply_manual_annotation()

    # sc.tl.dendrogram on the subsample representation (see book_dendrogram), over the fine labels the data holds
    # (unused categories of the model removed), and plotted from the subsample, where it is stored
    sub = book_representation(adata)
    labels = adata.obs["celltypist_cell_label_fine"].astype("category").cat.remove_unused_categories()
    book_dendrogram(sub, labels, "celltypist_cell_label_fine")

    sc.pl.dendrogram(sub, groupby="celltypist_cell_label_fine", show=False)
    save("dendrogram_celltypist_fine.png")
    log("CellTypist stage done")


stage = sys.argv[1:] or ["all"]  # stage given on the command line
if stage == ["cluster"]:
    stage_cluster()
elif stage[0] == "dea" and len(stage) == 2:
    stage_dea(stage[1])
elif stage == ["celltypist"]:
    stage_celltypist()
elif stage == ["all"]:
    stage_cluster()
    for r in RESOLUTIONS:
        stage_dea(r)
    stage_celltypist()
else:
    sys.exit(f"unknown stage {' '.join(stage)}; use cluster, dea leiden_1, dea leiden_2, celltypist or --apply")
log("done")
