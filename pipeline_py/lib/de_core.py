# The per-cohort differential expression and the merged analysis of 04_percohort_de.py as functions, so that the real
# cohorts (04_percohort_de.py) and the simulated ones (07_simulation.py) go through the same pseudobulk, filter and
# limma-voom code. The book's cell numbers and the CHANGED comments are those of step 04. Plots are made only when a
# figure folder is given: the simulation skips them.
import anndata as ad
import decoupler as dc
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc

from config import log
from config import from_r  # CHANGED (sc-meta-analysis): arrays copied out of R (config.from_r)
import rpy2.robjects as ro  # CHANGED: limma-voom for cells 53-64
from rpy2.robjects import numpy2ri, pandas2ri  # CHANGED: as above
from rpy2.robjects.conversion import localconverter  # CHANGED: as above

ro.r("suppressMessages({library(edgeR); library(limma)})")  # CHANGED: as above (edgeR for TMM)


def save(fig_dir, name, fig=None):  # CHANGED: plots are written to files instead of displayed
    fig_dir.mkdir(parents=True, exist_ok=True)
    (fig or plt.gcf()).savefig(fig_dir / name, dpi=150, bbox_inches="tight")
    plt.close("all")


def safe(name):  # CHANGED: cell-type names as file names
    return "".join(c if c.isalnum() or c in "-." else "_" for c in str(name))


def pseudobulk(sub):  # CHANGED (sc-meta-analysis): cells 26 and 28 as a function
    # --- cell 26 ---
    # CHANGED: one pseudobulk sample per donor (the notebook's sample is replicate x condition, since each of its
    # replicates was measured in both conditions; here each donor has one condition)
    sub.obs["sample"] = pd.Categorical(sub.obs["donor_id"].astype(str))

    # --- cell 28 ---
    adata_pb = dc.pp.pseudobulk(
        sub, sample_col="sample",  # CHANGED: the cohort's donors
        groups_col="cell_type",
        layer="counts",
        mode="sum"
    )
    return adata_pb


def explore(adata_pb, fig):  # CHANGED (sc-meta-analysis): cells 38-43 as a function, run per cohort and on the merged samples
    # --- cell 38 ---
    adata_pb.layers['counts'] = adata_pb.X.copy()

    sc.pp.normalize_total(adata_pb, target_sum=1e6)
    sc.pp.log1p(adata_pb)
    sc.pp.scale(adata_pb, max_value=10)
    sc.tl.pca(adata_pb)

    dc.pp.swap_layer(adata=adata_pb, key="counts", inplace=True)

    # --- cell 40 ---
    adata_pb.obs["psbulk_counts_log"] = np.log(adata_pb.obs["psbulk_counts"])
    adata_pb.obs["psbulk_cells_log"] = np.log(adata_pb.obs["psbulk_cells"])

    # --- cell 41 ---
    dc.tl.rankby_obsm(adata_pb, key="X_pca",  # CHANGED: obs columns with at least two levels only (exploratory, no
                      obs_keys=[c for c in adata_pb.obs.columns if adata_pb.obs[c].nunique() >= 2])  # effect on the DE): ANOVA needs two groups
    sc.pl.pca_variance_ratio(adata_pb, show=False)  # CHANGED: saved below
    save(fig, "pca_variance_ratio.png")  # CHANGED: saved to file
    f = dc.pl.obsm(
        adata=adata_pb,
        return_fig=True,
        nvar=5,
        titles=["PC scores", "Adjusted p-values"],
        figsize=(10, 5)
    )
    save(fig, "pca_covariates.png", f)  # CHANGED: saved to file

    # --- cell 43 ---
    adata_pb.obs = adata_pb.obs.sort_index(axis=1)
    covariates = [c for c in ["condition", "dataset", "batch", "sex", "cell_type", "psbulk_counts_log", "psbulk_cells_log"]
                  if c in adata_pb.obs and adata_pb.obs[c].nunique() >= 2]  # CHANGED: the design covariates and pseudobulk size (the notebook colours by every obs column)
    sc.pl.pca(adata_pb, color=covariates, ncols=2, size=300, show=False)  # CHANGED: as above; saved below
    save(fig, "pca.png")  # CHANGED: saved to file


def gene_filter(adata_ct, ct_fig):  # CHANGED (sc-meta-analysis): cells 49 and 51 as a function
    # --- cell 49 ---
    if ct_fig is not None:  # CHANGED (sc-meta-analysis): no plots in the simulation
        dc.pl.filter_by_expr(
            adata=adata_ct,
            group="condition",  # CHANGED: condition (label in the notebook)
            min_count=10,
            min_total_count=15,
            large_n=10,
            min_prop=0.7,
        )
        save(ct_fig, "filter_by_expr.png")  # CHANGED: saved to file
        dc.pl.filter_by_prop(
            adata=adata_ct,
            min_prop=0.1,
            min_smpls=2,
        )
        save(ct_fig, "filter_by_prop.png")  # CHANGED: saved to file

    # --- cell 51 ---
    # CHANGED (sc-meta-analysis): decoupler's filter_by_expr with the group, as the book: the minimum group size comes
    # from the condition, as in the book's group="label"
    mss = float(adata_ct.obs["condition"].value_counts().min())  # CHANGED: the smallest group, logged and recorded
    dc.pp.filter_by_expr(
        adata=adata_ct,
        group="condition",  # CHANGED: condition (label in the notebook)
        min_count=10,
        min_total_count=15,
        large_n=10,
        min_prop=0.7,
    )
    n_expr = adata_ct.n_vars  # CHANGED: recorded
    dc.pp.filter_by_prop(
        adata=adata_ct,
        min_prop=0.1,
        min_smpls=2,
    )
    return adata_ct, mss, n_expr


def drop_zero_samples(adata_ct, label, cell_type, case, rec, fits):
    # CHANGED (sc-meta-analysis): after the gene filters, a pseudobulk sample whose counts on the
    # tested genes sum to zero is dropped from this cell type's fit: it carries no data for any tested gene, and edgeR's
    # TMM is undefined for a zero library. The donor stays in every other fit. Each drop is logged with its cohort. If a
    # condition is left with fewer than 2 donors, the fit is skipped and recorded as with too few donors. The
    # same in the per-cohort and the merged fits. Returns the samples to fit, or None when the fit is skipped; rec's
    # n_case and n_control are the donors fitted.
    X = adata_ct.X
    zero = np.asarray(X.sum(axis=1)).ravel() == 0
    if not zero.any():
        return adata_ct
    coh = adata_ct.obs["dataset"].astype(str) if "dataset" in adata_ct.obs else pd.Series(label, index=adata_ct.obs_names)
    dropped = [f"{o} ({c}, {k})" for o, c, k in zip(adata_ct.obs_names[zero], coh[zero], adata_ct.obs["condition"][zero])]
    log(f"  {label} {cell_type}: dropped {int(zero.sum())} pseudobulk sample(s) with zero counts on the "
        f"{adata_ct.n_vars} tested genes: {', '.join(dropped)}")
    adata_ct = adata_ct[~zero].copy()
    n = adata_ct.obs["condition"].value_counts()
    rec.update(n_case=int(n.get(case, 0)), n_control=int(n.get("control", 0)), zero_count_samples_dropped=int(zero.sum()))
    if n.get(case, 0) < 2 or n.get("control", 0) < 2:  # a contrast needs donors of both conditions, after the drop too
        log(f"  {label} {cell_type}: skipped ({n.get(case, 0)} {case}, {n.get('control', 0)} control pseudobulk samples "
            f"after dropping zero-count samples)")
        fits.append(rec | dict(status="skipped: fewer than 2 donors in a condition", genes=adata_ct.n_vars))
        return None
    return adata_ct


def fit(adata_ct, terms, ct_fig, case):  # CHANGED (sc-meta-analysis): cells 53-64 as a function, for the cohorts and the merged fit
    # CHANGED (sc-meta-analysis): limma-voom in place of PyDESeq2 for cells 53-64, on the same pseudobulk, the same
    # filters (cells 49-51) and the same design: TMM normalisation, voom, lmFit, eBayes, and the SLE minus control
    # coefficient. Kept per gene: logFC, the moderated t, df.total, the unadjusted P.Value, the coefficient's
    # stdev.unscaled (recorded; no method reads it), and limma's adj.P.Val, which no meta-analysis method reads; the
    # donors per group are added by the caller. The PyDESeq2 diagnostic plots of cells 56, 61 and 64 have no limma
    # counterpart here and are left out.
    # --- cell 53 ---
    design = "~ " + " + ".join(terms)  # CHANGED: the cohort's design (the notebook: ~ label)
    counts_ct = adata_ct.X.toarray() if hasattr(adata_ct.X, "toarray") else np.asarray(adata_ct.X)
    with localconverter(ro.default_converter + numpy2ri.converter + pandas2ri.converter):
        ro.globalenv["y"] = counts_ct.T.astype(float)                       # genes x samples, as limma expects
        ro.globalenv["md"] = adata_ct.obs[terms].astype(str).reset_index(drop=True)
        ro.globalenv["genes"] = np.array(adata_ct.var_names, dtype=str)
    # --- cells 54 and 58, in limma ---
    ro.r(f'''
      rownames(y) <- genes
      md$condition <- relevel(factor(md$condition), ref = "control")      # control the baseline: the coefficient is SLE - control
      X <- model.matrix({design}, data = md)                              # the cohort's design (cell 53)
      cf <- "condition{case}"
      if (!cf %in% colnames(X)) stop("no coefficient ", cf, " in the design")
      dge <- suppressMessages(calcNormFactors(DGEList(y), method = "TMM"))  # TMM (edgeR 4 notes the alias normLibSizes)
      v <- voom(dge, X)                                                   # voom's precision weights
      fit <- eBayes(lmFit(v, X))                                          # moderated t on df.total = df.residual + df.prior
      tt <- topTable(fit, coef = cf, number = Inf, sort.by = "none")
      lim <- data.frame(variable = rownames(tt), ave_expr = tt$AveExpr, log_fc = tt$logFC,
                        lfcSE = fit$stdev.unscaled[, cf] * sqrt(fit$s2.post),  # limma's moderated SE of logFC (logFC / t)
                        stat = tt$t, df_total = fit$df.total, p_value = tt$P.Value, adj_p_value = tt$adj.P.Val,
                        stdev_unscaled = fit$stdev.unscaled[, cf],  # u: SE / s of the coefficient, from the same fit as t
                        contrast = cf, stringsAsFactors = FALSE)
    ''')
    with localconverter(ro.default_converter + pandas2ri.converter):
        res_df = from_r(ro.r("lim"))                                        # a copy that owns its memory (config.from_r)
    res_df = res_df.reset_index(drop=True)
    ro.r("rm(y, md, genes, X, dge, v, fit, tt, lim); invisible(gc(verbose = FALSE))")
    # --- cell 66 (plot_paired by replicate) left out ---
    # CHANGED: the notebook's replicates were measured in both conditions; here each donor has one condition
    return res_df, design


def terms_of(obs, covariates):  # CHANGED: design terms with more than one level in the samples, then condition
    return [c for c in covariates if obs[c].nunique() > 1] + ["condition"]


def cohort_fits(adata_pb, dataset, case, fig, fits, profiles, kept):  # CHANGED (sc-meta-analysis): one cohort, cells 30-64
    # fig: the cohort's figure folder, or None for no plots. fits, profiles, kept: appended to / filled for the merged
    # fit.
    # Returns the cohort's results over its cell types (None if no cell type was fitted).
    if fig is not None:  # CHANGED (sc-meta-analysis): no plots in the simulation
        # --- cell 30 ---
        dc.pl.filter_samples(
            adata=adata_pb,
            groupby=["condition", "cell_type", "batch"],  # CHANGED: this cohort's covariates (label/replicate in the notebook)
            min_cells=10,
            min_counts=1000,
            figsize=(5, 8),
        )
        save(fig, "filter_samples.png")  # CHANGED: saved to file

    # --- cell 32 ---
    dc.pp.filter_samples(adata_pb, min_cells=10,min_counts=1000)

    if fig is not None:  # CHANGED (sc-meta-analysis): no plots in the simulation
        # --- cell 34 ---
        dc.pl.obsbar(adata=adata_pb, y="cell_type", hue="condition", figsize=(6, 3))  # CHANGED: condition (label in the notebook)
        save(fig, "obsbar_cell_type.png")  # CHANGED: saved to file

    profiles.append(adata_pb.copy())  # CHANGED: the cohort's filtered pseudobulk counts, for the merged fit
    if fig is not None:  # CHANGED (sc-meta-analysis): no plots in the simulation
        explore(adata_pb, fig)  # CHANGED: cells 38-43

    res_ds = []  # CHANGED: one result table per cell type, written together
    for cell_type in sorted(adata_pb.obs["cell_type"].unique()):  # CHANGED: every cell type (the notebook shows CD14+ monocytes)
        # --- cell 47 ---
        adata_ct = adata_pb[adata_pb.obs["cell_type"] == cell_type].copy()  # CHANGED: as above
        n = adata_ct.obs["condition"].value_counts()  # CHANGED: a contrast needs donors of both conditions
        rec = dict(analysis=dataset, cell_type=cell_type, n_case=int(n.get(case, 0)), n_control=int(n.get("control", 0)))  # CHANGED: recorded
        if n.get(case, 0) < 2 or n.get("control", 0) < 2:  # CHANGED: as above
            log(f"  {cell_type}: skipped ({n.get(case, 0)} {case}, {n.get('control', 0)} control pseudobulk samples)")  # CHANGED: as above
            fits.append(rec | dict(status="skipped: fewer than 2 donors in a condition"))  # CHANGED: recorded
            continue  # CHANGED: as above
        ct_fig = fig / safe(cell_type) if fig is not None else None  # CHANGED: per-cell-type figures
        adata_ct, mss, n_expr = gene_filter(adata_ct, ct_fig)  # CHANGED: cells 49 and 51
        kept[(dataset, cell_type)] = set(adata_ct.var_names)  # CHANGED: genes that pass the cohort's filters
        # CHANGED (sc-meta-analysis): a cell type whose filters leave fewer than two genes is skipped, as one with too
        # few donors is: with no gene limma has nothing to fit, and with one voom stops with "Need at least two genes to
        # fit a mean-variance trend" (both happen in simulated replicates at the lowest depth)
        if adata_ct.n_vars < 2:
            log(f"  {dataset} {cell_type}: skipped (fewer than two genes passed the filters: {adata_ct.n_vars})")
            fits.append(rec | dict(status="skipped: fewer than two genes passed the filters", min_sample_size=round(mss, 2),
                                   genes_filter_by_expr=n_expr, genes=adata_ct.n_vars))
            continue
        adata_ct = drop_zero_samples(adata_ct, dataset, cell_type, case, rec, fits)  # CHANGED: zero-count samples dropped
        if adata_ct is None:
            kept.pop((dataset, cell_type), None)  # not fitted, as a cell type with too few donors
            continue
        terms = terms_of(adata_ct.obs, ["batch", "sex"])  # CHANGED: the design of cell 53; batch remains where a cohort has several (config.batch_of)
        res_df, design = fit(adata_ct, terms, ct_fig, case)  # CHANGED: cells 53-64

        # --- cell 59 ---
        res_ds.append(res_df.assign(dataset=dataset, cell_type=cell_type, design=design,  # CHANGED: written out instead of res_df.head(10)
                                    n_case=rec["n_case"], n_control=rec["n_control"]))
        fits.append(rec | dict(status="fitted", design=design, min_sample_size=round(mss, 2), genes_filter_by_expr=n_expr,
                               genes_tested=int(res_df["p_value"].notna().sum()), genes=adata_ct.n_vars))  # CHANGED: recorded
        log(f"  {cell_type}: {design}; {rec['n_case']} {case} vs {rec['n_control']} control; smallest group {mss:.0f}; "
            f"{n_expr} genes after filter_by_expr, {adata_ct.n_vars} after filter_by_prop, "
            f"{int(res_df['p_value'].notna().sum())} with a p-value")  # CHANGED: log
    return pd.concat(res_ds) if res_ds else None


def merged_fits(profiles, kept, cohort_names, case, fig, fits):
    # CHANGED (sc-meta-analysis): the merged analysis: every donor of a cell type, from all cohorts, in one
    # fit with ~ sex + condition and no cohort or batch term. It runs the reference's pseudobulk DE exactly as each
    # cohort does (cells 32, 47-58): filter_samples, then its own gene filters (filter_by_expr with the condition, then
    # filter_by_prop, cells 49 and 51) on the merged samples, then limma-voom on the genes that pass; no gene set comes
    # from the cohorts' filters. Only cell types fitted in at least two cohorts are analysed.
    # The samples are the cohorts' pseudobulks, which a joint pseudobulk would give unchanged.
    merged = ad.concat(profiles, merge="same")
    merged.obs_names_make_unique()
    # --- cell 32 ---
    dc.pp.filter_samples(merged, min_cells=10, min_counts=1000)  # the cohorts' own cut, per sample: a no-op on their profiles
    if fig is not None:  # no plots in the simulation
        explore(merged.copy(), fig)  # cells 38-43 on the merged samples, coloured by dataset among the covariates
    res_merged = []
    for cell_type in sorted(merged.obs["cell_type"].unique()):
        cohorts = [d for d in cohort_names if (d, cell_type) in kept]
        # --- cell 47 ---
        adata_ct = merged[merged.obs["cell_type"] == cell_type].copy()
        n = adata_ct.obs["condition"].value_counts()
        rec = dict(analysis="merged", cell_type=cell_type, n_case=int(n.get(case, 0)), n_control=int(n.get("control", 0)),
                   cohorts=",".join(cohorts))
        if len(cohorts) < 2:
            log(f"  merged {cell_type}: skipped (fitted in {len(cohorts)} of the cohorts)")
            fits.append(rec | dict(status=f"skipped: fitted in {len(cohorts)} of the cohorts"))
            continue
        if n.get(case, 0) < 2 or n.get("control", 0) < 2:  # as per cohort: a contrast needs donors of both conditions
            log(f"  merged {cell_type}: skipped ({n.get(case, 0)} {case}, {n.get('control', 0)} control pseudobulk samples)")
            fits.append(rec | dict(status="skipped: fewer than 2 donors in a condition"))
            continue
        ct_fig = fig / safe(cell_type) if fig is not None else None
        adata_ct, mss, n_expr = gene_filter(adata_ct, ct_fig)  # cells 49 and 51, on the merged samples
        if adata_ct.n_vars < 2:  # as per cohort: fewer than two genes
            log(f"  merged {cell_type}: skipped (fewer than two genes passed the filters: {adata_ct.n_vars})")
            fits.append(rec | dict(status="skipped: fewer than two genes passed the filters", min_sample_size=round(mss, 2),
                                   genes_filter_by_expr=n_expr, genes=adata_ct.n_vars))
            continue
        adata_ct = drop_zero_samples(adata_ct, "merged", cell_type, case, rec, fits)  # as per cohort
        if adata_ct is None:
            continue
        terms = terms_of(adata_ct.obs, ["sex"])  # ~ sex + condition: no cohort or batch term
        res_df, design = fit(adata_ct, terms, ct_fig, case)  # cells 53-58
        res_merged.append(res_df.assign(dataset="merged", cell_type=cell_type, design=design,
                                        n_case=rec["n_case"], n_control=rec["n_control"]))
        fits.append(rec | dict(status="fitted", design=design, min_sample_size=round(mss, 2), genes_filter_by_expr=n_expr,
                               genes=adata_ct.n_vars, genes_tested=int(res_df["p_value"].notna().sum())))
        log(f"  merged {cell_type}: {design}; {rec['n_case']} {case} vs {rec['n_control']} control from {len(cohorts)} cohorts; "
            f"smallest group {mss:.0f}; {n_expr} genes after filter_by_expr, {adata_ct.n_vars} after filter_by_prop, "
            f"{int(res_df['p_value'].notna().sum())} with a p-value")
    return pd.concat(res_merged) if res_merged else None
