# Step 06: every simulation parameter taken from the real data, in three stages run in this order, each a process of
# its own (python 06_simulation_parameters.py <stage>):
#   estimate  splatPop's parameters with splatter's own splatPopEstimate on the Perez controls:
#             - cell type: among the types step 04 fitted in every cohort, the one with the highest median cells per
#               Perez control donor, donors without the type counting as 0;
#             - population: per Perez control donor, that type's counts summed and divided by its cells, over the
#               donors whose profile passes filter_samples(min_cells = 10, min_counts = 1000);
#             - single cell: the control donor and 10x library pair with the most cells of that type, at most 1,000
#               cells (seed 7), genes with at least 5 counts;
#             counts are step 02's layer "counts", DecontX-corrected and rounded; splatter 1.36.0.
#   measure   the cohorts' properties the generator is matched to, R through rpy2, on profiles from step 04's
#             pseudobulk code: composition, cells per donor, donors per group and cell type, cohort-size imbalance,
#             the between-donor SD target, the batch effect (SD, shape, correlation between types), tau
#             (DerSimonian-Laird on step 04's per-cohort log2FC and its SE, limma-voom's; the measurement behind the
#             base level in use, 0.25, was made on PyDESeq2's log2FC and SE and not repeated) and the depth (median
#             DecontX-corrected UMIs per cell per cohort, over all of the cohort's cells in step 02's object).
#   solve     splatPop's similarity.scale against the measured between-donor SD: the generator (generator.R, run with
#             SOLVE_SIMILARITY=1) at the measured depth on 2 cohorts of 16 donors, 8 cases and 8 controls, at the
#             base cells per donor, one replicate (seed 760001) per step; per cohort, cell type and condition with at
#             least three profiles of at least 1,000 counts, sd_genes() of the measurement, the median per cohort,
#             then over cohorts; bisected on the log scale over [1, 200] in nine steps. Cells are made by spawned
#             workers, one embedded R each, as in step 07. For a level of the between-donor SD axis, SOLVE_SD_TARGET
#             replaces the measured SD, SOLVE_OUT names the file it writes (splatpop_similarity_bd<NNN>.tsv for the
#             level bd<NNN>; never splatpop_similarity.tsv, the base's), and SOLVE_SCALE_MIN and SOLVE_SCALE_MAX
#             [1, 200] the bracket, since a level above the SD at scale 1 needs a scale below 1; unset, the solve is
#             the one above.
# Usage: python 06_simulation_parameters.py estimate|measure|solve   (ATLAS_RUN=<folder of 02_integration.py>, default
#        02_integration; after step 04; estimate and measure take DE_DIR, step 04's folder, default 04_percohort_de)
# Input: $PIPELINE_OUT/py/joint/<ATLAS_RUN>/joint.h5ad (layer "counts"), 03_annotation/cells_manual_annotation.tsv.gz,
#        04_percohort_de/fits.tsv and de_<cohort>.tsv.gz
# Output: $PIPELINE_OUT/py/joint/<ATLAS_RUN>/06_simulation_parameters/
#   splatpop_estimates.rds, splatpop_estimates.tsv   (estimate) the parameters, type, donor, library, cells, splatter
#   celltype_structure_lupus.tsv, real_data_properties_lupus.tsv   (measure) the measured properties; the depth
#   splatpop_similarity.tsv   (solve) the scale, the target SD and the SD at the solution and at scale 1; with
#                             SOLVE_SD_TARGET, SOLVE_OUT instead, the SD at the bracket's lower end
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from config import DATASETS, OUT_ROOT, PIPELINE_DIR, excluded_labels, from_r, log

RUN = OUT_ROOT / "joint" / os.environ.get("ATLAS_RUN", "02_integration")
OUT = RUN / "06_simulation_parameters"
GENERATOR = PIPELINE_DIR / "lib" / "generator.R"

# the measurement in R; sd_genes() is also the solve's statistic
MEASURE_R = r"""
# The properties of the four lupus cohorts that the simulation is matched to:
#   - profiles come from step 04's pseudobulk code, and a profile is combined when it passes step 04's filter_samples
#     (min_cells = 10, min_counts = 1000), the cut the simulation applies too;
#   - tau is fitted by DerSimonian-Laird on step 04's log2FC and SE;
#   - the depth, which the generator reads, is measured in Python (measure()).
# PB: list per cohort of list(m = genes x profiles counts, md = data.frame(donor_id, cell_type, condition ("sle" or
# "healthy"), n_cells, n_counts)), every donor x cell-type profile, before the cut. DE: step 04's per-cohort results.
# transform_counts, the analysis transform (median-of-ratios size factors, then log2(x + 1)), stops when no gene is
# non-zero in every profile, which these profiles never reach; logcpm is log2(CPM + 1)
transform_counts <- function(counts){
  counts <- as.matrix(counts); logc <- log(counts)
  loggm <- rowMeans(logc); fin <- is.finite(loggm)                       # genes non-zero in every donor
  if (!any(fin)) stop("transform_counts: no gene is non-zero in every profile")
  sf <- apply(logc, 2, function(lc) exp(stats::median(lc[fin] - loggm[fin])))
  log2(sweep(counts, 2, sf, "/") + 1)
}
logcpm <- function(cnt) { cnt <- as.matrix(cnt); log2(sweep(cnt, 2, colSums(cnt), "/") * 1e6 + 1) }

# THE BETWEEN-DONOR SD, the target the similarity scale is solved against, defined once for the measurement and the
# solve: within one condition and cell type of one cohort (log2CPM, genes x profiles), the SD across profiles of each
# gene above the median mean among expressed genes and of at least SD_EXPR_MIN log2CPM, where counting noise is small
# and the deviate is what remains. Below about 4 log2CPM the datasets diverge widely and splatter's per-cell
# dispersion, (bcv + 1/sqrt(mean)), adds noise real counts do not show.
SD_EXPR_MIN <- 6
sd_genes <- function(s) { gm <- rowMeans(s); expr <- gm > quantile(gm[gm > 0], 0.5)
  v <- apply(s[expr, , drop = FALSE], 1, sd); v[gm[expr] >= SD_EXPR_MIN] }

measure_profiles <- function(PB, DE, MIN_COUNTS = 1000L, MIN_CELLS = 10L) {
  rows <- list(); R <- function(property, cohort, stat, value) rows[[length(rows)+1]] <<-
    data.frame(property = property, cohort = cohort, stat = stat, value = round(as.numeric(value), 4), stringsAsFactors = FALSE)
  # a profile is combined when it passes filter_samples (cells and counts), as in step 04
  ok_prof <- function(md) md$n_cells >= MIN_CELLS & md$n_counts >= MIN_COUNTS
  GENES <- Reduce(intersect, lapply(PB, function(x) rownames(x$m)))
  CT <- sort(unique(unlist(lapply(PB, function(x) unique(x$md$cell_type)))))
  USE <- list()                                  # USE[[cell type]][[dataset]] = profile columns
  for (ct in CT) { u <- list()
    for (nm in names(PB)) { md <- PB[[nm]]$md
      i <- which(md$cell_type == ct & ok_prof(md))
      if (sum(md$condition[i] == "sle") >= 2 && sum(md$condition[i] == "healthy") >= 2) u[[nm]] <- i }
    if (length(u) >= 2) USE[[ct]] <- u }
  TYPES <- names(USE)
  log_msg(length(TYPES), " combined cell types")

  # ===== composition ============================================================
  SHM <- matrix(NA_real_, length(TYPES), length(PB), dimnames = list(TYPES, names(PB)))   # mean share per type
  for (nm in names(PB)) {
    md <- PB[[nm]]$md; md <- md[md$cell_type %in% TYPES, ]
    X <- tapply(md$n_cells, list(md$donor_id, md$cell_type), sum); X[is.na(X)] <- 0
    X <- X[, TYPES[TYPES %in% colnames(X)], drop = FALSE]
    tot <- rowSums(X); S <- X / tot
    # The MEAN share, as splatPop's group probabilities are: a share's median falls below its mean, the
    # more so the rarer the type, so a median profile read as a mean would understate the abundant types
    # and overstate the rare ones.
    SHM[colnames(S), nm] <- colMeans(S, na.rm = TRUE)
    R("cells_per_donor_combined_types", nm, "median", median(tot))
  }
  tot_med <- median(unlist(lapply(rows, function(r) if (r$property == "cells_per_donor_combined_types" && r$stat == "median") r$value)))
  compm <- apply(SHM, 1, median, na.rm = TRUE); compm <- sort(compm / sum(compm), decreasing = TRUE)
  for (ct in names(compm)) { R("composition_share_mean", "median", ct, compm[[ct]]); for (nm in names(PB)) R("composition_share_mean", nm, ct, SHM[ct, nm]) }
  fitm <- lm(log(compm) ~ seq_along(compm))
  R("composition_fit_mean", "all", "log_slope_per_rank", coef(fitm)[2]); R("composition_fit_mean", "all", "r_squared", summary(fitm)$r.squared)
  log_msg("composition (renormalised mean shares): ", paste(sprintf("%.3f", compm), collapse = " "))
  log_msg(sprintf("total cells per donor over the combined types: median %.0f; log-share per rank slope %.4f (R2 %.3f)",
                  tot_med, coef(fitm)[2], summary(fitm)$r.squared))

  # ===== counted from the combined profiles =====================================
  for (nm in names(PB)) {                           # donors per group as Table 1 counts them
    u <- unique(PB[[nm]]$md[, c("donor_id", "condition")])
    R("donors_cases", nm, "n", sum(u$condition == "sle")); R("donors_controls", nm, "n", sum(u$condition == "healthy"))
  }
  for (ct in names(USE)) {                          # and within each combined cell type
    R("cohorts_combined", "all", ct, length(USE[[ct]]))
    tot <- c()
    for (nm in names(USE[[ct]])) { cond <- PB[[nm]]$md$condition[USE[[ct]][[nm]]]
      R("group_cases_celltype", nm, ct, sum(cond == "sle")); R("group_controls_celltype", nm, ct, sum(cond == "healthy"))
      tot[nm] <- length(cond) }
    R("cohort_size_imbalance_celltype", "all", ct, max(tot) / min(tot))
  }
  # THE TARGET THE DONOR DEVIATE IS SOLVED AGAINST: sd_genes over the combined profiles of each condition and cell type
  # with at least three profiles, pooled per cohort; the median per cohort
  for (nm in names(PB)) {
    lc <- logcpm(PB[[nm]]$m); md <- PB[[nm]]$md; sds6 <- c()
    for (ct in names(USE)) { i <- USE[[ct]][[nm]]; if (is.null(i)) next
      for (cond in c("sle", "healthy")) { cols <- i[md$condition[i] == cond]; if (length(cols) < 3) next
        sds6 <- c(sds6, sd_genes(lc[, cols, drop = FALSE])) } }
    R("between_donor_sd_log2cpm_expressed", nm, "median", median(sds6))
    R("between_donor_sd_log2cpm_expressed", nm, "genes", length(sds6))
    log_msg(nm, ": between-donor SD median ", round(median(sds6), 3), " over ", length(sds6), " gene x group values")
    rm(lc); gc(verbose = FALSE)
  }

  # ===== fitted from the analysis: tau ==========================================
  dl <- function(y, v) { w <- 1/v; S1 <- rowSums(w); S2 <- rowSums(w^2); yb <- rowSums(w * y) / S1
    Q <- rowSums(w * (y - yb)^2); k <- ncol(y); C <- S1 - S2 / S1
    list(pooled = sqrt(max(0, sum(Q - (k - 1)) / sum(C))), mean = yb) }
  # on step 04's log2FC and lfcSE^2, genes tested (p-value not NA) in every cohort the type was fitted in
  for (ct in names(USE)) {
    d <- DE[DE$cell_type == ct & !is.na(DE$p_value), ]
    coh <- sort(unique(d$dataset))
    Yl <- tapply(d$log_fc, list(d$variable, d$dataset), identity); Vl <- tapply(d$lfcSE^2, list(d$variable, d$dataset), identity)
    Yl <- matrix(as.numeric(Yl), nrow(Yl), dimnames = dimnames(Yl)); Vl <- matrix(as.numeric(Vl), nrow(Vl), dimnames = dimnames(Vl))
    ok <- rowSums(!is.finite(Yl) | !is.finite(Vl) | Vl <= 0) == 0
    l <- dl(Yl[ok, , drop = FALSE], Vl[ok, , drop = FALSE])
    top <- abs(l$mean) >= quantile(abs(l$mean), 0.95)                                           # largest pooled effects
    lt <- dl(Yl[ok, , drop = FALSE][top, , drop = FALSE], Vl[ok, , drop = FALSE][top, , drop = FALSE])
    R("tau_lfc_top5_pooled",      "all", ct, lt$pooled)
    log_msg(sprintf("  %-32s k=%d genes=%5d | tau, top 5%% of effects, pooled %.3f", ct, length(coh), sum(ok), lt$pooled))
  }

  # ===== cohort batch effect =======================================================
  # How far a gene's mean in one cohort departs from its mean across cohorts, within a cell type, beyond
  # donor variation and counting noise. Measured on CONTROLS only, so the disease effect cannot enter,
  # with each type's controls normalised TOGETHER by the analysis transform so size factors compare,
  # over genes of at least SD_EXPR_MIN log2CPM. Each cohort's controls are split in random halves and
  # the cohort's deviation from the across-cohort mean computed in each: noise is independent between
  # halves, so the covariance of the two over genes and cohorts is the shared batch effect. Averaged over
  # BATCH_SPLITS splits; subtracting each cohort mean's sampling variance from the variance of the
  # cohort means gives the same value.
  #
  # Written for the generator: the SD per type and its median; the SHAPE, as a quantile grid of the
  # deviations standardised to unit SD, since the batch effect is heavy-tailed (a 99th percentile of |effect|
  # near 1.7 against a median of 0.18), taken from cohorts with at least BATCH_MIN_CTL controls in the
  # type, whose deviations carry little sampling noise; and how far a cohort's batch effect is shared between
  # its cell types, the correlation of its deviations over common genes, median over pairs of types.
  BATCH_SPLITS <- 20L; BATCH_MIN_CTL <- 10L; QGRID <- seq(0, 1, by = 0.005)
  set.seed(11)
  bsd <- dsd <- shape <- c(); DEVB <- list()
  for (ct in TYPES) { u <- USE[[ct]]
    ctl <- lapply(names(u), function(nm) { i <- u[[nm]]; i[PB[[nm]]$md$condition[i] == "healthy"] }); names(ctl) <- names(u)
    X <- do.call(cbind, lapply(names(u), function(nm) as.matrix(PB[[nm]]$m[GENES, ctl[[nm]], drop = FALSE])))
    coh <- rep(names(u), vapply(ctl, length, 0L)); cs <- unique(coh)
    M <- transform_counts(X)
    M <- M[rowMeans(logcpm(X)) >= SD_EXPR_MIN & apply(M, 1, function(v) all(is.finite(v))), , drop = FALSE]
    cv <- replicate(BATCH_SPLITS, {
      h <- integer(length(coh)); for (c in cs) { j <- which(coh == c); h[j] <- sample(rep(1:2, length.out = length(j))) }
      mu <- function(hh) sapply(cs, function(c) rowMeans(M[, coh == c & h == hh, drop = FALSE]))
      A <- mu(1); B <- mu(2); A <- A - rowMeans(A); B <- B - rowMeans(B)
      mean(A * B) * ncol(A) / (ncol(A) - 1) })             # centring on k cohort means costs one df
    b <- sqrt(max(mean(cv), 0))
    wd <- median(unlist(lapply(cs, function(c) { Y <- M[, coh == c, drop = FALSE]; if (ncol(Y) >= 3) apply(Y, 1, sd) })))
    R("batch_effect_sd", ct, "reproducible", b); R("batch_effect_sd", ct, "donor_sd", wd); bsd <- c(bsd, b); dsd <- c(dsd, wd)
    cm <- sapply(cs, function(c) rowMeans(M[, coh == c, drop = FALSE])); D <- cm - rowMeans(cm); DEVB[[ct]] <- D
    for (c in cs) if (sum(coh == c) >= BATCH_MIN_CTL) shape <- c(shape, D[, c]) }
  R("batch_effect_sd", "median", "reproducible", median(bsd)); R("batch_effect_sd", "min", "reproducible", min(bsd))
  R("batch_effect_sd", "max", "reproducible", max(bsd)); R("batch_effect_sd", "median", "donor_sd", median(dsd))
  q <- quantile(shape / sd(shape), QGRID, names = FALSE)
  for (k in seq_along(QGRID)) R("batch_effect_quantile", "all", sprintf("q%.3f", QGRID[k]), q[k])
  R("batch_effect_quantile", "all", "n", length(shape))
  shr <- c(); for (c in names(PB)) { tys <- names(DEVB)[vapply(DEVB, function(d) c %in% colnames(d), TRUE)]
    if (length(tys) < 2) next
    for (i in 1:(length(tys) - 1)) for (j in (i + 1):length(tys)) { g <- intersect(rownames(DEVB[[tys[i]]]), rownames(DEVB[[tys[j]]]))
      shr <- c(shr, cor(DEVB[[tys[i]]][g, c], DEVB[[tys[j]]][g, c])) } }
  R("batch_effect_type_correlation", "median", "pairs", median(shr))
  log_msg(sprintf("batch effect: SD %.3f (%.3f to %.3f) over %d types, %.2fx the between-donor SD | shared across types r %.3f | shape from %d deviations",
                  median(bsd), min(bsd), max(bsd), length(bsd), median(bsd / dsd), median(shr), length(shape)))
  do.call(rbind, rows)
}

log_msg <- function(...) cat(format(Sys.time(), "[%Y-%m-%d %H:%M:%S] "), ..., "\n", sep = "")
"""


def estimate():
    import anndata as ad
    import h5py
    import scipy.sparse as sp
    import rpy2.robjects as ro
    from rpy2.robjects import numpy2ri
    from rpy2.robjects.conversion import localconverter
    run = RUN
    COHORT, MIN_CELLS, MIN_COUNTS, MAX_SC_CELLS, MIN_SC_COUNTS, SEED = "Perez", 10, 1000, 1000, 5, 7

    COHORT, MIN_CELLS, MIN_COUNTS, MAX_SC_CELLS, MIN_SC_COUNTS, SEED = "Perez", 10, 1000, 1000, 5, 7

    with h5py.File(run / "joint.h5ad", "r") as f:
        obs = ad.io.read_elem(f["obs"])[["dataset", "condition", "donor_id", "library"]]
        genes = pd.Index(ad.io.read_elem(f["var"]).index.astype(str))
    obs["cell_type"] = pd.read_csv(run / "03_annotation" / "cells_manual_annotation.tsv.gz", sep="\t", index_col=0)[
        "manual_celltype_annotation"].reindex(obs.index)
    # DE_DIR: step 04's folder, as in measure; only the cell types fitted in every cohort are taken from its fits.tsv
    fits = pd.read_csv(run / os.environ.get("DE_DIR", "04_percohort_de") / "fits.tsv", sep="\t")
    cohort_fits = fits[(fits.analysis != "merged") & (fits.status == "fitted")]
    n_cohorts = cohort_fits.analysis.nunique()
    types = sorted(t for t, n in cohort_fits.groupby("cell_type").analysis.nunique().items() if n == n_cohorts)

    # the cell type with the highest median cells per Perez control donor (donors without the type count as 0)
    ctl = (obs.dataset == COHORT) & (obs.condition == "control")
    donors = sorted(obs.loc[ctl, "donor_id"].astype(str).unique())
    cells = pd.crosstab(obs.loc[ctl, "donor_id"].astype(str), obs.loc[ctl, "cell_type"]).reindex(index=donors, columns=types, fill_value=0)
    med = cells.median().sort_values(ascending=False)
    TYPE = med.index[0]
    log(f"{len(types)} cell types fitted in all {n_cohorts} cohorts; median cells per {COHORT} control donor: "
        + ", ".join(f"{t} {v:.0f}" for t, v in med.head(5).items()) + f"; type {TYPE}")
    sel = np.flatnonzero((ctl & (obs.cell_type == TYPE)).to_numpy())
    sel_donor = obs.donor_id.astype(str).to_numpy()[sel]
    pairs = pd.Series(1, index=sel).groupby([sel_donor, obs.library.astype(str).to_numpy()[sel]]).size().sort_values(ascending=False)
    DONOR, LIBRARY = pairs.index[0]
    sel_lib = obs.library.astype(str).to_numpy()[sel]
    rng = np.random.default_rng(SEED)
    own = sel[(sel_donor == DONOR) & (sel_lib == LIBRARY)]
    sc_rows = np.sort(rng.choice(own, size=min(MAX_SC_CELLS, len(own)), replace=False))

    # one pass over the counts in row chunks: per-donor sums of the type's cells, and the single-cell rows
    d_index = {d: i for i, d in enumerate(donors)}
    sums = np.zeros((len(donors), len(genes)))
    sc_parts = []
    with h5py.File(run / "joint.h5ad", "r") as f:
        X = f["layers/counts"]; indptr = X["indptr"][:]
        for a in range(0, len(obs), 100_000):
            b = min(len(obs), a + 100_000)
            rows = sel[(sel >= a) & (sel < b)]
            if not len(rows):
                continue
            lo, hi = indptr[a], indptr[b]
            M = sp.csr_matrix((X["data"][lo:hi], X["indices"][lo:hi], indptr[a:b + 1] - lo), shape=(b - a, len(genes)))
            sub = M[rows - a]
            di = np.array([d_index[d] for d in obs.donor_id.astype(str).to_numpy()[rows]])
            sums += (sp.csr_matrix((np.ones(len(rows)), (di, np.arange(len(rows)))), shape=(len(donors), len(rows))) @ sub).toarray()
            r_sc = sc_rows[(sc_rows >= a) & (sc_rows < b)]
            if len(r_sc):
                sc_parts.append(M[r_sc - a])
    n_cells = cells[TYPE].to_numpy()
    keep = (n_cells >= MIN_CELLS) & (sums.sum(axis=1) >= MIN_COUNTS)  # filter_samples
    means = (sums[keep] / n_cells[keep, None]).T  # genes x donors, mean counts per cell
    g_any = means.sum(axis=1) > 0
    means = means[g_any]
    sc = sp.vstack(sc_parts).toarray().T  # genes x cells
    g_sc = sc.sum(axis=1) >= MIN_SC_COUNTS
    sc = sc[g_sc]
    log(f"population: {COHORT} controls in {TYPE}, {int(keep.sum())} of {len(donors)} donors pass filter_samples, "
        f"{int(g_any.sum())} genes with any count; single cell: donor {DONOR} in library {LIBRARY}, {sc.shape[1]} of {len(own)} cells (next pairs: "
        + ", ".join(f"{d}/{l[:8]} {n}" for (d, l), n in pairs.iloc[1:4].items()) + "), "
        f"{int(g_sc.sum())} genes with at least {MIN_SC_COUNTS} counts")

    # --- splatPopEstimate through rpy2 ---
    ro.r("suppressPackageStartupMessages(library(splatter))")
    with localconverter(ro.default_converter + numpy2ri.converter):
        ro.globalenv["X"] = sc.astype(float)
        ro.globalenv["MEANS"] = means
    ro.globalenv["xg"] = ro.StrVector(list(genes[g_sc])); ro.globalenv["mg"] = ro.StrVector(list(genes[g_any]))
    ro.globalenv["type"] = TYPE; ro.globalenv["donor"] = DONOR; ro.globalenv["library"] = LIBRARY; ro.globalenv["outdir"] = str(OUT)
    ro.r(f"""
    rownames(X) <- xg; rownames(MEANS) <- mg
    set.seed({SEED})
    P <- splatPopEstimate(counts = X, means = MEANS, params = newSplatPopParams())
    sc <- c("lib.loc", "lib.scale", "lib.norm", "bcv.common", "bcv.df", "out.prob", "out.facLoc", "out.facScale", "mean.shape", "mean.rate",
            "pop.mean.shape", "pop.mean.rate", "dropout.type")
    vals <- vapply(sc, function(p) as.character(getParam(P, p)[1]), "")
    cv <- getParam(P, "pop.cv.param")
    saveRDS(list(params = P, type = type, donor = donor, library = library, n_cells = ncol(X), n_donors = ncol(MEANS), n_genes_sc = nrow(X),
                 date = format(Sys.Date()), splatter = as.character(packageVersion("splatter"))),
            file.path(outdir, "splatpop_estimates.rds"))
    tab <- rbind(data.frame(parameter = sc, bin = NA, value = unname(vals)),
                 data.frame(parameter = rep(c("cv_bin_start", "cv_bin_end", "cv_bin_shape", "cv_bin_rate"), each = nrow(cv)),
                            bin = rep(seq_len(nrow(cv)), 4), value = as.character(signif(c(cv$start, cv$end, cv$shape, cv$rate), 5))))
    write.table(tab, file.path(outdir, "splatpop_estimates.tsv"), sep = "\\t", quote = FALSE, row.names = FALSE)
    """)
    log("splatter " + ro.r("as.character(packageVersion('splatter'))")[0] + ": " + ro.r("paste(sc, vals, collapse = ', ')")[0])
    log("between-donor CV bins:\n" + "\n".join(ro.r("capture.output(print(cv))")))


def measure():
    import anndata as ad
    import h5py
    import scipy.sparse as sp
    import rpy2.robjects as ro
    from rpy2.robjects import numpy2ri, pandas2ri
    from rpy2.robjects.conversion import localconverter
    import de_core
    run = RUN
    CASE = "SLE"
    # DE_DIR: step 04's folder, as in step 05 (default 04_percohort_de); the measurement goes to this step's folder
    de_dir = run / os.environ.get("DE_DIR", "04_percohort_de")
    out = OUT

    # --- as step 04 (cells 14-28): counts, labels, cells left out, one pseudobulk sample per donor and cell type ---
    with h5py.File(run / "joint.h5ad", "r") as f:
        adata = ad.AnnData(obs=ad.io.read_elem(f["obs"]), var=ad.io.read_elem(f["var"]))
        adata.layers["counts"] = ad.io.read_elem(f["layers/counts"])
    # depth: median corrected UMIs per cell, per cohort, over all of the cohort's cells in step 02's object
    lib = np.asarray(adata.layers["counts"].sum(axis=1)).ravel()
    depth = pd.Series(lib, index=adata.obs_names).groupby(adata.obs["dataset"].astype(str).values).median()
    labels = pd.read_csv(run / "03_annotation" / "cells_manual_annotation.tsv.gz", sep="\t", index_col=0)
    adata.obs["cell_type"] = labels["manual_celltype_annotation"].reindex(adata.obs_names)
    adata = adata[adata.obs["cell_type"].notna() & ~excluded_labels(adata.obs)].copy()
    log(f"{adata.n_obs} labelled cells; depth (median corrected UMIs per cell): " + ", ".join(f"{k} {v:.0f}" for k, v in depth.items()))

    ro.r(MEASURE_R)
    pb_list = {}
    for dataset in DATASETS["dataset"]:
        sub = adata[(adata.obs["dataset"] == dataset) & adata.obs["condition"].isin([CASE, "control"])].copy()
        adata_pb = de_core.pseudobulk(sub)  # step 04's pseudobulk code (one sample per donor, sums)
        del sub
        # every profile, before the cut; measure_profiles applies filter_samples' cut (min_cells 10, min_counts 1000)
        md = pd.DataFrame({"donor_id": adata_pb.obs["donor_id"].astype(str).values,
                           "cell_type": adata_pb.obs["cell_type"].astype(str).values,
                           "condition": np.where(adata_pb.obs["condition"].astype(str).values == CASE, "sle", "healthy"),
                           "n_cells": adata_pb.obs["psbulk_cells"].astype(float).values,
                           "n_counts": adata_pb.obs["psbulk_counts"].astype(float).values})
        X = adata_pb.X.toarray() if sp.issparse(adata_pb.X) else np.asarray(adata_pb.X)
        pb_list[dataset] = (X.T.astype(float), md, np.array(adata_pb.var_names, dtype=str))
        log(f"{dataset}: {adata_pb.n_obs} profiles, {int(((md.n_cells >= 10) & (md.n_counts >= 1000)).sum())} pass filter_samples")
    del adata

    de = pd.concat([pd.read_csv(de_dir / f"de_{d}.tsv.gz", sep="\t",
                                usecols=["variable", "log_fc", "lfcSE", "p_value", "dataset", "cell_type"]) for d in DATASETS["dataset"]],
                   ignore_index=True)
    with localconverter(ro.default_converter + numpy2ri.converter + pandas2ri.converter):
        ro.r("PB <- list()")
        for dataset, (m, md, genes) in pb_list.items():
            ro.globalenv["m"] = m; ro.globalenv["md"] = md; ro.globalenv["g"] = genes; ro.globalenv["nm"] = dataset
            ro.r("rownames(m) <- g; PB[[nm]] <- list(m = m, md = md)")
        ro.globalenv["DE"] = de
        tab = from_r(ro.r("measure_profiles(PB, DE)"))
    tab.to_csv(out / "celltype_structure_lupus.tsv", sep="\t", index=False)
    pd.DataFrame({"property": "median_umi_depth", "cohort": depth.index, "stat": "value", "value": depth.round(4).values}).to_csv(
        out / "real_data_properties_lupus.tsv", sep="\t", index=False)
    log(f"wrote celltype_structure_lupus.tsv ({len(tab)} rows) and real_data_properties_lupus.tsv -> {out}")


# --- solve: the workers, one embedded R each ---
_ro = None


def _init(gen_r, env):
    global _ro
    os.environ.update(env)  # one thread for R's and NumPy's maths, set before either loads
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)
    import rpy2.robjects as ro
    ro.r(f'source("{gen_r}")')
    ro.r("MIN_PARAMS <- do.call(setParams, c(list(MIN_PARAMS), lib_params(DEPTH_CAL)))")  # the measured depth
    _ro = ro


def _donor_sums(seed, scale, ci, t):
    """Per-donor sums of cohort ci's cells in type t of the replicate with this seed at this similarity scale, the profiles
    with at least MIN_COUNTS counts (genes x donors), and their conditions."""
    ro = _ro
    ro.r(f"if (!exists('SKEY_') || !identical(SKEY_, c({seed}, {scale!r}))) {{ MIN_PARAMS <- setParams(MIN_PARAMS, "
         f"similarity.scale = {scale!r}); SST_ <- replicate_setup({seed}L); SKEY_ <- c({seed}, {scale!r}) }}")
    ro.r(f"TC_ <- task_cells(SST_, {ci}L, {t}L); PB_ <- vapply(TC_$cells, Matrix::rowSums, numeric(NGENES)); "
         "dim(PB_) <- c(NGENES, length(TC_$cells)); OK_ <- colSums(PB_) >= MIN_COUNTS")
    from rpy2.robjects import numpy2ri
    from rpy2.robjects.conversion import localconverter
    with localconverter(ro.default_converter + numpy2ri.converter):
        pb = from_r(ro.r("PB_[, OK_, drop = FALSE]"), dtype=float)  # genes x donors, R's layout kept by numpy2ri
    cond = from_r(ro.r("TC_$cond[OK_]"), dtype=str)
    ro.r("rm(TC_, PB_, OK_); invisible(gc(verbose = FALSE))")
    return pb, cond


def solve():
    import math
    import rpy2.robjects as ro
    from rpy2.robjects import numpy2ri
    from rpy2.robjects.conversion import localconverter
    # cohorts of 16 donors with equal groups, 8 cases and 8 controls, for the base and every level of the between-donor
    # SD axis: the base case proportions are not applied to the solve
    env = dict(os.environ, SIM_PARAMS_DIR=str(OUT), SOLVE_SIMILARITY="1", K_COHORTS="2", DONORS_PER_COHORT="16",
               CASES_PER_COHORT="8")
    for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RCPP_PARALLEL_NUM_THREADS"]:
        env[v] = "1"
    os.environ.update({k: env[k] for k in ["SIM_PARAMS_DIR", "SOLVE_SIMILARITY", "K_COHORTS", "DONORS_PER_COHORT",
                                           "CASES_PER_COHORT"]})
    ro.r(f'source("{GENERATOR}")')
    ro.r(MEASURE_R)
    K = int(ro.r("K_COHORTS")[0]); NSUB = int(ro.r("length(SUB_PARENT)")[0])
    SD_TARGET = float(ro.r("SD_TARGET")[0]); DEPTH_CAL = float(ro.r("DEPTH_CAL")[0])
    out_name = os.environ.get("SOLVE_OUT", "splatpop_similarity.tsv")
    if os.environ.get("SOLVE_SD_TARGET"):          # a level of the between-donor SD axis
        SD_TARGET = float(os.environ["SOLVE_SD_TARGET"])
        if out_name == "splatpop_similarity.tsv":
            raise SystemExit("SOLVE_SD_TARGET needs its own SOLVE_OUT: splatpop_similarity.tsv holds the base's scale")
    s_min, s_max = float(os.environ.get("SOLVE_SCALE_MIN", "1")), float(os.environ.get("SOLVE_SCALE_MAX", "200"))
    SEED = 760001
    ncpu = len(os.sched_getaffinity(0))
    pool_exec = ProcessPoolExecutor(max_workers=ncpu, mp_context=mp.get_context("spawn"), initializer=_init,
                               initargs=(str(GENERATOR), env))

    def sd_at(scale):
        futs = {(ci, t): pool_exec.submit(_donor_sums, SEED, scale, ci, t) for ci in range(1, K + 1) for t in range(1, NSUB + 1)}
        sds = {}
        for (ci, t), f in futs.items():
            pb, cond = f.result()
            for cc in ("case", "control"):
                i = np.flatnonzero(cond == cc)
                if len(i) < 3:
                    continue
                with localconverter(ro.default_converter + numpy2ri.converter):
                    ro.globalenv["M_"] = pb[:, i]
                v = from_r(ro.r("sd_genes(logcpm(M_))"))
                if len(v):
                    sds.setdefault(ci, []).append(v)
        return float(np.median([np.median(np.concatenate(v)) for v in sds.values()]))

    log(f"solve: target between-donor SD {SD_TARGET:.4f} at depth {DEPTH_CAL:.0f}; {K} cohorts x 16 donors, 8 per group, "
        f"{int(ro.r('TOTAL_CELLS')[0])} cells per donor, 1 replicate per step, {ncpu} CPUs")
    lo, hi = math.log(s_min), math.log(s_max)
    s_lo, s_hi = sd_at(math.exp(lo)), sd_at(math.exp(hi))
    log(f"  scale {math.exp(lo):.4g} -> SD {s_lo:.4f} | scale {math.exp(hi):.4g} -> SD {s_hi:.4f}")
    if s_hi > SD_TARGET:
        raise SystemExit(f"even similarity.scale {math.exp(hi):.4g} leaves the SD at {s_hi:.4f}, above the target")
    if s_lo < SD_TARGET:
        raise SystemExit(f"at similarity.scale {math.exp(lo):.4g} the SD ({s_lo:.4f}) is already below the target {SD_TARGET:.4f}")
    for i in range(1, 10):
        mid = (lo + hi) / 2; v = sd_at(math.exp(mid))
        log(f"  step {i:2d}  scale {math.exp(mid):.4g} -> SD {v:.4f} (target {SD_TARGET:.4f})")
        if v > SD_TARGET:
            lo = mid
        else:
            hi = mid
    sc = math.exp((lo + hi) / 2); chk = sd_at(sc)
    pool_exec.shutdown()
    # sd_target is the target solved against: SOLVE_SD_TARGET for a level, the measured SD for the base
    ro.r(f"""write.table(data.frame(similarity_scale = signif({sc!r}, 5), sd_target = round({SD_TARGET!r}, 4),
        sd_at_solution = round({chk!r}, 4), sd_at_scale_{s_min:g} = round({s_lo!r}, 4), depth = round(DEPTH_CAL), cohorts = K_COHORTS,
        donors_per_cohort = DONORS_PER_COHORT[1], cells_per_donor = TOTAL_CELLS, replicates_per_step = 1L, splatter = SPLAT_VERSION,
        quant_norm = getParam(MIN_PARAMS, "pop.quant.norm"), date = format(Sys.Date())),
        file.path(PARAM_DIR, "{out_name}"), sep = "\t", quote = FALSE, row.names = FALSE)""")
    log(f"similarity.scale {sc:.5g}: between-donor SD {chk:.4f} against {SD_TARGET:.4f} ({s_lo:.4f} at scale {s_min:g}) -> {out_name}")


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    if stage not in ("estimate", "measure", "solve"):
        raise SystemExit("usage: 06_simulation_parameters.py estimate|measure|solve")
    OUT.mkdir(parents=True, exist_ok=True)
    {"estimate": estimate, "measure": measure, "solve": solve}[stage]()
    log("done")


if __name__ == "__main__":  # spawned workers import this file again
    main()
