# The per-cell-type combine of 05_meta_methods.py as a function, so that the real cohorts (05_meta_methods.py) and the
# simulated ones (07_simulation.py) go through the same code: the twelve methods in R (the block below) through rpy2,
# the merged analysis as "merged", log p for ranking and BH within each method and cell type. The per-cohort input is
# limma-voom's.
import numpy as np
import pandas as pd
from scipy import stats

from config import from_r, log
import rpy2.robjects as ro
from rpy2.robjects import numpy2ri, pandas2ri
from rpy2.robjects.conversion import localconverter

PADJ = 0.05
ro.r(r"""
# The twelve meta-analysis methods and the direction handling, in R. Each gene-by-gene method is called once per
# presence pattern, the set of cohorts that tested the gene, on matrices with no missing value; SR and PR once, on the
# genes tested in every cohort.
#   FEM, REM        MetaDE 1.0.5 MetaDE.ES, ES = Hedges' g', Var = its variance (meta_core.py); two-sided p,
#                   direction the sign of mu.hat
#   Fisher, minP, maxP, rOP   MetaDE 1.0.5 MetaDE.pvalue(asymptotic = TRUE); rOP with rth = ceiling(k / 2)
#   Stouffer, wStouffer       metap 1.14 sumz, equal weights, or sqrt(donors of the cohort and cell type)
#   logit           metap 1.14 logitp
#   AWFisher        AWFisher 1.26.0 AWFisher_pvalue
#   SR, PR          MetaDE 1.0.5 MetaDE.pvalue(asymptotic = FALSE), the package's sum and product of ranks, on the genes
#                   tested in every cohort only (sr_pr below)
# The per-cohort p-values are one-sided, from limma's moderated t on df.total (meta_core.one_sided). The p-value
# methods and SR and PR run for the up and the down direction separately (up: the upper-tail p; down: the lower-tail
# p, passed from meta_core.py, never 1 - p); each gene keeps the direction with the smaller p and
# returns twice that p, capped at 1. Per-cohort p-values are floored at 1e-300 and capped at 1 - 1e-15
# before any method, so that sumz and logitp, which drop a p-value of exactly 0 or 1, keep them.
# Each method's statistic is returned as its package returns it, for the winning direction: FEM and REM
# zval; Fisher -2 sum(log p); minP, maxP and rOP the order statistic; Stouffer and wStouffer z; logit t; SR the sum and
# PR the product of the ranks. AWFisher_pvalue returns no statistic, so it is NA.
suppressPackageStartupMessages({ library(MetaDE); library(metap); library(AWFisher) })

guard <- function(p) pmin(pmax(p, 1e-300), 1 - 1e-15)

# MetaDE's get.* functions index p[rnum, ], which drops a one-row matrix to a vector: a pattern with one gene is run on
# its row twice and the first result kept (rows are independent; only the unused FDR column depends on the others)
two_rows <- function(m) if (nrow(m) == 1) m[c(1, 1), , drop = FALSE] else m

# one-sided p of the gene-by-gene p-value methods for one direction, genes x cohorts with NA where untested
pvalue_methods <- function(P, W) {
  M <- c("Fisher", "minP", "maxP", "rOP", "Stouffer", "wStouffer", "logit", "AWFisher")
  out <- matrix(NA_real_, nrow(P), 8, dimnames = list(rownames(P), M))
  st <- out  # each method's statistic as its package returns it; AWFisher_pvalue returns none (NA)
  patt <- apply(!is.na(P), 1, function(r) paste(which(r), collapse = "-"))
  for (pt in unique(patt)) {
    cols <- as.integer(strsplit(pt, "-")[[1]]); idx <- which(patt == pt); k <- length(cols)
    sub <- two_rows(P[idx, cols, drop = FALSE]); n <- length(idx)
    mda <- MetaDE.pvalue(list(p = sub), meta.method = c("Fisher", "minP", "maxP"), asymptotic = TRUE)$meta.analysis
    roa <- MetaDE.pvalue(list(p = sub), meta.method = "roP", rth = ceiling(k / 2), asymptotic = TRUE)$meta.analysis
    md <- mda$pval; ro <- roa$pval; s_ <- seq_len(n)
    st[idx, "Fisher"] <- mda$stat[s_, "Fisher"]; st[idx, "minP"] <- mda$stat[s_, "minP"]
    st[idx, "maxP"] <- mda$stat[s_, "maxP"]; st[idx, "rOP"] <- roa$stat[s_, "roP"]
    w <- sqrt(W[cols])
    out[idx, "Fisher"] <- md[seq_len(n), "Fisher"]; out[idx, "minP"] <- md[seq_len(n), "minP"]
    out[idx, "maxP"] <- md[seq_len(n), "maxP"]; out[idx, "rOP"] <- ro[seq_len(n), "roP"]
    sz <- apply(sub, 1, function(x) { r <- sumz(x); c(r$p, r$z) })[, s_, drop = FALSE]
    wz <- apply(sub, 1, function(x) { r <- sumz(x, weights = w); c(r$p, r$z) })[, s_, drop = FALSE]
    lg <- apply(sub, 1, function(x) { r <- logitp(x); c(r$p, r$t) })[, s_, drop = FALSE]
    out[idx, "Stouffer"] <- sz[1, ]; st[idx, "Stouffer"] <- sz[2, ]
    out[idx, "wStouffer"] <- wz[1, ]; st[idx, "wStouffer"] <- wz[2, ]
    out[idx, "logit"] <- lg[1, ]; st[idx, "logit"] <- lg[2, ]
    out[idx, "AWFisher"] <- AWFisher_pvalue(sub)$pvalues[seq_len(n)]
  }
  list(p = out, stat = st)
}

# SR and PR: MetaDE 1.0.5's own sum and product of ranks, on the genes tested in every cohort of the meta-analysis,
# one call per direction. MetaDE ranks each cohort's p-values over every row it is given (rank(), NA last), so a gene
# missing from a cohort would still move the other genes' ranks: the call gets the complete genes only, and the others
# get no SR or PR p (NA), which scoring counts as not declared DE. Both need at least two such genes (MetaDE's
# apply(p, 2, rank) drops a one-row matrix). The package has no asymptotic null for them (check.asymptotic stops): it
# draws 500 sets of uniform p-values with runif inside get.SR and get.PR, so the seed is set before each call to make
# the result reproducible. Statistic: the sum (SR) or product (PR) of the ranks, as MetaDE returns it.
SRPR_SEED <- 20261110L
sr_pr <- function(P) {
  out <- matrix(NA_real_, nrow(P), 2, dimnames = list(rownames(P), c("SR", "PR"))); st <- out
  cc <- which(rowSums(is.na(P)) == 0)
  if (length(cc) >= 2) {
    set.seed(SRPR_SEED)
    a <- MetaDE.pvalue(list(p = P[cc, , drop = FALSE]), meta.method = c("SR", "PR"), asymptotic = FALSE)$meta.analysis
    out[cc, ] <- a$pval[, c("SR", "PR")]; st[cc, ] <- a$stat[, c("SR", "PR")]
  }
  list(p = out, stat = st)
}

# the direction with the smaller p, twice that p capped at 1, and the statistic of that direction
two_sided <- function(up, dn, su, sd) {
  dir <- ifelse(up <= dn, 1L, -1L)
  list(p = pmin(1, 2 * pmin(up, dn)), direction = dir, stat = ifelse(dir == 1L, su, sd)) }

# all twelve methods for one cell type. ES, V, P, Pd: genes x cohorts (NA where untested), kept for the genes tested in
# at least two cohorts (`scored`); ES and V Hedges' g' and its variance; P the upper-tail and Pd the
# lower-tail one-sided p of limma's moderated t on df.total; W: donors per cohort
run_methods <- function(ES, V, P, Pd, W, scored) {
  ES <- ES[scored, , drop = FALSE]; V <- V[scored, , drop = FALSE]; P <- P[scored, , drop = FALSE]; Pd <- Pd[scored, , drop = FALSE]
  k <- rowSums(!is.na(P)); g <- rownames(P)
  res <- list()
  # FEM and REM, per presence pattern
  fe <- re <- list(p = rep(NA_real_, length(g)), direction = rep(NA_integer_, length(g)), stat = rep(NA_real_, length(g)))
  patt <- apply(!is.na(P), 1, function(r) paste(which(r), collapse = "-"))
  for (pt in unique(patt)) {
    cols <- as.integer(strsplit(pt, "-")[[1]]); idx <- which(patt == pt); n <- length(idx)
    x <- list(ES = two_rows(ES[idx, cols, drop = FALSE]), Var = two_rows(V[idx, cols, drop = FALSE]))
    f <- MetaDE.ES(x, meta.method = "FEM"); r <- MetaDE.ES(x, meta.method = "REM")
    fe$p[idx] <- f$pval[seq_len(n)]; fe$direction[idx] <- as.integer(sign(f$mu.hat[seq_len(n)])); fe$stat[idx] <- f$zval[seq_len(n)]
    re$p[idx] <- r$pval[seq_len(n)]; re$direction[idx] <- as.integer(sign(r$mu.hat[seq_len(n)])); re$stat[idx] <- r$zval[seq_len(n)]
  }
  res$FEM <- fe; res$REM <- re
  # p-value methods, both directions
  up <- pvalue_methods(guard(P), W); dn <- pvalue_methods(guard(Pd), W)
  for (m in colnames(up$p)) res[[m]] <- two_sided(up$p[, m], dn$p[, m], up$stat[, m], dn$stat[, m])
  # SR and PR, both directions, on the genes tested in every cohort (sr_pr); NA for the others
  ru <- sr_pr(guard(P)); rd <- sr_pr(guard(Pd))
  for (m in colnames(ru$p)) res[[m]] <- two_sided(ru$p[, m], rd$p[, m], ru$stat[, m], rd$stat[, m])
  do.call(rbind, lapply(names(res), function(m) data.frame(method = m, variable = g, k = k, cohorts = patt,
                                                          direction = res[[m]]$direction, stat = res[[m]]$stat,
                                                          p_value = res[[m]]$p)))
}
""")


def bh(p):
    q = np.full(len(p), np.nan); ok = ~np.isnan(p)
    if ok.any():
        q[ok] = stats.false_discovery_control(p[ok], method="bh")
    return q


def log_p(r):
    # Genes are ranked by p. MetaDE's FEM, REM and Fisher compute 1 - pnorm and 1 - pchisq, so p reaches 0 below about
    # 1e-16; for them log p is recomputed from the statistic MetaDE returns, with the same null on the log scale: FEM
    # and REM log(2) + log Phi(-|z|); Fisher log(2) + log P(chi2 with 2k df > stat) for the winning direction, capped
    # at 0 as the two-sided p is capped at 1. Other methods: log of their p.
    lp = np.log(r["p_value"].to_numpy(float))
    z = r["method"].isin(["FEM", "REM"]).to_numpy()
    lp[z] = np.log(2) + stats.norm.logsf(np.abs(r["stat"].to_numpy(float)[z]))
    f = (r["method"] == "Fisher").to_numpy()
    lp[f] = np.minimum(0, np.log(2) + stats.chi2.logsf(r["stat"].to_numpy(float)[f], 2 * r["k"].to_numpy(float)[f]))
    return lp



def one_sided(T, df):
    # the one-sided p of limma's moderated t in each direction, each computed as its own tail of Student's t on
    # df.total: up P(T > t), down P(T < t), so that 2 min(up, down) is limma's unadjusted P.Value. The
    # down tail is never 1 - up, which is 0 in double precision far in the tail.
    T, df = np.asarray(T, dtype=float), np.asarray(df, dtype=float)
    return stats.t.sf(T, df), stats.t.cdf(T, df)


# Hedges' g' and its variance from limma's moderated t, as published in Villatoro-Garcia, Jurado-Bascon
# and Carmona-Saez 2026, IEEE TCBB 23:101, doi 10.1109/TCBBIO.2025.3635882 (GSEMA's effect size), eqs. 4 and 5 as
# written, with limma's df.total as df. limma's stdev.unscaled is not used: under voom's
# weights t u = coef / sigma, with sigma the residual SD of an observation of weight 1, a unit voom keeps near 1 and not
# a standardised effect, whereas t sqrt(1/nE + 1/nC) is about coef / (sigma / sqrt(mean weight)), coef over the SD of
# a typical observation, Cohen's d. These are the FEM and REM inputs; MetaDE.ES is unchanged. The
# formulas were checked by hand.
def cohen_d_prime(t, df, n_e, n_c):
    t, df, n_e, n_c = (np.asarray(x, dtype=float) for x in (t, df, n_e, n_c))
    return (n_e + n_c) * t / (np.sqrt(n_e * n_c) * np.sqrt(df))         # eq. 4: d' = (nE + nC) t / (sqrt(nE nC) sqrt(df))


def hedges_j(n_e, n_c):
    n_e, n_c = np.asarray(n_e, dtype=float), np.asarray(n_c, dtype=float)
    return 1 - 3 / (4 * (n_e + n_c - 2) - 1)                            # eq. 2: J = 1 - 3 / (4 (nE + nC - 2) - 1)


def hedges_g(t, df, n_e, n_c):
    return hedges_j(n_e, n_c) * cohen_d_prime(t, df, n_e, n_c)          # eq. 2: g' = J d'


def g_variance(G, n_e, n_c):
    # G: genes x cohorts (g'), NaN where a cohort did not test the gene; n_e, n_c: donors per group of each cohort
    G = np.asarray(G, dtype=float)
    n_e, n_c = np.asarray(n_e, dtype=float), np.asarray(n_c, dtype=float)
    gbar = np.nanmean(G, axis=1, keepdims=True)                         # eq. 5: gbar, mean g' over the cohorts that tested the gene
    v = 1 / n_e + 1 / n_c + gbar ** 2 / (2 * (n_e + n_c))               # eq. 5: v = 1/nE + 1/nC + gbar^2 / (2 N)
    return np.where(np.isnan(G), np.nan, v)                             # defined only where the cohort tested the gene


def combine(cell_type, d, merged, cohorts):
    # d: the cohorts' limma-voom results for one cell type (columns dataset, variable, log_fc, stat, the moderated t,
    # df_total, p_value, n_case, n_control); merged: the merged fit's results (all cell types). Returns the methods'
    # table, or None when the cell type was fitted in fewer than two cohorts, or when no single gene of it was tested in
    # two or more cohorts.
    present = [c for c in cohorts if (d.dataset == c).any()]
    if len(present) < 2:
        log(f"{cell_type}: fitted in {len(present)} cohort(s); not combined")
        return None
    t = d[d.p_value.notna()]  # tested: the fit returned a p-value
    wide = lambda col: t.pivot(index="variable", columns="dataset", values=col).reindex(columns=present)
    Z, DF = wide("stat"), wide("df_total")
    up, dn = one_sided(Z.to_numpy(), DF.to_numpy())
    P = pd.DataFrame(up, index=Z.index, columns=present)   # one-sided up p, P(T > t) on df.total
    Pd = pd.DataFrame(dn, index=Z.index, columns=present)  # one-sided down p, P(T < t) on df.total
    # FEM and REM inputs: g' per cohort and gene, then its variance over each gene's presence pattern,
    # before the matrices go to MetaDE.ES as ES and Var
    nd = d.groupby("dataset")[["n_case", "n_control"]].first().reindex(present)
    n_e, n_c = nd.n_case.to_numpy(float), nd.n_control.to_numpy(float)
    G = hedges_g(Z.to_numpy(), DF.to_numpy(), n_e, n_c)     # eqs. 4 and 2; NaN where the cohort did not test the gene
    ES = pd.DataFrame(G, index=Z.index, columns=present)
    VG = pd.DataFrame(g_variance(G, n_e, n_c), index=Z.index, columns=present)   # eq. 5
    k = Z.notna().sum(axis=1)
    scored = list(Z.index[k >= 2])
    if not scored:
        # The cohorts were fitted but share no gene: every gene this cell type has was tested in one cohort only, so
        # nothing can be combined and the cell type contributes no row to the counts. Without this the methods are
        # called on an empty gene set and R stops in do.call ("arguments imply differing number of rows: 1, 0").
        log(f"{cell_type}: fitted in {len(present)} cohorts but no gene tested in two or more of them; not combined")
        return None
    donors = d.groupby("dataset")[["n_case", "n_control"]].first().sum(axis=1).reindex(present).to_numpy(float)
    with localconverter(ro.default_converter + numpy2ri.converter + pandas2ri.converter):
        for name, M in {"ES": ES, "V": VG, "P": P, "Pd": Pd}.items():
            ro.globalenv[name] = M.to_numpy(float)
        ro.globalenv["W"] = donors
        ro.globalenv["genes"] = np.array(Z.index, dtype=str)
        ro.globalenv["scored"] = np.array(scored, dtype=str)
        ro.r("for (m in c('ES', 'V', 'P', 'Pd')) { x <- get(m); rownames(x) <- genes; assign(m, x) }")
        r = from_r(ro.r("run_methods(ES, V, P, Pd, W, scored)"))
    r["cohorts"] = r["cohorts"].map(lambda s: ",".join(present[int(i) - 1] for i in str(s).split("-")))
    # The merged analysis: every gene its own fit tested, plus the scored genes it did not test,
    # which keep no p-value; its BH runs over the genes it tested, as limma's would. A gene tested in fewer than two
    # cohorts has no row from the other methods, and the simulation's scoring counts it as not declared DE for them
    pl = merged[merged.cell_type == cell_type].set_index("variable")
    pg = list(dict.fromkeys(scored + list(pl.index[pl.p_value.notna()])))
    pl = pl.reindex(pg)
    r = pd.concat([r, pd.DataFrame({"method": "merged", "variable": pg, "k": k.reindex(pg).fillna(0).astype(int).to_numpy(),
                                    "cohorts": r.drop_duplicates("variable").set_index("variable").cohorts.reindex(pg).to_numpy(),
                                    "direction": np.sign(pl.log_fc.to_numpy()), "stat": pl.stat.to_numpy(), "p_value": pl.p_value.to_numpy()})])
    r["cell_type"] = cell_type
    r["log_p"] = log_p(r)  # for ranking only; significance stays on the packages' p
    r["adj_p_value"] = r.groupby("method").p_value.transform(lambda p: bh(p.to_numpy(float)))
    return r, present, scored, Z
