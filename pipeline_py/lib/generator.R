# The simulation's generator: splatPop natively within each cohort, with the gene classes, between-cohort
# heterogeneity (TAU), cohort-specific genes (COHORT_SPECIFIC_PROPORTION) and a per-cohort batch effect (BATCH_SD) on
# top. Sourced through rpy2 by 06_simulation_parameters.py (the similarity-scale solve) and 07_simulation.py (the
# sweep), in the main process and in every worker; it defines the generator and runs nothing. replicate_setup() makes a
# replicate's draws before any cell (population means, effects, truth, conditions, batch effects) under the replicate's
# seed, task_cells() one cohort's cells in one cell type under the task's own seed.
# Inputs (SIM_PARAMS_DIR, step 06's folder): real_data_properties_lupus.tsv and celltype_structure_lupus.tsv (measure),
#   splatpop_estimates.rds (estimate) and splatpop_similarity.tsv (solve; may be absent only with SOLVE_SIMILARITY=1).
# Environment (default in brackets): K_COHORTS [5]  DONORS_PER_COHORT [50, the donors of a cohort; one value, or k
#   values separated by ',' or '/']  CASES_PER_COHORT [the base case proportions, below; the same forms]
#   CASE_PROPORTIONS [unset; per-cohort case proportions, the same forms]  SIMILARITY_SCALE [step 06's solved scale]
#   TOTAL_CELLS [4000]  DE_FRAC [0.06667]  COHORT_SPECIFIC_PROPORTION [0.25]
#   TARGET_LFC [1]  TAU [0.25]  DEPTH [4000]  BATCH_SD [0.5]  SOLVE_SIMILARITY [0]
suppressPackageStartupMessages({ library(Matrix); library(SingleCellExperiment); library(splatter) })

# environment helpers and the log line
get_env <- function(key, default = "") {
  val <- Sys.getenv(key, default)
  if (identical(val, "")) default else val
}
get_env_numeric <- function(key, default) as.numeric(get_env(key, as.character(default)))
get_env_integer <- function(key, default) as.integer(get_env(key, as.character(default)))
log_msg <- function(...) {
  msg <- paste0(...)
  cat(format(Sys.time(), "[%H:%M:%S] "), msg, "\n", sep = "")
}

PARAM_DIR <- Sys.getenv("SIM_PARAMS_DIR"); if (!nzchar(PARAM_DIR)) stop("SIM_PARAMS_DIR (step 06's folder) is not set")

# ---- controlled design parameters ----
# DE_FRAC is the proportion of genes with ANY effect, DE and cohort-specific together. At the base, 1000 DE genes (5%)
# and 333 cohort-specific on top, so 1333 affected (6.667%) with a proportion of cohort-specific genes of 0.25
DE_FRAC        <- get_env_numeric("DE_FRAC", 0.06667)
N_TYPES        <- 15L                                  # cell types per donor, one combine each
TOTAL_CELLS    <- get_env_integer("TOTAL_CELLS", 4000) # cells per donor, split across its types
MIN_CELLS      <- 10L                                  # the application's cut on a profile: step 04's filter_samples,
MIN_COUNTS     <- 1000L                                # min_cells = 10 and min_counts = 1000
NGENES         <- 20000L                               # genes simulated
TARGET_LFC     <- get_env_numeric("TARGET_LFC", 1.0)  # median |log2FC| of the affected genes
# The base is 0.25, the level nearest the measured median of 0.130 other than 0, which would mean no between-cohort
# heterogeneity.
TAU            <- get_env_numeric("TAU", 0.25)         # between-cohort SD of the TRUE effect
# --- k-cohort (DE vs null) design ---
K_COHORTS    <- get_env_integer("K_COHORTS", 5)
COHORT_NAMES <- paste0("C", seq_len(K_COHORTS))
# scalar => recycled to all k cohorts; k comma/slash-separated entries => per-cohort
.to_k <- function(s, k, what){ v<-suppressWarnings(as.numeric(strsplit(s,"[,/]")[[1]]))
  if (anyNA(v)) stop(sprintf("%s='%s' did not parse as numbers - separator must be ',' or '/' (a pipe is NOT accepted)", what, s))
  if (length(v)==1) v<-rep(v,k)
  if (length(v)!=k) stop(sprintf("%s needs 1 or %d entries, got %d", what, k, length(v)))
  v }
# DONORS_PER_COHORT is each cohort's number of donors and CASES_PER_COHORT how many of them are cases, the rest
# controls (the case-control imbalance parameter; 25/25/25/25/25 is its balanced level). Unset, the base case
# proportions give it: 40, 40, 50, 60 and 60% of each cohort's donors at k = 5, 20/20/25/30/30 of 50, the round level
# closest to the spread of the real cohorts' case proportions (58 to 75%); repeated in blocks of five at k = 10 and 20,
# 40 and 60% at k = 2, 40, 50 and 60% at k = 3. Cases are the proportion of the cohort's donors rounded half up, with at
# least two cases and two controls; another k has no base and stops.
# CASE_PROPORTIONS: each cohort's case proportion in place of the base proportions, in the same forms, the cases given
# by the same rule (half up, at least two cases and two controls); step 07 sets it per replicate for the cohort-size
# imbalance configurations from inputs/case_proportion_orders.tsv. Unset, the base proportions give the cases.
DONORS_PER_COHORT <- as.integer(.to_k(get_env("DONORS_PER_COHORT", "50"), K_COHORTS, "DONORS_PER_COHORT"))
if (nzchar(Sys.getenv("CASE_PROPORTIONS")) && nzchar(Sys.getenv("CASES_PER_COHORT")))
  stop("set CASES_PER_COHORT or CASE_PROPORTIONS, not both")
base_case_proportions <- function(k) {
  if (k == 2) return(c(0.4, 0.6))
  if (k == 3) return(c(0.4, 0.5, 0.6))
  if (k %% 5 == 0) return(rep(c(0.4, 0.4, 0.5, 0.6, 0.6), k / 5))
  stop("no base case proportions for K_COHORTS = ", k, ": set CASES_PER_COHORT") }
CASES_PER_COHORT <- if (nzchar(Sys.getenv("CASES_PER_COHORT"))) {
  as.integer(.to_k(Sys.getenv("CASES_PER_COHORT"), K_COHORTS, "CASES_PER_COHORT"))
} else {
  nd_ <- DONORS_PER_COHORT
  sh_ <- if (nzchar(Sys.getenv("CASE_PROPORTIONS"))) .to_k(Sys.getenv("CASE_PROPORTIONS"), K_COHORTS, "CASE_PROPORTIONS") else base_case_proportions(K_COHORTS)
  as.integer(pmin(nd_ - 2L, pmax(2L, floor(sh_ * nd_ + 0.5)))) }
if (any(CASES_PER_COHORT < 2L | DONORS_PER_COHORT - CASES_PER_COHORT < 2L))
  stop("CASES_PER_COHORT must leave at least two cases and two controls in every cohort of DONORS_PER_COHORT donors")
# DE budget split: COHORT_SPECIFIC_PROPORTION of the affected genes become cohort-specific genes, with an effect in a
# single cohort, and the rest are `de`. Cohort-specific genes are assigned to cohorts ROUND-ROBIN, so each cohort
# carries the same number of them and no cohort is a privileged source of false signal. The `de` prevalence is held at
# (1 - COHORT_SPECIFIC_PROPORTION) of the DE budget INDEPENDENTLY of k, so MCC (DE vs null) stays comparable as the
# number of cohorts moves.
#
# THE BASE PROPORTION OF COHORT-SPECIFIC GENES IS 0.25: 333 genes with an effect in exactly one cohort, on top of the
# 1000 DE genes. The proportion cannot be measured from the cohorts, since it needs the truth; a base of 0 would assert
# that every affected gene responds in every cohort, which favours the merged analysis and the methods that call a gene
# on one cohort's evidence. Its levels are 0, 0.25, 0.5 and 0.75.
COHORT_SPECIFIC_PROPORTION <- get_env_numeric("COHORT_SPECIFIC_PROPORTION", 0.25)
if (COHORT_SPECIFIC_PROPORTION < 0 || COHORT_SPECIFIC_PROPORTION >= 1) stop("COHORT_SPECIFIC_PROPORTION must be in [0,1)")
TYPES      <- paste0("t", seq_len(N_TYPES))
GENES      <- paste0("g", seq_len(NGENES))

# ===== measured inputs =========================================================
# The cell-level properties of the lupus cohorts, from step 06 (measure).
char <- read.delim(file.path(PARAM_DIR,"real_data_properties_lupus.tsv"), stringsAsFactors=FALSE)
getp <- function(prop,coh,stat){ v<-char$value[char$property==prop & char$cohort==coh & char$stat==stat]
  if(!length(v)) stop(sprintf("missing %s/%s/%s",prop,coh,stat)); as.numeric(v[1]) }
REALCOH  <- unique(char$cohort[char$property == "median_umi_depth"])
# Two depths, kept apart. DEPTH_CAL is the measured median UMIs per cell across the cohorts, used only by the
# similarity-scale solve, since the between-donor SD it matches was measured at that depth. DEPTH is the depth the
# simulation runs at; its base is the round level 4000, so the sequencing depth's levels pass through the base
# configuration.
DEPTH_CAL<- median(sapply(REALCOH, function(c) getp("median_umi_depth",c,"value")))
DEPTH    <- get_env_numeric("DEPTH", 4000)

# ===== cell-type structure, measured by step 06 (measure) ================
CTS <- read.delim(file.path(PARAM_DIR, "celltype_structure_lupus.tsv"), stringsAsFactors = FALSE)
ctp <- function(prop, coh, stat = NULL) { v <- CTS[CTS$property == prop & CTS$cohort %in% coh & (is.null(stat) | CTS$stat %in% stat), ]
  if (!nrow(v)) stop("missing ", prop, "/", coh, " in celltype_structure_lupus.tsv"); v }
# SD_TARGET, the between-donor SD of pseudobulk log2CPM over genes of at least SD_EXPR_MIN log2CPM, is measured per
# cohort and cell type over the profiles the analysis combines, and is the median over the cohorts. Over weakly
# expressed genes splatter's per-cell dispersion adds noise real counts do not show, hence the floor.
coh_rows <- function(prop, stat) as.numeric(CTS$value[CTS$property == prop & CTS$stat == stat & !CTS$cohort %in% c("all", "median", "min", "max")])
SD_TARGET <- median(coh_rows("between_donor_sd_log2cpm_expressed", "median"), na.rm = TRUE)
# The measured mean composition of a donor's cells over the analysed types, most abundant first.
COMP_MEAS  <- { v <- ctp("composition_share_mean", "median"); sort(setNames(v$value, v$stat), decreasing = TRUE) }
# COHORT BATCH EFFECT. Within a cell type, a gene's mean in one cohort departs from its mean across cohorts with an
# SD of about 0.44 on the log2 scale beyond donor variation and counting noise, measured on controls
# (step 06). The base BATCH_SD is 0.5, the level nearest the measured value. The effect is
# heavy-tailed, so it is drawn from the measured shape (a unit-SD quantile grid, through a gaussian copula) rather
# than a normal, and it is largely the same in all of a cohort's cell types, so each cohort's effect has a part shared
# across its types and a part per type. It applies equally to a cohort's cases and controls, so it cancels inside
# each cohort's own comparison and enters only the merged analysis, which fits all cohorts together. 0 turns it off.
BATCH_SD   <- get_env_numeric("BATCH_SD", 0.5)
RHO_BATCH  <- ctp("batch_effect_type_correlation", "median", "pairs")$value
BE_Q <- { v <- CTS[CTS$property == "batch_effect_quantile" & grepl("^q", CTS$stat), ]
  if (!nrow(v)) stop("no batch_effect_quantile in celltype_structure_lupus.tsv: re-run step 06 (measure)")
  u <- as.numeric(sub("^q", "", v$stat)); o <- order(u); list(u = u[o], q = v$value[o]) }
# The grid is interpolated linearly, which fills its outermost cells evenly out to the most extreme values and
# inflates the SD; the interpolated distribution is therefore rescaled to unit SD, so the effect's SD is BATCH_SD.
qbatch <- local({
  f <- approxfun(BE_Q$u, BE_Q$q, rule = 2); s <- sd(f((seq_len(1e5) - 0.5) / 1e5)); function(u) f(u) / s })
# RHO_BATCH is how far the effects of two of a cohort's types correlate. Passing correlated normals through the
# heavy-tailed shape lowers their correlation, so the normals' correlation is solved for the effects to correlate as
# measured. It needs no counts: a fixed set of normal pairs, on a stream of its own so the solve moves no other draw.
RHO_BATCH_Z <- local({
  old <- if (exists(".Random.seed", envir = .GlobalEnv)) get(".Random.seed", envir = .GlobalEnv) else NULL
  on.exit(if (is.null(old)) suppressWarnings(rm(".Random.seed", envir = .GlobalEnv)) else assign(".Random.seed", old, envir = .GlobalEnv))
  set.seed(20260925L); a <- rnorm(2e5); b1 <- rnorm(2e5); b2 <- rnorm(2e5)
  f <- function(r) cor(qbatch(pnorm(sqrt(r) * a + sqrt(1 - r) * b1)), qbatch(pnorm(sqrt(r) * a + sqrt(1 - r) * b2))) - RHO_BATCH
  uniroot(f, c(RHO_BATCH, 0.9999), tol = 1e-5)$root })
batch_effect <- function(k) {                 # one cohort's batch effect in k cell types, genes x types
  if (BATCH_SD <= 0) return(matrix(0, NGENES, k))
  z <- sqrt(RHO_BATCH_Z) * rnorm(NGENES) + sqrt(1 - RHO_BATCH_Z) * matrix(rnorm(NGENES * k), NGENES, k)
  BATCH_SD * matrix(qbatch(pnorm(z)), NGENES, k) }
# The composition of a donor's cells over k types: the k most abundant measured shares, renormalised (no level needs
# more types than were measured).
composition <- function(k) { v <- unname(COMP_MEAS)
  if (k > length(v)) stop("N_TYPES ", k, " exceeds the ", length(v), " measured cell types")
  v <- v[seq_len(k)]; v / sum(v) }
COMP <- composition(N_TYPES)

# ===== splatPop's per-sample engine, called per donor and cell type ==========
#  Gene means for one donor in one type go in; that donor's cells in that type come out. The RNG is
#  R's own, seeded by the caller, so a result does not depend on which worker runs it.
SPLAT_VERSION <- as.character(packageVersion("splatter"))
SPS <- splatter:::splatPopSimulateSample
#  Every mean is positive: type_mean() floors them at 1e-5, as splatPop does.
sim_cells <- function(mu, ncell, params)
  counts(SPS(params = setParams(params, batchCells = as.integer(ncell)), method = "single",
             counts.only = TRUE, verbose = FALSE, sample.means = mu))

SOLVE_SIMILARITY <- get_env_integer("SOLVE_SIMILARITY", 0)
# DISEASE EFFECTS are splatPop's condition effects. The parameters map onto them: cde.prob is the proportion of genes
# affected, DE_FRAC by default, and cde.facLoc the location of the log fold change on the natural-log scale, SOLVED so
# that the MEDIAN |log2FC| of the affected genes is TARGET_LFC: |ln fold change| is |N(cde.facLoc, cde.facScale)|, a
# folded normal whose median is solved exactly. cde.facScale and cde.downProb stay at splatter's defaults, 0.4 and 0.5;
# at that scale the median cannot fall below 0.39 log2 units, so the median effect size starts at 0.5.
CDE_PROB     <- DE_FRAC
CDE_FACSCALE <- getParam(newSplatPopParams(), "cde.facScale"); CDE_DOWNPROB <- getParam(newSplatPopParams(), "cde.downProb")
cde_facloc <- function(med_log2, s = CDE_FACSCALE) { q <- med_log2 * log(2)
  f <- function(m) pnorm((q - m) / s) - pnorm((-q - m) / s) - 0.5        # P(|N(m, s)| < q) - 1/2, falling in m
  if (f(0) < 0) stop(sprintf("a median |log2FC| of %g is below the %.3f a cde.facScale of %g allows", med_log2, qnorm(0.75) * s / log(2), s))
  uniroot(f, c(0, q + 10 * s), tol = 1e-10)$root }
CDE_FACLOC   <- cde_facloc(TARGET_LFC)
# splatPop's similarity.scale divides its between-donor CV (it multiplies the rate of each bin's gamma). At the
# estimate's own CV the simulated between-donor SD is about twice the measured one (0.655 against 0.304 in step 06's
# solve): the CV is estimated from per-donor mean counts that already carry the counting noise the cell step adds
# again. As the splatPop authors did, the scale is tuned to the data: step 06 (solve) solves it against the
# between-donor SD and writes splatpop_similarity.tsv.
SIM_FILE <- file.path(PARAM_DIR, "splatpop_similarity.tsv")
SIMILARITY_SCALE <- if (file.exists(SIM_FILE)) read.delim(SIM_FILE)$similarity_scale[1] else NA_real_
# The between-donor SD parameter sets the scale itself (SIMILARITY_SCALE, each level's scale solved by step 06's solve
# against that level's between-donor SD); unset, the scale is the one solved against the measured SD.
if (nzchar(Sys.getenv("SIMILARITY_SCALE"))) {
  SIMILARITY_SCALE <- as.numeric(Sys.getenv("SIMILARITY_SCALE"))
  if (!is.finite(SIMILARITY_SCALE) || SIMILARITY_SCALE <= 0) stop("SIMILARITY_SCALE must be a positive number") }
if (is.na(SIMILARITY_SCALE) && SOLVE_SIMILARITY != 1) stop("no solved similarity.scale in ", SIM_FILE, ": run with SOLVE_SIMILARITY=1")
EST <- readRDS(file.path(PARAM_DIR, "splatpop_estimates.rds"))
# LIBRARY SIZES follow splatter's estimate: splatEstLib fits a lognormal, or a normal where a Shapiro-Wilk test does not
# reject normality (lib.norm, splatter's documented choice), and splatSimLibSizes draws rlnorm(lib.loc, lib.scale) or
# rnorm(lib.loc, lib.scale) accordingly. The depth is the design's, so lib.loc moves to it: log(depth) for a lognormal;
# depth itself for a normal, with lib.scale rescaled by depth / the estimated mean so that the coefficient of variation
# stays as estimated. Forcing lib.norm to FALSE would read a normal fit's lib.scale (counts) as a log-scale SD.
LIB_NORM <- isTRUE(getParam(EST$params, "lib.norm"))
lib_params <- function(depth) {
  if (!LIB_NORM) return(list(lib.norm = FALSE, lib.loc = log(depth), lib.scale = getParam(EST$params, "lib.scale")))
  list(lib.norm = TRUE, lib.loc = depth, lib.scale = getParam(EST$params, "lib.scale") * depth / getParam(EST$params, "lib.loc")) }
# pop.quant.norm is left at splatPop's own default, TRUE, which is also what splatPopEstimate returns; pop_means()
# reproduces either.
MIN_PARAMS <- do.call(setParams, c(list(EST$params, nGenes = NGENES, group.prob = COMP, batchCells = TOTAL_CELLS, eqtl.n = 0,
                        cde.prob = 0), lib_params(DEPTH), list(
                        similarity.scale = if (is.na(SIMILARITY_SCALE)) 1 else SIMILARITY_SCALE)))
MIN_GROUP_N <- ceiling(COMP * TOTAL_CELLS)       # splatPopSimulateSC's split of a donor's cells, same for every donor
# SUB_PARENT indexes each simulated cell type's group and batch column, SUB_N its cells per donor: the types themselves
SUB_PARENT <- seq_len(N_TYPES); SUB_N <- MIN_GROUP_N
log_msg("generator: splatPop natively within a cohort (splatPopEstimate on Perez controls, ", EST$type, ", ", EST$n_donors, " donors; single cell from ",
        EST$n_cells, " cells of donor ", EST$donor, ") | depth ", DEPTH, ", lib.scale ", round(getParam(MIN_PARAMS, "lib.scale"), 4), if (LIB_NORM) " (normal library sizes)" else "",
        ", bcv ", round(getParam(MIN_PARAMS, "bcv.common"), 4), ", bcv.df ", round(getParam(MIN_PARAMS, "bcv.df"), 2),
        ", out.prob ", round(getParam(MIN_PARAMS, "out.prob"), 4), ", gene means gamma(", signif(getParam(MIN_PARAMS, "pop.mean.shape"), 4), ", ",
        signif(getParam(MIN_PARAMS, "pop.mean.rate"), 4), "), similarity.scale ", signif(getParam(MIN_PARAMS, "similarity.scale"), 4),
        " | effects ", sprintf("splatPop cde.prob %.4g, cde.facLoc %.4g, cde.facScale %.2g, cde.downProb %.2g", CDE_PROB, CDE_FACLOC, CDE_FACSCALE, CDE_DOWNPROB),
        ", quantile-normalised population means ", getParam(MIN_PARAMS, "pop.quant.norm"),
        " | types in for every donor (>= ", MIN_CELLS, " cells): ", sum(MIN_GROUP_N >= MIN_CELLS), " of ", N_TYPES,
        " | cases per cohort ", paste(CASES_PER_COHORT, collapse = "/"), " of ", paste(DONORS_PER_COHORT, collapse = "/"))

# ===== the generator: splatPop natively within a cohort, three cross-cohort layers on top =====
#  The population of donors comes from splatPopSimulateMeans, ONE call for every donor of every cohort, so the cohorts
#  share one set of population gene means, as cohorts sampled from one disease population do: means from a gamma,
#  each donor's mean from a normal with splatPop's between-donor CV by bin of expression (negatives floored by
#  splatPop), cell types as splatPop's groups (lognormal GroupDE factors at splatter's defaults, the donor's
#  deviation shared fully across them), no eQTL (there are no genotypes) and no native condition effect. Its
#  parameters are splatPopEstimate's on Perez (step 06, estimate); depth (lib.loc) and the cells per donor
#  are the design values. Each donor's cells in a type are then made by the per-sample
#  engine at splatPopSimulateSC's own split, ceiling(group.prob * batchCells), the same for every donor, with
#  group.prob the measured mean composition.
#  On top: the gene classes; between-cohort heterogeneity (TAU); cohort-specific genes as negatives
#  (COHORT_SPECIFIC_PROPORTION); the per-cohort batch effect (BATCH_SD). The disease effect is shared fully across
#  cell types, as splatPop's is, and so is its TAU deviate.
# splatPopSimulateMeans, step for step and under its own seed, but returning the population's means before the cell
# types are applied (E, genes x donors) and each type's GroupDE factor, instead of one genes x donors matrix per type,
# which with many types and donors would hold a large matrix per worker. type_mean() rebuilds a type's means for one
# donor exactly as splatPopSimEffects and splatPopSimConditionalEffects do (the type's factor, negatives to 0, then
# anything not positive to 1e-5; the condition factor is 1 with one condition), so the values are the same.
pop_means <- function(vcf, params) { ns <- asNamespace("splatter")
  nG <- getParam(params, "nGroups"); groups <- paste0("Group", seq_len(nG))
  # as in splatter 1.36, the VCF is parsed and the conditions assigned before the seeded block
  vcf <- ns$splatPopParseVCF(vcf, params); samples <- colnames(VariantAnnotation::geno(vcf)$GT)
  conditions <- ns$splatPopDesignConditions(params, samples)
  r <- withr::with_seed(getParam(params, "seed"), {
    key <- ns$splatPopParseGenes(params, NULL)
    key <- ns$splatPopAssignMeans(params, key)
    key <- ns$splatPopeQTLEffects(params, key, vcf)
    if (nG > 1) key <- ns$splatPopGroupEffects(params, key, groups)
    key <- ns$splatPopConditionEffects(params, key, conditions)
    if (length(unique(conditions)) != 1 || any(key$ConditionDE.Condition1 != 1)) stop("pop_means assumes no native condition effect")
    means.pop <- ns$splatPopSimMeans(vcf, key, NULL)
    # splatPop's quantile normalisation, as splatPopSimulateMeans applies it: each donor's means mapped onto a
    # gamma(mean.shape, mean.rate) target, with more than four donors
    if (getParam(params, "pop.quant.norm") && ncol(means.pop) > 4) {
      means.pop <- ns$splatPopQuantNorm(params, means.pop); key <- ns$splatPopQuantNormKey(key, means.pop) }
    E <- ns$splatPopSimEffects("global", key, conditions, vcf, means.pop)
    list(E = unname(E), key = key) })
  r$FAC <- if (nG > 1) unname(as.matrix(r$key[, paste0("GroupDE.", groups)])) else matrix(1, nrow(r$key), 1)
  r }
type_mean <- function(pm, j, p) { x <- pm$E[, j] * pm$FAC[, p]; x[x < 0] <- 0; x[x <= 0] <- 1e-05; x }
# replicate_setup(): the draws of a replicate before any cell is made (population means, effects, truth, conditions,
# batch effects), under the replicate's seed. task_cells(): one cohort's cells in one cell type, under the task's own
# seed, so a task's cells do not depend on which process makes them; step 07 takes them through step 04's pseudobulk
# code, step 06's solve sums them per donor.
replicate_setup <- function(seed) {
  set.seed(seed)
  nd <- DONORS_PER_COHORT; off <- c(0L, cumsum(nd))
  pm <- pop_means(mockVCF(n.samples = sum(nd), seed = seed), setParams(MIN_PARAMS, seed = seed))
  # splatPop's own condition effects: the factor draw splatPopConditionEffects makes (getLNormFactors), each gene
  # affected with probability cde.prob, its log fold change |N(cde.facLoc, cde.facScale)| and down with cde.downProb.
  # Every gene given a factor other than 1 is affected, with no minimum effect; COHORT_SPECIFIC_PROPORTION of them, at
  # random, are cohort-specific and the rest DE, each keeping its drawn effect.
  fac <- splatter:::getLNormFactors(NGENES, CDE_PROB, CDE_DOWNPROB, CDE_FACLOC, CDE_FACSCALE); lfc0 <- log2(fac)
  idx <- which(fac != 1); idx <- idx[sample.int(length(idx))]
  n_cs <- round(length(idx) * COHORT_SPECIFIC_PROPORTION); n_de <- length(idx) - n_cs
  de <- idx[seq_len(n_de)]; cs_all <- if (n_cs) idx[n_de + seq_len(n_cs)] else integer(0)
  cs <- lapply(seq_len(K_COHORTS), function(i) cs_all[seq_along(cs_all) %% K_COHORTS == (i %% K_COHORTS)])
  eff_de <- lfc0[de]; eff_cs <- lapply(cs, function(ix) lfc0[ix])
  truth <- setNames(rep("null", NGENES), GENES); truth[de] <- "de"; truth[cs_all] <- "cohort_specific"
  lfcT <- sapply(seq_len(K_COHORTS), function(i) { v <- rep(0, NGENES); v[de] <- eff_de; if (length(cs[[i]])) v[cs[[i]]] <- eff_cs[[i]]; v })
  lfc_ck <- sapply(seq_len(K_COHORTS), function(i) { v <- lfcT[, i]; act <- c(de, cs[[i]])
    if (TAU > 0) v[act] <- v[act] + rnorm(length(act), 0, TAU); v })
  dimnames(lfcT) <- dimnames(lfc_ck) <- list(GENES, COHORT_NAMES)
  cond <- lapply(seq_len(K_COHORTS), function(ci) sample(rep(c("case", "control"), c(CASES_PER_COHORT[ci], nd[ci] - CASES_PER_COHORT[ci]))))
  # the batch effects on a stream of their own, one column per type
  BE <- local({ old <- .Random.seed; on.exit(assign(".Random.seed", old, envir = .GlobalEnv))
    set.seed(seed + 104729L); lapply(seq_len(K_COHORTS), function(ci) batch_effect(max(SUB_PARENT))) })
  list(seed = seed, nd = nd, off = off, pm = pm, truth = truth, lfcT = lfcT, lfc_ck = lfc_ck, cond = cond, BE = BE) }
task_cells <- function(st, ci, t) {
  n <- SUB_N[t]; p <- SUB_PARENT[t]
  set.seed(st$seed * 1000L + (ci - 1L) * 50L + t)
  # the split is fixed, so a type is in for every donor or none
  keep <- if (n >= MIN_CELLS) seq_len(st$nd[ci]) else integer(0)
  dn <- if (length(keep)) paste0(COHORT_NAMES[ci], "_d", keep) else character(0)
  cells <- vector("list", length(keep))
  for (j in seq_along(keep)) { d <- keep[j]
    mu <- setNames(type_mean(st$pm, st$off[ci] + d, p) * 2^(st$BE[[ci]][, p] + if (st$cond[[ci]][d] == "case") st$lfc_ck[, ci] else 0), GENES)
    cells[[j]] <- Matrix::Matrix(sim_cells(mu, n, MIN_PARAMS), sparse = TRUE) }
  list(cells = cells, donors = dn, cond = st$cond[[ci]][keep], n = as.integer(n)) }
