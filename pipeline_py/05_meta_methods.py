# Step 05: the twelve meta-analysis methods and the merged analysis on the lupus cohorts.
# Each method is its authors' published R implementation, called through rpy2 from meta_core.py; SR and PR are
# MetaDE's, on the genes tested in every cohort.
# Per cell type fitted in at least two cohorts, from step 04's per-cohort limma-voom results:
#   - a gene is tested in a cohort when limma returned a p-value for it; it is scored when tested in at least two
#     cohorts, and enters every method from every cohort that tested it, except SR and PR, which take only
#     the genes tested in every cohort;
#   - FEM and REM take Hedges' g' and its variance; the p-value methods and SR and PR the one-sided p of
#     the moderated t on df.total, P(T > t), up, and its own lower tail P(T < t), down, never 1 - p;
#   - wStouffer's weight is the square root of the cohort's donors in the cell type after filter_samples;
#   - the merged analysis ("merged") is step 04's merged limma-voom fit, with its own gene filters, its
#     unadjusted P.Value with the sign of its logFC; scored on the same genes as every method, a scored gene it did not
#     test counting as not declared DE.
# A gene is significant at BH-adjusted p < 0.05, adjusted within each method and cell type over the scored genes.
# Usage: python 05_meta_methods.py   (after step 04)
#   PIPELINE_OUT: the output root; ATLAS_RUN: the folder of step 02's output, default 02_integration; DE_DIR and
#   METHODS_DIR: the folders of step 04's and this step's output, default 04_percohort_de and 05_meta_methods
# Input: $PIPELINE_OUT/py/joint/<ATLAS_RUN>/<DE_DIR>/de_<cohort>.tsv.gz, de_merged.tsv.gz
# Output: $PIPELINE_OUT/py/joint/<ATLAS_RUN>/<METHODS_DIR>/
#   methods.tsv.gz   method, cell_type, variable, k (cohorts that tested the gene), cohorts, direction, stat (the
#                    method's statistic as its package returns it; the moderated t for merged), p_value, log_p
#                    (natural log of p, for ranking; from the statistic for FEM, REM and Fisher), adj_p_value, for the
#                    twelve methods and the merged analysis ("merged")
#   summary.tsv      per method and cell type: genes scored and significant
import os

import pandas as pd

from config import DATASETS, OUT_ROOT, log
import meta_core  # the per-cell-type combine, shared with the simulation
import rpy2.robjects as ro

run = OUT_ROOT / "joint" / os.environ.get("ATLAS_RUN", "02_integration")
inp = run / os.environ.get("DE_DIR", "04_percohort_de")         # DE_DIR and METHODS_DIR name other folders, so a
out = run / os.environ.get("METHODS_DIR", "05_meta_methods")      # rerun can keep an earlier run's outputs
out.mkdir(parents=True, exist_ok=True)
PADJ = meta_core.PADJ
log("R: MetaDE " + ro.r("as.character(packageVersion('MetaDE'))")[0] + ", metap " + ro.r("as.character(packageVersion('metap'))")[0]
    + ", AWFisher " + ro.r("as.character(packageVersion('AWFisher'))")[0])

cohorts = list(DATASETS["dataset"])
de = pd.concat([pd.read_csv(inp / f"de_{d}.tsv.gz", sep="\t") for d in cohorts])
merged = pd.read_csv(inp / "de_merged.tsv.gz", sep="\t")

res, summ = [], []
for cell_type, d in de.groupby("cell_type"):
    c = meta_core.combine(cell_type, d, merged, cohorts)
    if c is None:
        continue
    r, present, scored, Z = c
    res.append(r)
    for m, x in r.groupby("method"):
        summ.append(dict(cell_type=cell_type, method=m, cohorts=len(present), genes_scored=len(x),
                         p_missing=int(x.p_value.isna().sum()), significant=int((x.adj_p_value < PADJ).sum())))
    log(f"{cell_type}: {len(present)} cohorts, {len(scored)} genes tested in at least two of them (of {len(Z)} tested in any); "
        + ", ".join(f"{m} {int((x.adj_p_value < PADJ).sum())}" for m, x in r.groupby("method", sort=False)))
cols = ["method", "cell_type", "variable", "k", "cohorts", "direction", "stat", "p_value", "log_p", "adj_p_value"]
pd.concat(res)[cols].to_csv(out / "methods.tsv.gz", sep="\t", index=False)
s = pd.DataFrame(summ); s.to_csv(out / "summary.tsv", sep="\t", index=False)
log("significant genes summed over cell types:\n" + s.groupby("method").significant.sum().sort_values(ascending=False).to_string())
log("done")
