# Step 07: the simulation sweep. One replicate of one configuration per job: the generator (generator.R; splatPop on
# step 06's parameters) makes every cohort's cells, and every simulated cohort goes through the real data's code: step
# 04's pseudobulk, filter_samples, filter_by_expr with the condition and filter_by_prop, limma-voom and the merged fit
# (de_core.py, without plots), then step 05's twelve methods and the merged analysis (meta_core.py). Scoring
# (score_type): per method and cell type, genes split by true class (de, cohort_specific, null) and call (BH < 0.05)
# over three universes: the main one, the genes tested by at least one method, the merged analysis included, every
# method scored over that same set, a gene it did not test counting as not declared DE and genes no method tested left
# out; every simulated gene; the genes tested by every method.
# STAGE (default all):
#   all          one replicate in one job
#   pseudobulk   generation and pseudobulk; with COHORT_ARRAY=1 one cohort of one replicate per job (array task i:
#                replicate (i - 1) // K + 1, cohort (i - 1) % K + 1); every task (cohort x type) is seeded by replicate,
#                cohort and type in task_cells, so the cohorts made in separate jobs are those of the whole replicate
#   fits         per-cohort and merged fits of one replicate, after all of its cohorts' pseudobulk jobs
#   score        methods and scoring of one replicate, after its fits
#   from_pseudobulk   fits, methods and scoring of one replicate from the files SAVE_PSEUDOBULK wrote, read from
#                PSEUDOBULK_DIR; neither generator.R nor step 06's parameters are read (the test data)
#   merge        every replicate's shard of OUT_TAG: N_REPLICATES distinct replicates required (N_REPLICATES=5 merges a
#                pilot of replicates 1-5); MCC of DE against null per method and replicate over the main universe (0
#                when a method calls nothing), its mean over replicates and the SE
# The stages pass their results through stages/<OUT_TAG>/replicate<k>/ (h5ad and pickles), so the numbers are those of
# STAGE=all. The replicate is the array task (SLURM_ARRAY_TASK_ID), seeded 40000 + replicate. The configuration is read
# from the environment by generator.R (K_COHORTS, DONORS_PER_COHORT, CASES_PER_COHORT, CASE_PROPORTIONS, TOTAL_CELLS,
# DEPTH, TAU, BATCH_SD, DE_FRAC, COHORT_SPECIFIC_PROPORTION, TARGET_LFC, SIMILARITY_SCALE), plus N_REPLICATES [30],
# OUT_TAG and SIM_DIR [simulation] here; CASE_PROPORTION_ORDERS=<file under pipeline_py/> sets CASE_PROPORTIONS per
# replicate from that file.
# SAVE_PSEUDOBULK=<folder> (STAGE all or pseudobulk, all cohorts): also writes the replicate's pseudobulk profiles, as
# they enter the fits, to <folder>/<tag>_replicate<replicate>/: pb_<cohort>.h5ad (gzip; every cell type, with the
# donor, cohort and condition of each profile), truth.tsv.gz (each gene's true class: de, cohort_specific, null) and
# replicate.json (seed, configuration, cohorts, cell types). Generation is unchanged: the files are written after it.
# SIM_OUT=<folder>: where the shard and timing files go, in place of
# $PIPELINE_OUT/py/joint/<ATLAS_RUN>/07_simulation/<SIM_DIR>. ATLAS_RUN is the folder of step 02's output, default
# 02_integration.
# Usage: STAGE=<stage> SLURM_ARRAY_TASK_ID=<replicate> python 07_simulation.py   (after step 06);
#        slurm/submit_simulation.sh submits a sweep
#        One replicate of a configuration, from the repository root, OUT_TAG being its tag after an underscore:
#        env $(awk -F'\t' '$1 == "cs25" {print $2}' pipeline_py/inputs/configurations.tsv) OUT_TAG=_cs25 STAGE=all \
#            SLURM_ARRAY_TASK_ID=1 bash pipeline_py/run.sh 07_simulation.py
# Input: $PIPELINE_OUT/py/joint/<ATLAS_RUN>/06_simulation_parameters/ (generator.R's SIM_PARAMS_DIR); with STAGE=fits,
#        score or merge, the files of the earlier stages; with STAGE=from_pseudobulk, PSEUDOBULK_DIR
# Output: $PIPELINE_OUT/py/joint/<ATLAS_RUN>/07_simulation/<SIM_DIR>/sim_results_kcohort<OUT_TAG>_sh<replicate>.tsv,
#         timing<OUT_TAG>_sh<replicate>[_<stage>[_c<cohort>]].tsv (seconds per stage, peak memory of the job's
#         processes); with STAGE=merge, sim_results_kcohort<OUT_TAG>.tsv and mcc_kcohort<OUT_TAG>.tsv. The shards and
#         the merged results carry a column universe (tested_by_any, the main one; all_genes; tested_by_all)
import faulthandler
import multiprocessing as mp
import os
import threading
import time
from concurrent.futures import ProcessPoolExecutor

from pathlib import Path

import numpy as np
import pandas as pd

from config import OUT_ROOT, PIPELINE_DIR, from_r, log

RUN = OUT_ROOT / "joint" / os.environ.get("ATLAS_RUN", "02_integration")
GENERATOR = PIPELINE_DIR / "lib" / "generator.R"
CASE = "SLE"


class TreeMemory:
    """Peak RSS of this process and all its children, summed, sampled every 2 s: /usr/bin/time -v reports only the
    largest single process, and the workers are separate processes."""
    def __init__(self):
        import psutil
        self.p = psutil.Process(); self.peak = 0; self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        import psutil
        while not self._stop.is_set():
            try:
                tot = self.p.memory_info().rss + sum(c.memory_info().rss for c in self.p.children(recursive=True))
                self.peak = max(self.peak, tot)
            except psutil.Error:  # a child can end between listing and reading
                pass
            self._stop.wait(2)

    def stop(self):
        """Take a last reading and end the sampling thread: R is not thread-safe, and from here on the job calls R
        from the main thread only, so no other thread of this process may be alive."""
        import psutil
        try:
            tot = self.p.memory_info().rss + sum(c.memory_info().rss for c in self.p.children(recursive=True))
            self.peak = max(self.peak, tot)
        except psutil.Error:
            pass
        self._stop.set()
        self._thread.join(timeout=10)


# --- workers: one embedded R each, with generator.R sourced once ---
_ro = None
DONORS_PER_CHUNK = 50  # donors pseudobulked at a time, to bound memory at 400 donors per cohort; decoupler's sums
                       # per donor do not depend on the chunking


def init(gen_r, env):
    global _ro
    faulthandler.enable()   # a worker's segfault prints its Python stack
    os.environ.update(env)  # one thread for R's and NumPy's maths, set before either loads
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)
    import rpy2.robjects as ro
    ro.r(f'source("{gen_r}")')
    _ro = ro


def _sparse(expr):  # an R dgCMatrix (genes x cells) as scipy CSR (cells x genes)
    import scipy.sparse as sp
    ro = _ro
    ro.r(f"M_ <- as({expr}, 'CsparseMatrix')")
    i = from_r(ro.r("M_@i"), dtype=np.int32); p = from_r(ro.r("M_@p"), dtype=np.int64)
    x = from_r(ro.r("M_@x"), dtype=np.float32); d = [int(v) for v in ro.r("M_@Dim")]
    return sp.csc_matrix((x, i, p), shape=(d[0], d[1])).T.tocsr()


def task(seed, ci, t, case):
    """Pseudobulk of cohort ci's cells in cell type t of the replicate with this seed; None if no cells."""
    import anndata as ad
    import de_core
    ro = _ro
    ro.r(f"if (!exists('ST_') || ST_$seed != {seed}L) ST_ <- replicate_setup({seed}L)")
    ro.r(f"TC_ <- task_cells(ST_, {ci}L, {t}L)")
    nd = int(ro.r("length(TC_$cells)")[0])
    if nd == 0:
        return None
    genes = from_r(ro.r("GENES"), dtype=str)
    donors = from_r(ro.r("TC_$donors"), dtype=str); cond = from_r(ro.r("TC_$cond"), dtype=str)
    n = int(ro.r("TC_$n")[0]); cohort = str(ro.r(f"COHORT_NAMES[{ci}]")[0]); ctype = str(ro.r(f"TYPES[{t}]")[0])
    parts = []
    for a in range(0, nd, DONORS_PER_CHUNK):
        b = min(nd, a + DONORS_PER_CHUNK)
        X = _sparse(f"do.call(cbind, TC_$cells[{a + 1}:{b}])")
        # sex and batch are constants, so de_core's design reduces to ~ condition (terms with one level are dropped)
        obs = pd.DataFrame({"donor_id": np.repeat(donors[a:b], n), "cell_type": ctype, "dataset": cohort, "batch": cohort,
                            "sex": "female", "condition": np.repeat(np.where(cond[a:b] == "case", case, "control"), n)})
        obs.index = [f"{cohort}_{ctype}_c{k}" for k in range(a * n, b * n)]
        adata = ad.AnnData(obs=obs, var=pd.DataFrame(index=genes))
        adata.layers["counts"] = X
        parts.append(de_core.pseudobulk(adata))
    ro.r("rm(TC_, M_); invisible(gc(verbose = FALSE))")
    return ad.concat(parts, merge="same") if len(parts) > 1 else parts[0]


# The simulation's scoring of one cell type of one replicate: each method's calls against the truth, as
# true_class x detected counts, over three gene universes.
#   tested_by_any  (the main universe) the genes tested by at least one method, the merged analysis included;
#                  every method is scored over that same set, a gene in it that a method did not test or did not call
#                  counting as not declared DE for that method; genes no method tested are left out
#   all_genes      every simulated gene
#   tested_by_all  the genes tested by every method
# Tested: the method gave the gene a p-value; called: its BH-adjusted p is below PADJ.
TRUE_LV, DET_LV = ["de", "cohort_specific", "null"], ["DE", "none"]
UNIVERSES = ("tested_by_any", "all_genes", "tested_by_all")


def confusion(truth, genes, called):
    """true_class x detected counts over `genes` (an index of truth), a gene in `called` declared DE."""
    t = truth.reindex(genes)
    tc = pd.Categorical(t.to_numpy(), categories=TRUE_LV)
    det = pd.Categorical(np.where(t.index.isin(list(called)), "DE", "none"), categories=DET_LV)
    cf = pd.crosstab(tc, det, dropna=False).reindex(index=TRUE_LV, columns=DET_LV, fill_value=0)
    cf = cf.stack().rename("Freq").reset_index()
    cf.columns = ["true_class", "detected", "Freq"]
    return cf


def score_type(truth, tested, called, methods):
    """truth: the class of every simulated gene (index the genes); tested, called: {method: set of genes} for the
    methods that ran on this cell type (a method absent from them tested nothing); methods: every method of the
    replicate. Returns the counts of every method under each universe, with columns universe and method."""
    sets = [set(tested.get(m, ())) for m in methods]
    universes = {"tested_by_any": set().union(*sets), "all_genes": set(truth.index),
                 "tested_by_all": set.intersection(*sets) if sets else set()}
    rows = []
    for u in UNIVERSES:
        genes = truth.index[truth.index.isin(list(universes[u]))]
        for m in methods:
            rows.append(confusion(truth, genes, set(called.get(m, ())) & universes[u]).assign(universe=u, method=m))
    return pd.concat(rows, ignore_index=True)


def mcc_de(d):
    """MCC of DE against null from a true_class x detected count table. Cohort-specific genes are negatives with the
    nulls; 0 when a margin is empty, which here means the method made no call."""
    N = d.Freq.sum()
    tp = d.Freq[(d.true_class == "de") & (d.detected == "DE")].sum()
    fn = d.Freq[d.true_class == "de"].sum() - tp
    fp = d.Freq[d.detected == "DE"].sum() - tp
    tn = N - tp - fn - fp
    den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return 0.0 if den <= 0 else (float(tp) * tn - float(fp) * fn) / den


def merge(out, tag, n_replicates):
    import re
    fr = sorted(f for f in os.listdir(out) if re.fullmatch(rf"sim_results_kcohort{re.escape(tag)}_sh[0-9]+\.tsv", f))
    if not fr:
        raise SystemExit(f"merge: no shards for OUT_TAG='{tag}' in {out}")
    res = pd.concat([pd.read_csv(out / f, sep="\t", keep_default_na=False) for f in fr], ignore_index=True)
    nrep = res.replicate.nunique()
    if nrep != n_replicates:  # a missing or half-written shard must not pass as a complete run
        raise SystemExit(f"merge: got {nrep} distinct replicates from {len(fr)} shards, expected N_REPLICATES={n_replicates}")
    res.to_csv(out / f"sim_results_kcohort{tag}.tsv", sep="\t", index=False)
    # the summary is over the main universe, the genes tested by at least one method (score_type); the shards keep
    # all three
    main = res[res.universe == "tested_by_any"]
    per = main.groupby(["method", "replicate"]).apply(mcc_de, include_groups=False).rename("mcc").reset_index()
    rows = []
    for m, d in per.groupby("method"):
        v = d.mcc[np.isfinite(d.mcc)]
        rows.append(dict(method=m, mcc_de=round(v.mean(), 4) if len(v) else np.nan,
                         mcc_de_se=round(v.std(ddof=1) / np.sqrt(len(v)), 4) if len(v) > 1 else np.nan,
                         replicates_defined=len(v), replicates=len(d)))
    pd.DataFrame(rows).to_csv(out / f"mcc_kcohort{tag}.tsv", sep="\t", index=False, na_rep="NA")
    log(f"merged {len(fr)} shards -> {nrep} replicates for tag '{tag}'; wrote sim_results_kcohort{tag}.tsv and mcc_kcohort{tag}.tsv -> {out}")


CONFIG_VARS = ("K_COHORTS", "DONORS_PER_COHORT", "CASES_PER_COHORT", "CASE_PROPORTIONS", "TOTAL_CELLS", "DEPTH", "TAU",
               "BATCH_SD", "DE_FRAC", "COHORT_SPECIFIC_PROPORTION", "TARGET_LFC", "SIMILARITY_SCALE")


def save_pseudobulk(folder, tag, rk, seed, pb_cohort, truth, cohorts, all_types, n_types, total_cells):
    """One replicate's pseudobulk profiles, truth and configuration, in formats any Python or R can read (h5ad, tsv,
    json), so that its fits, methods and scoring can be run again without the generator (STAGE=from_pseudobulk)."""
    import json
    d = folder / f"{tag.lstrip('_') or 'base'}_replicate{rk}"
    d.mkdir(parents=True, exist_ok=True)
    for ci, a in sorted(pb_cohort.items()):
        a.write_h5ad(d / f"pb_{cohorts[ci - 1]}.h5ad", compression="gzip")
    pd.DataFrame({"gene": truth.index.astype(str), "true_class": truth.astype(str).values}).to_csv(
        d / "truth.tsv.gz", sep="\t", index=False)
    json.dump(dict(tag=tag, replicate=rk, seed=seed, cohorts=list(cohorts), cohorts_with_profiles=[cohorts[ci - 1] for ci in sorted(pb_cohort)],
                   cell_types=list(all_types), n_types=n_types, total_cells=total_cells,
                   configuration={v: os.environ[v] for v in CONFIG_VARS if os.environ.get(v)}),
              open(d / "replicate.json", "w"), indent=1)
    log(f"saved the pseudobulk profiles of {len(pb_cohort)} cohorts and the truth of {len(truth)} genes -> {d}")


def load_pseudobulk(d):
    """The files save_pseudobulk wrote: (replicate.json as a dict, {cohort index: AnnData}, truth as a Series)."""
    import json
    import anndata as ad
    meta = json.load(open(d / "replicate.json"))
    pb = {meta["cohorts"].index(c) + 1: ad.read_h5ad(d / f"pb_{c}.h5ad") for c in meta["cohorts_with_profiles"]}
    t = pd.read_csv(d / "truth.tsv.gz", sep="\t", dtype=str, keep_default_na=False)
    return meta, pb, pd.Series(t.true_class.values, index=t.gene.values)


def replicate_of(STAGE, K, N_REPLICATES, out, OUT_TAG):
    """The replicate (array task), the cohort of a per-cohort job, the cohorts this job makes, its stage folder and
    seed."""
    if not os.environ.get("SLURM_ARRAY_TASK_ID"):
        raise SystemExit("SLURM_ARRAY_TASK_ID (the replicate) is not set")
    i = int(os.environ["SLURM_ARRAY_TASK_ID"])
    COHORT = None
    if os.environ.get("COHORT_ARRAY") == "1":
        if STAGE != "pseudobulk":
            raise SystemExit("COHORT_ARRAY=1 only with STAGE=pseudobulk")
        rk = (i - 1) // K + 1; COHORT = (i - 1) % K + 1
    else:
        rk = i
    if not 1 <= rk <= N_REPLICATES:
        raise SystemExit(f"replicate {rk} outside 1-{N_REPLICATES}")
    MY_COHORTS = [COHORT] if COHORT is not None else list(range(1, K + 1))
    return rk, COHORT, MY_COHORTS, out / "stages" / (OUT_TAG or "_") / f"replicate{rk}", 40000 + rk


def main():
    faulthandler.enable()   # a segfault inside an embedded R call prints the Python stack that reached it
    SIM_DIR = os.environ.get("SIM_DIR", "") or "simulation"
    out = Path(os.environ["SIM_OUT"]) if os.environ.get("SIM_OUT") else RUN / "07_simulation" / SIM_DIR
    out.mkdir(parents=True, exist_ok=True)
    OUT_TAG = os.environ.get("OUT_TAG", ""); N_REPLICATES = int(os.environ.get("N_REPLICATES", "30"))
    STAGE = os.environ.get("STAGE", "all")
    if STAGE not in ("all", "pseudobulk", "fits", "score", "merge", "from_pseudobulk"):
        raise SystemExit(f"STAGE={STAGE}: expected all, pseudobulk, fits, score, merge or from_pseudobulk")
    if STAGE == "merge":
        merge(out, OUT_TAG, N_REPLICATES)
        log("done")
        return
    SAVE = Path(os.environ["SAVE_PSEUDOBULK"]) if os.environ.get("SAVE_PSEUDOBULK") else None
    if STAGE == "from_pseudobulk":  # one saved replicate: no generator, no step 06 parameters
        if not os.environ.get("PSEUDOBULK_DIR"):
            raise SystemExit("STAGE=from_pseudobulk needs PSEUDOBULK_DIR, a folder SAVE_PSEUDOBULK wrote")
        import rpy2.robjects as ro  # noqa: F401  (R for the fits and the methods)
        import de_core
        import meta_core
        saved, pb_cohort, truth = load_pseudobulk(Path(os.environ["PSEUDOBULK_DIR"]))
        COHORTS = saved["cohorts"]; K = len(COHORTS); ALL_TYPES = saved["cell_types"]; NSUB = len(ALL_TYPES)
        N_TYPES = saved["n_types"]; TOTAL_CELLS = saved["total_cells"]; PADJ = meta_core.PADJ
        OUT_TAG = saved["tag"]; rk = saved["replicate"]; COHORT = None; MY_COHORTS = list(range(1, K + 1))
        log(f"replicate {rk} of {OUT_TAG.lstrip('_')} from {os.environ['PSEUDOBULK_DIR']}: {K} cohorts, {NSUB} cell types, "
            f"stage {STAGE}")
        sd = None; seed = saved["seed"]
    else:
        # CASE_PROPORTION_ORDERS: the cohort-size imbalance configurations take each replicate's order of case
        # proportions from this file (inputs/case_proportion_orders.tsv), one row per replicate, as CASE_PROPORTIONS for
        # generator.R, set before it is sourced so the workers, spawned with this environment, draw the same cohorts
        if os.environ.get("CASE_PROPORTION_ORDERS"):
            if (os.environ.get("COHORT_ARRAY") == "1" or os.environ.get("CASES_PER_COHORT")
                    or os.environ.get("CASE_PROPORTIONS")):
                raise SystemExit("CASE_PROPORTION_ORDERS sets CASE_PROPORTIONS per replicate: not with COHORT_ARRAY, "
                                 "CASES_PER_COHORT or CASE_PROPORTIONS")
            if not os.environ.get("SLURM_ARRAY_TASK_ID"):
                raise SystemExit("SLURM_ARRAY_TASK_ID (the replicate) is not set")
            orders = pd.read_csv(PIPELINE_DIR / os.environ["CASE_PROPORTION_ORDERS"], sep="\t", comment="#", dtype=str)
            row = orders[orders["replicate"] == os.environ["SLURM_ARRAY_TASK_ID"]]
            if len(row) != 1:
                raise SystemExit(f"{os.environ['CASE_PROPORTION_ORDERS']}: no single row for replicate "
                                 f"{os.environ['SLURM_ARRAY_TASK_ID']}")
            os.environ["CASE_PROPORTIONS"] = "/".join(row.iloc[0].drop("replicate"))
            log(f"case proportions of replicate {os.environ['SLURM_ARRAY_TASK_ID']} from "
                f"{os.environ['CASE_PROPORTION_ORDERS']}: {os.environ['CASE_PROPORTIONS']}")
        os.environ["SIM_PARAMS_DIR"] = str(RUN / "06_simulation_parameters")  # generator.R's inputs
        import rpy2.robjects as ro  # after the environment above
        ro.r(f'source("{GENERATOR}")')
        import de_core
        import meta_core

        K = int(ro.r("K_COHORTS")[0]); COHORTS = list(ro.r("COHORT_NAMES")); NSUB = int(ro.r("length(SUB_PARENT)")[0])
        N_TYPES = int(ro.r("N_TYPES")[0]); TOTAL_CELLS = int(ro.r("TOTAL_CELLS")[0]); PADJ = meta_core.PADJ
        ALL_TYPES = [str(x) for x in ro.r("TYPES")]  # every simulated cell type of the replicate
    if STAGE != "from_pseudobulk":
        rk, COHORT, MY_COHORTS, sd, seed = replicate_of(STAGE, K, N_REPLICATES, out, OUT_TAG)
        if SAVE is not None and (STAGE not in ("all", "pseudobulk") or COHORT is not None):
            raise SystemExit("SAVE_PSEUDOBULK needs STAGE all or pseudobulk with every cohort in the job")
        log(f"simulation replicate {rk} of {N_REPLICATES}: {K} cohorts, {NSUB} cell types, {len(os.sched_getaffinity(0))} "
            f"CPUs, stage {STAGE}" + (f", cohort {COHORT}" if COHORT else "") + f"; generator {GENERATOR}")
    ncpu = len(os.sched_getaffinity(0))
    mem = TreeMemory()
    t0 = time.time()
    # --- generation and pseudobulk ---
    if STAGE in ("all", "pseudobulk"):
        wenv = dict(os.environ)
        for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RCPP_PARALLEL_NUM_THREADS"]:
            wenv[v] = "1"
        pool_exec = ProcessPoolExecutor(max_workers=ncpu, mp_context=mp.get_context("spawn"), initializer=init,
                                        initargs=(str(GENERATOR), wenv))
        if 1 in MY_COHORTS:  # the replicate's truth, the same in every cohort's job: made where it is used or written
            ro.r(f"STM_ <- replicate_setup({seed}L)")
            truth = pd.Series(list(ro.r("STM_$truth")), index=list(ro.r("names(STM_$truth)")))
        futs = {(ci, t): pool_exec.submit(task, seed, ci, t, CASE) for ci in MY_COHORTS for t in range(1, NSUB + 1)}
        pbs = {key: f.result() for key, f in futs.items()}
        pool_exec.shutdown()
        import anndata as ad
        pb_cohort = {}
        for ci in MY_COHORTS:
            parts = [pbs[(ci, t)] for t in range(1, NSUB + 1) if pbs[(ci, t)] is not None]
            if parts:
                pb_cohort[ci] = ad.concat(parts, merge="same")
        del pbs
        if SAVE is not None:  # after generation and pseudobulk, which it does not touch
            save_pseudobulk(SAVE, OUT_TAG, rk, seed, pb_cohort, truth, COHORTS, ALL_TYPES, N_TYPES, TOTAL_CELLS)
        if STAGE == "pseudobulk":
            sd.mkdir(parents=True, exist_ok=True)
            if 1 in MY_COHORTS:
                truth.to_pickle(sd / "truth.pkl")
            for ci in MY_COHORTS:
                if ci in pb_cohort:
                    pb_cohort[ci].write_h5ad(sd / f"pb_{ci}.h5ad")
                (sd / f"pseudobulk_{ci}.done").touch()
    mem.stop()  # the peak is reached in generation and pseudobulk; nothing else may run beside R
    t1 = time.time()
    # --- per-cohort and merged fits ---
    n_fits = 0
    if STAGE in ("all", "fits", "from_pseudobulk"):
        if STAGE == "fits":
            import anndata as ad
            missing = [ci for ci in range(1, K + 1) if not (sd / f"pseudobulk_{ci}.done").exists()]
            if missing:
                raise SystemExit(f"replicate {rk}: no finished pseudobulk stage for cohorts {missing} in {sd}")
            pb_cohort = {ci: ad.read_h5ad(sd / f"pb_{ci}.h5ad") for ci in range(1, K + 1) if (sd / f"pb_{ci}.h5ad").exists()}
        fits, profiles, kept, res = [], [], {}, []
        for ci, adata_pb in sorted(pb_cohort.items()):
            r = de_core.cohort_fits(adata_pb, COHORTS[ci - 1], CASE, None, fits, profiles, kept)
            if r is not None:
                res.append(r)
        del pb_cohort
        de = pd.concat(res) if res else pd.DataFrame()
        merged = de_core.merged_fits(profiles, kept, COHORTS, CASE, None, fits) if profiles else None
        n_fits = sum(f.get("status") == "fitted" for f in fits)
        if STAGE == "fits":
            pd.to_pickle(dict(de=de, merged=merged, n_fits=n_fits), sd / "fits.pkl")
            (sd / "fits.done").touch()
    t2 = time.time()
    # --- methods and scoring ---
    combined, rows, done_types, methods, ran = 0, [], [], [], {}
    if STAGE in ("all", "score", "from_pseudobulk"):
        alive = [t.name for t in threading.enumerate() if t is not threading.main_thread()]
        if alive:
            raise SystemExit("the methods stage calls R, which is not thread-safe, but these threads are still "
                             f"alive: {', '.join(alive)}")
        if STAGE == "score":
            if not (sd / "fits.done").exists():
                raise SystemExit(f"replicate {rk}: no finished fits stage in {sd}")
            truth = pd.read_pickle(sd / "truth.pkl"); f_ = pd.read_pickle(sd / "fits.pkl")
            de, merged, n_fits = f_["de"], f_["merged"], f_["n_fits"]
        for ctype, d in (de.groupby("cell_type") if len(de) else []):
            # named before the call, not after: a crash inside the methods then says which cell type reached it
            log(f"  combining {ctype}: {d.dataset.nunique()} cohorts, {d.variable.nunique()} genes, "
                f"{int(d.p_value.notna().sum())} cohort-gene pairs with a p-value")
            c = meta_core.combine(ctype, d, merged, COHORTS)  # None when fitted in fewer than two cohorts
            if c is None:
                continue
            r, present, scored, _ = c
            combined += 1; done_types.append(ctype); methods = methods or list(dict.fromkeys(r.method))
            # each method's genes tested (a p-value) and called (its own BH below PADJ), for score_type
            ran[ctype] = ({m: set(x.variable[x.p_value.notna()]) for m, x in r.groupby("method", sort=False)},
                          {m: set(x.variable[x.adj_p_value < PADJ]) for m, x in r.groupby("method", sort=False)})
        if combined == 0:
            raise SystemExit(f"replicate {rk}: no cell type could be combined")
        # scored over three universes (score_type): the main one, the genes tested by at least one method, the merged
        # analysis included; every simulated gene; the genes tested by every method. A cell type the methods did not
        # combine (fitted in fewer than two cohorts, no shared gene, or fitted nowhere) enters through the merged
        # analysis alone, with the genes its own fit tested there and its own BH, if any
        for ctype in ALL_TYPES:
            if ctype in ran:
                tested, called = ran[ctype]
            else:
                pl = merged[(merged.cell_type == ctype) & merged.p_value.notna()] if merged is not None and len(merged) else None
                if pl is not None and len(pl):
                    q = meta_core.bh(pl.p_value.to_numpy(float))
                    tested, called = {"merged": set(pl.variable)}, {"merged": set(pl.variable[q < PADJ])}
                else:
                    tested, called = {}, {}
                log(f"  {ctype}: not combined; {len(tested.get('merged', ()))} genes tested by the merged analysis alone")
            rows.append(score_type(truth, tested, called, methods).assign(type=ctype, replicate=rk))
        pd.concat(rows).to_csv(out / f"sim_results_kcohort{OUT_TAG}_sh{rk}.tsv", sep="\t", index=False)
        log(f"wrote sim_results_kcohort{OUT_TAG}_sh{rk}.tsv -> {out}")
    t3 = time.time()
    log(f"replicate {rk}, stage {STAGE}" + (f", cohort {COHORT}" if COHORT else "") + f": {combined}/{NSUB} cell types combined; "
        f"generation and pseudobulk {t1 - t0:.0f} s, DE {t2 - t1:.0f} s, methods and scoring {t3 - t2:.0f} s; "
        f"peak memory of the job's processes {mem.peak / 2**30:.1f} GiB")
    suffix = ("" if STAGE == "all" else f"_{STAGE}") + (f"_c{COHORT}" if COHORT else "")
    pd.DataFrame([dict(replicate=rk, stage=STAGE, cohort=COHORT or "all", generate_and_pseudobulk_s=round(t1 - t0),
                       de_s=round(t2 - t1), methods_and_scoring_s=round(t3 - t2), cell_types_combined=combined,
                       fits=n_fits, peak_rss_tree_gib=round(mem.peak / 2**30, 2))]).to_csv(
        out / f"timing{OUT_TAG}_sh{rk}{suffix}.tsv", sep="\t", index=False)
    log("done")


if __name__ == "__main__":  # spawned workers import this file again
    main()
