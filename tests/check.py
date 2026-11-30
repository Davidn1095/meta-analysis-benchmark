"""The test data's checks: the values the test recomputes from the saved pseudobulk profiles, compared
with the paper's, in expected/.
  simulation   per level of the case-control imbalance (cp50, the base cs25, cp70, cp80; replicate 1 of each) and per
               method: MCC, sensitivity and precision under HS_A (positives: the genes DE in every cohort), from step
               07's counts summed over the cell types, over the genes tested by at least one method (step 07's main
               universe, as Figure 2)
  lupus        the interferon-alpha genes each method calls in each cell type (Figure 3) and the mean over method pairs
               of the Spearman correlation of the ranked lists and of the Jaccard index of the significant sets (Figure 4)
Usage (inside the container, through run.sh): python tests/check.py <simulation|lupus|all> <test output folder>
       [levels]; exits 1 if any value is outside its tolerance. TOL (default 0.001) is the absolute tolerance on MCC,
       sensitivity, precision and the mean agreements; interferon counts must match exactly."""
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
# pipeline_py/ (config and the steps): PIPELINE_DIR, which run.sh sets to the copy it runs, else the one beside tests/
PIPELINE = Path(os.environ.get("PIPELINE_DIR") or HERE.parent / "pipeline_py")
sys.path.insert(0, str(PIPELINE))
LEVELS = ["cp50", "cs25", "cp70", "cp80"]
TOL = float(os.environ.get("TOL", "0.001"))


def sim_metrics(shard):
    """MCC, sensitivity and precision per method from one replicate's step 07 counts (HS_A, main universe)."""
    d = pd.read_csv(shard, sep="\t", keep_default_na=False)
    d = d[d.universe == "tested_by_any"]
    rows = []
    for m, x in d.groupby("method"):
        n = x.Freq.sum()
        pos = x.true_class == "de"; call = x.detected == "DE"
        tp = int(x.Freq[pos & call].sum()); fn = int(x.Freq[pos].sum()) - tp
        fp = int(x.Freq[call].sum()) - tp; tn = int(n) - tp - fn - fp
        den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        rows.append(dict(method="Merged" if m == "merged" else m, tp=tp, fp=fp, fn=fn, tn=tn,
                         mcc=0.0 if den <= 0 else (float(tp) * tn - float(fp) * fn) / den,
                         sensitivity=tp / (tp + fn) if tp + fn else 0.0, precision=tp / (tp + fp) if tp + fp else 0.0))
    return pd.DataFrame(rows)


def step08():
    spec = importlib.util.spec_from_file_location("step08", PIPELINE / "08_tables_figures.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def lupus_metrics(methods_file):
    """Interferon counts per method and cell type, and the mean pairwise Spearman and Jaccard, as step 08 computes
    them for Figures 3 and 4, from step 05's methods.tsv.gz."""
    s8 = step08()
    s8.METHODS_FILE = Path(methods_file)
    app = s8.application(s8.read_methods())
    counts = app["counts"][["cell_type", "method", "n_sig"]].sort_values(["cell_type", "method"]).reset_index(drop=True)
    iu = np.triu_indices(len(app["spearman"]), 1)
    agree = pd.DataFrame([dict(statistic="mean_spearman", value=float(app["spearman"].to_numpy()[iu].mean())),
                          dict(statistic="mean_jaccard", value=float(app["jaccard"].to_numpy()[iu].mean()))])
    return counts, agree


def compare(name, got, want, keys, cols, tol):
    m = want.merge(got, on=keys, how="outer", suffixes=("_expected", "_test"), indicator=True)
    bad = m[m._merge != "both"]
    for c in cols:
        diff = (m[f"{c}_test"] - m[f"{c}_expected"]).abs()
        m[f"{c}_diff"] = diff
        bad = pd.concat([bad, m[(m._merge == "both") & ~(diff <= tol)]])
    worst = max(float(m[f"{c}_diff"].max()) for c in cols)
    ok = len(bad) == 0
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {len(m)} values, largest difference {worst:.3g} (tolerance {tol:g})")
    if not ok:
        print(bad.drop(columns="_merge").drop_duplicates().to_string(index=False))
    return ok


def main():
    part, out = sys.argv[1], Path(sys.argv[2])
    levels = sys.argv[3:] or LEVELS
    ok = True
    if part in ("simulation", "all"):
        want = pd.read_csv(HERE / "expected" / "simulation_expected.tsv", sep="\t")
        for lv in levels:
            got = sim_metrics(out / "simulation" / f"sim_results_kcohort_{lv}_sh1.tsv")
            ok &= compare(f"simulation {lv}", got, want[want.level == lv].drop(columns="level"), ["method"],
                          ["mcc", "sensitivity", "precision"], TOL)
    if part in ("lupus", "all"):
        counts, agree = lupus_metrics(out / "py" / "joint" / "02_integration" / "05_meta_methods" / "methods.tsv.gz")
        ok &= compare("lupus interferon counts", counts,
                      pd.read_csv(HERE / "expected" / "lupus_ifn_counts_expected.tsv", sep="\t"),
                      ["cell_type", "method"], ["n_sig"], 0)
        ok &= compare("lupus mean agreement", agree, pd.read_csv(HERE / "expected" / "lupus_agreement_expected.tsv", sep="\t"),
                      ["statistic"], ["value"], TOL)
    print("ALL PASS" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
