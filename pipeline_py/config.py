"""Paths, dataset sheet and from_r() (the copy of every result taken from R) for the pipeline (pipeline_py/), which
ports the sc-best-practices notebooks (theislab/single-cell-best-practices, book commit dd6eb86, 2026-10-19).
Copied from the autoimmune atlas, github.com/Davidn1095/sle-sjd-atlas, its pipeline_py/config.py; changes are marked
CHANGED (sc-meta-analysis). Per-library inputs are written by 00_deposited_input.py to $PIPELINE_OUT/input/<dataset>/
(layout in its docstring).
Paths of the installation come from environment variables (listed in run.sh's header), which run.sh takes from
pipeline_py/site.env when that file is present; none has a default, and an unset one stops the step with its name."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def env_path(name, what):
    """The path in environment variable `name`; stops with a message naming it when it is unset or empty."""
    v = os.environ.get(name, "")
    if not v:
        sys.exit(f"set {name}, {what} in the environment or in pipeline_py/site.env (header of pipeline_py/run.sh)")
    return Path(v)


PIPELINE_DIR = Path(__file__).resolve().parent
# the shared code, pipeline_py/lib/ (de_core.py, meta_core.py), importable by name: every step and test imports config
# before it, and config sits beside the steps, so this resolves to lib/ of whichever copy runs (a checkout or run.sh's
# snapshot)
if str(PIPELINE_DIR / "lib") not in sys.path:
    sys.path.insert(1, str(PIPELINE_DIR / "lib"))
REPO = Path(os.environ.get("REPO_ROOT", PIPELINE_DIR.parent))
# CHANGED (sc-meta-analysis): this project's output root, from PIPELINE_OUT
DEV_ROOT = env_path("PIPELINE_OUT", "the folder every step writes to")
INPUT_ROOT = DEV_ROOT / "input"
OUT_ROOT = DEV_ROOT / "py"


def __getattr__(name):
    # REF_DIR, 10x Genomics' GRCh38-2024-A reference, read from the environment only by the steps that use it (00-03)
    if name == "REF_DIR":
        return env_path("REF_DIR", "the folder of 10x Genomics' refdata-gex-GRCh38-2024-A reference")
    raise AttributeError(f"module 'config' has no attribute {name!r}")


DATASETS = pd.read_csv(PIPELINE_DIR / "inputs" / "datasets.tsv", sep="\t", comment="#", dtype=str)

# scDblFinder's default expected doublet rate per 1,000 cells (scDblFinder 1.26.9, dbr.per1k = 0.008), always passed
# explicitly
DBL_RATE_PER_1K = 0.008


def dataset_dir(ds, step):
    return OUT_ROOT / "datasets" / ds / step


def log(*a):
    import datetime
    print(datetime.datetime.now().strftime("[%Y-%m-%d %H:%M:%S]"), *a, flush=True)


# manual labels of clusters left out of steps 04-06 (06 reads the DE tables of 04)
EXCLUDED_LABELS = ("low quality", "platelets", "unassigned")


def excluded_labels(obs, label="cell_type"):
    """Return a mask of the cells whose manual label is in EXCLUDED_LABELS, logging their number per dataset and label."""
    ex = obs[label].isin(EXCLUDED_LABELS)
    n = obs[ex].groupby(["dataset", label], observed=True).size()
    log("cells left out (labels " + ", ".join(EXCLUDED_LABELS) + "): " +
        ("; ".join(f"{d} {lab} {k}" for (d, lab), k in n.items()) if len(n) else "none") + f"; total {int(ex.sum())}")
    return ex


def write_10x_h5(path, X, barcodes, gene_ids, gene_names):
    """Write a genes x cells matrix in the Cell Ranger HDF5 layout. X: cells x genes sparse."""
    import h5py
    import scipy.sparse as sp
    M = sp.csc_matrix(X.T)  # genes x cells, CSC = per-cell columns
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        g = f.create_group("matrix")
        g.create_dataset("data", data=M.data.astype(np.int32), compression="gzip")
        g.create_dataset("indices", data=M.indices.astype(np.int64), compression="gzip")
        g.create_dataset("indptr", data=M.indptr.astype(np.int64))
        g.create_dataset("shape", data=np.array(M.shape, dtype=np.int32))
        g.create_dataset("barcodes", data=np.array(barcodes, dtype="S"))
        ft = g.create_group("features")
        ft.create_dataset("id", data=np.array(gene_ids, dtype="S"))
        ft.create_dataset("name", data=np.array(gene_names, dtype="S"))
        ft.create_dataset("feature_type", data=np.array(["Gene Expression"] * len(gene_ids), dtype="S"))
        ft.create_dataset("genome", data=np.array(["GRCh38"] * len(gene_ids), dtype="S"))
        ft.create_dataset("_all_tag_keys", data=np.array(["genome"], dtype="S"))


# curated markers of the CellTypist Pan Immune Atlas v2 low-hierarchy cell types, read by 02 (markers kept beyond the
# shared genes) and 03 (annotation). A typo and a retired symbol are corrected when read; the
# downloaded file is kept unchanged.
MARKER_FIX = {"SCL40A1": "SLC40A1", "SEPP1": "SELENOP"}


def curated_markers():
    """Return (markers table, {low-hierarchy cell type: [marker genes]})."""
    t = pd.read_excel(PIPELINE_DIR / "reference" / "celltypist_v2_Basic_celltype_information.xlsx", sheet_name="Main")
    m = {r["Low-hierarchy cell types"]: [MARKER_FIX.get(g.strip(), g.strip()) for g in str(r["Curated markers"]).split(",")
                                         if g.strip()] for _, r in t.iterrows()}
    return t, m


# batch for the DE design. Equal to the dataset, except for the two cohorts whose samples have a known batch:
#   - Perez (GSE174188): the authors' processing cohort (Processing_Cohort, deposited per sample; 00_deposited_input.py
#     writes it to input/Perez/donors.tsv as processing_cohort), Perez_1 to Perez_4. The batches are unbalanced between
#     SLE and controls (batch 1 controls only, batch 2 mostly SLE);
#   - GSE135779_paediatric: the 10x run of each sample in the table its authors published
#     (inputs/GSE135779_paediatric_batches.tsv), GSE135779_paediatric_B1 to _B6 (B1 SLE only).
# No batch assignment was available for the samples of GSE135779_adult and GSE298578.
def batch_of(obs):
    """Return the batch of each cell of `obs` (columns dataset and sample_id)."""
    donors = pd.read_csv(INPUT_ROOT / "Perez" / "donors.tsv", sep="\t", dtype={"sample_id": str})
    cohort = donors.set_index("sample_id")["processing_cohort"]
    runs = pd.read_csv(PIPELINE_DIR / "inputs" / "GSE135779_paediatric_batches.tsv", sep="\t", comment="#", dtype=str)
    run_of = runs.set_index("sample_id")["batch"]
    perez = obs["dataset"].astype(str) == "Perez"
    batch = obs["dataset"].astype(str).copy()
    c = obs.loc[perez, "sample_id"].astype(str).map(cohort)
    if c.isna().any():
        raise ValueError(f"Perez samples without a processing cohort: {sorted(obs.loc[perez][c.isna()].sample_id.unique())[:5]}")
    batch[perez] = "Perez_" + c.astype(float).astype(int).astype(str)
    paed = obs["dataset"].astype(str) == "GSE135779_paediatric"
    r = obs.loc[paed, "sample_id"].astype(str).map(run_of)
    if r.isna().any():
        raise ValueError(f"GSE135779 paediatric samples without a batch: {sorted(obs.loc[paed][r.isna()].sample_id.unique())[:5]}")
    batch[paed] = "GSE135779_paediatric_" + r
    return batch


# CHANGED (sc-meta-analysis): every array or table that leaves R goes through from_r().
# rpy2 hands back a window onto R's own memory, not a copy: numpy reports owndata False, and R is free to collect and
# reuse that memory while Python still holds the window, which silently changes the values. Measured in the image
# (rpy2 3.6.8, R 4.6.1): of 60 arrays taken from R the way the similarity solve did and held while R went on allocating,
# 45 had different contents afterwards; copies taken at the same moment were all intact. It broke the similarity solve,
# whose SD stopped being a function of the scale and came out as NaN or as 0.4175 where it should be 0.6553, and
# it corrupted the index array of a sparse matrix built from R (largest index 2,019,889,152 in a 200-row
# matrix).
# Which forms are windows, measured, not assumed:
#   window: np.asarray(FloatVector), np.asarray(FloatVector, dtype=float), np.asarray(IntVector, dtype=int32)
#   copy:   np.array(...), np.asarray(...) where the dtype changes (integer to int64, double to float32, logical to
#           bool), since the conversion has to allocate, and a data.frame converted by pandas2ri, whose columns share
#           no memory with a window onto the same R vector. (numpy's owndata flag is no guide for a pandas column:
#           to_numpy() returns a view of pandas' own block, so it reads False for a frame that holds nothing of R's.)
# A pandas object is still copied here, so that the rule holds whatever a later pandas or rpy2 version does.
# A copy is what the pipeline means in every one of these places, so from_r() is used even where today's dtype happens
# to force one: the next change of dtype must not reintroduce a window. Scalars and lists taken with int(), float(),
# str() or list() build Python objects and need nothing.
def from_r(x, dtype=None):
    """A copy of an R result, owning its memory: a numpy array, or a copy of a pandas object that pandas2ri returned."""
    if isinstance(x, (pd.DataFrame, pd.Series, pd.Index)):
        return x.copy()
    return np.array(x, dtype=dtype, copy=True)
