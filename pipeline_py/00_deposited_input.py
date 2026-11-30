"""Step 00 (deposited-matrix route): write a deposited cell-called matrix in the
standard per-library input layout that Cell Ranger outputs also follow:

  input/<dataset>/libraries.tsv          library, filtered_h5, raw_h5, cells_tsv, n_called, n_called_source
  input/<dataset>/<library>/filtered_feature_bc_matrix.h5   reference gene IDs (GRCh38-2024-A)
  input/<dataset>/<library>/cells.tsv    barcode, sample_id, donor_id (cells with a donor label)
  input/<dataset>/donors.tsv             donor_id, sample_id, condition, sex_reported, age, ...
  input/<dataset>/gene_map.tsv           deposited feature -> reference gene ID and how

Genes are mapped to GRCh38-2024-A by Ensembl ID (version stripped), then, for IDs not in the reference, by a
symbol that names exactly one reference gene not otherwise matched; deposited rows that reach the same
reference gene are summed. A library carries only the reference genes its deposit has (CHANGED: no
all-zero rows for absent genes, which gene_map.tsv lists); the step 02 merge keeps the genes shared by all
datasets. Counts must be non-negative integers.

Cell Ranger route (CHANGED): for Perez and GSE253568 the counts are our Cell Ranger 10.0.0 outputs (copies
kept with the atlas's data), and only the labels come from the deposited objects (Perez:
the h5ad's barcode, sample and donor; GSE253568: the hashtag labels with the atlas's hashtag-genotype
rule). CHANGED: the counts are exon-only, rebuilt from Cell Ranger's molecule_info.h5
(molecules with umi_type 1) into input/<dataset>/<library>/filtered_feature_bc_matrix.h5 and
raw_feature_bc_matrix.h5, keeping Cell Ranger's cell calls; libraries.tsv points to them. Labelled cells that our
Cell Ranger does not call are dropped and counted; n_called is Cell Ranger's called-cell count. GSE157278 has no
route: it is excluded, and as a public-FASTQ dataset it would go through Cell Ranger if it were included again.

Usage: python 00_deposited_input.py <dataset>   (Perez, GSE135779_adult, GSE135779_paediatric or GSE298578)
Variables: SC_META_DATA, the data folder download.sh and cellranger/ write to; PEREZ_DIR, the GSE174188 folder, where
cellranger/ is $SC_META_DATA/cellranger/Perez or a link to it; REF_DIR, 10x Genomics' refdata-gex-GRCh38-2024-A.

Copied from the autoimmune atlas. Changes are marked CHANGED (sc-meta-analysis):
  - datasets: the four lupus cohorts; the Sjögren's routes (GSE253568, GSE316482, HRA003613) are removed;
  - GSE135779: one route for both arms, each with its sample sheet in inputs/ (the paediatric arm is excluded from the
    atlas by its age criterion and included here);
  - GSE298578: Cell Ranger route, recounted from FASTQ with Cell Ranger 10.0.0, exon-only; all cells called by our
    Cell Ranger, one donor per library. Cell Ranger's calls are kept, as for Perez: the book takes the quantifier's
    cell calls;
  - input paths: Perez labels and Cell Ranger outputs are read, unchanged, from the atlas data folder; the GEO
    deposits from this project's data folder.
"""
import gzip
import os
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp

from config import DEV_ROOT, INPUT_ROOT, REF_DIR, env_path, log, write_10x_h5

# CHANGED (sc-meta-analysis): Perez (labels and Cell Ranger outputs) is read from PEREZ_DIR, the GEO deposits and the
# GSE298578 Cell Ranger outputs from this project's data folder, SC_META_DATA
PEREZ = env_path("PEREZ_DIR", "the GSE174188 folder (raw/GSE174188.h5ad from CELLxGENE and cellranger/<library>/)")
DATA = env_path("SC_META_DATA", "the data folder (GSE135779/, GSE298578/, cellranger/GSE298578/)")
RAW = {
    "Perez": PEREZ,
    "GSE135779": DATA / "GSE135779",  # CHANGED (sc-meta-analysis): both arms; same deposit as the atlas copy
    "GSE298578": DATA / "GSE298578",
}
# CHANGED: Cell Ranger outputs of the public-FASTQ route, sha256-verified copies of
# the atlas's; CHANGED (sc-meta-analysis): GSE298578 recounted for this project
CELLRANGER = {"Perez": RAW["Perez"] / "cellranger", "GSE298578": DATA / "cellranger" / "GSE298578"}
CR_DIR = {}
CONDITION = {"healthy": "control", "normal": "control", "HD": "control", "sle": "SLE", "SLE": "SLE",
             "systemic lupus erythematosus": "SLE",
             "Healthy donor": "control", "pediatric SLE donor": "SLE"}  # CHANGED (sc-meta-analysis): GSE298578 labels


def reference_genes():
    import re
    ids, names = [], []
    with gzip.open(REF_DIR / "genes" / "genes.gtf.gz", "rt") as f:
        for line in f:
            if line.startswith("#"):
                continue
            p = line.split("\t", 9)
            if p[2] != "gene":
                continue
            ids.append(re.search(r'gene_id "([^"]+)"', p[8]).group(1))
            names.append(re.search(r'gene_name "([^"]+)"', p[8]).group(1))
    return pd.DataFrame({"gene_id": ids, "gene_name": names})


def map_to_reference(dep_ids, dep_names, ref):
    """Map deposited genes to GRCh38-2024-A. Return (n_kept x n_dep aggregation matrix, the
    reference genes kept, gene_map table). CHANGED: Ensembl ID first (version stripped); a
    deposited gene whose ID is not in the reference is then mapped by its symbol, where the symbol names
    exactly one reference gene that no deposited ID matched and no other deposited symbol claims. Deposited
    IDs reaching the same reference gene are summed. Only reference genes present in the deposit are kept
    (no all-zero rows for absent genes); the step 02 merge keeps the genes shared by every dataset."""
    ref_idx = pd.Series(np.arange(len(ref)), index=ref.gene_id)
    target = pd.Series(dep_ids).str.replace(r"\.\d+$", "", regex=True).map(ref_idx)
    miss = target.isna().values
    u = ref.gene_name.value_counts()
    uniq = ref[ref.gene_name.map(u) == 1]
    by_sym = pd.Series(dep_names).map(pd.Series(uniq.index.values, index=uniq.gene_name))
    cand = miss & by_sym.notna().values & ~by_sym.isin(target[~miss]).values
    cand &= ~by_sym.duplicated(keep=False).values  # two deposited symbols on one gene: neither is used
    target[cand] = by_sym[cand]
    ok = target.notna().values
    by = np.where(cand, "symbol", np.where(ok, "ensembl", "unmapped"))
    kept = np.unique(target[ok].astype(int).values)  # reference order
    row = pd.Series(np.arange(len(kept)), index=kept)
    A = sp.csr_matrix((np.ones(ok.sum()), (row[target[ok].astype(int).values].values, np.where(ok)[0])),
                      shape=(len(kept), len(dep_ids)))
    gm = pd.DataFrame({"deposited_id": dep_ids, "deposited_name": dep_names, "mapped_by": by,
                       "gene_id": np.where(ok, ref.gene_id.values[target.fillna(0).astype(int)], "")})
    dup = gm.gene_id[(gm.gene_id != "") & gm.gene_id.duplicated(keep=False)]
    gm["summed"] = gm.gene_id.isin(dup)
    absent = ref[~ref.gene_id.isin(gm.gene_id)]  # recorded only; not written to the matrix
    gm = pd.concat([gm, pd.DataFrame({"deposited_id": "", "deposited_name": "", "mapped_by": "absent_from_deposit",
                                      "gene_id": absent.gene_id.values, "summed": False})])
    return A, ref.iloc[kept].reset_index(drop=True), gm


def check_counts(ds, lib, X):
    """Deposited counts must be non-negative integers (raw UMI counts)."""
    d = X.data
    if d.size and (d.min() < 0 or not np.array_equal(d, np.round(d))):
        sys.exit(f"{ds} {lib}: counts are not non-negative integers")


def read_mtx_dir(mtx, barcodes, features):
    X = scipy.io.mmread(mtx).tocsc()  # genes x cells
    bc = pd.read_csv(barcodes, header=None, sep="\t")[0].astype(str).values
    ft = pd.read_csv(features, header=None, sep="\t", dtype=str)
    return X, bc, ft


def write_library(ds, lib, X_genes_cells, barcodes, cells, genes):  # genes: the dataset's mapped reference genes
    if len(set(barcodes)) != len(barcodes):
        sys.exit(f"{ds} {lib}: duplicated barcodes within the library")
    check_counts(ds, lib, X_genes_cells)
    d = INPUT_ROOT / ds / lib
    write_10x_h5(d / "filtered_feature_bc_matrix.h5", X_genes_cells.T, barcodes, genes.gene_id.values,
                 genes.gene_name.values)
    cells.to_csv(d / "cells.tsv", sep="\t", index=False)
    return {"library": lib, "filtered_h5": str(d / "filtered_feature_bc_matrix.h5"), "raw_h5": "",
            "cells_tsv": str(d / "cells.tsv"), "n_called": len(barcodes)}


def exon_only_matrices(ds, lib, cr, d, called, ref):
    """CHANGED: exon-only counts from Cell Ranger's molecule_info.h5, which holds every
    counted molecule with umi_type 1 (transcriptomic) or 0 (counted only because Cell Ranger 10 includes introns).
    Molecules with umi_type 1 are counted per barcode and gene; the filtered matrix keeps Cell Ranger's called
    barcodes (pass_filter, checked against its filtered matrix), the raw matrix every barcode with an exonic UMI
    or called. Written to input/<dataset>/<library>/."""
    with h5py.File(cr / "molecule_info.h5", "r") as f:
        if not np.array_equal(f["features/id"][:].astype(str), ref.gene_id.values):
            sys.exit(f"{ds} {lib}: molecule_info features differ from the reference gene list")
        if not (f["features/feature_type"][:].astype(str) == "Gene Expression").all():
            sys.exit(f"{ds} {lib}: molecule_info holds features other than Gene Expression")
        gg = np.unique(f["gem_group"][:])
        if len(gg) != 1:
            sys.exit(f"{ds} {lib}: {len(gg)} GEM groups in molecule_info")
        bc = np.char.add(f["barcodes"][:].astype(str), f"-{gg[0]}")
        pf = np.unique(f["barcode_info/pass_filter"][:, 0])
        ut = f["umi_type"][:]
        exon = ut == 1
        bi, fi = f["barcode_idx"][:][exon], f["feature_idx"][:][exon]
    if not np.array_equal(np.sort(bc[pf]), np.sort(called)):
        sys.exit(f"{ds} {lib}: molecule_info pass_filter barcodes differ from Cell Ranger's filtered matrix")
    M = sp.csr_matrix((np.ones(len(bi), np.int32), (bi, fi)), shape=(len(bc), len(ref)))  # duplicates summed
    tot = np.asarray(M.sum(axis=1)).ravel()
    is_called = np.zeros(len(bc), bool)
    is_called[pf] = True
    raw = np.where((tot > 0) | is_called)[0]
    write_10x_h5(d / "filtered_feature_bc_matrix.h5", M[pf], bc[pf], ref.gene_id.values, ref.gene_name.values)
    write_10x_h5(d / "raw_feature_bc_matrix.h5", M[raw], bc[raw], ref.gene_id.values, ref.gene_name.values)
    n_called_exon = int(tot[pf].sum())
    log(ds, lib, f"exon-only: {int(exon.sum())} of {len(ut)} UMIs ({exon.mean():.3f}); called cells keep "
        f"{n_called_exon} UMIs, median {np.median(tot[pf]):.0f}; raw barcodes {len(raw)}")
    return int(exon.sum()), len(ut)


def cellranger_library(ds, lib, cells, ref):
    """CHANGED: Cell Ranger route. Counts come from our Cell Ranger outputs, exon-only (CHANGED, see
    exon_only_matrices); cells.tsv holds the labelled cells that our Cell Ranger also called.
    cells: barcode (10x form), sample_id, donor_id."""
    cr = CELLRANGER[ds] / CR_DIR.get(ds, {}).get(lib, lib)
    with h5py.File(cr / "filtered_feature_bc_matrix.h5", "r") as f:
        called = f["matrix/barcodes"][:].astype(str)
        ids = f["matrix/features/id"][:].astype(str)
    if not np.array_equal(ids, ref.gene_id.values):
        sys.exit(f"{ds} {lib}: Cell Ranger features differ from the reference gene list")
    est = int(pd.read_csv(cr / "metrics_summary.csv", thousands=",")["Estimated Number of Cells"].iloc[0])
    if est != len(called):
        sys.exit(f"{ds} {lib}: {len(called)} filtered barcodes vs {est} estimated cells in metrics_summary.csv")
    if cells.barcode.duplicated().any():
        sys.exit(f"{ds} {lib}: duplicated labelled barcodes")
    inc = cells.barcode.isin(set(called)).values
    d = INPUT_ROOT / ds / lib
    d.mkdir(parents=True, exist_ok=True)
    n_exon, n_umis = exon_only_matrices(ds, lib, cr, d, called, ref)  # CHANGED: exon-only
    cells[inc].to_csv(d / "cells.tsv", sep="\t", index=False)
    log(ds, lib, f"{len(called)} called by Cell Ranger; {len(cells)} labelled, {int((~inc).sum())} of them not called (dropped)")
    return {"library": lib, "filtered_h5": str(d / "filtered_feature_bc_matrix.h5"),
            "raw_h5": str(d / "raw_feature_bc_matrix.h5"), "cells_tsv": str(d / "cells.tsv"),
            "n_called": len(called), "n_labelled": len(cells), "n_labelled_not_called": int((~inc).sum()),
            "umis_exonic": n_exon, "umis_all": n_umis}


def perez(ref):
    f = h5py.File(RAW["Perez"] / "raw" / "GSE174188.h5ad", "r")
    obs = f["obs"]

    def col(k):
        g = obs[k]
        if isinstance(g, h5py.Group):
            return pd.Categorical.from_codes(g["codes"][:], g["categories"][:].astype(str))
        return g[:].astype(str)

    meta = pd.DataFrame({k: np.asarray(col(k)) for k in
                         ["library_uuid", "sample_uuid", "donor_id", "disease", "disease_state", "sex",
                          "development_stage", "Processing_Cohort", "ind_cov"]})
    # CELLxGENE appends merge suffixes to the 10x barcode (AAAC...-1-1-0-0-...); keep the 10x barcode
    meta["barcode"] = pd.Series(obs[obs.attrs["_index"]][:].astype(str)).str.extract(r"^([ACGT]+-\d+)")[0].values
    f.close()
    # CHANGED: counts from our Cell Ranger outputs; the h5ad gives only the labels, so its raw/X and the gene
    # mapping are not read
    libs = []
    for lib, idx in meta.groupby("library_uuid", observed=True).indices.items():
        cells = pd.DataFrame({"barcode": meta.barcode.values[idx], "sample_id": meta.sample_uuid.values[idx],
                              "donor_id": meta.donor_id.values[idx]})
        libs.append(cellranger_library("Perez", lib, cells, ref))
    s = meta.drop_duplicates("sample_uuid")
    donors = pd.DataFrame({"donor_id": s.donor_id, "sample_id": s.sample_uuid,
                           "condition": s.disease.map(CONDITION), "sex_reported": s.sex,
                           "age": s.development_stage, "disease_state": s.disease_state,
                           "processing_cohort": s.Processing_Cohort, "author_id": s.ind_cov})
    return libs, donors, None, "Cell Ranger 10.0.0 molecule_info, exon-only"  # CHANGED: Cell Ranger route, exon-only


# CHANGED: no route for GSE157278, which is excluded; as a public-FASTQ dataset it would go through Cell Ranger
# if it were included again


def gse135779(ref, arm):  # CHANGED (sc-meta-analysis): one route for both arms; arm = adult or paediatric
    ds = f"GSE135779_{arm}"
    r = RAW["GSE135779"] / "raw/extracted"
    s = pd.read_csv(Path(__file__).resolve().parent / f"inputs/{ds}_samples.tsv", sep="\t", dtype=str)
    libs, gm = [], None
    for g in s.gsm:
        stem = list(r.glob(f"{g}_*_matrix.mtx.gz"))[0].name.replace("_matrix.mtx.gz", "")
        X, bc, ft = read_mtx_dir(r / f"{stem}_matrix.mtx.gz", r / f"{stem}_barcodes.tsv.gz", r / f"{stem}_genes.tsv.gz")
        if gm is None:
            A, genes, gm = map_to_reference(ft[0].values, ft[1].values, ref)
            ids0 = ft[0].values
        elif not np.array_equal(ft[0].values, ids0):
            sys.exit(f"GSE135779: {g} has a different feature list")
        donor = s.title[s.gsm == g].iloc[0].split(" ")[0]
        cells = pd.DataFrame({"barcode": bc, "sample_id": donor, "donor_id": donor})
        libs.append(write_library(ds, g, (A @ X).tocsc(), bc, cells, genes))
    donors = pd.DataFrame({"donor_id": s.title.str.split(" ").str[0], "sample_id": s.title.str.split(" ").str[0],
                           "condition": s.geo_group.map(CONDITION), "sex_reported": "", "age": s.age, "gsm": s.gsm})
    return libs, donors, gm, "deposited Cell Ranger 2.1.0 filtered matrix"


def gse298578(ref):  # CHANGED (sc-meta-analysis): Cell Ranger route, one library and one donor per sample
    s = pd.read_csv(Path(__file__).resolve().parent / "inputs/GSE298578_samples.tsv", sep="\t", dtype=str)
    libs = []
    for _, S in s.iterrows():
        with h5py.File(CELLRANGER["GSE298578"] / S.gsm / "filtered_feature_bc_matrix.h5", "r") as f:
            called = f["matrix/barcodes"][:].astype(str)
        # no author labels: every cell our Cell Ranger calls belongs to the library's one donor
        cells = pd.DataFrame({"barcode": called, "sample_id": S["sample"], "donor_id": S["sample"]})
        libs.append(cellranger_library("GSE298578", S.gsm, cells, ref))
    donors = pd.DataFrame({"donor_id": s["sample"], "sample_id": s["sample"], "condition": s.geo_group.map(CONDITION),
                           "sex_reported": "", "age": "", "gsm": s.gsm})
    return libs, donors, None, "Cell Ranger 10.0.0 molecule_info, exon-only"


if __name__ == "__main__":
    ds = sys.argv[1]
    ref = reference_genes()
    # CHANGED (sc-meta-analysis): the four lupus cohorts
    routes = {"Perez": perez, "GSE135779_adult": lambda r: gse135779(r, "adult"),
              "GSE135779_paediatric": lambda r: gse135779(r, "paediatric"), "GSE298578": gse298578}
    if ds not in routes:
        sys.exit(f"{ds}: no input route in this script (GSE157278 is excluded; a public-FASTQ "
                 "dataset needs its Cell Ranger route)")
    libs, donors, gm, source = routes[ds](ref)
    out = INPUT_ROOT / ds
    lt = pd.DataFrame(libs)
    lt["n_called_source"] = source
    lt.to_csv(out / "libraries.tsv", sep="\t", index=False)
    if donors.condition.isna().any():
        sys.exit(f"{ds}: unmapped condition label(s)")
    donors.to_csv(out / "donors.tsv", sep="\t", index=False)
    if gm is None:  # CHANGED: Cell Ranger route, counts already on the reference; no gene map
        log(f"{ds}: {len(lt)} libraries, {lt.n_called.sum()} cells called by Cell Ranger, "
            f"{lt.n_labelled.sum()} labelled, {lt.n_labelled_not_called.sum()} labelled but not called (dropped), "
            f"{donors.donor_id.nunique()} donors, {donors.sample_id.nunique()} samples")
        sys.exit(0)
    gm.to_csv(out / "gene_map.tsv", sep="\t", index=False)
    k = gm.mapped_by.value_counts()
    log(f"{ds}: {len(lt)} libraries, {lt.n_called.sum()} cells, {donors.donor_id.nunique()} donors, "
        f"{donors.sample_id.nunique()} samples; deposited features {int((gm.mapped_by != 'absent_from_deposit').sum())}: "
        f"mapped by Ensembl ID {k.get('ensembl', 0)}, by symbol {k.get('symbol', 0)}, unmapped {k.get('unmapped', 0)}, "
        f"summed {int(gm.summed.sum())}; reference genes kept {gm.gene_id[gm.mapped_by.isin(['ensembl', 'symbol'])].nunique()}, "
        f"absent from the deposit {k.get('absent_from_deposit', 0)}")
