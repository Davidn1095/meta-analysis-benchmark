# Benchmarking meta-analysis methods for combining single-cell RNA-seq cohorts

Code for the paper of the same title, at https://github.com/Davidn1095/scrnaseq-meta-analysis-benchmark. Twelve
meta-analysis methods and a merged analysis of all donors are compared on cohorts simulated with splatPop, whose
parameters are estimated from four lupus peripheral blood cohorts, and then applied to those four cohorts.

There are two ways to use it. The test (Test data, below) reruns the analysis from the archived pseudobulk profiles and
checks the results against the paper's, with only this code, the container image and the test data, in 1 to 1.5 hours
on one node. The full analysis starts from the raw data, about 6 TB, and needs a Slurm cluster with large-memory nodes.

## Contents

| Folder | What |
|---|---|
| `pipeline_py/` | the analysis, steps 00 to 08 (`00_deposited_input.py` to `08_tables_figures.py`), their paths and settings (`config.py`), the runner (`run.sh`) and the download of the raw data (`download.sh`) |
| `pipeline_py/lib/` | the code the steps share: the per-cohort and merged fits (`de_core.py`), the meta-analysis methods (`meta_core.py`), the simulation's generator (`generator.R`), the 95% confidence intervals of Supplementary Tables S1 and S2 (`confint.py`) and the node-local scratch of Slurm jobs (`job_localscratch.sh`) |
| `pipeline_py/inputs/` | the datasets (`datasets.tsv`), the simulation's configurations (`configurations.tsv`) and the case-proportion orders of its cohort-size imbalance configurations (`case_proportion_orders.tsv`), sample sheets of GSE135779 and GSE298578, the SRA runs of GSE298578, the FASTQ files of GSE174188 and the manual annotation of the clusters (`manual_annotation.tsv`) |
| `pipeline_py/reference/` | the Hallmark gene sets of MSigDB 2025.1, the CellTypist marker table and a 10x feature list, each with a note on its source |
| `pipeline_py/cellranger/` | Cell Ranger quantification (Slurm) |
| `pipeline_py/slurm/` | submission of the simulation sweep to Slurm and its resource requests |
| `tests/` | the test of the whole analysis from the test data, with its runner, checks and the paper's values (Test data, below) |
| `container/` | the packages of the container image and their versions: R (`R.tsv`), Python (`pip.txt`) and system (`dpkg.tsv`) |

## Requirements

- For everything: Linux with bash and the usual command-line tools (awk, xargs, tar, sha256sum) and Apptainer, which
  runs the container image (Apptainer 1.5.3 was used). Nothing else is installed: every step runs in the image.
- For the test: the image (6.1 GB) and the test data (1.2 GB, about 1.2 GB more once unpacked), one node with 6 CPUs
  and 10 GiB of memory, and 1 GB of disk for its output. Slurm is optional.
- For the full analysis, also:
  - internet access on the machine that downloads the data and the CellTypist models (on a cluster, the login node),
    with curl and the SRA Toolkit 3.3.0;
  - a Slurm cluster, for Cell Ranger and the simulation sweep, with nodes of up to 200 GiB of memory (Time and memory,
    below);
  - Cell Ranger 10.0.0, FastQC 0.11.9 and the SRA Toolkit 3.3.0 on the compute nodes, as environment modules
    (`CR_MODULES`, below) or on the PATH, and 10x Genomics' `refdata-gex-GRCh38-2024-A` reference;
  - for a GPU, which only step 02's `scvi` stage can use, the cluster's GPU feature (`SC_META_GPU_CONSTRAINT`,
    below);
  - disk for the raw data (Data, below) and about 120 GB for the outputs of steps 00 to 08.

## Container

Every step runs in one Apptainer image, `sc-meta-analysis_2026.11c.sif` (6.1 GB), archived in the same Zenodo record
as this code, 10.5281/zenodo.24138233. Check it after download:

    sha256sum sc-meta-analysis_2026.11c.sif
    # b88bf6a48462200d23bd9156eb9281a793cd5d9af89ab2d99269a203011e8a75

It holds R 4.6.1 with Bioconductor 3.23 and Python 3.12 with every package the analysis uses, among them scanpy 1.12.4,
decoupler 2.2.0, scvi-tools 1.5.1, edgeR 4.10.7, limma 3.68.5, splatter 1.36.0, MetaDE 1.0.5, metap 1.14 and
AWFisher 1.26.0. `container/R.tsv` lists every R package with its version, `container/pip.txt` every Python package and
`container/dpkg.tsv` every system package (Ubuntu).

A reader has the image in two forms, with the package lists in `container/`: the `.sif` file above, at Zenodo, with its
checksum, and the container image it was made from with Apptainer 1.5.3,
`ghcr.io/davidn1095/sc-meta-analysis:2026.11c`, digest
`sha256:e674ba893de3b82292ac83209826973af93ec4dc9f7fd459d352caed61a96bea`.

## Variables

`pipeline_py/run.sh` and the scripts it runs take the paths of the installation from environment variables. None has a
default, and a step stops with the name of any it needs and does not find. They are best written in
`pipeline_py/site.env`, one per line, which `run.sh`, `download.sh`, `cellranger/submit_cr.sh`,
`slurm/submit_simulation.sh` and `tests/run_test.sh` read when it exists, for example:

    export SC_META_SIF="${SC_META_SIF:-/data/containers/sc-meta-analysis_2026.11c.sif}"
    export PIPELINE_OUT="${PIPELINE_OUT:-/data/sc-meta-analysis/output}"
    export LOCAL_SCRATCH="${LOCAL_SCRATCH:-/tmp/sc-meta-analysis}"
    export SC_META_BIND="${SC_META_BIND:-/data:/data}"
    # only for the full analysis
    export SC_META_DATA="${SC_META_DATA:-/data/sc-meta-analysis/raw}"
    export PEREZ_DIR="${PEREZ_DIR:-/data/sc-meta-analysis/raw/GSE174188}"
    export REF_DIR="${REF_DIR:-/data/references/refdata-gex-GRCh38-2024-A}"
    export CLEANUP_LOG="${CLEANUP_LOG:-/data/sc-meta-analysis/cleanup.log}"

A variable already set in the environment keeps its value: `site.env` sets only the others, so a setting given on the
command line, such as the test's own output folder, is never replaced. The scripts read `site.env` in a way that keeps
such a value whatever form its lines take; written as above, `VAR="${VAR:-value}"`, the file also keeps it when it is
sourced directly in a shell. `cellranger/cr_library.sh`, submitted with
`sbatch` directly, does not read `site.env`: run `source pipeline_py/site.env` in the shell first.

On another cluster than the one used, two more variables may be needed: `CR_MODULES`, the environment modules of the
Cell Ranger jobs, and `SC_META_GPU_CONSTRAINT`, the Slurm feature of the GPU nodes (both below).

| Variable | Used by | What |
|---|---|---|
| `SC_META_SIF` | `run.sh` | the container image, `sc-meta-analysis_2026.11c.sif` |
| `PIPELINE_OUT` | every step | the folder every step writes to, step 00 the inputs of step 01 to `$PIPELINE_OUT/input/` |
| `LOCAL_SCRATCH` | `run.sh` (every step, with or without Slurm), `cellranger/` | a folder for temporary files, on a cluster the node-local disk, where each run uses its own subfolder and deletes it |
| `SC_META_BIND` | `run.sh` (optional) | host folders to mount in the container, as `src:dest,...`, where Apptainer does not mount them by itself: every folder above that is not under the home folder or the current folder |
| `SC_META_MODULES` | `run.sh` (optional) | environment modules to load before running Apptainer, for example `apptainer/1.5.3` |
| `SC_META_DATA` | `download.sh`, step 00, `cellranger/` | the data folder of GSE135779 and GSE298578 (below) |
| `PEREZ_DIR` | `download.sh`, step 00 | the data folder of GSE174188 (below) |
| `REF_DIR` | steps 00 to 03, `cellranger/` | 10x Genomics' `refdata-gex-GRCh38-2024-A` reference |
| `CLEANUP_LOG` | `cellranger/` | the file every deletion of a downloaded file is recorded in |
| `CR_SBATCH_OPTS` | `cellranger/submit_cr.sh` (optional) | the cluster's own `sbatch` options for the Cell Ranger jobs, such as a QOS or partition |
| `CR_MODULES` | `cellranger/` (optional) | the environment modules the Cell Ranger jobs load, by default `sra_toolkit/3.3.0 cellranger/10.0.0 fastqc/0.11.9`, the cluster used's names; set empty, none is loaded and the tools on the PATH are used. Either way the job stops, before copying or deleting anything, unless it finds Cell Ranger 10.0.0 and FastQC 0.11.9 |
| `SC_META_GPU_CONSTRAINT` | `run.sh --sbatch` (optional) | the Slurm constraint added to a job whose options ask for a GPU (such as `--gres=gpu:1`), by default `gpu`, the cluster used's GPU feature; set empty, none is added. A constraint given in the options is used instead |

The steps also read optional variables that choose input and output folders (`ATLAS_RUN`, `DE_DIR`, `METHODS_DIR`,
`SIM_DIR`, `STEP08_DIR` and others), each described in the header of the step. With their defaults every step reads
what the step before it wrote.

## Data

All data are public and open access.

| Dataset | Cohorts | Source | Entry |
|---|---|---|---|
| GSE174188 (Perez et al. 2022) | one | FASTQ files from the Human Cell Atlas Data Portal, project 9fc0064b-84ce-40a5-a768-e6eb3d364ee0 and the donor of each cell from CELLxGENE Discover, collection 436154da-bcf1-4130-9c8b-120ff9a888f2, dataset version 4118e166-34f5-4c1f-9eed-c64b90a3dace | Cell Ranger 10.0.0 |
| GSE135779 (Nehar-Belaid et al. 2020) | a paediatric and an adult cohort | the deposited matrices in GEO, `GSE135779_RAW.tar` and `GSE135779_genes.tsv.gz` | deposited |
| GSE298578 | one, paediatric cases | the SRA runs listed in `pipeline_py/inputs/GSE298578_sra_runs.tsv` | Cell Ranger 10.0.0 |

Every file is fetched by `pipeline_py/download.sh`, named by its source, on a machine with internet access (on a
cluster, the login node), and checked against the size and SHA-256 of the copy the analysis used, or for the SRA runs
by prefetch against SRA's MD5 and again by vdb-validate. A file already present and correct is kept, and an
interrupted download is resumed when the script runs again. `DRY_RUN=1` checks each source without downloading: it
reports what is present and asks the server for the size of the rest (for the SRA runs, their address), and creates
no folder.

    bash pipeline_py/download.sh GSE135779              # 1.3 GB, into $SC_META_DATA/GSE135779/raw/
    bash pipeline_py/download.sh GSE174188_cellxgene    # 12.2 GB, into $PEREZ_DIR/raw/GSE174188.h5ad
    bash pipeline_py/download.sh GSE174188_fastq [3]    # 5.9 TB in 800 files, into $SC_META_DATA/downloads/Perez/<library>/
    bash pipeline_py/download.sh GSE298578 [3]          # 154 GiB in 56 runs, into $SC_META_DATA/downloads/GSE298578/sra/

The number after the FASTQ and SRA sources is how many files are fetched at once (3 by default). Each source writes a
log, in `$SC_META_DATA/logs/` (`$PEREZ_DIR/` for the CELLxGENE object).

The FASTQ files of GSE174188 are listed in `pipeline_py/inputs/GSE174188_hca_fastq.tsv`, with the 10x library each
belongs to (88 libraries), its Cell Ranger sample name, size, SHA-256 and address. `LIBS="<library> ..."` fetches some
libraries only, so that they can be fetched and quantified in batches. The same reads are also deposited in dbGaP,
phs002812, under controlled access, which the analysis did not use.

The two FASTQ datasets are then quantified with Cell Ranger 10.0.0 on a Slurm cluster, one job per 10x library (32
CPUs, 64 GB and 200 GB of node-local disk, at most 2 hours), by `pipeline_py/cellranger/cr_library.sh`. For GSE298578,
`bash pipeline_py/cellranger/submit_cr.sh GSE298578` submits every library (14), once every run has been downloaded and
validated. For GSE174188, each library is submitted from its FASTQ folder, with the sample names of the table:

    source pipeline_py/site.env
    CR_SNAPSHOT=$PWD/pipeline_py/lib FASTQ_DIR=$SC_META_DATA/downloads/Perez/<library> SAMPLES=<sample>[,<sample>] \
        sbatch $CR_SBATCH_OPTS pipeline_py/cellranger/cr_library.sh Perez <library>

which writes `$SC_META_DATA/cellranger/Perez/<library>/` and deletes the FASTQ folder once it is copied to the node.

Step 00 reads the data in this layout:

- `$PEREZ_DIR/raw/GSE174188.h5ad`, the CELLxGENE object, and `$PEREZ_DIR/cellranger/<library>/`, the Cell Ranger
  output of each 10x library (`molecule_info.h5`, `filtered_feature_bc_matrix.h5`, `raw_feature_bc_matrix.h5`), so
  `$PEREZ_DIR/cellranger` is `$SC_META_DATA/cellranger/Perez` or a link to it;
- `$SC_META_DATA/GSE135779/raw/extracted/`, the contents of `GSE135779_RAW.tar`, with `GSE135779_genes.tsv.gz` copied
  beside each sample's matrix as `<sample>_genes.tsv.gz` (`download.sh GSE135779` does both);
- `$SC_META_DATA/cellranger/GSE298578/<GSM>/`, the Cell Ranger output of each library.

Step 03 also needs the CellTypist models Immune_All_Low and Immune_All_High (version 2, 2022-07-16), downloaded once,
on a machine with internet access, into `$PIPELINE_OUT/reference/celltypist/data/models/`:

    source pipeline_py/site.env; [ -n "$SC_META_MODULES" ] && module load $SC_META_MODULES
    apptainer exec ${SC_META_BIND:+--bind $SC_META_BIND} --env CELLTYPIST_FOLDER=$PIPELINE_OUT/reference/celltypist \
        $SC_META_SIF python -c "from celltypist import models; models.download_models(model=['Immune_All_Low.pkl', 'Immune_All_High.pkl'])"

## Running

Each step runs in the container through `run.sh`:

    bash pipeline_py/run.sh <step> [arguments]

On a Slurm cluster `bash pipeline_py/run.sh --sbatch "<sbatch options>" <step> [arguments]` submits the step as a job
instead and prints its job ID. It first copies `pipeline_py/` to a read-only snapshot in `$PIPELINE_OUT/snapshots/`, so
later edits never reach a queued job, and writes the job's log to `$PIPELINE_OUT/logs/`. Git is not needed: in a git
checkout of this repository the code must match its last commit, which the job log records, and elsewhere,
as in the extracted archive, the log records a checksum of `pipeline_py/` instead. Slurm is needed for the simulation
sweep, whose 47 configurations of 30 replicates each are only practical on a cluster, and in practice for the steps
that need large memory (Time and memory, below).

| Step | What | Writes to `$PIPELINE_OUT/py/` |
|---|---|---|
| `00_deposited_input.py <dataset>` | each dataset's libraries on the GRCh38-2024-A genes, with the donor of each cell, for the datasets of `inputs/datasets.tsv` | `../input/<dataset>/` |
| `01_quality_control.py <dataset>` | quality control, ambient RNA removal (DecontX) and doublet calls (scDblFinder) per library | `datasets/<dataset>/01_quality_control/` |
| `02_integration.py` | the four cohorts merged, normalised and integrated with scVI, then clustered | `joint/02_integration/joint.h5ad` |
| `02b_integration_metrics.py` | integration metrics (scIB) | `joint/02_integration/02b_integration_metrics/` |
| `03_annotation.py` | marker genes, CellTypist predictions and the manual cell-type labels of `inputs/manual_annotation.tsv` | `joint/02_integration/03_annotation/` |
| `04_percohort_de.py` | pseudobulk profiles and limma-voom per cohort and cell type and the merged analysis | `joint/02_integration/04_percohort_de/` |
| `05_meta_methods.py` | the twelve meta-analysis methods on the lupus cohorts | `joint/02_integration/05_meta_methods/` |
| `06_simulation_parameters.py estimate`, then `measure`, then `solve` | the simulation's parameters from the lupus cohorts | `joint/02_integration/06_simulation_parameters/` |
| `07_simulation.py` | the simulation sweep: generation, the steps 04 and 05 code on each simulated cohort, scoring and the merge of the replicates | `joint/02_integration/07_simulation/simulation/` |
| `08_tables_figures.py all --install` | Figures 2 to 4, Supplementary Figures S1 and S2, Table 3, Supplementary Tables S1 and S2 and every number the text quotes | `joint/02_integration/08_tables_figures/` |

A full run, in this order, each command through `bash pipeline_py/run.sh` (or `run.sh --sbatch "<options>"`), where
`<dataset>` is each of `Perez`, `GSE135779_adult`, `GSE135779_paediatric` and `GSE298578`:

    00_deposited_input.py <dataset>
    01_quality_control.py <dataset>         # or by stage: --stage qc, then --stage library <i> for each library, then --stage merge
    02_integration.py merge, then diagnostics, scvi and cluster    # or 02_integration.py alone, the four in one process
    03_annotation.py cluster, then dea leiden_1, dea leiden_2 and celltypist
    02b_integration_metrics.py
    04_percohort_de.py
    05_meta_methods.py
    06_simulation_parameters.py estimate, then measure, then solve
    the simulation sweep (below)
    08_tables_figures.py all --install

The `celltypist` stage applies the manual cell-type labels: it copies the paper's, `pipeline_py/inputs/manual_annotation.tsv`,
to `$PIPELINE_OUT/py/joint/02_integration/03_annotation/manual_annotation.tsv` when no file is there (an existing one is
never replaced, and the log says which) and writes `cells_manual_annotation.tsv.gz`, which steps 02b, 04, 06 and 08
read. The labels name the Leiden clusters of the paper's run; after a rerun of step 02 on other hardware, check them
against the cluster figures of step 03, edit that copy if needed and apply it again with `03_annotation.py --apply`.

**Time and memory** of each step in the paper's run, on the cluster used (Intel Xeon Gold 6230R and AMD EPYC 7H12
nodes), as wall time and peak memory with the CPUs it had:

| Step | Time | Peak memory | CPUs |
|---|---|---|---|
| 00, per dataset | 2 to 20 minutes | 4 GiB | 1 to 4 |
| 01, per library (158 libraries in all) | 5 to 17 minutes | 7 GiB | 2 |
| 01, merge stage per dataset | 2 to 4 minutes | 66 GiB (Perez) | 1 |
| 02 merge | 47 minutes | 177 GiB | 16 |
| 02 diagnostics | 14 minutes | 86 GiB | 16 |
| 02 scvi, on CPUs (a GPU shortens it: `--gres=gpu:1` in the job's options) | 24 hours | 16 GiB | 16 |
| 02 cluster | 57 minutes | 77 GiB | 16 |
| 02b | 17 minutes | 3.5 GiB | 16 |
| 03 cluster | 11 minutes | 49 GiB | 2 |
| 03 dea, per resolution | 83 minutes | 81 GiB | 2 |
| 03 celltypist | 11 minutes | 192 GiB | 4 |
| 04 | 16 minutes | 61 GiB | 8 |
| 05 | 4 minutes | 1.2 GiB | 1 |
| 06 estimate, measure, solve | 1, 9 and 39 minutes | 3.6, 49 and 4.3 GiB | 1, 2 and 6 |
| 07, per replicate (1440 in the sweep), as requested | 30 minutes to 1 hour 51 minutes | 26 to 273 GiB | 6 to 24 |
| 08 | 2 minutes | 2.1 GiB | 1 |

The outputs of steps 00 to 08 take about 120 GB. The sweep's requests per configuration are in
`pipeline_py/slurm/simulation_requests.tsv`.

The sweep's 47 configurations are the rows of `inputs/configurations.tsv`, one per level of the 12 axes, the base
configuration, `cs25`, shared by every axis and counted once. In its settings column `DONORS_PER_COHORT` holds the
donors of each cohort, cases and controls together (50 in the base configuration). In the cohort-size imbalance
configurations each replicate takes its own order of the base case proportions from
`inputs/case_proportion_orders.tsv`. `bash pipeline_py/slurm/submit_simulation.sh` submits
them all, or `submit_simulation.sh <tag> ...` those named, each as a job array of 30 replicates and a merge (`n400` in
three stages), with the requests of `slurm/simulation_requests.tsv`. `DRY=1` prints the `sbatch` commands without
submitting them. Without Slurm, one replicate of one configuration runs as

    env $(awk -F'\t' '$1 == "cs25" {print $2}' pipeline_py/inputs/configurations.tsv) OUT_TAG=_cs25 STAGE=all \
        SLURM_ARRAY_TASK_ID=1 bash pipeline_py/run.sh 07_simulation.py

for replicates 1 to 30 (`SLURM_ARRAY_TASK_ID`), followed by `STAGE=merge OUT_TAG=_cs25` for that configuration.

## Test data

The test data, archived in the same Zenodo record as `sc-meta-analysis_test_data.tar` (1.2 GB, SHA-256
`782056adacad3b82435e4816bbbeda76805bd2228231c78bb368985d30c3b9d7`), let the analysis be checked without the raw data,
starting from pseudobulk profiles. The file is unpacked with `tar -xf sc-meta-analysis_test_data.tar` in the folder given
as `TEST_DATA` below, and has two parts, `simulation/` and `lupus/`.

- `simulation/`, one replicate of each level of the case-control imbalance axis, `cp50`, the base `cs25`, `cp70` and `cp80`
  (replicate 1, seed 40001): for each, the pseudobulk profiles of the five simulated cohorts with every donor's cohort
  and condition (`pb_C1.h5ad` to `pb_C5.h5ad`, 47 MB each), the true class of every gene, DE in every cohort,
  cohort-specific or null (`truth.tsv.gz`) and the replicate's seed and configuration (`replicate.json`).
- `lupus/`, the pseudobulk profiles of the four lupus cohorts in the 15 combined cell types, with each donor's cohort,
  condition, sex and batch (`pb_<cohort>.h5ad`, 254 MB in all).

`tests/run_test.sh` reruns the analysis from them in the container, without Slurm, and compares the
results with the paper's, kept in `tests/expected/`:

    TEST_DATA=<folder of the test data> TEST_OUT=<output folder> bash tests/run_test.sh [simulation|lupus|all] [level ...]

`all` is the default, and the levels (`cp50`, `cs25`, `cp70` and `cp80`, all four by default) choose the simulated
replicates. For the simulation it runs, for each replicate, the per-cohort fits, the merged analysis, the twelve methods
and the scoring (`07_simulation.py`, `STAGE=from_pseudobulk`), and checks each method's MCC, sensitivity and precision
under HS<sub>A</sub>. For the lupus cohorts it runs steps 04 and 05 and checks the interferon genes each method calls in
each cell type (Figure 3) and the mean Spearman correlation and Jaccard index between methods (Figure 4). Every output
goes to `TEST_OUT` (`simulation/` and `py/joint/02_integration/`, about 60 MB), and `SC_META_SIF`, `LOCAL_SCRATCH` and,
where needed, `SC_META_BIND` and `SC_META_MODULES` must be set (Variables, above); `PIPELINE_OUT` is not used.

It prints a line per check, for example `PASS  simulation cp50: 13 values, largest difference 0 (tolerance 0.001)`, then
`ALL PASS` when every value equals the paper's within the tolerance: an absolute 0.001 (`TOL`) on MCC, sensitivity,
precision and the mean agreements, and none on the interferon counts. A check outside its tolerance prints `FAIL`
with the values that differ, the script ends with `SOME CHECKS FAILED` and exits with status 1, and a step that
stops with an error ends the script at that step, with the error in its output. Reruns on Intel and AMD nodes of the
cluster used matched the paper's values with no difference, so a difference points to a change in the code, the image
or the test data: check the image's and the test data's SHA-256 first.

The simulation part takes 58 to 75 minutes on 6 CPUs, 14 to 21 minutes per replicate (Intel Xeon Gold 6230R and AMD
EPYC 7H12 nodes), with a peak of 5.2 GiB, and the lupus part about 8 minutes on 2 CPUs, with a peak of 6.9 GiB. As a Slurm job, each part fits a 2-hour limit on its
own:

    sbatch --cpus-per-task=6 --mem=8G --time=1:50:00 --wrap "TEST_DATA=<folder> TEST_OUT=<folder> bash tests/run_test.sh simulation"
    sbatch --cpus-per-task=2 --mem=10G --time=0:20:00 --wrap "TEST_DATA=<folder> TEST_OUT=<folder> bash tests/run_test.sh lupus"

from the folder that holds `pipeline_py/`.

The simulated replicates can be regenerated from their seeds, after steps 00 to 06, as replicate 1 of the sweep
(`SLURM_ARRAY_TASK_ID=1`, seed 40001) with `SAVE_PSEUDOBULK`, for example for `cp70`:

    env $(awk -F'\t' '$1 == "cp70" {print $2}' pipeline_py/inputs/configurations.tsv) OUT_TAG=_cp70 STAGE=all \
        SLURM_ARRAY_TASK_ID=1 SAVE_PSEUDOBULK=<folder> bash pipeline_py/run.sh 07_simulation.py

which takes 40 to 60 minutes on 6 CPUs and 32 GiB. The lupus profiles are written by step 04 with
`SAVE_PSEUDOBULK=<folder>`, after steps 00 to 03, in about 10 minutes with 61 GiB.

## Figures and tables of the paper

Step 08 writes Figures 2 to 4 and Supplementary Figures S1 and S2 (PDF), Table 3 (LaTeX), Supplementary Tables S1 and S2
(xlsx) and every number the text quotes (`manuscript_numbers.tex` as LaTeX macros and `manuscript_numbers.tsv` as a table)
to `$PIPELINE_OUT/py/joint/02_integration/08_tables_figures/`, with the tables behind them (`topsets.tsv`,
`application_ifn_counts.tsv`, `application_agreement.tsv`). With `--install` it also copies the figures to
`manuscript/figures/`, the tables to `results/tables/` and `manuscript_numbers.tex` to `manuscript/`, beside
`pipeline_py/`, creating those folders. Figure 1 is a diagram of the design and is not drawn from data.
The MCC of a method at a configuration comes, as every other measure, from its counts summed over the cell types and the
replicates. Supplementary Tables S1 and S2 give it for every method and configuration, with 95% confidence intervals
from the mean confusion matrix: Agresti-Coull for the rates and the delta method for the MCC (`lib/confint.py`).
Figures 2 and S1 show it without error or interval bars. The MCC of each replicate is
used only for the top sets, in the paired tests between methods.

## Citation

Núñez-Nepomuceno D, Jurado-Bascón PP, Carmona-Sáez P. Benchmarking meta-analysis methods for combining single-cell
RNA-seq cohorts. Submitted to Briefings in Bioinformatics.

Code and container: Núñez-Nepomuceno D, Jurado-Bascón PP, Carmona-Sáez P. Zenodo, 2026. doi:10.5281/zenodo.24138233.

## Licence

MIT, in `LICENSE`. The data and the reference files keep the terms of their sources, given in the notes in
`pipeline_py/reference/`.
