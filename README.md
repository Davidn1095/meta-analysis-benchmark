# scrnaseq-meta-analysis-benchmark

Code for the analyses in "Benchmarking meta-analysis methods for combining single-cell RNA-seq datasets" (Núñez-Nepomuceno et al., submitted).

Twelve meta-analysis methods and a merged analysis of all donors are compared on simulated cohorts, in which the differentially expressed genes are known, and on four cohorts of peripheral blood mononuclear cells from systemic lupus erythematosus. The cohorts are simulated with splatPop, with parameters estimated from the lupus cohorts.

## Data

| Cohort | Cases | Controls | Source | Reference |
|---|---|---|---|---|
| GSE174188 | 162 | 99 | Human Cell Atlas Data Portal, CELLxGENE | [Perez et al., Science 2022](https://doi.org/10.1126/science.abf1970) |
| GSE135779, paediatric | 33 | 11 | GEO | [Nehar-Belaid et al., Nat Immunol 2020](https://doi.org/10.1038/s41590-020-0743-0) |
| GSE135779, adult | 7 | 5 | GEO | [Nehar-Belaid et al., Nat Immunol 2020](https://doi.org/10.1038/s41590-020-0743-0) |
| GSE298578 | 9 | 5 | SRA | [Balasubramanian et al., Nat Immunol 2025](https://doi.org/10.1038/s41590-025-02297-2) |

## Software

Analyses were run in the container image `ghcr.io/davidn1095/sc-meta-analysis:2026.11d` (digest `sha256:16b15153264476fbf1bf6caef6cda2f96ab2e0713618347695f38427eb6aa15a`), also archived as an Apptainer file in Zenodo ([10.5281/zenodo.24138233](https://doi.org/10.5281/zenodo.24138233)). Its package versions are in `container/`. Main packages: scanpy 1.12.4, scvi-tools 1.5.1, CellTypist 1.7.1, decoupler 2.2.0, decontX 1.10.0, scDblFinder 1.26.9, splatter 1.36.0, edgeR 4.10.7, limma 3.68.5, MetaDE 1.0.5, metap 1.14 and AWFisher 1.26.0. Cell Ranger 10.0.0 was run outside the container.

The scripts in `pipeline_py/` are numbered in the order they run: processing of the lupus cohorts (00 to 03), differential expression per cohort and the merged analysis (04), the meta-analysis methods (05), the simulation (06 and 07) and the figures and tables (08).

## Test

`tests/run_test.sh` reruns the analysis from the pseudobulk profiles archived in Zenodo and compares the results with those of the paper. It needs only this code, the container image and the test data, and takes 1 to 1.5 hours on one node.

## Citation

Núñez-Nepomuceno D, Jurado-Bascón PP, Carmona-Sáez P. Benchmarking meta-analysis methods for combining single-cell RNA-seq datasets. Submitted.

## Licence

MIT.
