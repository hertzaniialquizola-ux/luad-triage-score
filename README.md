# Multi-omic prognostic score vs CD274 expression in lung adenocarcinoma: analysis code

Code that regenerates every number, table and figure in the manuscript *"A Multi-Omic Prognostic Score Compared with CD274 Expression in Lung Adenocarcinoma: Development in TCGA and Evaluation in Two External Cohorts"* (submitted to NHSJS Reports) from public data.

Data: TCGA-LUAD PanCancer Atlas (development, n = 487), GSE31210 (n = 204) and GSE68465 (n = 442) (external evaluation).
The raw data are **not** stored in this repository; download them as described below. Derived result tables and figures are in `results/`, and the supplementary workbook is `release/Supplementary_Tables.xlsx`.

## Requirements
Python 3.13 (tested with 3.13.9). Package versions used are listed in `release/MANIFEST.txt` (numpy 2.3.5, pandas 2.3.3, scipy 1.18.1, matplotlib 3.10.6, seaborn 0.13.2, lifelines 0.30.3, openpyxl 3.1.5).

    pip install -r requirements.txt
    python tests/test_survutils.py           # unit tests of the survival functions
    python tests/crosscheck_lifelines.py     # compares our implementation with the lifelines package

## Data (download into `data/`)
| What | Source | Save as |
|---|---|---|
| TCGA-LUAD PanCancer Atlas | cBioPortal study `luad_tcga_pan_can_atlas_2018` (https://www.cbioportal.org) | extract to `data/tcga_luad_pan_can_atlas_2018/` |
| TCGA smoking history | GDC clinical exposure table for TCGA-LUAD | `data/tcga_luad_pan_can_atlas_2018/exposure.tsv` |
| GSE31210 | https://ftp.ncbi.nlm.nih.gov/geo/series/GSE31nnn/GSE31210/matrix/GSE31210_series_matrix.txt.gz | `data/geo/` |
| GSE68465 | https://ftp.ncbi.nlm.nih.gov/geo/series/GSE68nnn/GSE68465/matrix/GSE68465_series_matrix.txt.gz | `data/geo/` |
| Platform tables GPL570 and GPL96 | the full-table downloads from the GEO platform pages | `data/geo/GPL570-55999.txt`, `data/geo/GPL96-57554.txt` |
| COSMIC v3.3.1 SBS signatures (GRCh37) | https://cancer.sanger.ac.uk/signatures/downloads/ (free account; not redistributed here) | `data/cosmic/COSMIC_v3.3.1_SBS_GRCh37.txt` |

`release/MANIFEST.txt` lists the SHA-256 checksum, size and download date of every input file used for the reported results.
Run `python 00_check_data.py` to check that the files are in place.

## Run
    python run_all.py              # all steps in order, about 15 minutes
    python run_all.py --from 06    # resume from step 06

| Step | Script | Produces |
|---|---|---|
| 00 | `00_check_data.py` | which input files are present |
| 01 | `01_tcga_cohort.py` | patient flow 566 to 487, descriptives, Kaplan-Meier medians, CD274 methylation summary |
| 02 | `02_smoking.py` | clinical smoking group per patient |
| 03 | `03_sbs96.py` | SNV-only 96-channel matrix, COSMIC fit, signature classes |
| 04 | `04_features.py` | the ten candidate predictors |
| 05 | `05_triage_tcga.py` | Cox-LASSO, optimism correction, nested cross-validation, locked model |
| 06 | `06_validate_geo.py` | locked model applied to GSE31210 and GSE68465 |
| 07 | `07_probe_qc.py` | microarray probe checks (no survival data) |
| 08 | `08_figures.py` | figure files for the TCGA analysis |
| 15, 16 | `15_paper_figures.py`, `16_extra_figures.py` | Kaplan-Meier figures and the signature-class and WNT/IFN-gamma quadrant figures |
| 10 | `10_never_smoker_definition.py` | effect of different never-smoker definitions |
| 11 | `11_methylation_threshold.py` | methylation threshold sweep and mixture model |
| 12 | `12_sensitivity.py` | LASSO sensitivity analyses; single-gene and leave-one-out analyses |
| 13 | `13_geo_original_recipe.py` | external evaluation with the originally submitted probe recipe |
| 09 | `09_paper_vs_rebuild.py` | submitted value vs regenerated value for every reported number |
| 14 | `14_package_supplement.py` | `release/`: supplementary workbook, manifest, code archive |

## Analysis choices fixed in `config.py` before the external cohorts were scored
1. Risk direction: for every marker a higher value means higher hazard; C < 0.5 means a higher value goes with longer survival.
2. TCGA never-smokers come from the clinical smoking-history field (GDC exposure table), not from SBS4.
3. LASSO: 10-fold cross-validation stratified by event; penalty chosen on mean out-of-fold Harrell C ("min" rule); "1se" run as a sensitivity analysis.
4. TCGA performance: apparent C, Harrell bootstrap optimism-corrected C (200 resamples, whole pipeline re-run), and nested 10-fold cross-validation.
5. Locked model: `results/triage_fit_tcga.json`, written by step 05 and only read afterwards.
6. External cohorts: gene scores are z-scored within each cohort; fixed probe sets shared by both arrays; the WNT score uses seven genes (GPL96 has no AXIN2).
7. GSE31210: the 22 patients flagged "exclude for prognosis analysis" are excluded; keeping them is a sensitivity analysis.
8. Kaplan-Meier median survival and reverse-Kaplan-Meier median follow-up are reported separately.

## AI assistance
The analysis scripts were written and tested with assistance from Claude (Anthropic). The author ran every script, checked the outputs, and takes responsibility for the code and results.

## Citation and license
See `CITATION.cff`. Code is released under the MIT license (`LICENSE`). Input data remain under the terms of their original sources (TCGA/cBioPortal, GEO, COSMIC).
