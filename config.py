"""
config.py - every analysis choice that must NOT change between development and validation.
Edit this file deliberately and note the date; do not tweak values after seeing validation results.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
TCGA_DIR = DATA / "tcga_luad_pan_can_atlas_2018"          # extracted cBioPortal study folder
GEO_DIR = DATA / "geo"                                    # series matrix + platform annotation files
COSMIC_DIR = DATA / "cosmic"                              # COSMIC_v3.3_SBS_GRCh37.txt

SEED = 20261010
CV_FOLDS = 10                  # stratified by event status, standardisation learned inside each fold
N_BOOT_CI = 1000               # bootstrap resamples for C-index / correlation CIs
N_BOOT_OPTIMISM = 200          # bootstrap resamples for optimism correction (whole pipeline re-run each time)
LASSO_N_LAMBDA = 50
LASSO_RULE = "min"             # primary: highest mean out-of-fold C; "1se" run as sensitivity analysis

# --- risk convention (see survutils.py): higher value = higher hazard, for every marker
# --- never-smokers in TCGA are defined from the clinical smoking-history field, NOT from SBS4

# --- gene sets (fixed)
HLA_GENES = ["HLA-A", "HLA-B", "HLA-C", "HLA-DRA", "HLA-DRB1"]
WNT_GENES = ["CTNNB1", "WNT5A", "MYC", "AXIN2", "LEF1", "TCF7", "FZD1", "DKK1"]
IFN_GENES_MODIFIED = ["IFNG", "STAT1", "CXCL9", "CXCL10", "IDO1", "PRF1", "GZMA", "HLA-DRA", "CD8A", "TIGIT"]
IFN_GENES_AYERS = ["IFNG", "STAT1", "CCR5", "CXCL9", "CXCL10", "CXCL11", "IDO1", "PRF1", "GZMA", "HLA-DRA"]  # original 10-gene panel (sensitivity)
CD274 = "CD274"

# --- methylation
METH_PROBES = ["cg02823866", "cg19724470"]    # CD274 TSS200 and 5'UTR
METH_BETA_THRESHOLD = 0.30                    # needs a citation or a data-driven justification (reviewer 3)

# --- ten candidate predictors for the LASSO Cox model (order fixed)
CANDIDATES = ["TMB", "SBS4", "CD274_meth", "IFNG_score", "WNT_score", "CD8A", "HLA_mean",
              "CNA_burden", "CD274_expr", "EGFR_mut"]

# --- smoking (GDC clinical exposure.tsv; NOT derived from SBS4)
SMOKING_FILE = TCGA_DIR / "exposure.tsv"
NEVER_LABELS = ["Lifelong Non-Smoker"]
EVER_LABELS = ["Current Smoker", "Current Reformed Smoker for < or = 15 yrs", "Current Reformed Smoker for > 15 yrs",
               "Current Reformed Smoker, Duration Not Specified"]          # everything else = unknown

# --- mutational signatures (SBS96)
SBS_VARIANT_TYPE = "SNP"                       # single-base substitutions ONLY (indels/ONP have no SBS96 channel)
SBS_CLASSES_PAPER = ["Missense_Mutation", "Nonsense_Mutation", "Splice_Site", "Nonstop_Mutation"]   # non-synonymous SNVs (primary)
SBS_SIGNATURES = ["SBS1", "SBS2", "SBS4", "SBS5", "SBS6", "SBS13"]           # the six of interest in the submitted paper
SBS4_DOMINANT = 0.30                          # SBS4 weight > 0.30
AGING_DOMINANT = 0.40                         # SBS1+SBS5 weight > 0.40 (and SBS4 <= 0.30)
SBS_MIN_SNV_FLAG = 50                         # samples with fewer SNVs get a "low count" flag
COSMIC_FILE = COSMIC_DIR / "COSMIC_v3.3.1_SBS_GRCh37.txt"

# --- step 04 additions (feature building)
WNT_GENES_7 = [g for g in WNT_GENES if g != "AXIN2"]    # PRIMARY WNT score: AXIN2 has no probe on GPL96 (GSE68465), so 7 genes everywhere
WNT_PRIMARY = "7gene"                                    # "7gene" (primary) or "8gene" (sensitivity, TCGA and GSE31210 only)
TMB_EXOME_MB = 38.0                                      # Mb used by the TCGA PanCancer Atlas for TMB
NONSYN_CLASSES = ["Missense_Mutation", "Nonsense_Mutation", "Splice_Site", "Nonstop_Mutation", "Frame_Shift_Del",
                  "Frame_Shift_Ins", "In_Frame_Del", "In_Frame_Ins", "Translation_Start_Site"]   # for TMB and EGFR_mut

# --- step 06: external validation (decided on 2026-10-10 BEFORE the locked model was applied to any GEO cohort)
GEO_LOG_FLOOR = 1.0                        # both series matrices hold MAS5 intensities (not log): value = log2(max(x, 1))
GEO_ZSCORE_WITHIN_COHORT = True            # PRIMARY: z-score each gene score inside each cohort (no outcome information used);
                                           # sensitivity: apply TCGA means/SDs unchanged
GSE31210_EXCLUDE_FLAGGED = True            # PRIMARY: drop the 22 patients the data curators flag "exclude for prognosis analysis
                                           # due to incomplete resection or adjuvant therapy"; sensitivity: keep them
GEO_SEED = 20261011
