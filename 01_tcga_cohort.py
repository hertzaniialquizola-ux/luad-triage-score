"""
01_tcga_cohort.py  -  build the TCGA analytic cohort and the patient-flow table (566 -> 487?).

Run:  python 01_tcga_cohort.py
Writes: results/tcga_flow_table.csv, results/tcga_cohort.csv, results/tcga_step01_report.txt
Answers reviewer points: Recommended 2 (patient flow), Must-fix 4 (medians vs follow-up), and shows which
numbers in the submitted paper reproduce and which do not.
"""
import sys
import numpy as np
import pandas as pd
import config as C
sys.path.insert(0, str(C.ROOT / "src"))
import survutils as su

T = C.TCGA_DIR
C.RESULTS.mkdir(exist_ok=True)
log = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.append(s)

def read_cbio(path, **kw):
    return pd.read_csv(path, sep="\t", comment="#", low_memory=False, **kw)

def header_ids(path, first_data_col):
    cols = pd.read_csv(path, sep="\t", comment="#", nrows=0).columns.tolist()
    return [c for c in cols[first_data_col:] if c.startswith("TCGA-")]

# ---- clinical (patient + sample)
pat = read_cbio(T / "data_clinical_patient.txt")
smp = read_cbio(T / "data_clinical_sample.txt")
say(f"clinical patients: {pat.PATIENT_ID.nunique()}   clinical samples: {smp.SAMPLE_ID.nunique()}")
say("SAMPLE_TYPE values:", smp.SAMPLE_TYPE.value_counts().to_dict())

# one primary-tumour sample per patient (TCGA barcode suffix -01)
prim = smp[smp.SAMPLE_ID.str.endswith("-01")].drop_duplicates("PATIENT_ID")
say(f"primary-tumour (-01) samples: {len(prim)}")
prim_ids = set(prim.SAMPLE_ID)

# ---- which samples exist in each data layer
mut_ids = set(pd.read_csv(T / "data_mutations.txt", sep="\t", comment="#", usecols=["Tumor_Sample_Barcode"],
                          low_memory=False).Tumor_Sample_Barcode.unique())
rna_ids = set(header_ids(T / "data_mrna_seq_v2_rsem.txt", 2))
cna_ids = set(header_ids(T / "data_cna.txt", 2))
METH_FILE = T / "data_methylation_hm27_hm450_merged.txt"   # the submitted paper evidently used this one (562 samples)
met_ids = set(header_ids(METH_FILE, 4))
layers = {"Mutations (WES)": mut_ids, "RNA-seq RSEM": rna_ids, "Copy number (GISTIC)": cna_ids,
          "Methylation (HM27/HM450 merged)": met_ids}

# ---- survival
pat["event"] = pat.OS_STATUS.astype(str).str.startswith("1").astype(int)
pat["time"] = pd.to_numeric(pat.OS_MONTHS, errors="coerce")
valid_os = pat[(pat.time > 0) & pat.OS_STATUS.notna()]

# ---- flow table, in a fixed order
paper = {"Clinical annotations": 566, "Mutations (WES)": 562, "RNA-seq RSEM": 510,
         "Copy number (GISTIC)": 511, "Methylation (HM27/HM450 merged)": 562}
rows = [("Clinical annotations (patients)", pat.PATIENT_ID.nunique(), paper["Clinical annotations"], "")]
cur = prim_ids.copy()
for name, ids in layers.items():
    rows.append((f"{name}: samples present among primary tumours", len(cur & ids), paper[name], ""))
for name, ids in layers.items():
    before = len(cur); cur &= ids
    rows.append((f"  cumulative complete after requiring {name}", len(cur), None, f"dropped {before-len(cur)}"))
cohort = prim[prim.SAMPLE_ID.isin(cur)].merge(pat, on="PATIENT_ID")
n0 = len(cohort)
cohort = cohort[(cohort.time > 0) & cohort.OS_STATUS.notna()]
rows.append(("  after requiring valid OS_MONTHS > 0 (final analytic cohort)", len(cohort), 487, f"dropped {n0-len(cohort)}"))
flow = pd.DataFrame(rows, columns=["step", "n_this_run", "n_in_submitted_paper", "note"])
flow.to_csv(C.RESULTS / "tcga_flow_table.csv", index=False)
say("\n=== PATIENT FLOW (this run vs submitted paper) ===")
say(flow.to_string(index=False))

# ---- stage, sex, age
def stage_group(s):
    s = str(s).upper()
    if s in ("NAN", "NA", "[NOT AVAILABLE]", "NONE", ""): return "missing"
    if s.startswith("STAGE IV") or s.startswith("STAGE III"): return "III-IV"
    if s.startswith("STAGE II") or s.startswith("STAGE I"): return "I-II"
    return "missing"
cohort["stage_group"] = cohort.AJCC_PATHOLOGIC_TUMOR_STAGE.map(stage_group)
cohort.to_csv(C.RESULTS / "tcga_cohort.csv", index=False)

n = len(cohort); d = int(cohort.event.sum())
age = pd.to_numeric(cohort.AGE, errors="coerce")
say("\n=== DESCRIPTIVES: this run vs submitted paper ===")
cmp_rows = [
    ("analytic cohort n", n, 487),
    ("males", int((cohort.SEX == "Male").sum()), 226),
    ("females", int((cohort.SEX == "Female").sum()), 261),
    ("median age", float(age.median()), 66),
    ("age Q1 / Q3", f"{age.quantile(.25):.0f} / {age.quantile(.75):.0f}", "59 / 73"),
    ("deaths", d, 175),
    ("stage I-II", int((cohort.stage_group == "I-II").sum()), 383),
    ("stage III-IV", int((cohort.stage_group == "III-IV").sum()), 102),
    ("stage missing", int((cohort.stage_group == "missing").sum()), 2),
]
say(pd.DataFrame(cmp_rows, columns=["item", "this_run", "paper"]).to_string(index=False))

# ---- Must-fix 4: three DIFFERENT quantities that the paper's "median survival" may have mixed up
t, e = cohort.time.values, cohort.event.values
med, lo, hi = su.km_median(t, e)
fu, flo, fhi = su.median_followup(t, e)
say("\n=== SURVIVAL SUMMARIES (months) - three different quantities ===")
say(f"median of observed times, everybody (what the paper's 21.5 probably is): {np.median(t):.1f}")
say(f"Kaplan-Meier median overall survival: {med if np.isfinite(med) else 'not reached'}  (95% CI {lo:.1f} - {hi:.1f})"
    if np.isfinite(med) else "Kaplan-Meier median overall survival: not reached")
say(f"median follow-up (reverse Kaplan-Meier): {fu:.1f}  (95% CI {flo:.1f} - {fhi:.1f})")
say(f"survival at 12 / 24 / 36 / 60 months: " + " / ".join(f"{su.survival_at(t, e, m):.2f}" for m in (12, 24, 36, 60)))

# ---- CD274 promoter methylation sanity check (reviewer Must-fix 3)
want = set(C.METH_PROBES); rows_ = {}
with open(METH_FILE) as f:
    hdr = f.readline().rstrip("\n").split("\t")
    for line in f:
        key = line.split("\t", 1)[0]
        if key in want:
            rows_[key] = pd.to_numeric(pd.Series(line.rstrip("\n").split("\t")[4:], index=hdr[4:]), errors="coerce")
            if len(rows_) == len(want): break
meth = pd.DataFrame(rows_)
meth["CD274_meth_mean"] = meth[C.METH_PROBES].mean(axis=1, skipna=False)
meth_c = meth.reindex(cohort.SAMPLE_ID)
meth_c.index.name = "SAMPLE_ID"; meth_c.to_csv(C.RESULTS / "cd274_methylation_step01.csv")
m = meth_c.CD274_meth_mean.dropna()
say("\n=== CD274 PROMOTER METHYLATION in the analytic cohort (mean of the 2 probes) ===")
say(f"n with both probes: {len(m)}   median {m.median():.3f}   Q1-Q3 {m.quantile(.25):.3f}-{m.quantile(.75):.3f}   "
    f"5th-95th pct {m.quantile(.05):.3f}-{m.quantile(.95):.3f}   max {m.max():.3f}")
say(f"tumours with mean beta > {C.METH_BETA_THRESHOLD}: {(m > C.METH_BETA_THRESHOLD).sum()}   "
    f"(paper: median .118, 'IQR' .027-.412, 13 tumours > .30)")
say(f"tumours with mean beta > 0.412 (the paper's 'upper quartile'): {(m > 0.412).sum()}")
open(C.RESULTS / "tcga_step01_report.txt", "w").write("\n".join(log))
print("\nSaved: results/tcga_flow_table.csv, results/tcga_cohort.csv, results/tcga_step01_report.txt")
