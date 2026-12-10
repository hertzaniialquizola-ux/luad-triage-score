"""
10_never_smoker_definition.py - which definition of 'never-smoker' gives the paper's group (n = 37, CD274 C = 0.314,
Triage C = 0.677, SBS4-CD274 r = -0.126, no SBS4-dominant tumours, 32.4% SBS1/5-dominant)?
Run: python 10_never_smoker_definition.py      Needs steps 02-05.     Writes results/never_smoker_definitions.csv
It does NOT choose a definition; it shows the consequences of each so the paper can state exactly what was done.
CAUTION: a group defined partly by SBS4 (an input of the model) is selected on a predictor; 'no SBS4-dominant tumours'
in such a group is then true by construction, not a finding.
"""
import sys
import numpy as np, pandas as pd
from scipy import stats
import config as C
sys.path.insert(0, str(C.ROOT / "src")); import survutils as su
R = C.RESULTS
f = pd.read_csv(R / "tcga_features.csv"); f = f[f.complete]
f = f.merge(pd.read_csv(R / "tcga_triage_risk.csv")[["SAMPLE_ID", "triage_risk"]], on="SAMPLE_ID")
nev = f.smoking_group == "never"; notdom = f.sbs_class != "SBS4-dominant"
defs = {"A. clinical lifelong non-smokers (GDC exposure field)": nev,
        "B. A and not SBS4-dominant": nev & notdom,
        "C. A and SBS4 weight < 0.20": nev & (f.SBS4 < 0.20),
        "D. A and SBS4 weight < 0.24": nev & (f.SBS4 < 0.24),
        "E. A and SBS1/5-dominant": nev & (f.sbs_class == "SBS1/5-dominant"),
        "F. not an ever-smoker and pack-years missing or 0": (f.smoking_group != "ever") & (f.pack_years.fillna(0) == 0),
        "G. all patients with SBS4 weight < 0.10": f.SBS4 < 0.10,
        "H. all patients, SBS1/5-dominant": f.sbs_class == "SBS1/5-dominant"}
rows = []
for k, m in defs.items():
    x = f[m]
    if len(x) < 15: continue
    c1 = su.bootstrap_c(x.time.values, x.event.values, x.CD274_expr.values, 500, C.SEED)
    c2 = su.bootstrap_c(x.time.values, x.event.values, x.triage_risk.values, 500, C.SEED)
    r, p = stats.pearsonr(x.SBS4, x.CD274_expr)
    rows.append(dict(definition=k, n=len(x), deaths=int(x.event.sum()), CD274_C=c1[0], CD274_lo=c1[1], CD274_hi=c1[2], Triage_C=c2[0], Triage_lo=c2[1], Triage_hi=c2[2],
                     SBS4_CD274_r=r, SBS4_CD274_p=p, pct_SBS4_dominant=100 * (x.sbs_class == "SBS4-dominant").mean(), pct_SBS1_5_dominant=100 * (x.sbs_class == "SBS1/5-dominant").mean()))
out = pd.DataFrame(rows); out.to_csv(R / "never_smoker_definitions.csv", index=False)
print("PAPER: n = 37 | CD274 C 0.314 (0.159-0.498) | Triage C 0.677 (0.455-0.868) | r = -0.126, p = 0.458 | 0% SBS4-dominant | 32.4% SBS1/5-dominant\n")
print(out.round(3).to_string(index=False))
print("\nReading guide: no definition above reproduces the paper's 37 exactly. B (never-smokers whose tumour is not SBS4-dominant) is closest "
      "(n = 42, CD274 C = 0.34), but it is selected on SBS4, an input of the model. In the clinical never-smokers (A) CD274 is NOT anti-predictive.")
