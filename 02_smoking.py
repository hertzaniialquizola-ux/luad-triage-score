"""
02_smoking.py - smoking groups from the GDC clinical 'exposure.tsv' (independent of mutational signatures).
Run:  python 02_smoking.py      Writes results/tcga_smoking.csv and prints counts.
"""
import numpy as np
import pandas as pd
import config as C

coh = pd.read_csv(C.RESULTS / "tcga_cohort.csv")
e = pd.read_csv(C.SMOKING_FILE, sep="\t", na_values=["'--", "--"], dtype=str)
e = e.rename(columns={"cases.submitter_id": "PATIENT_ID", "exposures.tobacco_smoking_status": "smoking_status",
                      "exposures.pack_years_smoked": "pack_years"})[["PATIENT_ID", "smoking_status", "pack_years"]]
assert e.PATIENT_ID.is_unique
m = coh[["PATIENT_ID", "SAMPLE_ID", "time", "event"]].merge(e, on="PATIENT_ID", how="left")
m["pack_years"] = pd.to_numeric(m.pack_years, errors="coerce")
m["smoking_group"] = np.select([m.smoking_status.isin(C.NEVER_LABELS), m.smoking_status.isin(C.EVER_LABELS)],
                               ["never", "ever"], default="unknown")
m.to_csv(C.RESULTS / "tcga_smoking.csv", index=False)
print("=== Smoking status (GDC exposure.tsv) in the analytic cohort, n =", len(m), "===")
print(m.smoking_status.fillna("(missing)").value_counts().to_string())
g = m.groupby("smoking_group").agg(n=("event", "size"), deaths=("event", "sum"), median_pack_years=("pack_years", "median"))
print("\n", g.to_string())
print("\nSubmitted paper: 37 never-smokers (defined by an unstated 'proxy'); here: "
      f"{(m.smoking_group == 'never').sum()} lifelong non-smokers, {int(m[m.smoking_group == 'never'].event.sum())} deaths")
