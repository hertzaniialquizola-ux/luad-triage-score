"""
03_sbs96.py - 96-channel SBS matrix + COSMIC v3.3 signature fitting (NNLS) for the TCGA cohort.

Answers reviewer Must-fix 6: exactly which variants enter the matrix, genome build, trinucleotide procedure.
 * Only single-base substitutions (Variant_Type == "SNP") are used; indels (DEL/INS) and ONP never enter.
 * Genome build is read from the file (NCBI_Build); the trinucleotide context comes from the MAF's CONTEXT column
   (11-bp reference sequence centred on the variant); substitutions are collapsed to the pyrimidine strand.
Two matrices are built:  'paper' = non-synonymous SNVs only (what the Methods described, minus indels)  <- PRIMARY
                         'allsnv' = every SNV in the MAF (sensitivity analysis)
Run:  python 03_sbs96.py   (needs scipy for nnls)
"""
import numpy as np
import pandas as pd
from scipy.optimize import nnls
import config as C

COMP = str.maketrans("ACGT", "TGCA")
def revcomp(s): return s.translate(COMP)[::-1]

coh = pd.read_csv(C.RESULTS / "tcga_cohort.csv")
smk = pd.read_csv(C.RESULTS / "tcga_smoking.csv")[["SAMPLE_ID", "smoking_group"]]
samples = coh.SAMPLE_ID.tolist()

cols = ["Tumor_Sample_Barcode", "NCBI_Build", "Variant_Type", "Variant_Classification", "Reference_Allele",
        "Tumor_Seq_Allele2", "CONTEXT"]
maf = pd.read_csv(C.TCGA_DIR / "data_mutations.txt", sep="\t", comment="#", usecols=cols, low_memory=False)
maf = maf[maf.Tumor_Sample_Barcode.isin(samples)]
print("=== INPUT ===")
print("genome build(s) in file:", maf.NCBI_Build.unique().tolist())
print("variants in cohort samples, by Variant_Type:", maf.Variant_Type.value_counts().to_dict())

snv = maf[maf.Variant_Type == C.SBS_VARIANT_TYPE].copy()
for c_ in ("Reference_Allele", "Tumor_Seq_Allele2", "CONTEXT"):
    snv[c_] = snv[c_].astype(str).str.upper()
ok = (snv.Reference_Allele.isin(list("ACGT")) & snv.Tumor_Seq_Allele2.isin(list("ACGT")) &
      (snv.Reference_Allele != snv.Tumor_Seq_Allele2) & (snv.CONTEXT.str.len() == 11) &
      snv.CONTEXT.str.fullmatch("[ACGT]{11}") & (snv.CONTEXT.str[5] == snv.Reference_Allele))
print(f"SNVs: {len(snv)}; usable (valid bases, context centred on the reference base): {int(ok.sum())}")
snv = snv[ok].copy()

def channel(ctx, ref, alt):
    tri = ctx[4:7]
    if ref in "AG":
        tri, ref, alt = revcomp(tri), revcomp(ref), revcomp(alt)
    return f"{tri[0]}[{ref}>{alt}]{tri[2]}"
snv["channel"] = [channel(a, b, c_) for a, b, c_ in zip(snv.CONTEXT, snv.Reference_Allele, snv.Tumor_Seq_Allele2)]

cos = pd.read_csv(C.COSMIC_FILE, sep="\t", index_col=0)
channels = cos.index.tolist(); assert len(channels) == 96 and set(snv.channel) <= set(channels)
S = cos[C.SBS_SIGNATURES].values
print("\nvariant classes entering the PRIMARY matrix:", C.SBS_CLASSES_PAPER)
print("signatures fitted:", C.SBS_SIGNATURES, "| COSMIC file:", C.COSMIC_FILE.name)

def build(df):
    mat = pd.crosstab(df.Tumor_Sample_Barcode, df.channel).reindex(index=samples, columns=channels, fill_value=0).fillna(0)
    return mat.astype(int)

def fit(mat):
    rows = []
    for s_, x in zip(mat.index, mat.values.astype(float)):
        n = x.sum()
        if n == 0:
            rows.append([s_, 0] + [np.nan] * len(C.SBS_SIGNATURES) + [np.nan]); continue
        w, _ = nnls(S, x); rec = S @ w
        cs = float(x @ rec / (np.linalg.norm(x) * np.linalg.norm(rec))) if rec.any() else np.nan
        rows.append([s_, int(n)] + (w / w.sum()).tolist() + [cs])
    out = pd.DataFrame(rows, columns=["SAMPLE_ID", "n_snv"] + [f"w_{s}" for s in C.SBS_SIGNATURES] + ["cosine"])
    w4 = out["w_SBS4"]; age = out["w_SBS1"] + out["w_SBS5"]
    out["sbs_class"] = np.select([out.n_snv == 0, w4 > C.SBS4_DOMINANT, age > C.AGING_DOMINANT],
                                 ["no SNVs", "SBS4-dominant", "SBS1/5-dominant"], default="Other")
    out["low_count"] = out.n_snv < C.SBS_MIN_SNV_FLAG
    return out

res = {}
for key, df in {"paper": snv[snv.Variant_Classification.isin(C.SBS_CLASSES_PAPER)], "allsnv": snv}.items():
    mat = build(df); w = fit(mat)
    mat.to_csv(C.RESULTS / f"sbs96_matrix_{key}.csv"); w.to_csv(C.RESULTS / f"sbs_weights_{key}.csv", index=False)
    res[key] = w
    w2 = w.merge(smk, on="SAMPLE_ID", how="left")
    print(f"\n=== {key.upper()} matrix: {int(mat.values.sum())} SNVs in {len(mat)} tumours ===")
    print(f"SNVs per tumour: median {w.n_snv.median():.0f} (IQR {w.n_snv.quantile(.25):.0f}-{w.n_snv.quantile(.75):.0f}); "
          f"tumours with < {C.SBS_MIN_SNV_FLAG} SNVs: {int(w.low_count.sum())}; tumours with 0: {int((w.n_snv == 0).sum())}")
    print(f"fit quality, cosine similarity: median {w.cosine.median():.3f} (IQR {w.cosine.quantile(.25):.3f}-{w.cosine.quantile(.75):.3f}); "
          f"< 0.80 in {int((w.cosine < 0.8).sum())} tumours")
    print("signature class counts:", w.sbs_class.value_counts().to_dict(), "   (submitted paper, n=487: SBS4 374 / SBS1/5 44 / Other 69)")
    print("\nclass by smoking group (rows = smoking group):")
    print(pd.crosstab(w2.smoking_group, w2.sbs_class, margins=True).to_string())
    print("\nmedian SBS4 weight by smoking group:", w2.groupby("smoking_group").w_SBS4.median().round(3).to_dict())
