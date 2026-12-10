"""Run this after downloading the data:   python 00_check_data.py
It only LOOKS at the files (sizes, first rows) so the loaders can be written against the real formats."""
import config as C

def peek(path, n=3, width=140):
    lines = []
    with open(path, "r", errors="replace") as f:
        for line in f:
            if line.startswith("#"):
                continue
            lines.append(line.rstrip("\n")[:width])
            if len(lines) >= n:
                break
    return lines

print("== TCGA (cBioPortal PanCancer Atlas) ==")
want = ["data_clinical_patient.txt", "data_clinical_sample.txt", "data_mutations.txt",
        "data_mrna_seq_v2_rsem.txt", "data_methylation_hm450.txt", "data_cna.txt"]  # hm450 = CD274 probes live here
for name in want:
    p = C.TCGA_DIR / name
    print(("OK      " if p.exists() else "MISSING ") + name + (f"  ({p.stat().st_size/1e6:,.1f} MB)" if p.exists() else ""))
    if p.exists():
        for l in peek(p):
            print("     ", l)
print("\n== GEO ==")
for name in ["GSE31210_series_matrix.txt.gz", "GSE68465_series_matrix.txt.gz"]:
    p = C.GEO_DIR / name
    print(("OK      " if p.exists() else "MISSING ") + name + (f"  ({p.stat().st_size/1e6:,.1f} MB)" if p.exists() else ""))
for gpl in ["GPL570", "GPL96"]:                       # accept annot.gz, a full-table .txt, or any file starting with the GPL id
    hits = sorted(C.GEO_DIR.glob(gpl + "[.-]*")) if C.GEO_DIR.exists() else []
    print(("OK      " if hits else "MISSING ") + gpl + " annotation" + (": " + ", ".join(h.name for h in hits) if hits else ""))
print("\n== COSMIC ==")
found = sorted(C.COSMIC_DIR.glob("*SBS*")) if C.COSMIC_DIR.exists() else []
for p in found:
    print("OK      ", p.name)
if not found:
    print("MISSING  COSMIC SBS v3.3 signature file (see README)")
