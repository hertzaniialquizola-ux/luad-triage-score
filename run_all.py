"""
run_all.py - regenerate EVERYTHING from the frozen data, in order.    Run:  python run_all.py            (about 30-40 minutes)
   python run_all.py --from 05        start at step 05      |   python run_all.py --only 09      one step
Stops at the first error.  A log of this run is saved to results/run_all_log.txt.
"""
import subprocess, sys, time
import config as C
STEPS = ["00_check_data.py", "01_tcga_cohort.py", "02_smoking.py", "03_sbs96.py", "04_features.py", "05_triage_tcga.py", "06_validate_geo.py", "07_probe_qc.py",
         "08_figures.py", "15_paper_figures.py", "16_extra_figures.py", "10_never_smoker_definition.py", "11_methylation_threshold.py", "12_sensitivity.py", "13_geo_original_recipe.py", "09_paper_vs_rebuild.py",
         "14_package_supplement.py"]   # 09 and 14 last: they read everything above (08 re-run at the end would also pick up new files)
args = sys.argv[1:]; steps = STEPS
if "--only" in args: steps = [s for s in STEPS if s.startswith(args[args.index("--only") + 1])]
if "--from" in args: steps = STEPS[[i for i, s in enumerate(STEPS) if s.startswith(args[args.index("--from") + 1])][0]:]
C.RESULTS.mkdir(exist_ok=True); log = open(C.RESULTS / "run_all_log.txt", "a")
for s in steps:
    t0 = time.time(); print(f"\n######## {s} ########", flush=True)
    r = subprocess.run([sys.executable, s], cwd=C.ROOT)
    msg = f"{time.strftime('%Y-%m-%d %H:%M')}  {s}  exit {r.returncode}  {time.time()-t0:.0f}s"; print(msg); log.write(msg + "\n"); log.flush()
    if r.returncode != 0:
        print("STOPPED: fix the error above, then rerun with  python run_all.py --from", s[:2]); sys.exit(r.returncode)
print("\nAll steps finished.")
