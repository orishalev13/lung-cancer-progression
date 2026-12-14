"""Add one or more NSCLC-Radiomics patients end to end:
download (IDC) -> NIfTI -> MONAI lung lobes -> refresh features + tumour location.

Usage:  .venv\\Scripts\\python.exe add_patient.py LUNG1-031 [LUNG1-032 ...] [--force]
Steps already done for a patient are skipped (--force re-runs the lobe segmentation).
Segmentation takes ~5-12 min per patient on CPU. Exit code 0 = all patients ready.
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
NIFTI_ROOT = r"C:\CT_Test\nifti"
OUT_ROOT = r"C:\CT_Test\out"


def run(script, *args):
    print(f"\n=== {script} {' '.join(args)}", flush=True)
    env = dict(os.environ, MLFLOW_DISABLE_AGENT_HINT="1")
    return subprocess.call([sys.executable, os.path.join(HERE, script), *args], cwd=HERE, env=env)


def main():
    force = "--force" in sys.argv
    pids = [a.upper() for a in sys.argv[1:] if not a.startswith("--")]
    if not pids:
        sys.exit(__doc__)
    failed = []
    for pid in pids:
        ok = True
        if not os.path.exists(os.path.join(NIFTI_ROOT, f"{pid}_gtv.nii.gz")):
            ok = run("download_idc.py", pid) == 0 and run("convert_to_nifti.py", pid) == 0
        if ok and (force or not os.path.exists(os.path.join(OUT_ROOT, f"{pid}_lobes.nii.gz"))):
            ok = run("segment_lungs.py", pid) == 0
        ok = ok and os.path.exists(os.path.join(OUT_ROOT, f"{pid}_lobes.nii.gz"))
        print(f"\n{pid}: {'READY' if ok else 'FAILED'}", flush=True)
        if not ok:
            failed.append(pid)
    # cheap, all patients: keep the tables in step with the new cases
    run("extract_features.py")
    run("tumor_location.py")
    print("\nDONE" if not failed else f"\nFAILED: {' '.join(failed)}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
