"""Which lung lobe is each tumor in?  (expert GTV x MONAI lobes)

The dense tumor itself is usually NOT labelled as lung by the lobe model, so we look at
the GTV plus a 5 mm shell around it and count which lobe labels fall there.
Outputs C:\\CT_Test\\out\\tumor_location.csv with, per patient:
  lobe            dominant lobe (most voxels in GTV + 5 mm shell)
  side            L / R
  upper_lobe      1 if dominant lobe is an upper lobe, else 0 (middle + lower = 0)
  right_side      1 if right lung
  multi_lobe      1 if a second lobe has >= 20% of the lobe voxels (tumor crosses a fissure)
  lobe_fraction   share of lobe voxels belonging to the dominant lobe
  lung_contact    share of the GTV+shell that is lung at all (low = central/hilar tumor)
  central         1 if no lobe within 5 mm (search widened to 10/20/30 mm, see search_mm)
  frac_<lobe>     share per lobe
Usage: python tumor_location.py           (all patients with both files)
"""
import glob
import os

import numpy as np
import pandas as pd
import SimpleITK as sitk

NIFTI_ROOT = r"C:\CT_Test\nifti"
OUT_ROOT = r"C:\CT_Test\out"
SHELL_MM = 5.0
# label values written by segment_lungs.py (1..5 in LOBES order)
LOBE_NAMES = {1: "upper_left", 2: "lower_left", 3: "upper_right", 4: "middle_right", 5: "lower_right"}


def locate(pid):
    gtv = sitk.ReadImage(os.path.join(NIFTI_ROOT, f"{pid}_gtv.nii.gz"), sitk.sitkUInt8)
    lobes = sitk.ReadImage(os.path.join(OUT_ROOT, f"{pid}_lobes.nii.gz"), sitk.sitkUInt8)
    lobes = sitk.Resample(lobes, gtv, sitk.Transform(), sitk.sitkNearestNeighbor, 0)  # same grid, safety

    lab_arr = sitk.GetArrayViewFromImage(lobes)
    # central/hilar tumors may not touch lung within 5 mm: widen the search, and flag them
    for mm in (SHELL_MM, 10.0, 20.0, 30.0):
        radius = [max(1, int(round(mm / s))) for s in gtv.GetSpacing()]
        r = sitk.GetArrayFromImage(sitk.BinaryDilate(gtv > 0, radius, sitk.sitkBall)).astype(bool)
        lab = lab_arr[r]
        counts = {k: int((lab == k).sum()) for k in LOBE_NAMES}
        in_lobes = sum(counts.values())
        if in_lobes >= 50:
            break
    row = {"PatientID": pid, "search_mm": mm, "central": int(mm > SHELL_MM),
           "lung_contact": in_lobes / max(1, r.sum()) if mm == SHELL_MM else 0.0}
    if in_lobes == 0:
        return {**row, "lobe": "none"}
    fr = {LOBE_NAMES[k]: v / in_lobes for k, v in counts.items()}
    ordered = sorted(fr.items(), key=lambda kv: -kv[1])
    top = ordered[0][0]
    row.update({
        "lobe": top,
        "side": "R" if top.endswith("right") else "L",
        "upper_lobe": int(top.startswith("upper")),
        "right_side": int(top.endswith("right")),
        "multi_lobe": int(ordered[1][1] >= 0.20),
        "lobe_fraction": ordered[0][1],
        **{f"frac_{k}": v for k, v in fr.items()},
    })
    return row


def main():
    pids = sorted(os.path.basename(f).split("_")[0] for f in glob.glob(os.path.join(OUT_ROOT, "*_lobes.nii.gz")))
    rows = []
    for pid in pids:
        if not os.path.exists(os.path.join(NIFTI_ROOT, f"{pid}_gtv.nii.gz")):
            continue
        row = locate(pid)
        rows.append(row)
        print(f"{pid}: {row['lobe']:<13} top={row.get('lobe_fraction', 0):.2f} "
              f"multi={row.get('multi_lobe', '-')} lung_contact={row['lung_contact']:.2f}")
    df = pd.DataFrame(rows)
    path = os.path.join(OUT_ROOT, "tumor_location.csv")
    df.to_csv(path, index=False)
    print(f"\n{len(df)} patients -> {path}")
    print(df.lobe.value_counts().to_string())


if __name__ == "__main__":
    main()
