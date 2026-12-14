"""Quantitative tumor features from the expert GTV mask (pilot, SimpleITK only).

For every C:\\CT_Test\\nifti\\<PID>_gtv.nii.gz, computes shape + HU intensity features
and writes C:\\CT_Test\\out\\features.csv (one row per patient).
Usage: python extract_features.py
"""
import glob
import os

import numpy as np
import pandas as pd
import SimpleITK as sitk

NIFTI_ROOT = r"C:\CT_Test\nifti"
OUT_ROOT = r"C:\CT_Test\out"


def features(pid):
    ct = sitk.ReadImage(os.path.join(NIFTI_ROOT, f"{pid}_ct.nii.gz"))
    m = sitk.ReadImage(os.path.join(NIFTI_ROOT, f"{pid}_gtv.nii.gz"), sitk.sitkUInt8)
    m.CopyInformation(ct)
    # treat the whole GTV as one label (some patients have several tumor components)
    m = sitk.Cast(m > 0, sitk.sitkUInt8)

    shape = sitk.LabelShapeStatisticsImageFilter()
    shape.SetComputePerimeter(True)
    shape.SetComputeFeretDiameter(True)
    shape.Execute(m)
    inten = sitk.LabelIntensityStatisticsImageFilter()
    inten.Execute(m, ct)

    n_components = sitk.ConnectedComponentImageFilter()
    n_components.Execute(m)

    vol_mm3 = shape.GetPhysicalSize(1)
    area = shape.GetPerimeter(1)  # surface area in mm^2 for 3D images
    sphericity = (np.pi ** (1 / 3)) * (6 * vol_mm3) ** (2 / 3) / area if area else np.nan
    return {
        "PatientID": pid,
        "volume_cc": vol_mm3 / 1000,
        "surface_area_mm2": area,
        "surface_to_volume": area / vol_mm3,
        "sphericity": sphericity,
        "max_diameter_mm": shape.GetFeretDiameter(1),
        "elongation": shape.GetElongation(1),
        "flatness": shape.GetFlatness(1),
        "n_components": n_components.GetObjectCount(),
        "hu_mean": inten.GetMean(1),
        "hu_std": inten.GetStandardDeviation(1),
        "hu_skewness": inten.GetSkewness(1),
        "hu_kurtosis": inten.GetKurtosis(1),
        "hu_median": inten.GetMedian(1),
    }


if __name__ == "__main__":
    rows = []
    for path in sorted(glob.glob(os.path.join(NIFTI_ROOT, "*_gtv.nii.gz"))):
        pid = os.path.basename(path).replace("_gtv.nii.gz", "")
        try:
            rows.append(features(pid))
        except Exception as e:
            print(f"{pid}: FAILED - {e}")
    df = pd.DataFrame(rows)
    os.makedirs(OUT_ROOT, exist_ok=True)
    out = os.path.join(OUT_ROOT, "features.csv")
    df.to_csv(out, index=False)
    print(df.round(2).to_string(index=False))
    print(f"\n{len(df)} patients -> {out}")
