"""Convert a downloaded Lung1 patient (CT DICOM + expert DICOM SEG) to NIfTI.

Writes C:\\CT_Test\\nifti\\<PID>_ct.nii.gz and <PID>_gtv.nii.gz (same grid).
Usage: python convert_to_nifti.py LUNG1-001 [LUNG1-002 ...]   (no args = all downloaded patients)
"""
import glob
import os
import sys

import highdicom as hd
import numpy as np
import pydicom
import SimpleITK as sitk

DICOM_ROOT = r"C:\CT_Test\dicom"
NIFTI_ROOT = r"C:\CT_Test\nifti"


def read_ct(ct_dir):
    reader = sitk.ImageSeriesReader()
    files = reader.GetGDCMSeriesFileNames(ct_dir)
    reader.SetFileNames(files)
    img = reader.Execute()  # keeps spacing, origin, direction; values already in HU
    return img, files


def read_gtv(seg_dir, ct_files, ct_img):
    seg_path = glob.glob(os.path.join(seg_dir, "**", "*.dcm"), recursive=True)[0]
    seg = hd.seg.segread(seg_path)
    names = {s.SegmentNumber: s.SegmentLabel for s in seg.SegmentSequence}
    # Lung1 expert SEG labels the tumor "Neoplasm, Primary" (= GTV-1 in the RTSTRUCT)
    gtv = [n for n, lbl in names.items()
           if lbl.upper().startswith("GTV") or "NEOPLASM" in lbl.upper()]
    if not gtv:
        raise RuntimeError(f"no GTV segment in {seg_path}; segments: {names}")

    # map each CT slice (SOPInstanceUID) to its z index in the SimpleITK volume
    uids = [pydicom.dcmread(f, stop_before_pixels=True).SOPInstanceUID for f in ct_files]
    arr = seg.get_pixels_by_source_instance(
        source_sop_instance_uids=uids,
        segment_numbers=gtv,
        combine_segments=True,
        skip_overlap_checks=True,
        ignore_spatial_locations=True,
        assert_missing_frames_are_empty=True,
    )  # (z, y, x)
    mask = sitk.GetImageFromArray((arr > 0).astype(np.uint8))
    mask.CopyInformation(ct_img)
    return mask, [names[n] for n in gtv]


def convert(pid):
    ct_dir = os.path.join(DICOM_ROOT, pid, "CT")
    seg_dir = os.path.join(DICOM_ROOT, pid, "SEG")
    os.makedirs(NIFTI_ROOT, exist_ok=True)
    ct, files = read_ct(ct_dir)
    mask, labels = read_gtv(seg_dir, files, ct)
    sitk.WriteImage(ct, os.path.join(NIFTI_ROOT, f"{pid}_ct.nii.gz"))
    sitk.WriteImage(mask, os.path.join(NIFTI_ROOT, f"{pid}_gtv.nii.gz"))
    nvox = int(sitk.GetArrayViewFromImage(mask).sum())
    vol_cc = nvox * np.prod(ct.GetSpacing()) / 1000
    print(f"{pid}: size={ct.GetSize()} spacing={tuple(round(s, 2) for s in ct.GetSpacing())} "
          f"GTV segments={labels} volume={vol_cc:.1f} cc")


if __name__ == "__main__":
    pids = sys.argv[1:] or sorted(os.listdir(DICOM_ROOT))
    for p in pids:
        try:
            convert(p)
        except Exception as e:  # keep going in batch mode
            print(f"{p}: FAILED - {e}")
