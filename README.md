# Lung cancer progression – CT pipeline (NSCLC-Radiomics / Lung1)

All data and outputs live under `C:\CT_Test\` (English-only path; Hebrew paths break SimpleITK / 3D Slicer).
The data are NOT in this repository: every computer downloads them itself with step 1 (public data).

## First-time setup (new computer)
Requires Python 3.13 and Git. In PowerShell, inside the cloned folder:
```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m monai.bundle download wholeBody_ct_segmentation --bundle_dir monai_models
```
The last line downloads the MONAI model weights (~150 MB) into `monai_models\`.
Optional: 3D Slicer 5.x for `slicer_render.py`.

## Working together with Git
- Before you start: `git pull` (gets your partner's changes).
- When you finish: `git add .` → `git commit -m "what I changed"` → `git push`.

## Pipeline
Run with the project venv (`.venv\Scripts\python.exe`), in this order:

| Step | Script | Output |
|---|---|---|
| 1 | `download_idc.py LUNG1-001` or `download_idc.py --first 30` | `C:\CT_Test\dicom\<PID>\CT`, `\SEG` (expert contours) |
| 2 | `convert_to_nifti.py` (no args = all patients) | `C:\CT_Test\nifti\<PID>_ct.nii.gz`, `<PID>_gtv.nii.gz` |
| 3 | `segment_lungs.py LUNG1-001` (~12 min on CPU) | `C:\CT_Test\out\<PID>_lobes.nii.gz` |
| 4 | `make_figure.py LUNG1-001` | `C:\CT_Test\out\<PID>_figure.png` |
| 5 | `extract_features.py` | `C:\CT_Test\out\features.csv` |
| 5b | `tumor_location.py` | `tumor_location.csv` (tumor lobe: GTV + 5 mm shell vs MONAI lobes) |
| 6 | `pilot_outcome.py` | `km_volume.png`, `km_location.png`, `cox_univariable.csv` |

Notes
- Tumor = expert "Neoplasm, Primary" segment (GTV-1) from the collection's DICOM SEG.
- Lobes = MONAI `wholeBody_ct_segmentation` (labels 13–17), preprocessing identical to the bundle's
  `inference.json`. Only 6 output channels (other + 5 lobes) are kept to fit CPU memory.
- Clinical data (survival time, death event, stage) is pulled automatically from IDC.
- `run_patient.py` and `nifti_patient/fix_ct.py` are the old versions (wrong preprocessing / lost orientation); kept for reference.

## 3D view in 3D Slicer
1. File → Add Data → choose `C:\CT_Test\nifti\LUNG1-001_ct.nii.gz`, `LUNG1-001_gtv.nii.gz`
   and `C:\CT_Test\out\LUNG1-001_lobes.nii.gz`. For the two masks tick **Show Options → LabelMap**.
2. Segmentations module → Import/Export → import each labelmap as a segmentation.
3. Click **Show 3D**. Set the lobes' opacity to ~0.3 and color the tumor red.
4. Screenshot: right-click the 3D view → Capture (or the camera icon in the toolbar).
