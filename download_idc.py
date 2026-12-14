"""Download CT + expert segmentation (DICOM SEG) for NSCLC-Radiomics (Lung1) patients from IDC.

Usage:
    python download_idc.py LUNG1-001            # one patient
    python download_idc.py --first 30           # first 30 patients (pilot)
"""
import argparse
import os

from idc_index import IDCClient

DATA_ROOT = r"C:\CT_Test\dicom"  # English-only path (Hebrew paths break SimpleITK / Slicer)


def series_for(client, patient_ids):
    ids = ",".join(f"'{p}'" for p in patient_ids)
    # CT series + the original expert SEG (analysis_result_id is NULL for the collection's own SEG;
    # the nnU-Net SEGs come from a separate analysis result and are skipped)
    return client.sql_query(f"""
        SELECT PatientID, SeriesInstanceUID, Modality, instanceCount
        FROM index
        WHERE collection_id = 'nsclc_radiomics'
          AND PatientID IN ({ids})
          AND (Modality = 'CT' OR (Modality = 'SEG' AND analysis_result_id IS NULL))
    """)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("patients", nargs="*")
    ap.add_argument("--first", type=int, default=0)
    args = ap.parse_args()

    client = IDCClient()
    patients = list(args.patients)
    if args.first:
        all_ids = client.sql_query(
            "SELECT DISTINCT PatientID FROM index WHERE collection_id='nsclc_radiomics' ORDER BY PatientID"
        )["PatientID"].tolist()
        patients += all_ids[: args.first]
    if not patients:
        ap.error("give patient IDs or --first N")

    df = series_for(client, patients)
    for pid, grp in df.groupby("PatientID"):
        out = os.path.join(DATA_ROOT, pid)
        for _, row in grp.iterrows():
            dest = os.path.join(out, row["Modality"])
            have = len(os.listdir(dest)) if os.path.isdir(dest) else 0
            if have >= row["instanceCount"]:
                continue  # complete; partial downloads (dropped connection) are retried
            os.makedirs(dest, exist_ok=True)
            print(f"{pid}: downloading {row['Modality']} ...")
            client.download_from_selection(
                seriesInstanceUID=[row["SeriesInstanceUID"]],
                downloadDir=dest,
                dirTemplate=None,
                quiet=True,
            )
    print("done")


if __name__ == "__main__":
    main()
