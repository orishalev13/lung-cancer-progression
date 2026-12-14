"""PILOT: does tumor volume relate to overall survival in Lung1?

Merges C:\\CT_Test\\out\\features.csv with the NSCLC-Radiomics clinical table from IDC
(Survival.time in days, deadstatus.event 1=dead), then:
  * Kaplan-Meier curves for a median split of tumor volume + log-rank test
  * univariable Cox model per feature (hazard ratio per 1 SD)
Saves km_volume.png and cox_univariable.csv in C:\\CT_Test\\out.
Usage: python pilot_outcome.py
"""
import os

import matplotlib.pyplot as plt
import pandas as pd
from idc_index import IDCClient
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test

OUT_ROOT = r"C:\CT_Test\out"


def clinical():
    c = IDCClient()
    df = c.get_clinical_table("nsclc_radiomics_clinical")
    df = df.rename(columns={"patientid": "PatientID", "survivaltime": "time", "deadstatusevent": "event"})
    df["time"] = pd.to_numeric(df["time"], errors="coerce") / 30.44  # days -> months
    df["event"] = pd.to_numeric(df["event"], errors="coerce")
    return df[["PatientID", "time", "event", "overallstage", "histology", "age"]]


def km_location(df):
    """Kaplan-Meier: upper-lobe vs middle/lower-lobe tumors."""
    up = df.upper_lobe == 1
    res = logrank_test(df.time[up], df.time[~up], df.event[up], df.event[~up])
    fig, ax = plt.subplots(figsize=(7, 5))
    for mask, lbl, col in [(up, f"Upper lobe (n={int(up.sum())})", "#2E5FA8"),
                           (~up, f"Middle / lower lobe (n={int((~up).sum())})", "#E8873C")]:
        KaplanMeierFitter().fit(df.time[mask], df.event[mask], label=lbl).plot_survival_function(
            ax=ax, ci_show=True, color=col)
    ax.set_xlabel("Months from diagnosis")
    ax.set_ylabel("Overall survival probability")
    ax.set_title(f"PILOT (n={len(df)}): tumor lobe (MONAI lobes x expert GTV)\nlog-rank p = {res.p_value:.3f}")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    path = os.path.join(OUT_ROOT, "km_location.png")
    plt.savefig(path, dpi=300)
    plt.close(fig)
    print(f"upper vs middle/lower lobe: log-rank p = {res.p_value:.4f} -> {path}")


def main():
    feats = pd.read_csv(os.path.join(OUT_ROOT, "features.csv"))
    df = feats.merge(clinical(), on="PatientID").dropna(subset=["time", "event"])
    n = len(df)
    print(f"{n} patients with features + survival ({int(df.event.sum())} deaths)")

    # Kaplan-Meier: median split of tumor volume
    med = df.volume_cc.median()
    big = df.volume_cc > med
    res = logrank_test(df.time[big], df.time[~big], df.event[big], df.event[~big])
    fig, ax = plt.subplots(figsize=(7, 5))
    for mask, lbl, col in [(~big, f"Volume ≤ {med:.0f} cc (n={int((~big).sum())})", "#2E5FA8"),
                           (big, f"Volume > {med:.0f} cc (n={int(big.sum())})", "#E8413C")]:
        KaplanMeierFitter().fit(df.time[mask], df.event[mask], label=lbl).plot_survival_function(
            ax=ax, ci_show=True, color=col)
    ax.set_xlabel("Months from diagnosis")
    ax.set_ylabel("Overall survival probability")
    ax.set_title(f"PILOT (n={n}): tumor volume vs. survival\nlog-rank p = {res.p_value:.3f}")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    km_path = os.path.join(OUT_ROOT, "km_volume.png")
    plt.savefig(km_path, dpi=300)
    print(f"log-rank p = {res.p_value:.4f} -> {km_path}")

    # Tumor location from tumor_location.py (lobe of the expert GTV, from the MONAI lobes)
    loc_cols, bin_cols = [], []
    loc_path = os.path.join(OUT_ROOT, "tumor_location.csv")
    if os.path.exists(loc_path):
        loc = pd.read_csv(loc_path)
        bin_cols = ["upper_lobe", "right_side", "multi_lobe"]  # 0/1 -> HR = group 1 vs group 0
        loc_cols = bin_cols + ["lung_contact"]
        df = df.merge(loc[["PatientID", "lobe"] + loc_cols], on="PatientID", how="left")
        km_location(df)

    # Univariable Cox per feature (continuous standardized -> HR per 1 SD; binary -> HR group 1 vs 0)
    feat_cols = [c for c in list(feats.columns) + loc_cols if c != "PatientID" and df[c].std() > 0]
    rows = []
    for col in feat_cols:
        d = df[["time", "event", col]].dropna().copy()
        if col not in bin_cols:
            d[col] = (d[col] - d[col].mean()) / d[col].std()
        try:
            s = CoxPHFitter().fit(d, "time", "event").summary.loc[col]
            rows.append({"feature": col, "type": "binary" if col in bin_cols else "per SD",
                         "HR": s["exp(coef)"],
                         "CI_low": s["exp(coef) lower 95%"], "CI_high": s["exp(coef) upper 95%"], "p": s["p"]})
        except Exception as e:
            print(f"cox {col}: {e}")
    cox = pd.DataFrame(rows).sort_values("p")
    cox.to_csv(os.path.join(OUT_ROOT, "cox_univariable.csv"), index=False)
    print(cox.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
