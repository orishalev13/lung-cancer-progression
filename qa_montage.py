"""Visual QA of all patients: for each, an axial slice (largest tumor section) and a coronal slice
through the tumor, with MONAI lobes (colors) and the expert GTV (red contour).
Title shows the lobe assigned by tumor_location.py so it can be checked by eye.
Saves C:\\CT_Test\\out\\qa_montage_<page>.png (15 patients per page).
Usage: python qa_montage.py
"""
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from make_figure import GTV_COLOR, LOBE_COLORS, LOBE_NAMES, NIFTI_ROOT, OUT_ROOT, arr

PER_PAGE, COLS = 15, 5  # 5 patients per row, 2 panels each


def main():
    pids = sorted(os.path.basename(f).split("_")[0] for f in glob.glob(os.path.join(OUT_ROOT, "*_lobes.nii.gz")))
    loc_path = os.path.join(OUT_ROOT, "tumor_location.csv")
    loc = pd.read_csv(loc_path).set_index("PatientID") if os.path.exists(loc_path) else None
    cmap = ListedColormap(LOBE_COLORS)

    for page, start in enumerate(range(0, len(pids), PER_PAGE), start=1):
        chunk = pids[start:start + PER_PAGE]
        rows = int(np.ceil(len(chunk) / COLS))
        fig, axes = plt.subplots(rows, COLS * 2, figsize=(COLS * 2 * 2.4, rows * 2.9))
        fig.patch.set_facecolor("black")
        axes = np.atleast_2d(axes)
        for ax in axes.ravel():
            ax.axis("off")
        for i, pid in enumerate(chunk):
            ct, sp = arr(os.path.join(NIFTI_ROOT, f"{pid}_ct.nii.gz"))
            gtv, _ = arr(os.path.join(NIFTI_ROOT, f"{pid}_gtv.nii.gz"))
            lobes, _ = arr(os.path.join(OUT_ROOT, f"{pid}_lobes.nii.gz"))
            z = int(np.argmax(gtv.sum(axis=(1, 2))))
            y = int(np.round(np.argwhere(gtv)[:, 1].mean()))
            r, c = divmod(i, COLS)
            for k, (ct2, lb2, gt2, asp) in enumerate([
                (ct[z], lobes[z], gtv[z], 1),
                (np.flipud(ct[:, y]), np.flipud(lobes[:, y]), np.flipud(gtv[:, y]), sp[2] / sp[0]),
            ]):
                ax = axes[r, c * 2 + k]
                ax.imshow(ct2, cmap="gray", vmin=-1350, vmax=150, aspect=asp)
                ax.imshow(np.ma.masked_where(lb2 == 0, lb2 - 1), cmap=cmap, vmin=0, vmax=4,
                          alpha=0.4, aspect=asp, interpolation="nearest")
                if gt2.any():
                    ax.contour(gt2, levels=[0.5], colors=GTV_COLOR, linewidths=1.0)
            label = pid.replace("LUNG1-", "#")
            if loc is not None and pid in loc.index:
                l = loc.loc[pid]
                label += f"  {l.lobe.replace('_', ' ')}" + ("  [central]" if l.get("central", 0) == 1 else "")
            axes[r, c * 2].set_title(label, color="white", fontsize=9, loc="left")
        handles = [Patch(color=col, label=n) for col, n in zip(LOBE_COLORS, LOBE_NAMES)]
        handles.append(Patch(edgecolor=GTV_COLOR, facecolor="none", label="Tumor (GTV)"))
        fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, labelcolor="white", fontsize=9)
        fig.suptitle("QA: axial + coronal per patient (image left = patient right)", color="white")
        plt.tight_layout(rect=(0, 0.04, 1, 0.96))
        out = os.path.join(OUT_ROOT, f"qa_montage_{page}.png")
        plt.savefig(out, dpi=150, facecolor="black")
        plt.close(fig)
        print("saved", out)


if __name__ == "__main__":
    main()
