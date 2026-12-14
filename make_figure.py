"""Presentation figure: CT (lung window) + MONAI lung lobes + expert tumor (GTV) contour.

Axial slice at the largest tumor cross-section + coronal slice through the tumor center.
Usage: python make_figure.py LUNG1-001
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import SimpleITK as sitk
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

NIFTI_ROOT = r"C:\CT_Test\nifti"
OUT_ROOT = r"C:\CT_Test\out"

LOBE_NAMES = ["Left upper lobe", "Left lower lobe", "Right upper lobe", "Right middle lobe", "Right lower lobe"]
LOBE_COLORS = ["#4C9BE8", "#9B6BD6", "#5CC48A", "#E8C547", "#E8873C"]
GTV_COLOR = "#E8413C"


def arr(path):
    img = sitk.ReadImage(path)
    # make in-plane display radiological: (z, y, x) with LPS directions
    img = sitk.DICOMOrient(img, "LPS")
    return sitk.GetArrayFromImage(img), img.GetSpacing()


def main(pid):
    ct, sp = arr(os.path.join(NIFTI_ROOT, f"{pid}_ct.nii.gz"))
    gtv, _ = arr(os.path.join(NIFTI_ROOT, f"{pid}_gtv.nii.gz"))
    lobes, _ = arr(os.path.join(OUT_ROOT, f"{pid}_lobes.nii.gz"))

    z = int(np.argmax(gtv.sum(axis=(1, 2))))          # largest tumor cross-section
    y = int(np.round(np.argwhere(gtv)[:, 1].mean()))  # coronal plane through tumor center
    vol_cc = gtv.sum() * np.prod(sp) / 1000

    lobe_cmap = ListedColormap(LOBE_COLORS)
    ct_kw = dict(cmap="gray", vmin=-1350, vmax=150)   # lung window (W 1500 / L -600)

    fig, axes = plt.subplots(1, 3, figsize=(16, 6), gridspec_kw={"width_ratios": [1, 1, 1.15]})
    fig.patch.set_facecolor("black")

    def panel(ax, ct2d, lobe2d, gtv2d, title, aspect):
        ax.imshow(ct2d, aspect=aspect, **ct_kw)
        if lobe2d is not None:
            ax.imshow(np.ma.masked_where(lobe2d == 0, lobe2d - 1), cmap=lobe_cmap, vmin=0, vmax=4,
                      alpha=0.35, aspect=aspect, interpolation="nearest")
        if gtv2d is not None and gtv2d.any():
            ax.contour(gtv2d, levels=[0.5], colors=GTV_COLOR, linewidths=1.8)
        ax.set_title(title, color="white", fontsize=13)
        ax.axis("off")

    panel(axes[0], ct[z], None, None, "Axial CT", 1)
    panel(axes[1], ct[z], lobes[z], gtv[z], "Axial: lobes (MONAI) + tumor (expert)", 1)
    cor = lambda a: np.flipud(a[:, y, :])
    panel(axes[2], cor(ct), cor(lobes), cor(gtv), "Coronal through tumor", sp[2] / sp[0])

    handles = [Patch(color=c, alpha=0.6, label=n) for c, n in zip(LOBE_COLORS, LOBE_NAMES)]
    handles.append(Line2D([0], [0], color=GTV_COLOR, lw=2, label=f"Tumor (GTV), {vol_cc:.0f} cc"))
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, labelcolor="white", fontsize=10)
    fig.suptitle(f"NSCLC-Radiomics {pid}", color="white", fontsize=14)
    for ax in axes:  # patient orientation markers
        ax.text(0.02, 0.5, "R", color="yellow", transform=ax.transAxes, fontsize=11, va="center")
        ax.text(0.97, 0.5, "L", color="yellow", transform=ax.transAxes, fontsize=11, va="center")
    plt.tight_layout(rect=(0, 0.06, 1, 0.95))
    out = os.path.join(OUT_ROOT, f"{pid}_figure.png")
    plt.savefig(out, dpi=300, facecolor="black")
    print(f"saved {out}  (axial slice {z}, coronal row {y}, GTV {vol_cc:.1f} cc)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "LUNG1-001")
