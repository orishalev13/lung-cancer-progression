"""Figures styled for the presentation (large fonts, slide background, no titles - the slide has them).
Outputs in C:\\CT_Test\\out\\slides\\: forest_cox.png, km_volume_slide.png, km_location_slide.png
Usage: python make_slide_figures.py   (run pilot_outcome.py and tumor_location.py first)
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test

from pilot_outcome import OUT_ROOT, clinical

SAVE = os.path.join(OUT_ROOT, "slides")
os.makedirs(SAVE, exist_ok=True)
BG, INK, MUTED, GRID = "#F6F5F1", "#13233A", "#4A5568", "#D9D6CC"
CORAL, BLUE = "#D6362F", "#2F64B4"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 20, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})

NICE = {"surface_area_mm2": "Surface area", "max_diameter_mm": "Max. diameter", "volume_cc": "Volume",
        "sphericity": "Sphericity", "surface_to_volume": "Surface / volume", "hu_median": "Median HU",
        "lung_contact": "Lung contact", "hu_mean": "Mean HU", "hu_std": "HU std. dev.",
        "multi_lobe": "Crosses a fissure*", "right_side": "Right lung*", "upper_lobe": "Upper lobe*",
        "n_components": "No. of components", "hu_skewness": "HU skewness", "elongation": "Elongation",
        "hu_kurtosis": "HU kurtosis", "flatness": "Flatness"}


def forest():
    cox = pd.read_csv(os.path.join(OUT_ROOT, "cox_univariable.csv")).sort_values("p").head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(12, 8.2))
    y = np.arange(len(cox))
    sig = cox.p < 0.05
    tr = ax.get_yaxis_transform()  # x in axes fraction, y in data
    for yi, (_, r), s in zip(y, cox.iterrows(), sig):
        c = CORAL if s else MUTED
        ax.plot([r.CI_low, r.CI_high], [yi, yi], color=c, lw=3, solid_capstyle="round")
        ax.plot(r.HR, yi, "o", color=c, ms=13)
        ax.text(1.10, yi, f"{r.HR:.2f}", va="center", ha="right", color=INK, fontsize=19, transform=tr)
        ax.text(1.27, yi, f"{r.p:.3f}", va="center", ha="right", color=CORAL if s else INK, transform=tr,
                fontsize=19, fontweight="bold" if s else "normal")
    ax.axvline(1, color=INK, lw=1.5, ls="--")
    ax.set_xscale("log")
    ax.set_xlim(0.3, 4.5)
    ax.set_xticks([0.5, 1, 2, 4])
    ax.set_xticklabels(["0.5", "1", "2", "4"])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_yticks(y)
    ax.set_yticklabels([NICE.get(f, f) for f in cox.feature])
    ax.text(1.10, len(cox) - 0.2, "HR", ha="right", fontweight="bold", color=INK, transform=tr)
    ax.text(1.27, len(cox) - 0.2, "p", ha="right", fontweight="bold", color=INK, transform=tr)
    ax.set_ylim(-0.7, len(cox) + 0.2)
    ax.set_xlabel("Hazard ratio (95% CI)   ← better · worse survival →")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID)
    plt.subplots_adjust(left=0.25, right=0.76, top=0.97, bottom=0.11)
    plt.savefig(os.path.join(SAVE, "forest_cox.png"), dpi=200)
    plt.close(fig)


def km(df, mask, labels, colors, name):
    res = logrank_test(df.time[mask], df.time[~mask], df.event[mask], df.event[~mask])
    fig, ax = plt.subplots(figsize=(10, 7))
    for m, lbl, col in [(mask, labels[0], colors[0]), (~mask, labels[1], colors[1])]:
        KaplanMeierFitter().fit(df.time[m], df.event[m], label=f"{lbl} (n={int(m.sum())})").plot_survival_function(
            ax=ax, ci_show=True, ci_alpha=0.12, color=col, lw=3.5)
    ax.set_xlabel("Months from diagnosis")
    ax.set_ylabel("Overall survival")
    ax.set_xlim(0, 72)
    ax.set_ylim(0, 1.03)
    ax.text(0.97, 0.62, f"log-rank p = {res.p_value:.2f}", transform=ax.transAxes, ha="right",
            fontsize=22, color=INK, fontweight="bold")
    ax.legend(frameon=False, loc="upper right")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(color=GRID)
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE, name), dpi=200)
    plt.close(fig)
    return res.p_value


def example(pid="LUNG1-001"):
    """Two panels (axial + coronal) with lobes and GTV, big legend, black background."""
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    from make_figure import GTV_COLOR, LOBE_COLORS, LOBE_NAMES, NIFTI_ROOT, arr
    ct, sp = arr(os.path.join(NIFTI_ROOT, f"{pid}_ct.nii.gz"))
    gtv, _ = arr(os.path.join(NIFTI_ROOT, f"{pid}_gtv.nii.gz"))
    lobes, _ = arr(os.path.join(OUT_ROOT, f"{pid}_lobes.nii.gz"))
    z = int(np.argmax(gtv.sum(axis=(1, 2))))
    y = int(np.round(np.argwhere(gtv)[:, 1].mean()))
    cmap = ListedColormap(LOBE_COLORS)
    fig, axes = plt.subplots(1, 2, figsize=(16, 7.6), facecolor="black")
    cor = lambda a: np.flipud(a[:, y, :])
    for ax, c2, l2, g2, asp, t in [(axes[0], ct[z], lobes[z], gtv[z], 1, "Axial"),
                                   (axes[1], cor(ct), cor(lobes), cor(gtv), sp[2] / sp[0], "Coronal")]:
        ax.imshow(c2, cmap="gray", vmin=-1350, vmax=150, aspect=asp)
        ax.imshow(np.ma.masked_where(l2 == 0, l2 - 1), cmap=cmap, vmin=0, vmax=4, alpha=0.4, aspect=asp,
                  interpolation="nearest")
        ax.contour(g2, levels=[0.5], colors=GTV_COLOR, linewidths=2.2)
        ax.set_title(t, color="white", fontsize=22)
        ax.text(0.02, 0.5, "R", color="#E8C547", transform=ax.transAxes, fontsize=20, va="center")
        ax.text(0.95, 0.5, "L", color="#E8C547", transform=ax.transAxes, fontsize=20, va="center")
        ax.axis("off")
    h = [Patch(color=c, alpha=0.7, label=n) for c, n in zip(LOBE_COLORS, LOBE_NAMES)]
    h.append(Line2D([0], [0], color=GTV_COLOR, lw=3, label="Tumour (expert)"))
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, labelcolor="white", fontsize=19)
    plt.tight_layout(rect=(0, 0.13, 1, 1))
    plt.savefig(os.path.join(SAVE, "example_slide.png"), dpi=150, facecolor="black")
    plt.close(fig)


def main():
    forest()
    example()
    feats = pd.read_csv(os.path.join(OUT_ROOT, "features.csv"))
    loc = pd.read_csv(os.path.join(OUT_ROOT, "tumor_location.csv"))
    df = feats.merge(loc, on="PatientID").merge(clinical(), on="PatientID").dropna(subset=["time", "event"])
    med = df.volume_cc.median()
    p1 = km(df, df.volume_cc <= med, [f"Volume ≤ {med:.0f} cc", f"Volume > {med:.0f} cc"], [BLUE, CORAL],
            "km_volume_slide.png")
    p2 = km(df, df.upper_lobe == 1, ["Upper lobe", "Middle / lower lobe"], [BLUE, CORAL], "km_location_slide.png")
    print(f"saved to {SAVE}; volume p={p1:.3f}, location p={p2:.3f}, median volume {med:.0f} cc, n={len(df)}")


if __name__ == "__main__":
    main()
