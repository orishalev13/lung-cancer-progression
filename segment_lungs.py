"""MONAI wholeBody_ct_segmentation -> 5 lung lobes, saved on the ORIGINAL CT grid.

Preprocessing matches the bundle's configs/inference.json exactly
(1.5 mm isotropic, NormalizeIntensity(nonzero) + ScaleIntensity(-1, 1)), and the
prediction is inverted back to the input CT space so it overlays correctly in Slicer.

Usage: python segment_lungs.py LUNG1-001 [...]
"""
import os
import sys
import time

import numpy as np
import SimpleITK as sitk
import torch
from monai.inferers import SlidingWindowInferer
from monai.networks.nets import SegResNet
from monai.transforms import (
    Compose, EnsureChannelFirstd, EnsureTyped, LoadImaged,
    NormalizeIntensityd, Orientationd, ScaleIntensityd, Spacingd,
)

BUNDLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "monai_models", "wholeBody_ct_segmentation")
NIFTI_ROOT = r"C:\CT_Test\nifti"
OUT_ROOT = r"C:\CT_Test\out"

# label ids from configs/metadata.json -> new compact ids 1..5
LOBES = {13: "lung_upper_lobe_left", 14: "lung_lower_lobe_left", 15: "lung_upper_lobe_right",
         16: "lung_middle_lobe_right", 17: "lung_lower_lobe_right"}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

pre = Compose([
    LoadImaged(keys="image"),
    EnsureTyped(keys="image"),
    EnsureChannelFirstd(keys="image"),
    Orientationd(keys="image", axcodes="RAS"),
    Spacingd(keys="image", pixdim=(1.5, 1.5, 1.5), mode="bilinear"),
    NormalizeIntensityd(keys="image", nonzero=True),
    ScaleIntensityd(keys="image", minv=-1.0, maxv=1.0),
])


def to_original_grid(arr_ijk, affine_ras, ref, interp=sitk.sitkNearestNeighbor):
    """Put an (i, j, k) array with a MONAI RAS affine back onto the reference CT grid.

    (Explicit SimpleITK resample instead of monai Invertd, which can silently skip inversion.)
    """
    a = np.asarray(affine_ras, dtype=float)
    a_lps = np.diag([-1.0, -1.0, 1.0, 1.0]) @ a  # ITK world space is LPS
    spacing = np.linalg.norm(a_lps[:3, :3], axis=0)
    img = sitk.GetImageFromArray(np.transpose(arr_ijk, (2, 1, 0)))  # sitk arrays are (k, j, i)
    img.SetSpacing(spacing.tolist())
    img.SetDirection((a_lps[:3, :3] / spacing).ravel().tolist())
    img.SetOrigin(a_lps[:3, 3].tolist())
    return sitk.Resample(img, ref, sitk.Transform(), interp, 0, img.GetPixelID())


class LobeHead(torch.nn.Module):
    """Reduce 105 organ logits to 6: [max of all non-lobe classes, lobe13..lobe17].

    argmax over these 6 picks lobe k exactly when lobe k is the overall argmax, but the
    sliding-window output buffer is 6 channels instead of 105 (~0.7 GB instead of ~12.5 GB on CPU).
    """

    def __init__(self, net):
        super().__init__()
        self.net = net
        self.lobe_idx = list(LOBES)
        self.other_idx = [i for i in range(105) if i not in LOBES]

    def forward(self, x):
        y = self.net(x)
        other = y[:, self.other_idx].amax(dim=1, keepdim=True)
        return torch.cat([other, y[:, self.lobe_idx]], dim=1)


def load_model():
    net = SegResNet(spatial_dims=3, in_channels=1, out_channels=105, init_filters=32,
                    blocks_down=[1, 2, 2, 4], blocks_up=[1, 1, 1], dropout_prob=0.2)
    sd = torch.load(os.path.join(BUNDLE, "models", "model.pt"), map_location="cpu", weights_only=True)
    net.load_state_dict(sd)
    return LobeHead(net).to(device).eval()


def segment(pid, net):
    ct_path = os.path.join(NIFTI_ROOT, f"{pid}_ct.nii.gz")
    data = pre({"image": ct_path})
    inferer = SlidingWindowInferer(roi_size=(96, 96, 96), sw_batch_size=1, overlap=0.25,
                                   mode="gaussian", padding_mode="replicate")
    t0 = time.time()
    with torch.no_grad():
        logits = inferer(data["image"].unsqueeze(0).to(device), net)
    # 0 = other, 1..5 = lobes in LOBES order, on the 1.5 mm RAS grid
    labels = torch.argmax(torch.as_tensor(logits), dim=1)[0].numpy().astype(np.uint8)

    ref = sitk.ReadImage(ct_path)
    out = to_original_grid(labels, data["image"].affine, ref)
    os.makedirs(OUT_ROOT, exist_ok=True)
    out_path = os.path.join(OUT_ROOT, f"{pid}_lobes.nii.gz")
    sitk.WriteImage(out, out_path)

    vox_cc = np.prod(ref.GetSpacing()) / 1000
    lobes = sitk.GetArrayViewFromImage(out)
    vols = {LOBES[o]: round(float((lobes == n).sum() * vox_cc), 1) for n, o in enumerate(LOBES, start=1)}
    print(f"{pid}: {time.time() - t0:.0f}s on {device}; lobe volumes (cc): {vols}")


if __name__ == "__main__":
    model = load_model()
    for p in sys.argv[1:]:
        segment(p, model)
