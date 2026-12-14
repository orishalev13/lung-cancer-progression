"""Run INSIDE 3D Slicer: CT + MONAI lobes + expert GTV -> 3D render, four-up view, and a .mrb scene.

Usage (PowerShell; copy this file to an English path first, Slicer dislikes Hebrew paths):
  & "<Slicer.exe>" --no-splash --python-script C:\\CT_Test\\slicer_render.py LUNG1-001          (stays open)
  & "<Slicer.exe>" --no-splash --python-script C:\\CT_Test\\slicer_render.py LUNG1-001 --exit   (closes when done)
Outputs in C:\\CT_Test\\out\\slicer\\: <PID>_3d_anterior.png, <PID>_3d_oblique.png, <PID>_fourup.png, <PID>.mrb
"""
import os
import sys

import numpy as np
import qt
import ScreenCapture
import slicer
import vtk

PID = next((a for a in sys.argv[1:] if a.startswith("LUNG1-")), "LUNG1-001")
NIFTI_ROOT = r"C:\CT_Test\nifti"
OUT_ROOT = r"C:\CT_Test\out"
SAVE = os.path.join(OUT_ROOT, "slicer")
os.makedirs(SAVE, exist_ok=True)

LOBES = [("Left upper lobe", "#4C9BE8"), ("Left lower lobe", "#9B6BD6"), ("Right upper lobe", "#5CC48A"),
         ("Right middle lobe", "#E8C547"), ("Right lower lobe", "#E8873C")]
GTV_COLOR = "#E8413C"


def rgb(h):
    return [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]


def render():
    slicer.app.processEvents()
    for i in range(slicer.app.layoutManager().threeDViewCount):
        slicer.app.layoutManager().threeDWidget(i).threeDView().forceRender()
    slicer.app.processEvents()


def main():
    slicer.util.mainWindow().resize(1800, 1100)
    ct = slicer.util.loadVolume(os.path.join(NIFTI_ROOT, f"{PID}_ct.nii.gz"))
    ct.SetName(f"{PID} CT")
    d = ct.GetDisplayNode()
    d.SetAutoWindowLevel(False)
    d.SetWindowLevel(1500, -600)  # lung window

    lobes_lm = slicer.util.loadLabelVolume(os.path.join(OUT_ROOT, f"{PID}_lobes.nii.gz"))
    gtv_lm = slicer.util.loadLabelVolume(os.path.join(NIFTI_ROOT, f"{PID}_gtv.nii.gz"))

    seg = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode", f"{PID} lobes + tumor")
    seg.CreateDefaultDisplayNodes()
    seg.SetReferenceImageGeometryParameterFromVolumeNode(ct)
    logic = slicer.modules.segmentations.logic()
    logic.ImportLabelmapToSegmentationNode(lobes_lm, seg)
    segmentation = seg.GetSegmentation()
    ids = [segmentation.GetNthSegmentID(i) for i in range(segmentation.GetNumberOfSegments())]
    disp = seg.GetDisplayNode()
    for sid, (name, color) in zip(ids, LOBES):  # imported in label order 1..5
        s = segmentation.GetSegment(sid)
        s.SetName(name)
        s.SetColor(*rgb(color))
        disp.SetSegmentOpacity3D(sid, 0.22)
    logic.ImportLabelmapToSegmentationNode(gtv_lm, seg)
    gid = segmentation.GetNthSegmentID(segmentation.GetNumberOfSegments() - 1)
    segmentation.GetSegment(gid).SetName("Tumor (GTV, expert)")
    segmentation.GetSegment(gid).SetColor(*rgb(GTV_COLOR))
    disp.SetSegmentOpacity3D(gid, 1.0)
    disp.SetOpacity2DFill(0.35)
    disp.SetOpacity2DOutline(0.9)
    for n in (lobes_lm, gtv_lm):
        slicer.mrmlScene.RemoveNode(n)
    seg.CreateClosedSurfaceRepresentation()

    slicer.util.setSliceViewerLayers(background=ct, foreground=None, label=None, fit=True)

    # center slice views on the tumor centroid
    g = slicer.util.arrayFromSegmentBinaryLabelmap(seg, gid, ct)
    k, j, i = np.argwhere(g).mean(axis=0)
    m = vtk.vtkMatrix4x4()
    ct.GetIJKToRASMatrix(m)
    ras = m.MultiplyPoint([i, j, k, 1])[:3]
    slicer.vtkMRMLSliceNode.JumpAllSlices(slicer.mrmlScene, *ras, slicer.vtkMRMLSliceNode.CenteredJumpSlice)

    # 3D view styling
    lm = slicer.app.layoutManager()
    for vn in slicer.util.getNodesByClass("vtkMRMLViewNode"):
        vn.SetBackgroundColor(0, 0, 0)
        vn.SetBackgroundColor2(0, 0, 0)
        vn.SetBoxVisible(False)
        vn.SetAxisLabelsVisible(False)
        vn.SetOrientationMarkerType(slicer.vtkMRMLAbstractViewNode.OrientationMarkerTypeHuman)
        vn.SetOrientationMarkerSize(slicer.vtkMRMLAbstractViewNode.OrientationMarkerSizeSmall)

    cap = ScreenCapture.ScreenCaptureLogic()

    lm.setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutOneUp3DView)
    render()
    view = lm.threeDWidget(0).threeDView()
    view.resetFocalPoint()
    view.lookFromViewAxis(5)  # anterior
    view.resetCamera()
    render()
    cap.captureImageFromView(view, os.path.join(SAVE, f"{PID}_3d_anterior.png"))

    c = view.renderWindow().GetRenderers().GetFirstRenderer().GetActiveCamera()
    c.Azimuth(35)
    c.Elevation(15)
    c.OrthogonalizeViewUp()
    view.renderWindow().GetRenderers().GetFirstRenderer().ResetCameraClippingRange()
    render()
    cap.captureImageFromView(view, os.path.join(SAVE, f"{PID}_3d_oblique.png"))

    lm.setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutFourUpView)
    render()
    view = lm.threeDWidget(0).threeDView()
    view.lookFromViewAxis(5)
    view.resetCamera()
    render()
    cap.captureImageFromView(None, os.path.join(SAVE, f"{PID}_fourup.png"))

    slicer.util.saveScene(os.path.join(SAVE, f"{PID}.mrb"))
    print("SLICER_DONE", SAVE)


try:
    main()
except Exception as e:  # make failures visible in the console and still exit
    import traceback
    traceback.print_exc()
    print("SLICER_FAILED", e)
finally:
    # Slicer stays open so you can explore the scene; pass --exit to close it after the images are saved
    if "--exit" in sys.argv:
        qt.QTimer.singleShot(500, lambda: slicer.util.exit(0))
