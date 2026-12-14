"""3D Slicer workspace for the lung project. Opens Slicer with a "Lung project" panel (right side):
  * pick or type a patient ID (LUNG1-001 ... LUNG1-422)
  * "Load / show"   - loads CT + lobes (MONAI) + tumour (expert) as one segmentation, or switches to it
  * "Add new patient" - for a patient not processed yet: downloads, converts and segments the lungs in
                        the background (~5-12 min on CPU, Slicer stays usable), then loads it automatically
Slicer stays open; load as many patients as you like (only the selected one is shown).

Start (PowerShell, from this folder):
  & "$env:LOCALAPPDATA\\slicer.org\\3D Slicer 5.12.4\\Slicer.exe" --python-script slicer_lung.py [LUNG1-001 ...]
"""
import csv
import glob
import os
import subprocess
import sys

import numpy as np
import qt
import slicer
import vtk

PROJECT = os.path.dirname(os.path.abspath(globals().get("__file__", os.getcwd())))
VENV_PY = os.path.join(PROJECT, ".venv", "Scripts", "python.exe")
NIFTI_ROOT = r"C:\CT_Test\nifti"
OUT_ROOT = r"C:\CT_Test\out"
LOBES = [("Left upper lobe", "#4C9BE8"), ("Left lower lobe", "#9B6BD6"), ("Right upper lobe", "#5CC48A"),
         ("Right middle lobe", "#E8C547"), ("Right lower lobe", "#E8873C")]
GTV_COLOR = "#E8413C"

state = {"loaded": {}, "job": None}  # loaded: pid -> (ct node, segmentation node, tumour segment id)


def rgb(h):
    return [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]


def available():
    return sorted(os.path.basename(f).split("_")[0] for f in glob.glob(os.path.join(OUT_ROOT, "*_lobes.nii.gz")))


def location_text(pid):
    path = os.path.join(OUT_ROOT, "tumor_location.csv")
    if not os.path.exists(path):
        return ""
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            if r["PatientID"] == pid:
                extra = ", crosses a fissure" if r.get("multi_lobe") == "1" else ""
                return f"tumour: {r['lobe'].replace('_', ' ')} lobe{extra}"
    return ""


def load_patient(pid):
    pid = pid.strip().upper()
    if pid in state["loaded"]:
        return show(pid)
    ct_path = os.path.join(NIFTI_ROOT, f"{pid}_ct.nii.gz")
    lobes_path = os.path.join(OUT_ROOT, f"{pid}_lobes.nii.gz")
    gtv_path = os.path.join(NIFTI_ROOT, f"{pid}_gtv.nii.gz")
    if not all(os.path.exists(p) for p in (ct_path, lobes_path, gtv_path)):
        status(f"{pid} is not processed yet - use 'Add new patient'.")
        return
    ct = slicer.util.loadVolume(ct_path)
    ct.SetName(f"{pid} CT")
    ct.GetDisplayNode().SetAutoWindowLevel(False)
    ct.GetDisplayNode().SetWindowLevel(1500, -600)  # lung window

    seg = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode", f"{pid} lobes + tumour")
    seg.CreateDefaultDisplayNodes()
    seg.SetReferenceImageGeometryParameterFromVolumeNode(ct)
    logic = slicer.modules.segmentations.logic()
    sg = seg.GetSegmentation()
    disp = seg.GetDisplayNode()
    lobes_lm = slicer.util.loadLabelVolume(lobes_path)
    logic.ImportLabelmapToSegmentationNode(lobes_lm, seg)
    for i, (name, color) in enumerate(LOBES):
        sid = sg.GetNthSegmentID(i)
        sg.GetSegment(sid).SetName(name)
        sg.GetSegment(sid).SetColor(*rgb(color))
        disp.SetSegmentOpacity3D(sid, 0.22)
    gtv_lm = slicer.util.loadLabelVolume(gtv_path)
    logic.ImportLabelmapToSegmentationNode(gtv_lm, seg)
    gid = sg.GetNthSegmentID(sg.GetNumberOfSegments() - 1)
    sg.GetSegment(gid).SetName("Tumour (expert)")
    sg.GetSegment(gid).SetColor(*rgb(GTV_COLOR))
    disp.SetSegmentOpacity3D(gid, 1.0)
    disp.SetOpacity2DFill(0.35)
    for n in (lobes_lm, gtv_lm):
        slicer.mrmlScene.RemoveNode(n)
    seg.CreateClosedSurfaceRepresentation()
    state["loaded"][pid] = (ct, seg, gid)
    refresh_list()
    show(pid)


def show(pid):
    ct, seg, gid = state["loaded"][pid]
    for other, (_, s, _) in state["loaded"].items():
        s.GetDisplayNode().SetVisibility(other == pid)
    slicer.util.setSliceViewerLayers(background=ct, foreground=None, label=None, fit=True)
    g = slicer.util.arrayFromSegmentBinaryLabelmap(seg, gid, ct)
    if g.any():  # centre the slice views on the tumour
        k, j, i = np.argwhere(g).mean(axis=0)
        m = vtk.vtkMatrix4x4()
        ct.GetIJKToRASMatrix(m)
        ras = m.MultiplyPoint([i, j, k, 1])[:3]
        slicer.vtkMRMLSliceNode.JumpAllSlices(slicer.mrmlScene, *ras, slicer.vtkMRMLSliceNode.CenteredJumpSlice)
    view = slicer.app.layoutManager().threeDWidget(0).threeDView()
    view.resetFocalPoint()
    view.resetCamera()
    status(f"Showing {pid}. {location_text(pid)}")
    ui["list"].setCurrentRow(sorted(state["loaded"]).index(pid))


def add_new_patient(pid):
    pid = pid.strip().upper()
    if os.path.exists(os.path.join(OUT_ROOT, f"{pid}_lobes.nii.gz")):
        return load_patient(pid)
    if state["job"]:
        status(f"Still working on {state['job'][0]} - wait for it to finish first.")
        return
    if not os.path.exists(VENV_PY):
        slicer.util.errorDisplay(f"Project Python not found:\n{VENV_PY}\nSee README: First-time setup.")
        return
    log_path = os.path.join(OUT_ROOT, f"{pid}_add_log.txt")
    # run with the project's own Python, without Slicer's Python/DLL settings
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONHOME", "PYTHONPATH", "PYTHONNOUSERSITE")}
    env["PATH"] = os.pathsep.join(p for p in env.get("PATH", "").split(os.pathsep) if "slicer" not in p.lower())
    log = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen([VENV_PY, os.path.join(PROJECT, "add_patient.py"), pid], cwd=PROJECT, env=env,
                            stdout=log, stderr=subprocess.STDOUT, creationflags=0x08000000)  # no console window
    state["job"] = (pid, proc, log, log_path)
    status(f"Processing {pid} in the background (~5-12 min). Slicer stays usable.")
    timer.start(5000)


def poll():
    pid, proc, log, log_path = state["job"]
    rc = proc.poll()
    if rc is None:
        try:
            lines = [ln.strip() for ln in open(log_path, encoding="utf-8", errors="ignore") if ln.strip()]
            status(f"Processing {pid}... {lines[-1][:80] if lines else ''}")
        except OSError:
            pass
        return
    timer.stop()
    log.close()
    state["job"] = None
    if rc == 0:
        refresh_combo()
        load_patient(pid)
    else:
        status(f"{pid} failed - see {log_path}")
        slicer.util.errorDisplay(f"Processing {pid} failed.\nDetails in:\n{log_path}")


# ---------- panel ----------
def status(text):
    ui["status"].setText(text)
    print(text)


def refresh_combo():
    cur = ui["pid"].currentText
    ui["pid"].clear()
    ui["pid"].addItems(available())
    ui["pid"].setEditText(cur)


def refresh_list():
    ui["list"].clear()
    ui["list"].addItems(sorted(state["loaded"]))


ui = {}
panel = qt.QWidget()
lay = qt.QVBoxLayout(panel)
lay.addWidget(qt.QLabel("Patient ID (pick, or type a new one):"))
ui["pid"] = qt.QComboBox()
ui["pid"].setEditable(True)
lay.addWidget(ui["pid"])
b_load = qt.QPushButton("Load / show")
b_new = qt.QPushButton("Add new patient (download + segment)")
lay.addWidget(b_load)
lay.addWidget(b_new)
lay.addWidget(qt.QLabel("Loaded in this session (click to show):"))
ui["list"] = qt.QListWidget()
lay.addWidget(ui["list"])
ui["status"] = qt.QLabel("")
ui["status"].setWordWrap(True)
lay.addWidget(ui["status"])
b_load.connect("clicked()", lambda: load_patient(ui["pid"].currentText))
b_new.connect("clicked()", lambda: add_new_patient(ui["pid"].currentText))
ui["list"].connect("itemClicked(QListWidgetItem*)", lambda item: show(item.text()))

dock = qt.QDockWidget("Lung project")
dock.setWidget(panel)
slicer.util.mainWindow().addDockWidget(qt.Qt.RightDockWidgetArea, dock)
timer = qt.QTimer()
timer.connect("timeout()", poll)
slicer.lungProject = {"dock": dock, "timer": timer, "state": state, "ui": ui}  # keep references alive

for vn in slicer.util.getNodesByClass("vtkMRMLViewNode"):
    vn.SetBackgroundColor(0, 0, 0)
    vn.SetBackgroundColor2(0, 0, 0)
    vn.SetBoxVisible(False)
    vn.SetAxisLabelsVisible(False)
slicer.app.layoutManager().setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutFourUpView)
refresh_combo()
status(f"{len(available())} patients ready. Data: C:\\CT_Test")
for a in sys.argv[1:]:
    if a.upper().startswith("LUNG1-"):
        load_patient(a)

# Automated check (developers): --selftest[=NEW_PID] saves screenshots to C:\CT_Test\out\slicer and exits
if any(a.startswith("--selftest") for a in sys.argv):
    import ScreenCapture

    def _shot(name):
        os.makedirs(os.path.join(OUT_ROOT, "slicer"), exist_ok=True)
        slicer.app.processEvents()
        ScreenCapture.ScreenCaptureLogic().captureImageFromView(None, os.path.join(OUT_ROOT, "slicer", name))

    _shot("selftest_loaded.png")
    _new = [a.split("=", 1)[1] for a in sys.argv if a.startswith("--selftest=")]
    if _new:
        add_new_patient(_new[0])

        def _wait():
            if state["job"] is None:
                _shot("selftest_new.png")
                print("SELFTEST_DONE", ui["status"].text)
                slicer.util.exit(0)

        _t = qt.QTimer()
        _t.connect("timeout()", _wait)
        _t.start(3000)
        slicer.lungProject["selftest"] = _t
    else:
        slicer.util.exit(0)
