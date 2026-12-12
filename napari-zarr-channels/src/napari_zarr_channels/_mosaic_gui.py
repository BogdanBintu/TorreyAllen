"""'Make mosaic' menu for napari: pick folders, set parameters, run in background."""
from __future__ import annotations

import os

from qtpy.QtCore import QSettings
from qtpy.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListView,
    QListWidget,
    QPushButton,
    QSpinBox,
    QTreeView,
    QVBoxLayout,
)

from ._mosaic import DEFAULTS, iter_mosaic_image_T

_SETTINGS = QSettings("napari-zarr-channels", "make-mosaic")


# ---------------------------------------------------------------- folders ---
def pick_folders(parent=None, start_dir: str = "") -> list[str]:
    """Folder dialog that allows selecting several folders (Ctrl/Shift-click)."""
    dlg = QFileDialog(parent, "Select data folders for the mosaic (Ctrl/Shift-click for several)")
    dlg.setFileMode(QFileDialog.FileMode.Directory)
    dlg.setOption(QFileDialog.Option.DontUseNativeDialog, True)
    dlg.setOption(QFileDialog.Option.ShowDirsOnly, True)
    if start_dir and os.path.isdir(start_dir):
        dlg.setDirectory(start_dir)
    for view in dlg.findChildren(QListView) + dlg.findChildren(QTreeView):
        view.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
    if not dlg.exec():
        return []
    chosen = [os.path.normpath(f) for f in dlg.selectedFiles() if os.path.isdir(f)]
    # Pressing "Choose" inside a folder with nothing selected returns that folder.
    return sorted(dict.fromkeys(chosen))


# ------------------------------------------------------------- parameters ---
class MosaicDialog(QDialog):
    def __init__(self, folders: list[str], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Make mosaic")
        self.setMinimumWidth(560)
        d = DEFAULTS
        layout = QVBoxLayout(self)

        layout.addWidget(QLabel("Data folders:"))
        self.folder_list = QListWidget()
        self.folder_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.folder_list.addItems(folders)
        layout.addWidget(self.folder_list)
        row = QHBoxLayout()
        add_btn, rm_btn = QPushButton("Add folders..."), QPushButton("Remove selected")
        add_btn.clicked.connect(self._add)
        rm_btn.clicked.connect(self._remove)
        row.addWidget(add_btn)
        row.addWidget(rm_btn)
        row.addStretch()
        layout.addLayout(row)

        form = QFormLayout()
        self.resc = QSpinBox(); self.resc.setRange(1, 64); self.resc.setValue(d["resc"])
        self.icol = QSpinBox(); self.icol.setRange(0, 9); self.icol.setValue(d["icol"])
        self.icol_hint = QLabel()
        self.icol.valueChanged.connect(self._update_hint); self._update_hint()
        icol_row = QHBoxLayout(); icol_row.addWidget(self.icol); icol_row.addWidget(self.icol_hint); icol_row.addStretch()
        self.frame = QLineEdit(str(d["frame"])); self.frame.setPlaceholderText("frame index, or 'all' for max projection")
        self.force = QCheckBox(); self.force.setChecked(d["force"])
        self.nmax = QLineEdit("" if d["nmax"] is None else str(d["nmax"])); self.nmax.setPlaceholderText("blank = all tiles")
        self.pad = QSpinBox(); self.pad.setRange(-1, 5000); self.pad.setValue(-1 if d["pad"] is None else d["pad"])
        self.pad.setSpecialValueText("-1 (auto, from overlap)")
        self.save_tiff = QCheckBox(); self.save_tiff.setChecked(d["save_tiff"])
        self.um_per_pix = QDoubleSpinBox(); self.um_per_pix.setDecimals(7); self.um_per_pix.setRange(1e-4, 100)
        self.um_per_pix.setSingleStep(0.001); self.um_per_pix.setValue(d["um_per_pix"])
        self.show_layer = QCheckBox(); self.show_layer.setChecked(True)

        form.addRow("resc (downsample)", self.resc)
        form.addRow("icol", icol_row)
        form.addRow("frame", self.frame)
        form.addRow("force (recompute)", self.force)
        form.addRow("nmax", self.nmax)
        form.addRow("pad (pixels cropped per side; 0 = none)", self.pad)
        form.addRow("save_tiff", self.save_tiff)
        form.addRow("um_per_pix (full resolution)", self.um_per_pix)
        form.addRow("Show mosaic in napari", self.show_layer)
        layout.addLayout(form)

        self.error = QLabel(); self.error.setStyleSheet("color: #d33")
        layout.addWidget(self.error)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Make mosaic")
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.params = None

    def _update_hint(self):
        n = self.icol.value() + 1
        self.icol_hint.setText(f"→ *_c{n}.zarr  (old format: channel {n} as read_im returns it)")

    def _folders(self):
        return [self.folder_list.item(i).text() for i in range(self.folder_list.count())]

    def _add(self):
        start = self._folders()[-1] if self._folders() else _SETTINGS.value("last_dir", "")
        for f in pick_folders(self, os.path.dirname(start) if self._folders() else start):
            if f not in self._folders():
                self.folder_list.addItem(f)

    def _remove(self):
        for item in self.folder_list.selectedItems():
            self.folder_list.takeItem(self.folder_list.row(item))

    def _accept(self):
        folders = self._folders()
        if not folders:
            self.error.setText("Add at least one folder.")
            return
        frame = self.frame.text().strip()
        if frame.lower() != "all":
            try:
                frame = int(frame)
            except ValueError:
                self.error.setText("frame must be a whole number or 'all'.")
                return
        nmax = self.nmax.text().strip()
        try:
            nmax = int(nmax) if nmax else None
        except ValueError:
            self.error.setText("nmax must be a whole number or blank.")
            return
        self.params = dict(
            data_flds=folders,
            resc=self.resc.value(),
            icol=self.icol.value(),
            frame=frame,
            force=self.force.isChecked(),
            nmax=nmax,
            pad=self.pad.value() or None,  # -1 = auto
            save_tiff=self.save_tiff.isChecked(),
            um_per_pix=self.um_per_pix.value(),
        )
        self.show_in_napari = self.show_layer.isChecked()
        self.accept()


# ------------------------------------------------------------------- run ---
def _add_result_layers(viewer, result, params):
    name = os.path.splitext(os.path.basename(result["fl_save"]))[0]
    im = result["mosaic"]
    kwargs = dict(name=name, metadata={"mosaic_params": params, "files": result["files"]})
    if result["vmin"] is not None:
        kwargs["contrast_limits"] = (float(result["vmin"]), float(result["vmax"]))
    # Shown as in the notebook's PNG (im_big.T); a tiff loaded back is shown as saved.
    viewer.add_image(im if result["skipped"] else im.T, **kwargs)
    if result["xs"] is not None:
        import numpy as np

        viewer.add_points(
            np.column_stack([result["ys"], result["xs"]]),
            name=f"{name} FOV labels",
            features={"fov": result["labels"]},
            text={"string": "{fov}", "color": "red", "size": 10, "anchor": "center"},
            size=1,
            face_color="transparent",
            border_width=0,
        )


def make_mosaic(viewer):
    """Menu action: choose folders, set parameters, build the mosaic."""
    from napari.qt.threading import thread_worker
    from napari.utils import progress
    from napari.utils.notifications import show_error, show_info

    parent = viewer.window._qt_window
    folders = pick_folders(parent, _SETTINGS.value("last_dir", ""))
    if not folders:
        return
    _SETTINGS.setValue("last_dir", os.path.dirname(folders[0]))

    dlg = MosaicDialog(folders, parent)
    if not dlg.exec() or dlg.params is None:
        return
    params, show = dlg.params, dlg.show_in_napari

    @thread_worker
    def run():
        # Generator: progress steps are yielded to the main (GUI) thread.
        return (yield from iter_mosaic_image_T(**params))

    pbar = progress(total=0, desc="Make mosaic")

    def step(update):
        i, n, msg = update
        if pbar.total != n:
            pbar.total = n
        pbar.n = i
        pbar.set_description(f"Make mosaic: {msg}")
        pbar.refresh()

    def done(result):
        if result["skipped"]:
            show_info(f"Mosaic already exists (force is off), loaded it: {result['fl_save']}")
        else:
            crop = result.get("pad_used")
            crop_txt = f" Cropped {crop[0]} x {crop[1]} px per side." if crop else ""
            show_info(f"Mosaic done.{crop_txt} Saved:\n" + "\n".join(result["saved"]))
        if show:
            _add_result_layers(viewer, result, params)

    worker = run()
    worker.yielded.connect(step)
    worker.finished.connect(pbar.close)
    worker.returned.connect(done)
    worker.errored.connect(lambda e: show_error(f"Make mosaic failed: {e}"))
    worker.start()
    show_info(f"Making mosaic from {len(params['data_flds'])} folder(s)...")
    return worker


def make_mosaic_command(viewer: "napari.viewer.Viewer"):  # noqa: F821
    """npe2 command (File > IO Utilities > Make mosaic...)."""
    make_mosaic(viewer)


def add_mosaic_menu(viewer):
    """Add a top-level 'Mosaic' menu with 'Make mosaic...' to the window."""
    menubar = viewer.window._qt_window.menuBar()
    menu = None
    for action in menubar.actions():
        if action.text().replace("&", "") == "Help":
            from qtpy.QtWidgets import QMenu

            menu = QMenu("&Mosaic", menubar)
            menubar.insertMenu(action, menu)
            break
    if menu is None:
        menu = menubar.addMenu("&Mosaic")
    action = menu.addAction("Make mosaic...")
    action.triggered.connect(lambda: make_mosaic(viewer))
    return menu
