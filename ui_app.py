#!/usr/bin/env python3
"""PyQt5 UI for license plate OCR using FastPlateOCR."""

import sys
import time
from pathlib import Path

# Import onnxruntime BEFORE PyQt5 to avoid DLL conflicts on Windows
try:
    import onnxruntime
except ImportError:
    onnxruntime = None

import cv2
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

from runtime.api import PlateReader
from runtime.province import get_province
from runtime.location import get_location_string
from runtime import csv_logger

PROJECT_ROOT = Path(__file__).parent


class PlateOcrWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("License Plate OCR")
        self.resize(1200, 800)

        self.reader = None
        try:
            self.reader = PlateReader(ocr_mode="fastplateocr")
            print("PlateReader initialized successfully")
        except Exception as exc:
            import traceback
            traceback.print_exc()
            QtWidgets.QMessageBox.critical(
                self,
                "OCR Engine Error",
                f"OCR engine failed to initialize.\n\n"
                f"Error: {type(exc).__name__}: {exc}\n\n"
                "Try:\n"
                "  pip install fast-plate-ocr[onnx]\n"
                "  pip install numpy<2 onnxruntime"
            )
        self.current_image = None
        self.display_image = None
        self.current_path = None

        self._build_ui()

    def _build_ui(self):
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        main_layout = QtWidgets.QVBoxLayout(central)

        # Top panel: input + crop/info
        top_layout = QtWidgets.QHBoxLayout()
        main_layout.addLayout(top_layout, stretch=3)

        self.input_label = QtWidgets.QLabel("Input Image")
        self.input_label.setAlignment(QtCore.Qt.AlignCenter)
        self.input_label.setMinimumSize(640, 360)
        self.input_label.setStyleSheet("background:#222;color:#bbb;border:1px solid #444;")
        top_layout.addWidget(self.input_label, stretch=3)

        right_panel = QtWidgets.QVBoxLayout()
        top_layout.addLayout(right_panel, stretch=2)

        self.crop_label = QtWidgets.QLabel("Plate Crop")
        self.crop_label.setAlignment(QtCore.Qt.AlignCenter)
        self.crop_label.setMinimumSize(320, 180)
        self.crop_label.setStyleSheet("background:#222;color:#bbb;border:1px solid #444;")
        right_panel.addWidget(self.crop_label, stretch=2)

        self.info_label = QtWidgets.QLabel("Plate: -\nConfidence: -\nBBox: -")
        self.info_label.setAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignTop)
        self.info_label.setStyleSheet("""
            QLabel {
                color: #00ff00;
                background: #1a1a1a;
                padding: 15px;
                font-size: 18px;
                font-weight: bold;
                border: 2px solid #00ff00;
            }
        """)
        self.info_label.setWordWrap(True)
        self.info_label.setMinimumHeight(100)
        right_panel.addWidget(self.info_label, stretch=1)

        # Buttons
        btn_layout = QtWidgets.QHBoxLayout()
        main_layout.addLayout(btn_layout)

        self.btn_open = QtWidgets.QPushButton("Open Image")
        self.btn_open.clicked.connect(self.open_image)
        btn_layout.addWidget(self.btn_open)

        self.btn_open_folder = QtWidgets.QPushButton("Open Folder")
        self.btn_open_folder.clicked.connect(self.open_folder)
        btn_layout.addWidget(self.btn_open_folder)

        self.btn_process = QtWidgets.QPushButton("Process Selected")
        self.btn_process.clicked.connect(self.process_selected)
        btn_layout.addWidget(self.btn_process)

        self.btn_clear = QtWidgets.QPushButton("Clear")
        self.btn_clear.clicked.connect(self.clear_all)
        btn_layout.addWidget(self.btn_clear)

        self.btn_camera = QtWidgets.QPushButton("Camera (Coming Soon)")
        self.btn_camera.setEnabled(False)
        btn_layout.addWidget(self.btn_camera)

        self.btn_view_records = QtWidgets.QPushButton("View Records")
        self.btn_view_records.clicked.connect(self.open_csv_viewer)
        btn_layout.addWidget(self.btn_view_records)

        # Bottom panel: batch list + camera placeholder
        bottom_split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        main_layout.addWidget(bottom_split, stretch=2)

        batch_widget = QtWidgets.QWidget()
        batch_layout = QtWidgets.QVBoxLayout(batch_widget)
        batch_layout.addWidget(QtWidgets.QLabel("Batch Images"))
        self.batch_list = QtWidgets.QListWidget()
        self.batch_list.itemDoubleClicked.connect(self.process_selected)
        batch_layout.addWidget(self.batch_list)
        bottom_split.addWidget(batch_widget)

        cam_widget = QtWidgets.QWidget()
        cam_layout = QtWidgets.QVBoxLayout(cam_widget)
        cam_layout.addWidget(QtWidgets.QLabel("Live Camera"))
        cam_placeholder = QtWidgets.QLabel("Camera preview will appear here")
        cam_placeholder.setAlignment(QtCore.Qt.AlignCenter)
        cam_placeholder.setStyleSheet("background:#222;color:#777;border:1px dashed #444;")
        cam_layout.addWidget(cam_placeholder)
        bottom_split.addWidget(cam_widget)

        bottom_split.setSizes([600, 400])

    def open_image(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Open Image",
            str(PROJECT_ROOT),
            "Images (*.png *.jpg *.jpeg *.bmp)"
        )
        if not path:
            return
        self.load_image(Path(path))
        self.process_current()

    def open_folder(self):
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, "Open Folder", str(PROJECT_ROOT))
        if not folder:
            return
        self.batch_list.clear()
        for ext in ("*.png", "*.jpg", "*.jpeg", "*.bmp"):
            for img_path in Path(folder).glob(ext):
                self.batch_list.addItem(str(img_path))

    def process_selected(self):
        item = self.batch_list.currentItem()
        if not item:
            return
        self.load_image(Path(item.text()))
        self.process_current()

    def load_image(self, path: Path):
        img = cv2.imread(str(path))
        if img is None:
            QtWidgets.QMessageBox.warning(self, "Load Error", "Could not read image.")
            return
        self.current_image = img
        self.display_image = img
        self.current_path = path
        self.set_image(self.input_label, img)
        self.crop_label.setText("Plate Crop")
        self.info_label.setText("Plate: -\nConfidence: -\nBBox: -")

    def process_current(self):
        if self.current_image is None:
            return
        if self.reader is None:
            QtWidgets.QMessageBox.warning(self, "Not Ready", "OCR engine is not available.")
            return

        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        start_time = time.time()
        try:
            result = self.reader.read_plate_from_array(self.current_image)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        processing_time = time.time() - start_time

        if result.plate_crop.size == 0:
            QtWidgets.QMessageBox.information(self, "No Plate", "No plate detected.")
            return

        # Draw bbox on input
        display = self.current_image.copy()
        x1, y1, x2, y2 = result.bbox
        cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)
        self.display_image = display
        self.set_image(self.input_label, display)

        # Show crop
        self.set_image(self.crop_label, result.plate_crop)

        # Get province from plate text
        province = get_province(result.text)
        province_str = province if province else "Unknown"

        # Get device location
        location = get_location_string()

        # Save to CSV
        try:
            csv_logger.log_record(
                input_image=self.current_image,
                plate_image=result.plate_crop,
                plate_text=result.text,
                province=province_str,
                processing_time=processing_time,
                location=location
            )
        except Exception as e:
            print(f"[ERROR] Failed to log record: {e}")

        # Info
        info_text = (
            f"Plate: {result.text}\n"
            f"Province: {province_str}\n"
            f"Confidence: {result.confidence:.2%}\n"
            f"Processing: {processing_time:.3f}s\n"
            f"BBox: {result.bbox}"
        )
        print(f"[DEBUG] Setting info text: {info_text}")
        self.info_label.setText(info_text)
        self.info_label.repaint()

    def clear_all(self):
        self.current_image = None
        self.display_image = None
        self.current_path = None
        self.input_label.setText("Input Image")
        self.crop_label.setText("Plate Crop")
        self.info_label.setText("Plate: -\nConfidence: -\nBBox: -")
        self.batch_list.clear()

    def set_image(self, label: QtWidgets.QLabel, img: np.ndarray):
        if img is None:
            return
        if len(img.shape) == 2:
            rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        else:
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        qimg = QtGui.QImage(rgb.data, w, h, w * 3, QtGui.QImage.Format_RGB888)
        pix = QtGui.QPixmap.fromImage(qimg)
        label.setPixmap(pix.scaled(label.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))

    def resizeEvent(self, event):
        if self.display_image is not None:
            self.set_image(self.input_label, self.display_image)
        super().resizeEvent(event)

    def open_csv_viewer(self):
        """Open the CSV viewer window."""
        from csv_viewer import CSVViewerWindow
        self.viewer = CSVViewerWindow()
        self.viewer.show()


def main():
    app = QtWidgets.QApplication(sys.argv)
    win = PlateOcrWindow()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
