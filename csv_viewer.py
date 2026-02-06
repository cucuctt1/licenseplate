#!/usr/bin/env python3
"""CSV Viewer for license plate recognition records with image preview."""

import sys
from pathlib import Path

import cv2
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

from runtime import csv_logger
from runtime.csv_logger import PlateRecord, get_output_dir

PROJECT_ROOT = Path(__file__).parent


class ImageDelegate(QtWidgets.QStyledItemDelegate):
    """Custom delegate to display images in table cells."""
    
    def __init__(self, parent=None, image_size=(80, 60)):
        super().__init__(parent)
        self.image_size = image_size
        self.image_cache = {}
    
    def paint(self, painter, option, index):
        image_path = index.data(QtCore.Qt.UserRole)
        
        if image_path:
            pixmap = self._get_pixmap(image_path)
            if pixmap:
                # Draw image centered in cell
                x = option.rect.x() + (option.rect.width() - pixmap.width()) // 2
                y = option.rect.y() + (option.rect.height() - pixmap.height()) // 2
                painter.drawPixmap(x, y, pixmap)
                return
        
        # Draw gray placeholder
        painter.fillRect(option.rect, QtGui.QColor(80, 80, 80))
        painter.setPen(QtGui.QColor(150, 150, 150))
        painter.drawText(option.rect, QtCore.Qt.AlignCenter, "No Image")
    
    def _get_pixmap(self, image_path: str) -> QtGui.QPixmap:
        """Load and cache image pixmap."""
        if image_path in self.image_cache:
            return self.image_cache[image_path]
        
        full_path = get_output_dir() / image_path
        if not full_path.exists():
            return None
        
        try:
            img = cv2.imread(str(full_path))
            if img is None:
                return None
            
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            qimg = QtGui.QImage(rgb.data, w, h, w * 3, QtGui.QImage.Format_RGB888)
            pixmap = QtGui.QPixmap.fromImage(qimg)
            scaled = pixmap.scaled(
                self.image_size[0], self.image_size[1],
                QtCore.Qt.KeepAspectRatio,
                QtCore.Qt.SmoothTransformation
            )
            self.image_cache[image_path] = scaled
            return scaled
        except Exception as e:
            print(f"[ERROR] Failed to load image {image_path}: {e}")
            return None
    
    def sizeHint(self, option, index):
        return QtCore.QSize(self.image_size[0] + 10, self.image_size[1] + 10)


class CSVViewerWindow(QtWidgets.QMainWindow):
    """Window for viewing CSV records with image previews."""
    
    def __init__(self):
        super().__init__()
        self.setWindowTitle("License Plate Records Viewer")
        self.resize(1400, 700)
        
        self.records = []
        self._build_ui()
        self.load_records()
    
    def _build_ui(self):
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        layout = QtWidgets.QVBoxLayout(central)
        
        # Toolbar
        toolbar = QtWidgets.QHBoxLayout()
        layout.addLayout(toolbar)
        
        self.btn_refresh = QtWidgets.QPushButton("Refresh")
        self.btn_refresh.clicked.connect(self.load_records)
        toolbar.addWidget(self.btn_refresh)
        
        self.btn_clear_all = QtWidgets.QPushButton("Clear All Records")
        self.btn_clear_all.clicked.connect(self.clear_all_records)
        toolbar.addWidget(self.btn_clear_all)
        
        self.lbl_count = QtWidgets.QLabel("Records: 0")
        toolbar.addWidget(self.lbl_count)
        
        toolbar.addStretch()
        
        # Search box
        self.search_input = QtWidgets.QLineEdit()
        self.search_input.setPlaceholderText("Search plate text or province...")
        self.search_input.textChanged.connect(self.filter_records)
        self.search_input.setMaximumWidth(250)
        toolbar.addWidget(self.search_input)
        
        # Table
        self.table = QtWidgets.QTableWidget()
        self.table.setColumnCount(8)
        self.table.setHorizontalHeaderLabels([
            "ID", "Input Image", "Plate Image", "Plate Text", 
            "Province", "Processing (s)", "Input Time", "Location"
        ])
        
        # Set column widths
        self.table.setColumnWidth(0, 50)   # ID
        self.table.setColumnWidth(1, 100)  # Input Image
        self.table.setColumnWidth(2, 100)  # Plate Image
        self.table.setColumnWidth(3, 120)  # Plate Text
        self.table.setColumnWidth(4, 150)  # Province
        self.table.setColumnWidth(5, 100)  # Processing Time
        self.table.setColumnWidth(6, 160)  # Input Time
        self.table.setColumnWidth(7, 200)  # Location
        
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setDefaultSectionSize(70)
        
        # Set image delegates for image columns
        self.input_img_delegate = ImageDelegate(self.table, (80, 60))
        self.plate_img_delegate = ImageDelegate(self.table, (80, 40))
        self.table.setItemDelegateForColumn(1, self.input_img_delegate)
        self.table.setItemDelegateForColumn(2, self.plate_img_delegate)
        
        layout.addWidget(self.table)
        
        # Preview panel at bottom
        preview_layout = QtWidgets.QHBoxLayout()
        layout.addLayout(preview_layout)
        
        # Input image preview
        input_preview_group = QtWidgets.QGroupBox("Input Image")
        input_preview_layout = QtWidgets.QVBoxLayout(input_preview_group)
        self.preview_input = QtWidgets.QLabel()
        self.preview_input.setAlignment(QtCore.Qt.AlignCenter)
        self.preview_input.setMinimumSize(400, 300)
        self.preview_input.setStyleSheet("background: #333; border: 1px solid #555;")
        input_preview_layout.addWidget(self.preview_input)
        preview_layout.addWidget(input_preview_group)
        
        # Plate image preview
        plate_preview_group = QtWidgets.QGroupBox("Plate Image")
        plate_preview_layout = QtWidgets.QVBoxLayout(plate_preview_group)
        self.preview_plate = QtWidgets.QLabel()
        self.preview_plate.setAlignment(QtCore.Qt.AlignCenter)
        self.preview_plate.setMinimumSize(300, 150)
        self.preview_plate.setStyleSheet("background: #333; border: 1px solid #555;")
        plate_preview_layout.addWidget(self.preview_plate)
        preview_layout.addWidget(plate_preview_group)
        
        # Record details
        details_group = QtWidgets.QGroupBox("Record Details")
        details_layout = QtWidgets.QVBoxLayout(details_group)
        self.details_label = QtWidgets.QLabel("Select a record to view details")
        self.details_label.setWordWrap(True)
        self.details_label.setStyleSheet("font-size: 14px; padding: 10px;")
        details_layout.addWidget(self.details_label)
        preview_layout.addWidget(details_group)
        
        # Connect selection change
        self.table.selectionModel().selectionChanged.connect(self.on_selection_changed)
    
    def load_records(self):
        """Load records from CSV and populate table."""
        self.records = csv_logger.load_records()
        self._populate_table(self.records)
        self.lbl_count.setText(f"Records: {len(self.records)}")
        
        # Clear image cache to reload updated images
        self.input_img_delegate.image_cache.clear()
        self.plate_img_delegate.image_cache.clear()
    
    def _populate_table(self, records):
        """Populate table with records."""
        self.table.setRowCount(len(records))
        
        for row, record in enumerate(records):
            # ID
            item = QtWidgets.QTableWidgetItem(str(record.idx))
            item.setTextAlignment(QtCore.Qt.AlignCenter)
            self.table.setItem(row, 0, item)
            
            # Input Image (store path in UserRole for delegate)
            item = QtWidgets.QTableWidgetItem()
            item.setData(QtCore.Qt.UserRole, record.In_img)
            self.table.setItem(row, 1, item)
            
            # Plate Image
            item = QtWidgets.QTableWidgetItem()
            item.setData(QtCore.Qt.UserRole, record.Plate_img)
            self.table.setItem(row, 2, item)
            
            # Plate Text
            item = QtWidgets.QTableWidgetItem(record.plate_text)
            item.setTextAlignment(QtCore.Qt.AlignCenter)
            font = item.font()
            font.setBold(True)
            item.setFont(font)
            self.table.setItem(row, 3, item)
            
            # Province
            item = QtWidgets.QTableWidgetItem(record.province)
            item.setTextAlignment(QtCore.Qt.AlignCenter)
            self.table.setItem(row, 4, item)
            
            # Processing Time
            item = QtWidgets.QTableWidgetItem(f"{record.processing_time:.3f}")
            item.setTextAlignment(QtCore.Qt.AlignCenter)
            self.table.setItem(row, 5, item)
            
            # Input Time
            item = QtWidgets.QTableWidgetItem(record.input_time)
            item.setTextAlignment(QtCore.Qt.AlignCenter)
            self.table.setItem(row, 6, item)
            
            # Location
            item = QtWidgets.QTableWidgetItem(record.location)
            self.table.setItem(row, 7, item)
        
        self.table.viewport().update()
    
    def filter_records(self, text: str):
        """Filter records by search text."""
        if not text:
            self._populate_table(self.records)
            return
        
        text_lower = text.lower()
        filtered = [
            r for r in self.records
            if text_lower in r.plate_text.lower() or text_lower in r.province.lower()
        ]
        self._populate_table(filtered)
    
    def on_selection_changed(self):
        """Handle row selection change to show preview."""
        selected = self.table.selectedIndexes()
        if not selected:
            return
        
        row = selected[0].row()
        
        # Get image paths from table
        in_img_path = self.table.item(row, 1).data(QtCore.Qt.UserRole)
        plate_img_path = self.table.item(row, 2).data(QtCore.Qt.UserRole)
        
        # Load and display input image
        self._display_preview(self.preview_input, in_img_path)
        self._display_preview(self.preview_plate, plate_img_path)
        
        # Display details
        plate_text = self.table.item(row, 3).text()
        province = self.table.item(row, 4).text()
        proc_time = self.table.item(row, 5).text()
        input_time = self.table.item(row, 6).text()
        location = self.table.item(row, 7).text()
        idx = self.table.item(row, 0).text()
        
        details = f"""<b>Record #{idx}</b><br><br>
<b>Plate:</b> {plate_text}<br>
<b>Province:</b> {province}<br>
<b>Processing Time:</b> {proc_time}s<br>
<b>Input Time:</b> {input_time}<br>
<b>Location:</b> {location if location else 'N/A'}"""
        self.details_label.setText(details)
    
    def _display_preview(self, label: QtWidgets.QLabel, image_path: str):
        """Display image in preview label."""
        if not image_path:
            label.setText("No Image")
            label.setPixmap(QtGui.QPixmap())
            return
        
        full_path = get_output_dir() / image_path
        if not full_path.exists():
            label.setText("Image not found")
            label.setPixmap(QtGui.QPixmap())
            return
        
        try:
            img = cv2.imread(str(full_path))
            if img is None:
                label.setText("Failed to load")
                return
            
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            qimg = QtGui.QImage(rgb.data, w, h, w * 3, QtGui.QImage.Format_RGB888)
            pixmap = QtGui.QPixmap.fromImage(qimg)
            scaled = pixmap.scaled(
                label.size(),
                QtCore.Qt.KeepAspectRatio,
                QtCore.Qt.SmoothTransformation
            )
            label.setPixmap(scaled)
        except Exception as e:
            label.setText(f"Error: {e}")
    
    def clear_all_records(self):
        """Clear all records after confirmation."""
        reply = QtWidgets.QMessageBox.question(
            self,
            "Clear All Records",
            "Are you sure you want to delete ALL records and images?\nThis cannot be undone.",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.No
        )
        
        if reply == QtWidgets.QMessageBox.Yes:
            csv_logger.clear_all_records()
            self.load_records()
            self.preview_input.setText("No Image")
            self.preview_input.setPixmap(QtGui.QPixmap())
            self.preview_plate.setText("No Image")
            self.preview_plate.setPixmap(QtGui.QPixmap())
            self.details_label.setText("Select a record to view details")


def main():
    """Standalone entry point for CSV viewer."""
    app = QtWidgets.QApplication(sys.argv)
    
    # Apply dark theme
    app.setStyle("Fusion")
    palette = QtGui.QPalette()
    palette.setColor(QtGui.QPalette.Window, QtGui.QColor(53, 53, 53))
    palette.setColor(QtGui.QPalette.WindowText, QtCore.Qt.white)
    palette.setColor(QtGui.QPalette.Base, QtGui.QColor(25, 25, 25))
    palette.setColor(QtGui.QPalette.AlternateBase, QtGui.QColor(53, 53, 53))
    palette.setColor(QtGui.QPalette.ToolTipBase, QtCore.Qt.white)
    palette.setColor(QtGui.QPalette.ToolTipText, QtCore.Qt.white)
    palette.setColor(QtGui.QPalette.Text, QtCore.Qt.white)
    palette.setColor(QtGui.QPalette.Button, QtGui.QColor(53, 53, 53))
    palette.setColor(QtGui.QPalette.ButtonText, QtCore.Qt.white)
    palette.setColor(QtGui.QPalette.BrightText, QtCore.Qt.red)
    palette.setColor(QtGui.QPalette.Link, QtGui.QColor(42, 130, 218))
    palette.setColor(QtGui.QPalette.Highlight, QtGui.QColor(42, 130, 218))
    palette.setColor(QtGui.QPalette.HighlightedText, QtCore.Qt.black)
    app.setPalette(palette)
    
    win = CSVViewerWindow()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
