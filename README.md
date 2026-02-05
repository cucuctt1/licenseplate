# 🚗 Hệ Thống Nhận Dạng Biển Số Xe Việt Nam

Hệ thống nhận dạng biển số xe sử dụng **YOLOv8 OBB** (Oriented Bounding Box) để phát hiện biển số và **Fast-Plate-OCR** để đọc ký tự.

## 📋 Mục Lục

- [Tổng Quan](#tổng-quan)
- [Kiến Trúc Hệ Thống](#kiến-trúc-hệ-thống)
- [Cài Đặt](#cài-đặt)
- [Sử Dụng](#sử-dụng)
- [Cấu Trúc Thư Mục](#cấu-trúc-thư-mục)
- [Chi Tiết Kỹ Thuật](#chi-tiết-kỹ-thuật)
- [API Reference](#api-reference)

---

## 🎯 Tổng Quan

Hệ thống này thực hiện:
1. **Phát hiện biển số** từ ảnh xe sử dụng YOLO với Oriented Bounding Box
2. **Cắt và căn chỉnh** biển số (xử lý biển số nghiêng)
3. **Nhận dạng ký tự** sử dụng mô hình OCR pretrained

### Đặc Điểm Chính
- ✅ Hỗ trợ biển số xe Việt Nam (format: `51A-12345`, `30K-99999`, ...)
- ✅ Xử lý biển số nghiêng với OBB (Oriented Bounding Box)
- ✅ Giao diện PyQt5 trực quan
- ✅ Hỗ trợ xử lý hàng loạt (batch processing)
- ✅ Độ chính xác phát hiện > 93%

---

## 🏗️ Kiến Trúc Hệ Thống

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   Ảnh Đầu Vào   │───▶│  YOLO Detector   │───▶│  Plate Crop     │
│   (Input Image) │    │  (OBB Mode)      │    │  (Perspective)  │
└─────────────────┘    └──────────────────┘    └────────┬────────┘
                                                        │
                                                        ▼
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   Kết Quả       │◀───│  Fast-Plate-OCR  │◀───│  Preprocessed   │
│   (Text Result) │    │  (ONNX Runtime)  │    │  Plate Image    │
└─────────────────┘    └──────────────────┘    └─────────────────┘
```

### Quy Trình Chi Tiết

#### 1. Phát Hiện Biển Số (YOLOv8-OBB)

```
Ảnh gốc ─▶ YOLOv8-OBB ─▶ 4 điểm góc (xyxyxyxy) ─▶ Bounding Box định hướng
```

- **Input**: Ảnh RGB kích thước bất kỳ
- **Model**: YOLOv8 huấn luyện với OBB task
- **Output**: 
  - `bbox`: (x1, y1, x2, y2) - bounding box axis-aligned
  - `obb_points`: 4 điểm góc của hình chữ nhật xoay
  - `confidence`: độ tin cậy (0-1)

#### 2. Cắt Biển Số (Perspective Transform)

```python
# Sắp xếp 4 điểm theo thứ tự: TL, TR, BR, BL
# Áp dụng perspective transform để "duỗi thẳng" biển số
cv2.warpPerspective(image, M, (width, height))
```

- Xử lý biển số nghiêng bằng **perspective transformation**
- Tự động xác định hướng dựa trên vị trí các điểm góc
- Kết quả: ảnh biển số đã căn chỉnh ngang

#### 3. Nhận Dạng Ký Tự (Fast-Plate-OCR)

```
Plate Crop ─▶ Fast-Plate-OCR ─▶ "51A65474"
```

- **Model**: CCT-XS (Compact Convolutional Transformer)
- **Backend**: ONNX Runtime
- **Output**: Chuỗi ký tự biển số (A-Z, 0-9)

---

## 💻 Cài Đặt

### Yêu Cầu Hệ Thống
- Python 3.8+
- Windows 10/11 hoặc Linux
- GPU (tùy chọn, để tăng tốc YOLO)

### Cài Đặt Dependencies

```bash
# Clone repository
git clone <repository-url>
cd vn_plate_yolo_ocr

# Cài đặt dependencies
pip install -r requirements.txt
```

### Lưu Ý Quan Trọng

⚠️ **NumPy Version**: Cần sử dụng NumPy < 2.0 để tương thích với ONNX Runtime

```bash
pip install "numpy>=1.21.0,<2.0.0"
```

⚠️ **Import Order**: Khi sử dụng PyQt5, phải import `onnxruntime` TRƯỚC `PyQt5` để tránh xung đột DLL trên Windows.

---

## 🚀 Sử Dụng

### 1. Giao Diện Đồ Họa (GUI)

```bash
python ui_app.py
```

**Tính năng GUI:**
- 📁 Mở ảnh đơn lẻ
- 📂 Mở thư mục (xử lý hàng loạt)
- 🖼️ Hiển thị ảnh gốc với bounding box
- ✂️ Hiển thị ảnh biển số đã cắt
- 📝 Hiển thị kết quả OCR

### 2. Sử Dụng Code

```python
from runtime.api import PlateReader

# Khởi tạo
reader = PlateReader()

# Đọc từ file ảnh
result = reader.read_plate("path/to/image.jpg")
print(f"Biển số: {result.text}")
print(f"Độ tin cậy: {result.confidence:.2%}")
print(f"Vị trí: {result.bbox}")

# Đọc từ numpy array
import cv2
image = cv2.imread("path/to/image.jpg")
result = reader.read_plate_from_array(image)

# Đọc tất cả biển số trong ảnh
results = reader.read_all_plates("path/to/image.jpg")
for r in results:
    print(f"{r.text} ({r.confidence:.2%})")
```

---

## 📁 Cấu Trúc Thư Mục

```
vn_plate_yolo_ocr/
├── model/                      # Các file mô hình
│   ├── yolo_plate.pt          # YOLO model (OBB) cho phát hiện biển số
│   └── ocr_cnn.pt             # CNN model (không sử dụng)
│
├── runtime/                    # Core application code
│   ├── api.py                 # API chính (PlateReader class)
│   ├── yolo_detector.py       # YOLO detector wrapper
│   ├── fast_plate_ocr_recognizer.py  # Fast-Plate-OCR wrapper
│   └── segment.py             # Character segmentation (legacy)
│
├── training/                   # Training scripts & data
│   ├── dataset1/              # YOLO training dataset
│   ├── samples/               # Sample images for testing
│   ├── train_yolo.py          # Script huấn luyện YOLO
│   └── train_config.yaml      # Cấu hình huấn luyện
│
├── unused/                     # Old/unused code & data
│
├── ui_app.py                   # PyQt5 GUI application
├── requirements.txt            # Python dependencies
├── .gitignore                 # Git ignore rules
└── README.md                  # Tài liệu này
```

---

## 🔧 Chi Tiết Kỹ Thuật

### YOLO Detector

| Thuộc tính | Giá trị |
|-----------|---------|
| Model | YOLOv8-OBB |
| Task | Oriented Object Detection |
| Classes | 1 (license_plate) |
| Input Size | Dynamic |
| Confidence | > 0.5 (mặc định) |

### Fast-Plate-OCR

| Thuộc tính | Giá trị |
|-----------|---------|
| Model | CCT-XS-V1-Global |
| Architecture | Compact Convolutional Transformer |
| Backend | ONNX Runtime |
| Characters | A-Z, 0-9 |
| Input | Plate crop image |

### Perspective Transform Algorithm

```python
def order_points(points):
    """Sắp xếp 4 điểm theo thứ tự: TL, TR, BR, BL"""
    # 1. Sắp xếp theo tọa độ Y để tách top/bottom
    sorted_by_y = points[np.argsort(points[:, 1])]
    top_points = sorted_by_y[:2]
    bottom_points = sorted_by_y[2:]
    
    # 2. Sắp xếp mỗi cặp theo X
    top_left, top_right = top_points[np.argsort(top_points[:, 0])]
    bottom_left, bottom_right = bottom_points[np.argsort(bottom_points[:, 0])]
    
    return [top_left, top_right, bottom_right, bottom_left]
```

---

## 📖 API Reference

### PlateReader

```python
class PlateReader:
    def __init__(self, ocr_mode="fastplateocr", yolo_model_path=None, ocr_model_path=None)
    
    def read_plate(self, image_path: str) -> PlateResult
    def read_plate_from_array(self, image: np.ndarray) -> PlateResult
    def read_all_plates(self, image_path: str) -> List[PlateResult]
    def read_all_plates_from_array(self, image: np.ndarray) -> List[PlateResult]
```

### PlateResult

```python
@dataclass
class PlateResult:
    text: str           # Chuỗi ký tự biển số
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    plate_crop: np.ndarray  # Ảnh biển số đã cắt
    confidence: float   # Độ tin cậy (0-1)
```

---

## 📊 Hiệu Năng

| Metric | Giá Trị |
|--------|---------|
| Detection Accuracy | ~95% |
| OCR Accuracy | ~90% |
| Processing Time | ~100-200ms/ảnh (CPU) |
| Memory Usage | ~500MB |

---

## 🐛 Khắc Phục Sự Cố

### 1. DLL Load Failed (Windows)

```
ImportError: DLL load failed while importing onnxruntime_pybind11_state
```

**Giải pháp**: Import `onnxruntime` trước `PyQt5`:
```python
import onnxruntime  # Import FIRST
from PyQt5 import QtWidgets  # Import AFTER
```

### 2. NumPy Version Error

```
A module that was compiled using NumPy 1.x cannot be run in NumPy 2.x
```

**Giải pháp**:
```bash
pip install "numpy>=1.21.0,<2.0.0"
```

### 3. OCR Engine Not Available

**Giải pháp**:
```bash
pip install fast-plate-ocr[onnx]
pip install onnxruntime
```

---

## 📄 License

MIT License

---

## 🙏 Credits

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [Fast-Plate-OCR](https://github.com/ankandrew/fast-plate-ocr)
- [ONNX Runtime](https://onnxruntime.ai/)
