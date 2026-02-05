import os
import cv2
import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple

@dataclass
class PlateResult:
    text: str
    bbox: Tuple[int, int, int, int]
    plate_crop: np.ndarray
    confidence: float = 0.0

class PlateReader:
    def __init__(self, ocr_mode: str = "fastplateocr", yolo_model_path: str = None,
                 ocr_model_path: str = None):
        self.ocr_mode = ocr_mode.lower()
        self.model_dir = os.path.join(os.path.dirname(__file__), "..", "model")
        self.detector = None
        self.recognizer = None
        self.segmenter = None
        self._init_detector(yolo_model_path)
        self._init_recognizer(ocr_model_path)
        self._init_segmenter()

    def _init_detector(self, model_path):
        from runtime.yolo_detector import YOLODetector
        if model_path is None:
            model_path = os.path.join(self.model_dir, "yolo_plate.pt")
        self.detector = YOLODetector(model_path)

    def _init_recognizer(self, model_path):
        if self.ocr_mode == "fastplateocr":
            from runtime.fast_plate_ocr_recognizer import FastPlateOCRRecognizer
            self.recognizer = FastPlateOCRRecognizer()
        else:
            raise ValueError(f"Unknown OCR mode: {self.ocr_mode}. Use 'fastplateocr'")

    def _init_segmenter(self):
        from runtime.segment import CharacterSegmenter
        self.segmenter = CharacterSegmenter()

    def read_plate(self, image_path: str) -> PlateResult:
        image = cv2.imread(image_path)
        if image is None:
            return PlateResult(text="", bbox=(0, 0, 0, 0), plate_crop=np.array([]))
        return self.read_plate_from_array(image)

    def read_plate_from_array(self, image: np.ndarray) -> PlateResult:
        detection = self.detector.detect_single(image)
        if detection is None:
            return PlateResult(text="", bbox=(0, 0, 0, 0), plate_crop=np.array([]), confidence=0.0)
        plate_crop = detection['plate_crop']
        bbox = detection['bbox']
        confidence = detection['confidence']
        text = self.recognizer.recognize_plate(plate_crop)
        return PlateResult(text=text, bbox=bbox, plate_crop=plate_crop, confidence=confidence)

    def read_all_plates(self, image_path: str) -> list:
        image = cv2.imread(image_path)
        if image is None:
            return []
        return self.read_all_plates_from_array(image)

    def read_all_plates_from_array(self, image: np.ndarray) -> list:
        detections = self.detector.detect(image)
        results = []
        for detection in detections:
            plate_crop = detection['plate_crop']
            bbox = detection['bbox']
            confidence = detection['confidence']
            text = self.recognizer.recognize_plate(plate_crop)
            results.append(PlateResult(text=text, bbox=bbox, plate_crop=plate_crop, confidence=confidence))
        return results

    def set_ocr_mode(self, mode: str, model_path: str = None):
        self.ocr_mode = mode.lower()
        self._init_recognizer(model_path)

    def segment_only(self, plate_image: np.ndarray) -> list:
        char_images, bboxes = self.segmenter.segment(plate_image)
        if len(char_images) == 0:
            char_images, bboxes = self.segmenter.segment_two_line(plate_image)
        return char_images, bboxes

    def recognize_only(self, char_images: list) -> str:
        return ""


class SimplePlateReader:
    def __init__(self, ocr_mode: str = "fastplateocr"):
        self.ocr_mode = ocr_mode.lower()
        self.model_dir = os.path.join(os.path.dirname(__file__), "..", "model")
        self.recognizer = None
        self._init_recognizer()

    def _init_recognizer(self):
        if self.ocr_mode == "fastplateocr":
            from runtime.fast_plate_ocr_recognizer import FastPlateOCRRecognizer
            self.recognizer = FastPlateOCRRecognizer()
        else:
            raise ValueError(f"Unknown OCR mode: {self.ocr_mode}. Use 'fastplateocr'")

    def read_plate_crop(self, plate_image: np.ndarray) -> str:
        return self.recognizer.recognize_plate(plate_image)
