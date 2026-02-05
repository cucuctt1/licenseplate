import os
import cv2
import numpy as np

class YOLODetector:
    def __init__(self, model_path=None, use_obb=False):
        if model_path is None:
            model_path = os.path.join(os.path.dirname(__file__), "..", "model", "yolo_plate.pt")
        self.model_path = model_path
        self.model = None
        self.use_obb = use_obb
        self._load_model()

    def _load_model(self):
        from ultralytics import YOLO
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"YOLO model not found: {self.model_path}")
        self.model = YOLO(self.model_path)
        task = getattr(self.model, 'task', None)
        if task == 'obb':
            self.use_obb = True

    def detect(self, image, conf_threshold=0.5):
        if isinstance(image, str):
            image = cv2.imread(image)
            if image is None:
                return []
        results = self.model(image, conf=conf_threshold, verbose=False)
        detections = []
        for result in results:
            if self.use_obb and hasattr(result, 'obb') and result.obb is not None:
                obb = result.obb
                for i in range(len(obb)):
                    conf = float(obb.conf[i].cpu().numpy())
                    xyxyxyxy = obb.xyxyxyxy[i].cpu().numpy().astype(int)
                    x_coords = xyxyxyxy[:, 0]
                    y_coords = xyxyxyxy[:, 1]
                    x1, x2 = max(0, int(x_coords.min())), min(image.shape[1], int(x_coords.max()))
                    y1, y2 = max(0, int(y_coords.min())), min(image.shape[0], int(y_coords.max()))
                    if x2 > x1 and y2 > y1:
                        plate_crop = self._crop_rotated(image, xyxyxyxy)
                        detections.append({
                            'bbox': (x1, y1, x2, y2),
                            'obb_points': xyxyxyxy,
                            'confidence': conf,
                            'plate_crop': plate_crop
                        })
            elif hasattr(result, 'boxes') and result.boxes is not None:
                boxes = result.boxes
                for i in range(len(boxes)):
                    box = boxes.xyxy[i].cpu().numpy().astype(int)
                    conf = float(boxes.conf[i].cpu().numpy())
                    x1, y1, x2, y2 = box
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(image.shape[1], x2), min(image.shape[0], y2)
                    if x2 > x1 and y2 > y1:
                        plate_crop = image[y1:y2, x1:x2].copy()
                        detections.append({
                            'bbox': (x1, y1, x2, y2),
                            'confidence': conf,
                            'plate_crop': plate_crop
                        })
        detections.sort(key=lambda x: x['confidence'], reverse=True)
        return detections

    def _crop_rotated(self, image, points):
        """Crop rotated plate using perspective transform with proper orientation"""
        points = np.array(points, dtype=np.float32)
        
        # Order points: top-left, top-right, bottom-right, bottom-left
        # Step 1: Sort by y-coordinate to get top and bottom pairs
        sorted_by_y = points[np.argsort(points[:, 1])]
        top_points = sorted_by_y[:2]
        bottom_points = sorted_by_y[2:]
        
        # Step 2: Sort each pair by x-coordinate
        top_left, top_right = top_points[np.argsort(top_points[:, 0])]
        bottom_left, bottom_right = bottom_points[np.argsort(bottom_points[:, 0])]
        
        # Ordered points: TL, TR, BR, BL
        ordered = np.array([top_left, top_right, bottom_right, bottom_left], dtype=np.float32)
        
        # Calculate width and height
        width = int(max(
            np.linalg.norm(top_right - top_left),
            np.linalg.norm(bottom_right - bottom_left)
        ))
        height = int(max(
            np.linalg.norm(top_left - bottom_left),
            np.linalg.norm(top_right - bottom_right)
        ))
        
        # Ensure minimum size
        width = max(width, 50)
        height = max(height, 20)
        
        # If height > width, the plate is vertical - we need to rotate the point ordering
        if height > width:
            # Rotate ordering: what was "top" becomes "left"
            ordered = np.array([top_right, bottom_right, bottom_left, top_left], dtype=np.float32)
            width, height = height, width
        
        # Destination points
        dst = np.array([
            [0, 0],
            [width - 1, 0],
            [width - 1, height - 1],
            [0, height - 1]
        ], dtype=np.float32)
        
        # Apply perspective transform
        M = cv2.getPerspectiveTransform(ordered, dst)
        crop = cv2.warpPerspective(image, M, (width, height))
        
        return crop

    def detect_single(self, image, conf_threshold=0.5):
        detections = self.detect(image, conf_threshold)
        if len(detections) > 0:
            return detections[0]
        return None
