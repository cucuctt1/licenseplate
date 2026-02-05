import cv2
import numpy as np

class CharacterSegmenter:
    """Robust character segmenter for Vietnamese license plates"""
    
    def __init__(self, char_width=20, char_height=30, min_char_width=5, max_char_width=60,
                 min_char_height=10, max_char_height=80, min_area_ratio=0.008):
        self.char_width = char_width
        self.char_height = char_height
        self.min_char_width = min_char_width
        self.max_char_width = max_char_width
        self.min_char_height = min_char_height
        self.max_char_height = max_char_height
        self.min_area_ratio = min_area_ratio

    def preprocess_plate(self, plate_img):
        """Preprocess plate with upscaling and contrast enhancement"""
        if len(plate_img.shape) == 3:
            gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
        else:
            gray = plate_img.copy()
        
        # Scale up small plates
        target_height = 80
        if gray.shape[0] < target_height:
            scale = target_height / gray.shape[0]
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        
        # Apply CLAHE for better contrast
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        
        return enhanced

    def _try_threshold(self, gray, method='otsu'):
        """Try different thresholding methods"""
        if method == 'otsu':
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        elif method == 'otsu_inv':
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        elif method == 'adaptive':
            binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                          cv2.THRESH_BINARY, 15, 5)
        elif method == 'adaptive_inv':
            binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                          cv2.THRESH_BINARY_INV, 15, 5)
        else:
            _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
        
        # Morphological cleanup
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        
        return binary

    def _find_char_contours(self, binary, plate_height, max_chars=None):
        """Find character contours with strict filtering to remove garbage"""
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        candidates = []
        plate_width = binary.shape[1]
        plate_area = plate_width * plate_height
        
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            area = cv2.contourArea(contour)
            rect_area = w * h
            area_ratio = rect_area / plate_area if plate_area > 0 else 0
            
            # Skip too small or too large
            if w < self.min_char_width or w > self.max_char_width:
                continue
            if h < self.min_char_height or h > self.max_char_height:
                continue

            # Reject tiny blobs (dot, dash)
            if area_ratio < self.min_area_ratio:
                continue
            
            # Aspect ratio check (chars are typically taller than wide)
            aspect_ratio = w / h if h > 0 else 0
            if aspect_ratio > 1.0 or aspect_ratio < 0.2:  # Stricter: chars are taller than wide
                continue
            
            # Height ratio check - char should be significant portion of plate height
            height_ratio = h / plate_height if plate_height > 0 else 0
            if height_ratio < 0.3 or height_ratio > 0.95:  # Stricter bounds
                continue
            
            # Width ratio check - single char shouldn't be too wide
            width_ratio = w / plate_width if plate_width > 0 else 0
            if width_ratio > 0.2:  # Single char shouldn't be more than 20% of plate width
                continue
            
            # Solidity check - filter out hollow/garbage shapes
            if rect_area > 0:
                solidity = area / rect_area
                if solidity < 0.2:  # Too hollow, probably garbage
                    continue
            
            # Y position check - char should be in middle vertical region
            y_center = (y + h/2) / plate_height
            if y_center < 0.1 or y_center > 0.9:  # Not at extreme top/bottom
                continue
            
            candidates.append((x, y, w, h, rect_area))
        
        # Drop smallest blobs if too many candidates
        if max_chars is not None and len(candidates) > max_chars:
            candidates.sort(key=lambda c: c[4], reverse=True)
            candidates = candidates[:max_chars]

        # Sort left to right
        candidates.sort(key=lambda c: c[0])
        return candidates

    def _extract_chars(self, binary, candidates):
        """Extract and normalize character images from a binary plate image."""
        char_images = []
        char_bboxes = []
        
        for (x, y, w, h, _) in candidates:
            # Add padding
            pad = 3
            x1 = max(0, x - pad)
            y1 = max(0, y - pad)
            x2 = min(binary.shape[1], x + w + pad)
            y2 = min(binary.shape[0], y + h + pad)
            
            char_binary = binary[y1:y2, x1:x2]

            # Ensure white text on black background (match OCR training)
            white_ratio = cv2.countNonZero(char_binary) / (char_binary.shape[0] * char_binary.shape[1])
            if white_ratio > 0.5:
                char_binary = 255 - char_binary
            
            # Resize to standard size
            char_resized = cv2.resize(char_binary, (self.char_width, self.char_height))
            char_images.append(char_resized)
            char_bboxes.append((x1, y1, x2, y2))
        
        return char_images, char_bboxes

    def segment(self, plate_img):
        """Segment characters from plate - tries multiple methods"""
        gray = self.preprocess_plate(plate_img)
        plate_height = gray.shape[0]
        
        best_chars = []
        best_bboxes = []
        best_count = 0
        
        # Try different thresholding methods
        for method in ['otsu', 'otsu_inv', 'adaptive', 'adaptive_inv']:
            binary = self._try_threshold(gray, method)
            candidates = self._find_char_contours(binary, plate_height, max_chars=8)
            
            if len(candidates) > best_count:
                best_count = len(candidates)
                chars, bboxes = self._extract_chars(binary, candidates)
                best_chars = chars
                best_bboxes = bboxes
        
        # Filter unlikely results
        if len(best_chars) > 15:  # Too many, probably noise
            best_chars = best_chars[:10]
            best_bboxes = best_bboxes[:10]
        
        return best_chars, best_bboxes

    def segment_two_line(self, plate_img):
        """Segment two-line Vietnamese plate (XX-YY on top, ZZZZZ on bottom)"""
        gray = self.preprocess_plate(plate_img)
        plate_height = gray.shape[0]
        mid_y = plate_height // 2
        
        # Split into top and bottom halves with overlap
        overlap = int(plate_height * 0.1)
        top_half = gray[:mid_y + overlap, :]
        bottom_half = gray[mid_y - overlap:, :]
        
        # Segment each half
        top_chars, top_bboxes = self._segment_half(top_half)
        bottom_chars, bottom_bboxes = self._segment_half(bottom_half)
        
        # Adjust bottom bboxes for original coordinates
        adjusted_bottom_bboxes = []
        for (x1, y1, x2, y2) in bottom_bboxes:
            adjusted_bottom_bboxes.append((x1, y1 + mid_y - overlap, x2, y2 + mid_y - overlap))
        
        return top_chars + bottom_chars, top_bboxes + adjusted_bottom_bboxes

    def _segment_half(self, gray_half):
        """Segment one half of a two-line plate"""
        plate_height = gray_half.shape[0]
        
        best_chars = []
        best_bboxes = []
        best_count = 0
        
        for method in ['otsu', 'otsu_inv', 'adaptive', 'adaptive_inv']:
            binary = self._try_threshold(gray_half, method)
            candidates = self._find_char_contours(binary, plate_height, max_chars=5)
            
            if len(candidates) > best_count:
                best_count = len(candidates)
                chars, bboxes = self._extract_chars(binary, candidates)
                best_chars = chars
                best_bboxes = bboxes
        
        return best_chars, best_bboxes
