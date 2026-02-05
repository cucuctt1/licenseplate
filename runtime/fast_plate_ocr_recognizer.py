import os
import tempfile
import cv2

VALID_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"

class FastPlateOCRRecognizer:
    def __init__(self, model_name="cct-xs-v1-global-model"):
        try:
            from fast_plate_ocr import LicensePlateRecognizer
        except ImportError as exc:
            raise ImportError(
                "fast-plate-ocr (and a compatible onnx runtime) is required. "
                "Try: pip install fast-plate-ocr[onnx]"
            ) from exc
        self.model_name = model_name
        self.model = LicensePlateRecognizer(model_name)

    def _run_on_path(self, image_path):
        result = self.model.run(image_path)
        return self._normalize_result(result)

    def _normalize_result(self, result):
        if isinstance(result, str):
            text = result
        elif isinstance(result, (list, tuple)):
            parts = []
            for item in result:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and "text" in item:
                    parts.append(str(item["text"]))
                elif isinstance(item, (list, tuple)) and item:
                    parts.append(str(item[0]))
            text = "".join(parts)
        else:
            text = str(result)

        text = text.upper()
        cleaned = "".join([c for c in text if c in VALID_CHARS])
        return cleaned

    def recognize_plate(self, plate_img):
        if isinstance(plate_img, str) and os.path.exists(plate_img):
            return self._run_on_path(plate_img)

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            temp_path = tmp.name
        try:
            cv2.imwrite(temp_path, plate_img)
            return self._run_on_path(temp_path)
        finally:
            try:
                os.remove(temp_path)
            except OSError:
                pass
