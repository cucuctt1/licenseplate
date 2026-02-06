"""CSV logging for license plate recognition results."""

import csv
import os
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass, asdict

import cv2
import numpy as np


# CSV columns: idx, In_img, Plate_img, plate_text, province, processing_time, input_time, location
CSV_COLUMNS = ["idx", "In_img", "Plate_img", "plate_text", "province", "processing_time", "input_time", "location"]


@dataclass
class PlateRecord:
    idx: int
    In_img: str  # Path to input image
    Plate_img: str  # Path to plate crop image
    plate_text: str
    province: str
    processing_time: float  # in seconds
    input_time: str  # timestamp when image was input
    location: str


def get_output_dir() -> Path:
    """Get or create the outputs directory."""
    output_dir = Path(__file__).parent.parent / "outputs"
    output_dir.mkdir(exist_ok=True)
    return output_dir


def get_images_dir() -> Path:
    """Get or create the images subdirectory."""
    images_dir = get_output_dir() / "images"
    images_dir.mkdir(exist_ok=True)
    return images_dir


def get_csv_path() -> Path:
    """Get the path to the records CSV file."""
    return get_output_dir() / "records.csv"


def get_next_idx() -> int:
    """Get the next available index for a new record."""
    csv_path = get_csv_path()
    if not csv_path.exists():
        return 1
    
    try:
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
            if not rows:
                return 1
            max_idx = max(int(row.get("idx", 0)) for row in rows)
            return max_idx + 1
    except Exception:
        return 1


def save_images(input_image: np.ndarray, plate_image: np.ndarray, idx: int) -> tuple:
    """
    Save input and plate images to the images directory.
    
    Returns:
        Tuple of (input_image_path, plate_image_path) relative to outputs folder
    """
    images_dir = get_images_dir()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Save input image
    input_filename = f"input_{idx:05d}_{timestamp}.jpg"
    input_path = images_dir / input_filename
    cv2.imwrite(str(input_path), input_image)
    
    # Save plate crop
    plate_filename = f"plate_{idx:05d}_{timestamp}.jpg"
    plate_path = images_dir / plate_filename
    if plate_image is not None and plate_image.size > 0:
        cv2.imwrite(str(plate_path), plate_image)
    else:
        plate_filename = ""
    
    # Return relative paths (relative to outputs folder)
    return f"images/{input_filename}", f"images/{plate_filename}" if plate_filename else ""


def log_record(
    input_image: np.ndarray,
    plate_image: np.ndarray,
    plate_text: str,
    province: str,
    processing_time: float,
    location: str = ""
) -> PlateRecord:
    """
    Log a plate recognition result to CSV and save images.
    
    Args:
        input_image: Original input image
        plate_image: Cropped plate image
        plate_text: Recognized plate text
        province: Province name
        processing_time: Time taken to process (seconds)
        location: Device location string
    
    Returns:
        The created PlateRecord
    """
    idx = get_next_idx()
    input_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    # Save images
    in_img_path, plate_img_path = save_images(input_image, plate_image, idx)
    
    # Create record
    record = PlateRecord(
        idx=idx,
        In_img=in_img_path,
        Plate_img=plate_img_path,
        plate_text=plate_text,
        province=province if province else "",
        processing_time=round(processing_time, 3),
        input_time=input_time,
        location=location
    )
    
    # Append to CSV
    csv_path = get_csv_path()
    file_exists = csv_path.exists()
    
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(asdict(record))
    
    print(f"[INFO] Logged record #{idx}: {plate_text} ({province})")
    return record


def load_records() -> List[PlateRecord]:
    """Load all records from the CSV file."""
    csv_path = get_csv_path()
    if not csv_path.exists():
        return []
    
    records = []
    try:
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    record = PlateRecord(
                        idx=int(row.get("idx", 0)),
                        In_img=row.get("In_img", ""),
                        Plate_img=row.get("Plate_img", ""),
                        plate_text=row.get("plate_text", ""),
                        province=row.get("province", ""),
                        processing_time=float(row.get("processing_time", 0)),
                        input_time=row.get("input_time", ""),
                        location=row.get("location", "")
                    )
                    records.append(record)
                except (ValueError, KeyError) as e:
                    print(f"[WARNING] Skipping invalid row: {e}")
    except Exception as e:
        print(f"[ERROR] Failed to load records: {e}")
    
    return records


def delete_record(idx: int) -> bool:
    """Delete a record by index."""
    records = load_records()
    records = [r for r in records if r.idx != idx]
    
    # Rewrite CSV
    csv_path = get_csv_path()
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for record in records:
            writer.writerow(asdict(record))
    
    return True


def clear_all_records() -> bool:
    """Clear all records and delete images."""
    import shutil
    
    csv_path = get_csv_path()
    if csv_path.exists():
        csv_path.unlink()
    
    images_dir = get_images_dir()
    if images_dir.exists():
        shutil.rmtree(images_dir)
        images_dir.mkdir()
    
    return True
