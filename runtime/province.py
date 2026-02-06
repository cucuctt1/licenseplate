"""Province code lookup from CSV data."""

import csv
import os
from pathlib import Path
from typing import Optional, Dict

# Cache for province data
_province_cache: Dict[str, str] = {}


def _load_provinces() -> Dict[str, str]:
    """Load province mapping from CSV file."""
    global _province_cache
    if _province_cache:
        return _province_cache
    
    csv_path = Path(__file__).parent.parent / "data" / "provinces.csv"
    if not csv_path.exists():
        print(f"[WARNING] Province CSV not found: {csv_path}")
        return {}
    
    try:
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                code = row.get("code", "").strip()
                province = row.get("province", "").strip()
                if code and province:
                    _province_cache[code] = province
        print(f"[INFO] Loaded {len(_province_cache)} province codes")
    except Exception as e:
        print(f"[ERROR] Failed to load provinces: {e}")
    
    return _province_cache


def get_province(plate_text: str) -> Optional[str]:
    """
    Extract province from license plate text.
    Vietnamese plates start with 2-digit province code.
    
    Args:
        plate_text: Recognized plate text (e.g., "29A12345")
    
    Returns:
        Province name or None if not found
    """
    if not plate_text or len(plate_text) < 2:
        return None
    
    # Extract first 2 characters (should be digits)
    code = plate_text[:2]
    if not code.isdigit():
        return None
    
    provinces = _load_provinces()
    return provinces.get(code, None)


def get_province_code(plate_text: str) -> Optional[str]:
    """Extract just the province code from plate text."""
    if not plate_text or len(plate_text) < 2:
        return None
    code = plate_text[:2]
    return code if code.isdigit() else None


def reload_provinces() -> int:
    """Force reload province data from CSV. Returns count of loaded entries."""
    global _province_cache
    _province_cache = {}
    return len(_load_provinces())
