"""Province code lookup from CSV data."""

import csv
import os
from pathlib import Path
from typing import Optional, Dict, Tuple

# Cache for province data
_province_cache: Dict[str, str] = {}
_province_cache_v2: Dict[str, str] = {}  # Old code -> New merged province name
_use_merged_2025: bool = True  # Default to use 2025 merged provinces


def _load_provinces() -> Dict[str, str]:
    """Load province mapping from CSV file (original pre-2025)."""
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
        print(f"[INFO] Loaded {len(_province_cache)} province codes (original)")
    except Exception as e:
        print(f"[ERROR] Failed to load provinces: {e}")
    
    return _province_cache


def _load_provinces_v2() -> Dict[str, str]:
    """Load 2025 merged province mapping. Maps old codes to new merged province names."""
    global _province_cache_v2
    if _province_cache_v2:
        return _province_cache_v2
    
    csv_path = Path(__file__).parent.parent / "data" / "provinces2.csv"
    if not csv_path.exists():
        print(f"[WARNING] Province2 CSV not found: {csv_path}")
        return {}
    
    try:
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                new_province = row.get("new_province", "").strip()
                old_codes_str = row.get("old_codes", "").strip()
                
                if new_province and old_codes_str:
                    # Parse old codes (semicolon-separated)
                    old_codes = [c.strip() for c in old_codes_str.split(";")]
                    for old_code in old_codes:
                        if old_code:
                            _province_cache_v2[old_code] = new_province
        
        print(f"[INFO] Loaded {len(_province_cache_v2)} province remappings (2025 merged)")
    except Exception as e:
        print(f"[ERROR] Failed to load provinces2: {e}")
    
    return _province_cache_v2


def set_use_merged_2025(use_merged: bool):
    """Set whether to use 2025 merged province names."""
    global _use_merged_2025
    _use_merged_2025 = use_merged
    print(f"[INFO] Province lookup set to: {'2025 merged' if use_merged else 'original'}")


def get_province(plate_text: str, use_merged: Optional[bool] = None) -> Optional[str]:
    """
    Extract province from license plate text.
    Vietnamese plates start with 2-digit province code.
    
    Args:
        plate_text: Recognized plate text (e.g., "29A12345")
        use_merged: Override to use merged (True) or original (False) names.
                   If None, uses global setting (_use_merged_2025).
    
    Returns:
        Province name or None if not found
    """
    if not plate_text or len(plate_text) < 2:
        return None
    
    # Extract first 2 characters (should be digits)
    code = plate_text[:2]
    if not code.isdigit():
        return None
    
    # Determine which mapping to use
    should_use_merged = use_merged if use_merged is not None else _use_merged_2025
    
    if should_use_merged:
        provinces = _load_provinces_v2()
        result = provinces.get(code)
        if result:
            return result
        # Fallback to original if not found in v2
        provinces = _load_provinces()
        return provinces.get(code, None)
    else:
        provinces = _load_provinces()
        return provinces.get(code, None)


def get_province_both(plate_text: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Get both original and merged province names.
    
    Returns:
        Tuple of (original_province, merged_2025_province)
    """
    if not plate_text or len(plate_text) < 2:
        return None, None
    
    code = plate_text[:2]
    if not code.isdigit():
        return None, None
    
    original = _load_provinces().get(code)
    merged = _load_provinces_v2().get(code)
    
    return original, merged


def get_province_code(plate_text: str) -> Optional[str]:
    """Extract just the province code from plate text."""
    if not plate_text or len(plate_text) < 2:
        return None
    code = plate_text[:2]
    return code if code.isdigit() else None


def reload_provinces() -> Tuple[int, int]:
    """Force reload province data from CSV. Returns count of loaded entries (original, merged)."""
    global _province_cache, _province_cache_v2
    _province_cache = {}
    _province_cache_v2 = {}
    return len(_load_provinces()), len(_load_provinces_v2())
