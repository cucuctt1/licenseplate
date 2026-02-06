"""Device location detection using IP-based geolocation."""

from typing import Optional, Tuple
from dataclasses import dataclass


@dataclass
class LocationInfo:
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    city: Optional[str] = None
    country: Optional[str] = None
    
    def to_string(self) -> str:
        """Format location as string for CSV storage."""
        if self.city:
            return f"{self.city}, {self.country}" if self.country else self.city
        elif self.latitude and self.longitude:
            return f"{self.latitude:.4f}, {self.longitude:.4f}"
        return ""
    
    def is_valid(self) -> bool:
        return self.latitude is not None and self.longitude is not None


def get_device_location() -> Optional[LocationInfo]:
    """
    Get device location using IP-based geolocation.
    
    Returns:
        LocationInfo object or None if location cannot be determined.
    """
    try:
        import geocoder
        g = geocoder.ip('me')
        if g.ok:
            return LocationInfo(
                latitude=g.lat,
                longitude=g.lng,
                city=g.city,
                country=g.country
            )
    except ImportError:
        print("[WARNING] geocoder not installed. Run: pip install geocoder")
    except Exception as e:
        print(f"[WARNING] Could not get location: {e}")
    
    return None


def get_location_string() -> str:
    """Get location as a formatted string, or empty string if unavailable."""
    loc = get_device_location()
    return loc.to_string() if loc else ""


# Cached location to avoid repeated API calls
_cached_location: Optional[LocationInfo] = None
_location_fetched: bool = False


def get_cached_location() -> Optional[LocationInfo]:
    """Get location with caching to reduce API calls."""
    global _cached_location, _location_fetched
    
    if not _location_fetched:
        _cached_location = get_device_location()
        _location_fetched = True
    
    return _cached_location


def clear_location_cache():
    """Clear the cached location to force a fresh lookup."""
    global _cached_location, _location_fetched
    _cached_location = None
    _location_fetched = False
