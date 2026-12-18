"""EXIF metadata reading, DMS <-> decimal conversion, and resilient GPS/DateTime writing."""

from __future__ import annotations

import io
import math
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import piexif
from PIL import ExifTags, Image, ImageOps

EXIF_DATETIME_FMT = "%Y:%m:%d %H:%M:%S"
GPS_IFD_TAG = 0x8825


@dataclass(frozen=True)
class ReferenceMetadata:
    """Metadata extracted from a reference or target photo."""

    has_gps: bool
    latitude: float | None
    longitude: float | None
    datetime_original: str | None
    width: int | None
    height: int | None
    orientation: int
    image_format: str | None


def _rational_to_float(value: Any) -> float:
    """Convert an EXIF rational tuple, IFDRational, or scalar number to float."""
    if isinstance(value, (tuple, list)) and len(value) == 2:
        num, den = value
        if den == 0:
            raise ValueError("Invalid zero denominator in EXIF rational.")
        return float(num) / float(den)
    return float(value)


def _normalize_ref(ref: Any) -> str:
    """Normalize GPS ref bytes/string to uppercase single letter (N/S/E/W)."""
    if isinstance(ref, bytes):
        text = ref.decode("ascii", errors="ignore")
    else:
        text = str(ref)
    cleaned = text.replace("\x00", "").strip().upper()
    if not cleaned:
        raise ValueError("Empty GPS reference direction.")
    return cleaned[0]


def dms_to_decimal(dms: Any, ref: Any) -> float:
    """Convert EXIF DMS rational triplet and N/S/E/W ref into signed decimal degrees."""
    if not isinstance(dms, (tuple, list)) or len(dms) != 3:
        raise ValueError(f"Expected 3-element DMS sequence, got: {dms!r}")

    deg = _rational_to_float(dms[0])
    minutes = _rational_to_float(dms[1])
    seconds = _rational_to_float(dms[2])

    if any(math.isnan(v) or math.isinf(v) for v in (deg, minutes, seconds)):
        raise ValueError("DMS contains NaN or infinite values.")

    decimal = abs(deg) + (abs(minutes) / 60.0) + (abs(seconds) / 3600.0)
    direction = _normalize_ref(ref)
    if direction in ("S", "W"):
        decimal = -decimal
    elif direction not in ("N", "E"):
        raise ValueError(f"Unsupported GPS reference direction: {ref!r}")

    return decimal


def decimal_to_dms(
    decimal_deg: float, sec_precision: int = 10000
) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
    """Convert signed decimal degrees to unsigned EXIF DMS rational tuples.

    Handles carry-over when rounded seconds reach 60.0.
    """
    if math.isnan(decimal_deg) or math.isinf(decimal_deg):
        raise ValueError(f"Invalid coordinate value: {decimal_deg!r}")

    abs_val = abs(float(decimal_deg))
    deg = int(abs_val)
    rem_min = (abs_val - deg) * 60.0
    minutes = int(rem_min)
    rem_sec = (rem_min - minutes) * 60.0

    sec_num = int(round(rem_sec * sec_precision))
    max_sec = 60 * sec_precision
    if sec_num >= max_sec:
        sec_num -= max_sec
        minutes += 1
    if minutes >= 60:
        minutes -= 60
        deg += 1

    return ((deg, 1), (minutes, 1), (sec_num, sec_precision))


def validate_coordinates(lat: float, lon: float) -> tuple[float, float]:
    """Validate geographic latitude [-90, 90] and longitude [-180, 180]."""
    if math.isnan(lat) or math.isinf(lat) or not (-90.0 <= lat <= 90.0):
        raise ValueError(f"Latitude out of range [-90, 90]: {lat}")
    if math.isnan(lon) or math.isinf(lon) or not (-180.0 <= lon <= 180.0):
        raise ValueError(f"Longitude out of range [-180, 180]: {lon}")
    return float(lat), float(lon)


def _extract_gps_from_piexif(exif_dict: dict[str, Any]) -> tuple[float, float] | None:
    gps = exif_dict.get("GPS") or {}
    lat_dms = gps.get(piexif.GPSIFD.GPSLatitude)
    lat_ref = gps.get(piexif.GPSIFD.GPSLatitudeRef)
    lon_dms = gps.get(piexif.GPSIFD.GPSLongitude)
    lon_ref = gps.get(piexif.GPSIFD.GPSLongitudeRef)

    if not (lat_dms and lat_ref and lon_dms and lon_ref):
        return None

    lat = dms_to_decimal(lat_dms, lat_ref)
    lon = dms_to_decimal(lon_dms, lon_ref)
    return validate_coordinates(lat, lon)


def _extract_gps_from_pillow(img: Image.Image) -> tuple[float, float] | None:
    try:
        exif = img.getexif()
        if not exif:
            return None
        gps_ifd = exif.get_ifd(GPS_IFD_TAG)
        if not gps_ifd:
            return None
        # Standard EXIF GPS tag IDs: 1=LatRef, 2=Lat, 3=LonRef, 4=Lon
        lat_ref = gps_ifd.get(1)
        lat_dms = gps_ifd.get(2)
        lon_ref = gps_ifd.get(3)
        lon_dms = gps_ifd.get(4)
        if not (lat_dms and lat_ref and lon_dms and lon_ref):
            return None
        lat = dms_to_decimal(lat_dms, lat_ref)
        lon = dms_to_decimal(lon_dms, lon_ref)
        return validate_coordinates(lat, lon)
    except Exception:
        return None


def _decode_exif_str(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bytes):
        text = value.decode("utf-8", errors="ignore").replace("\x00", "").strip()
        return text or None
    text = str(value).replace("\x00", "").strip()
    return text or None


def read_reference_metadata(image_bytes: bytes) -> ReferenceMetadata:
    """Extract GPS coordinates, EXIF timestamp, orientation, and oriented dimensions."""
    lat: float | None = None
    lon: float | None = None
    dt_orig: str | None = None
    orientation = 1
    width: int | None = None
    height: int | None = None
    image_format: str | None = None

    try:
        exif_dict = piexif.load(image_bytes)
    except Exception:
        exif_dict = None

    if isinstance(exif_dict, dict):
        try:
            coords = _extract_gps_from_piexif(exif_dict)
            if coords:
                lat, lon = coords
        except Exception:
            pass
        try:
            dt_orig = _decode_exif_str(
                (exif_dict.get("Exif") or {}).get(piexif.ExifIFD.DateTimeOriginal)
                or (exif_dict.get("0th") or {}).get(piexif.ImageIFD.DateTime)
            )
        except Exception:
            pass
        try:
            raw_orientation = (exif_dict.get("0th") or {}).get(piexif.ImageIFD.Orientation)
            if isinstance(raw_orientation, int):
                orientation = raw_orientation
        except Exception:
            pass

    with Image.open(io.BytesIO(image_bytes)) as img:
        image_format = img.format
        if lat is None or lon is None:
            coords = _extract_gps_from_pillow(img)
            if coords:
                lat, lon = coords
        if orientation == 1:
            try:
                exif = img.getexif()
                ori_tag = next(
                    (k for k, v in ExifTags.TAGS.items() if v == "Orientation"), 274
                )
                raw_ori = exif.get(ori_tag)
                if isinstance(raw_ori, int):
                    orientation = raw_ori
            except Exception:
                pass
        transposed = ImageOps.exif_transpose(img)
        width, height = transposed.size

    return ReferenceMetadata(
        has_gps=(lat is not None and lon is not None),
        latitude=lat,
        longitude=lon,
        datetime_original=dt_orig,
        width=width,
        height=height,
        orientation=orientation,
        image_format=image_format,
    )


def _fresh_exif_dict() -> dict[str, Any]:
    return {"0th": {}, "Exif": {}, "GPS": {}, "1st": {}, "thumbnail": None}


def _apply_updates_to_exif_dict(
    exif_dict: dict[str, Any],
    lat: float,
    lon: float,
    dt: datetime,
    width: int | None,
    height: int | None,
    reset_orientation: bool,
) -> dict[str, Any]:
    dt_bytes = dt.strftime(EXIF_DATETIME_FMT).encode("ascii")

    exif_dict.setdefault("0th", {})
    exif_dict.setdefault("Exif", {})
    # Clear stale GPS sub-tags (e.g. GPSAltitude, GPSTimeStamp, GPSDateStamp) from target photos.
    exif_dict["GPS"] = {}
    # Clear old thumbnail so viewers never display an unstamped preview thumbnail.
    exif_dict["1st"] = {}
    exif_dict["thumbnail"] = None

    exif_dict["0th"][piexif.ImageIFD.DateTime] = dt_bytes
    if reset_orientation:
        exif_dict["0th"][piexif.ImageIFD.Orientation] = 1

    # Strip stale sub-second and offset-time tags that would conflict with sequential timestamps.
    for stale_exif_tag in (
        piexif.ExifIFD.SubSecTime,
        piexif.ExifIFD.SubSecTimeOriginal,
        piexif.ExifIFD.SubSecTimeDigitized,
        0x9010,  # OffsetTime
        0x9011,  # OffsetTimeOriginal
        0x9012,  # OffsetTimeDigitized
    ):
        exif_dict["Exif"].pop(stale_exif_tag, None)

    exif_dict["Exif"][piexif.ExifIFD.DateTimeOriginal] = dt_bytes
    exif_dict["Exif"][piexif.ExifIFD.DateTimeDigitized] = dt_bytes
    if width is not None:
        exif_dict["Exif"][piexif.ExifIFD.PixelXDimension] = int(width)
    if height is not None:
        exif_dict["Exif"][piexif.ExifIFD.PixelYDimension] = int(height)

    exif_dict["GPS"][piexif.GPSIFD.GPSVersionID] = (2, 3, 0, 0)
    exif_dict["GPS"][piexif.GPSIFD.GPSLatitudeRef] = b"N" if lat >= 0 else b"S"
    exif_dict["GPS"][piexif.GPSIFD.GPSLatitude] = decimal_to_dms(lat)
    exif_dict["GPS"][piexif.GPSIFD.GPSLongitudeRef] = b"E" if lon >= 0 else b"W"
    exif_dict["GPS"][piexif.GPSIFD.GPSLongitude] = decimal_to_dms(lon)

    return exif_dict


def build_updated_exif_bytes(
    original_bytes: bytes | None,
    lat: float,
    lon: float,
    dt: datetime,
    width: int | None = None,
    height: int | None = None,
    reset_orientation: bool = True,
) -> bytes:
    """Build serialized EXIF APP1 bytes with updated GPS and DateTime fields.

    Preserves safe existing EXIF tags when possible and falls back cleanly if the
    source photo has missing or malformed EXIF structures.
    """
    lat, lon = validate_coordinates(lat, lon)

    exif_dict = _fresh_exif_dict()
    if original_bytes:
        try:
            loaded = piexif.load(original_bytes)
            if isinstance(loaded, dict):
                for section in ("0th", "Exif", "GPS"):
                    if isinstance(loaded.get(section), dict):
                        exif_dict[section] = dict(loaded[section])
        except Exception:
            exif_dict = _fresh_exif_dict()

    _apply_updates_to_exif_dict(exif_dict, lat, lon, dt, width, height, reset_orientation)

    try:
        return piexif.dump(exif_dict)
    except Exception:
        # Real-world smartphone/camera photos occasionally contain invalid MakerNote
        # or SceneType values that make piexif.dump() fail; strip risky tags first.
        for risky_tag in (
            piexif.ExifIFD.MakerNote,
            piexif.ExifIFD.UserComment,
            piexif.ExifIFD.SceneType,
            piexif.ExifIFD.ComponentsConfiguration,
            piexif.ExifIFD.FileSource,
        ):
            exif_dict["Exif"].pop(risky_tag, None)
        exif_dict.pop("Interop", None)
        try:
            return piexif.dump(exif_dict)
        except Exception:
            minimal = _fresh_exif_dict()
            _apply_updates_to_exif_dict(
                minimal, lat, lon, dt, width, height, reset_orientation
            )
            return piexif.dump(minimal)
