"""Batch photo orchestrator, coordinate jitter, CSV/JSON reports, and ZIP builder."""

from __future__ import annotations

import csv
import io
import json
import random
import re
import zipfile
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable

import piexif

from .exif_utils import build_updated_exif_bytes, validate_coordinates
from .image_stamp import extract_reference_card_style_from_bytes, render_stamped_image

SUPPORTED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".bmp",
    ".tif",
    ".tiff",
}

REPORT_COLUMNS = [
    "original_filename",
    "output_filename",
    "applied_title",
    "applied_address",
    "applied_lat",
    "applied_lon",
    "applied_datetime",
    "stamp_mode",
    "status",
    "error_message",
]


@dataclass(frozen=True)
class BatchConfig:
    """Configuration for a batch GPS stamping run."""

    address: str
    start_datetime: datetime
    time_gap_minutes: float
    gps_offset: float
    base_lat: float
    base_lon: float
    location_title: str = ""
    coordinate_source: str = "reference_exif"
    timezone_label: str = "GMT +05:30"
    preserve_originals: bool = True
    include_json_summary: bool = True
    show_india_flag: bool = True
    reference_photo_path: Path | None = None
    jpeg_quality: int = 95


@dataclass(frozen=True)
class InputPhotoItem:
    """Represents a staged target photo on disk."""

    original_filename: str
    source_path: Path


@dataclass
class ReportRow:
    """Single row in processing_report.csv and processing_summary.json."""

    original_filename: str
    output_filename: str
    applied_title: str
    applied_address: str
    applied_lat: str
    applied_lon: str
    applied_datetime: str
    stamp_mode: str
    status: str
    error_message: str


@dataclass
class BatchResult:
    """Summary and artifact path of a completed batch run."""

    zip_path: Path
    total_files: int
    succeeded: int
    failed: int
    rows: list[ReportRow]


def sanitize_filename(filename: str, fallback: str = "photo.jpg") -> str:
    """Strip path segments and unsafe filesystem characters from an uploaded filename."""
    # Handle both Windows and POSIX separators regardless of host OS.
    leaf = filename.replace("\\", "/").split("/")[-1].strip()
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", leaf)
    cleaned = cleaned.strip(". ")
    return cleaned or fallback


def _unique_name(desired_name: str, used_names: set[str]) -> str:
    """Return a case-insensitively unique filename within a ZIP folder."""
    candidate = desired_name
    stem = Path(desired_name).stem
    suffix = Path(desired_name).suffix
    counter = 2
    while candidate.lower() in used_names:
        candidate = f"{stem}_{counter}{suffix}"
        counter += 1
    used_names.add(candidate.lower())
    return candidate


def generate_unique_coordinate(
    base_lat: float,
    base_lon: float,
    gps_offset: float,
    seen_coords: set[tuple[float, float]],
    rng: random.Random | None = None,
) -> tuple[float, float]:
    """Sample a unique coordinate pair within ±gps_offset around (base_lat, base_lon)."""
    validate_coordinates(base_lat, base_lon)
    if gps_offset <= 0:
        return base_lat, base_lon

    generator = rng or random.Random()
    lat = base_lat
    lon = base_lon

    for _ in range(32):
        d_lat = generator.uniform(-gps_offset, gps_offset)
        d_lon = generator.uniform(-gps_offset, gps_offset)
        cand_lat = max(-90.0, min(90.0, base_lat + d_lat))
        cand_lon = max(-180.0, min(180.0, base_lon + d_lon))
        key = (round(cand_lat, 6), round(cand_lon, 6))
        lat, lon = cand_lat, cand_lon
        if key not in seen_coords:
            seen_coords.add(key)
            return lat, lon

    seen_coords.add((round(lat, 6), round(lon, 6)))
    return lat, lon


def _insert_exif_into_jpeg(exif_bytes: bytes, jpeg_bytes: bytes) -> bytes:
    """Inject serialized EXIF bytes into an encoded JPEG payload."""
    out_buf = io.BytesIO()
    piexif.insert(exif_bytes, jpeg_bytes, out_buf)
    return out_buf.getvalue()


def build_csv_report(rows: list[ReportRow]) -> bytes:
    """Serialize processing report rows into UTF-8 CSV bytes."""
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=REPORT_COLUMNS)
    writer.writeheader()
    for row in rows:
        writer.writerow(asdict(row))
    return buf.getvalue().encode("utf-8-sig")


def build_json_summary(config: BatchConfig, rows: list[ReportRow]) -> bytes:
    """Serialize batch metadata and per-file results into JSON bytes."""
    succeeded = sum(1 for r in rows if r.status == "success")
    failed = len(rows) - succeeded
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "coordinate_source": config.coordinate_source,
        "base_latitude": round(config.base_lat, 6),
        "base_longitude": round(config.base_lon, 6),
        "location_title": config.location_title,
        "address": config.address,
        "start_datetime": config.start_datetime.isoformat(timespec="seconds"),
        "time_gap_minutes": config.time_gap_minutes,
        "gps_offset": config.gps_offset,
        "timezone_label": config.timezone_label,
        "preserve_originals": config.preserve_originals,
        "total_files": len(rows),
        "succeeded": succeeded,
        "failed": failed,
        "items": [asdict(r) for r in rows],
    }
    return json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")


def process_batch(
    items: list[InputPhotoItem],
    config: BatchConfig,
    output_zip_path: Path,
    progress_callback: Callable[[int, int, str, str], None] | None = None,
    rng: random.Random | None = None,
) -> BatchResult:
    """Process staged target photos, render GPS stamps, write EXIF, and build ZIP archive."""
    validate_coordinates(config.base_lat, config.base_lon)
    if config.gps_offset < 0:
        raise ValueError("GPS variation offset must be non-negative.")

    rows: list[ReportRow] = []
    seen_coords: set[tuple[float, float]] = set()
    used_processed_names: set[str] = set()
    used_original_names: set[str] = set()
    total = len(items)
    succeeded = 0
    failed = 0

    output_zip_path.parent.mkdir(parents=True, exist_ok=True)

    reference_minimap = None
    reference_style = None
    if config.reference_photo_path and config.reference_photo_path.exists():
        reference_minimap, reference_style = extract_reference_card_style_from_bytes(
            config.reference_photo_path.read_bytes()
        )

    with zipfile.ZipFile(
        output_zip_path, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as zf:
        for idx, item in enumerate(items):
            safe_orig = sanitize_filename(
                item.original_filename, fallback=f"photo_{idx + 1}.jpg"
            )
            orig_ext = Path(safe_orig).suffix.lower()
            desired_out_name = f"{Path(safe_orig).stem}.jpg"
            out_name = _unique_name(desired_out_name, used_processed_names)

            photo_dt = config.start_datetime + timedelta(
                minutes=config.time_gap_minutes * idx
            )
            applied_dt_str = photo_dt.strftime("%Y-%m-%d %H:%M:%S")
            lat, lon = generate_unique_coordinate(
                config.base_lat,
                config.base_lon,
                config.gps_offset,
                seen_coords,
                rng=rng,
            )

            try:
                raw_bytes = item.source_path.read_bytes()
                if not raw_bytes:
                    raise ValueError("Uploaded file is empty.")

                if orig_ext and orig_ext not in SUPPORTED_EXTENSIONS:
                    raise ValueError(f"Unsupported image extension: {orig_ext}")

                if config.preserve_originals:
                    orig_zip_name = _unique_name(safe_orig, used_original_names)
                    zf.writestr(f"originals/{orig_zip_name}", raw_bytes)

                stamped_jpeg, width, height, stamp_mode = render_stamped_image(
                    image_bytes=raw_bytes,
                    address=config.address,
                    lat=lat,
                    lon=lon,
                    dt=photo_dt,
                    location_title=config.location_title,
                    timezone_label=config.timezone_label,
                    jpeg_quality=config.jpeg_quality,
                    reference_minimap=reference_minimap,
                    show_india_flag=config.show_india_flag,
                    reference_style=reference_style,
                )

                exif_bytes = build_updated_exif_bytes(
                    original_bytes=raw_bytes,
                    lat=lat,
                    lon=lon,
                    dt=photo_dt,
                    width=width,
                    height=height,
                    reset_orientation=True,
                )

                final_jpeg = _insert_exif_into_jpeg(exif_bytes, stamped_jpeg)
                zf.writestr(f"processed/{out_name}", final_jpeg)

                succeeded += 1
                row = ReportRow(
                    original_filename=safe_orig,
                    output_filename=f"processed/{out_name}",
                    applied_title=config.location_title,
                    applied_address=config.address,
                    applied_lat=f"{lat:.6f}",
                    applied_lon=f"{lon:.6f}",
                    applied_datetime=applied_dt_str,
                    stamp_mode=stamp_mode,
                    status="success",
                    error_message="",
                )
            except Exception as exc:
                failed += 1
                row = ReportRow(
                    original_filename=safe_orig,
                    output_filename="",
                    applied_title=config.location_title,
                    applied_address=config.address,
                    applied_lat=f"{lat:.6f}",
                    applied_lon=f"{lon:.6f}",
                    applied_datetime=applied_dt_str,
                    stamp_mode="",
                    status="failed",
                    error_message=str(exc),
                )

            rows.append(row)
            if progress_callback:
                progress_callback(idx + 1, total, safe_orig, row.status)

        zf.writestr("processing_report.csv", build_csv_report(rows))
        if config.include_json_summary:
            zf.writestr("processing_summary.json", build_json_summary(config, rows))

    return BatchResult(
        zip_path=output_zip_path,
        total_files=total,
        succeeded=succeeded,
        failed=failed,
        rows=rows,
    )
