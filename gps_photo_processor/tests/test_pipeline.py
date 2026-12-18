"""Unit and integration tests for DMS math, EXIF R/W, stamp rendering, and FastAPI batch pipeline."""

from __future__ import annotations

import csv
import io
import json
import random
import time
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import piexif
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from app.exif_utils import (
    build_updated_exif_bytes,
    decimal_to_dms,
    dms_to_decimal,
    read_reference_metadata,
)
from app.image_stamp import (
    ReferenceCardStyle,
    _load_font,
    _sample_card_dark_color,
    detect_existing_stamp_box,
    extract_reference_card_style,
    extract_reference_minimap,
    extract_reference_minimap_from_bytes,
    format_stamp_datetime,
    render_stamped_image,
    wrap_text_by_width,
)
from app.main import app
from app.ocr_utils import (
    _is_garbled_location_text,
    _normalize_devanagari_digits,
    extract_stamp_from_image,
    parse_gps_stamp_lines,
)
from app.processor import generate_unique_coordinate


def _make_jpeg_bytes(
    size: tuple[int, int] = (640, 480),
    color: tuple[int, int, int] = (120, 170, 210),
    exif_bytes: bytes | None = None,
) -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGB", size, color)
    if exif_bytes is not None:
        img.save(buf, format="JPEG", exif=exif_bytes, quality=92)
    else:
        img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def _make_png_rgba_bytes(size: tuple[int, int] = (500, 400)) -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGBA", size, (40, 110, 180, 220))
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_dms_decimal_roundtrip_all_hemispheres() -> None:
    cases = [
        (28.494950, b"N"),
        (-33.868820, b"S"),
        (77.089540, b"E"),
        (-70.669265, b"W"),
        (0.0, b"N"),
    ]
    for value, expected_ref in cases:
        dms = decimal_to_dms(value)
        recovered = dms_to_decimal(dms, expected_ref)
        assert recovered == pytest.approx(value, abs=1e-6)


def test_decimal_to_dms_carryover_edge_case() -> None:
    # 12.99999999 deg rounds seconds to 60.0 and must carry into 13 deg 0 min 0 sec
    dms = decimal_to_dms(12.99999999, sec_precision=10000)
    assert dms == ((13, 1), (0, 1), (0, 10000))


def test_dms_to_decimal_rejects_zero_denominator() -> None:
    with pytest.raises(ValueError, match="zero denominator"):
        dms_to_decimal(((28, 1), (30, 0), (0, 1)), b"N")


def test_exif_read_write_with_and_without_headers() -> None:
    # 1. Image without any EXIF headers
    plain_jpeg = _make_jpeg_bytes()
    meta_plain = read_reference_metadata(plain_jpeg)
    assert meta_plain.has_gps is False
    assert meta_plain.latitude is None
    assert meta_plain.longitude is None

    # Write fresh EXIF onto plain JPEG
    target_dt = datetime(2026, 12, 17, 14, 30, 45)
    exif_bytes = build_updated_exif_bytes(
        original_bytes=plain_jpeg,
        lat=-23.550520,
        lon=-46.633308,
        dt=target_dt,
        width=640,
        height=480,
    )
    out_buf = io.BytesIO()
    piexif.insert(exif_bytes, plain_jpeg, out_buf)
    stamped_bytes = out_buf.getvalue()

    meta_written = read_reference_metadata(stamped_bytes)
    assert meta_written.has_gps is True
    assert meta_written.latitude == pytest.approx(-23.550520, abs=1e-5)
    assert meta_written.longitude == pytest.approx(-46.633308, abs=1e-5)
    assert meta_written.datetime_original == "2026:12:17 14:30:45"

    parsed = piexif.load(stamped_bytes)
    assert parsed["0th"][piexif.ImageIFD.DateTime] == b"2026:12:17 14:30:45"
    assert parsed["Exif"][piexif.ExifIFD.DateTimeOriginal] == b"2026:12:17 14:30:45"
    assert parsed["Exif"][piexif.ExifIFD.DateTimeDigitized] == b"2026:12:17 14:30:45"
    assert parsed["GPS"][piexif.GPSIFD.GPSLatitudeRef] == b"S"
    assert parsed["GPS"][piexif.GPSIFD.GPSLongitudeRef] == b"W"


def test_exif_write_handles_corrupt_original_exif() -> None:
    corrupt_bytes = b"not-a-valid-exif-payload"
    exif_bytes = build_updated_exif_bytes(
        original_bytes=corrupt_bytes,
        lat=28.613939,
        lon=77.209021,
        dt=datetime(2026, 12, 17, 9, 15, 0),
    )
    parsed = piexif.load(exif_bytes)
    assert parsed["GPS"][piexif.GPSIFD.GPSLatitudeRef] == b"N"
    assert parsed["GPS"][piexif.GPSIFD.GPSLongitudeRef] == b"E"


def test_stamp_rendering_respects_exif_orientation_and_darkens_banner() -> None:
    # Raw pixel layout is landscape 800x600 with Orientation=6 (90 deg CW -> upright 600x800)
    exif_dict = {
        "0th": {piexif.ImageIFD.Orientation: 6},
        "Exif": {},
        "GPS": {},
        "1st": {},
        "thumbnail": None,
    }
    raw_portrait_jpeg = _make_jpeg_bytes(
        size=(800, 600),
        color=(220, 220, 220),
        exif_bytes=piexif.dump(exif_dict),
    )

    stamped_bytes, w, h, stamp_mode = render_stamped_image(
        image_bytes=raw_portrait_jpeg,
        address="Plot 42, Sector 18, Cyber Hub Road, Gurugram, Haryana 122002, India",
        lat=28.494950,
        lon=77.089540,
        dt=datetime(2026, 12, 17, 12, 5, 47),
        location_title="Gurugram, Haryana, India",
        timezone_label="GMT +05:30",
    )

    assert stamp_mode == "fallback_banner"
    assert (w, h) == (600, 800)
    with Image.open(io.BytesIO(stamped_bytes)) as result_img:
        assert result_img.size == (600, 800)
        # Top area remains bright (~220), bottom banner area is darkened significantly
        top_pixel = result_img.getpixel((300, 50))
        bottom_pixel = result_img.getpixel((550, 770))
        assert sum(top_pixel) > 550
        assert sum(bottom_pixel) < 250


def test_wrap_text_handles_long_unbroken_token() -> None:
    from app.image_stamp import _load_font

    font = _load_font(18, bold=True)
    lines = wrap_text_by_width(
        "SuperLongUnbrokenLocationIdentifierStringWithoutSpaces1234567890",
        font,
        max_width=140,
    )
    assert len(lines) > 1


def test_generate_unique_coordinate_within_bounds() -> None:
    rng = random.Random(42)
    seen: set[tuple[float, float]] = set()
    base_lat, base_lon = 28.494950, 77.089540
    offset = 0.00008

    coords = [
        generate_unique_coordinate(base_lat, base_lon, offset, seen, rng=rng)
        for _ in range(25)
    ]
    rounded = {(round(lat, 6), round(lon, 6)) for lat, lon in coords}
    assert len(rounded) == 25
    for lat, lon in coords:
        assert abs(lat - base_lat) <= offset + 1e-12
        assert abs(lon - base_lon) <= offset + 1e-12


def test_api_process_batch_with_corrupted_file_and_zip_verification() -> None:
    client = TestClient(app)

    # Create reference photo WITH GPS
    ref_exif = build_updated_exif_bytes(
        original_bytes=None,
        lat=28.494950,
        lon=77.089540,
        dt=datetime(2026, 12, 17, 10, 0, 0),
    )
    ref_bytes = _make_jpeg_bytes((800, 600), exif_bytes=ref_exif)

    # Inspect reference endpoint
    inspect_res = client.post(
        "/api/inspect-reference",
        files={"reference_photo": ("ref.jpg", ref_bytes, "image/jpeg")},
    )
    assert inspect_res.status_code == 200
    inspect_json = inspect_res.json()
    assert inspect_json["has_gps"] is True
    assert inspect_json["latitude"] == pytest.approx(28.494950, abs=1e-5)
    assert inspect_json["longitude"] == pytest.approx(77.089540, abs=1e-5)

    # Batch: 1 valid JPEG, 1 RGBA PNG, 1 corrupted JPEG
    good_jpg = _make_jpeg_bytes((1000, 750), color=(90, 140, 190))
    good_png = _make_png_rgba_bytes((700, 500))
    bad_jpg = b"corrupted-not-an-image-bytes"

    response = client.post(
        "/api/process",
        files=[
            ("reference_photo", ("ref.jpg", ref_bytes, "image/jpeg")),
            ("target_photos", ("photo_1.jpg", good_jpg, "image/jpeg")),
            ("target_photos", ("photo_2.png", good_png, "image/png")),
            ("target_photos", ("broken_3.jpg", bad_jpg, "image/jpeg")),
        ],
        data={
            "address": "123 Innovation Park, Bengaluru, Karnataka 560001",
            "start_datetime": "2026-12-17T12:00",
            "time_gap_minutes": "2",
            "gps_offset": "0.00008",
            "timezone_label": "GMT +05:30",
            "preserve_originals": "true",
            "include_json_summary": "true",
        },
    )

    assert response.status_code == 200
    assert response.headers["X-Total-Files"] == "3"
    assert response.headers["X-Succeeded-Files"] == "2"
    assert response.headers["X-Failed-Files"] == "1"
    assert response.headers["X-Coordinate-Source"] == "reference_exif"

    with zipfile.ZipFile(io.BytesIO(response.content), "r") as zf:
        names = set(zf.namelist())
        assert "processed/photo_1.jpg" in names
        assert "processed/photo_2.jpg" in names
        assert "originals/photo_1.jpg" in names
        assert "originals/photo_2.png" in names
        assert "processing_report.csv" in names
        assert "processing_summary.json" in names

        # Check CSV report contents
        csv_text = zf.read("processing_report.csv").decode("utf-8-sig")
        rows = list(csv.DictReader(io.StringIO(csv_text)))
        assert len(rows) == 3
        assert rows[0]["status"] == "success"
        assert rows[0]["applied_datetime"] == "2026-12-17 12:00:00"
        assert rows[1]["status"] == "success"
        assert rows[1]["applied_datetime"] == "2026-12-17 12:02:00"
        assert rows[2]["status"] == "failed"
        assert rows[2]["original_filename"] == "broken_3.jpg"
        assert rows[2]["error_message"] != ""

        # Check JSON summary
        summary = json.loads(zf.read("processing_summary.json").decode("utf-8"))
        assert summary["succeeded"] == 2
        assert summary["failed"] == 1

        # Verify processed image EXIF GPS matches CSV report
        meta_1 = read_reference_metadata(zf.read("processed/photo_1.jpg"))
        assert meta_1.has_gps is True
        assert meta_1.latitude == pytest.approx(float(rows[0]["applied_lat"]), abs=1e-5)
        assert meta_1.longitude == pytest.approx(float(rows[0]["applied_lon"]), abs=1e-5)
        assert meta_1.datetime_original == "2026:12:17 12:00:00"


def test_api_manual_fallback_when_reference_has_no_gps() -> None:
    client = TestClient(app)
    plain_ref = _make_jpeg_bytes((400, 300))
    target = _make_jpeg_bytes((600, 400))

    # Missing fallback coords -> 400 error
    err_res = client.post(
        "/api/process",
        files=[
            ("reference_photo", ("ref.jpg", plain_ref, "image/jpeg")),
            ("target_photos", ("target.jpg", target, "image/jpeg")),
        ],
        data={
            "address": "Fallback Test Site",
            "start_datetime": "2026-12-17T15:00",
            "time_gap_minutes": "0",
            "gps_offset": "0",
        },
    )
    assert err_res.status_code == 400

    # With fallback coords -> succeeds cleanly
    ok_res = client.post(
        "/api/process",
        files=[
            ("reference_photo", ("ref.jpg", plain_ref, "image/jpeg")),
            ("target_photos", ("target.jpg", target, "image/jpeg")),
        ],
        data={
            "address": "Fallback Test Site",
            "start_datetime": "2026-12-17T15:00",
            "time_gap_minutes": "0",
            "gps_offset": "0",
            "fallback_lat": "19.076090",
            "fallback_lon": "72.877426",
            "preserve_originals": "false",
        },
    )
    assert ok_res.status_code == 200
    assert ok_res.headers["X-Coordinate-Source"] == "manual_fallback"
    with zipfile.ZipFile(io.BytesIO(ok_res.content), "r") as zf:
        assert not any(n.startswith("originals/") for n in zf.namelist())
        meta = read_reference_metadata(zf.read("processed/target.jpg"))
        assert meta.latitude == pytest.approx(19.076090, abs=1e-5)
        assert meta.longitude == pytest.approx(72.877426, abs=1e-5)


def test_async_job_lifecycle_and_cleanup() -> None:
    client = TestClient(app)
    plain_ref = _make_jpeg_bytes((400, 300))
    target = _make_jpeg_bytes((600, 400))

    create_res = client.post(
        "/api/jobs",
        files=[
            ("reference_photo", ("ref.jpg", plain_ref, "image/jpeg")),
            ("target_photos", ("img1.jpg", target, "image/jpeg")),
        ],
        data={
            "address": "Async Job Test",
            "start_datetime": "2026-12-17T16:30",
            "time_gap_minutes": "2",
            "gps_offset": "0.00005",
            "fallback_lat": "12.971599",
            "fallback_lon": "77.594566",
        },
    )
    assert create_res.status_code == 202
    job_id = create_res.json()["job_id"]

    # Poll until completed (first run may lazily initialize OCR engine)
    status_data = {}
    for _ in range(100):
        poll_res = client.get(f"/api/jobs/{job_id}")
        assert poll_res.status_code == 200
        status_data = poll_res.json()
        if status_data["status"] == "completed":
            break
        time.sleep(0.1)
    assert status_data["status"] == "completed"
    assert status_data["succeeded"] == 1

    dl_res = client.get(f"/api/jobs/{job_id}/download")
    assert dl_res.status_code == 200
    assert dl_res.headers["content-type"] == "application/zip"

    # After download BackgroundTask runs, job entry should be cleaned up
    after_res = client.get(f"/api/jobs/{job_id}")
    assert after_res.status_code == 404


def _make_synthetic_gps_map_camera_image(
    width: int = 1000,
    height: int = 800,
    title: str = "Old City, Rajasthan, India",
    address: str = "OLD-999, Very Long Old Street Address That Spans Right Side",
    lat_str: str = "Lat 26.912434°  Long 75.787271°",
    date_str: str = "01/01/2025 08:00:00 AM GMT +05:30",
) -> bytes:
    """Create a synthetic photo with left mini-map, top-right badge, and dark text card."""
    img = Image.new("RGB", (width, height), (145, 185, 220))
    draw = ImageDraw.Draw(img)

    # Left-side mini-map thumbnail (bright green/tan map tile with blue road & red pin)
    draw.rectangle((20, 612, 210, 782), fill=(190, 220, 175))
    draw.line((20, 690, 210, 660), fill=(70, 130, 220), width=6)
    draw.ellipse((105, 685, 125, 705), fill=(220, 40, 40))

    # Top-right 'GPS Map Camera' badge above main text card
    draw.rectangle((760, 578, 980, 608), fill=(20, 24, 30))
    draw.text((775, 585), "GPS Map Camera", font=_load_font(16, bold=True), fill=(255, 255, 255))

    # Right-side dark text card
    draw.rectangle((226, 612, 980, 782), fill=(18, 22, 28))
    draw.text((246, 624), title, font=_load_font(24, bold=True), fill=(255, 255, 255))
    draw.text((246, 662), address, font=_load_font(18, bold=False), fill=(230, 235, 240))
    # Bright marker bar on far right of old card to test zero-ghosting replacement
    draw.rectangle((890, 624, 965, 650), fill=(250, 250, 250))
    draw.text((246, 704), lat_str, font=_load_font(18, bold=False), fill=(255, 255, 255))
    draw.text((246, 738), date_str, font=_load_font(16, bold=False), fill=(210, 215, 220))

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def test_in_place_stamp_detection_zero_ghosting_and_preserves_minimap() -> None:
    raw_bytes = _make_synthetic_gps_map_camera_image()
    with Image.open(io.BytesIO(raw_bytes)) as orig_img:
        orig_arr = np.array(orig_img)

    detected = detect_existing_stamp_box(orig_arr)
    assert detected is not None
    x1, y1, x2, y2 = detected
    # Must isolate the right-side dark card without overlapping mini-map (x<=210) or top-right badge (y<=608)
    assert x1 >= 215
    assert y1 >= 605
    assert x2 >= 970
    assert y2 >= 775

    stamped_bytes, w, h, stamp_mode = render_stamped_image(
        image_bytes=raw_bytes,
        location_title="Baroli, Madhya Pradesh, India",
        address="P59q+4r, Baroli, Madhya Pradesh 455221",
        lat=22.845123,
        lon=76.123456,
        dt=datetime(2026, 12, 17, 13, 15, 0),
        timezone_label="GMT +05:30",
    )
    assert stamp_mode == "in_place"
    assert (w, h) == (1000, 800)

    with Image.open(io.BytesIO(stamped_bytes)) as out_img:
        out_arr = np.array(out_img)

    # Left mini-map thumbnail region must remain untouched
    minimap_diff = np.abs(
        orig_arr[620:770, 30:200].astype(np.int16)
        - out_arr[620:770, 30:200].astype(np.int16)
    ).mean()
    assert minimap_diff < 3.0

    # Top-right 'GPS Map Camera' badge region must remain untouched
    badge_diff = np.abs(
        orig_arr[580:605, 765:975].astype(np.int16)
        - out_arr[580:605, 765:975].astype(np.int16)
    ).mean()
    assert badge_diff < 3.0

    # Old bright marker at (890..965, 624..650) must be completely filled dark (zero ghosting)
    wiped_region = out_arr[624:650, 890:965]
    assert wiped_region.max() < 55


def test_dark_unstamped_image_uses_fallback_banner_without_false_positive() -> None:
    # Solid dark image without stamp text must NOT trigger in_place detection
    dark_bytes = _make_jpeg_bytes((800, 600), color=(22, 24, 28))
    with Image.open(io.BytesIO(dark_bytes)) as img:
        assert detect_existing_stamp_box(np.array(img)) is None

    _, _, _, stamp_mode = render_stamped_image(
        image_bytes=dark_bytes,
        location_title="Test Site",
        address="Sector 18, Gurugram",
        lat=28.494950,
        lon=77.089540,
        dt=datetime(2026, 12, 17, 13, 0, 0),
    )
    assert stamp_mode == "fallback_banner"


def test_ocr_parser_extracts_title_address_and_coords() -> None:
    lines = [
        "GPS Map Camera",
        "Baroli, Madhya Pradesh, India",
        "P59q+4r, Baroli, Madhya Pradesh",
        "455221, India",
        "Lat 22.845123° Long 76.123456°",
        "17/12/2026 12:05:47 PM GMT +05:30",
    ]
    parsed = parse_gps_stamp_lines(lines)
    assert parsed.ocr_status == "ok"
    assert parsed.extracted_title == "Baroli, Madhya Pradesh, India"
    assert parsed.extracted_address == "P59q+4r, Baroli, Madhya Pradesh 455221, India"
    assert parsed.ocr_lat == pytest.approx(22.845123, abs=1e-6)
    assert parsed.ocr_lon == pytest.approx(76.123456, abs=1e-6)

    # Southern/Western hemisphere sign parsing
    sw_parsed = parse_gps_stamp_lines(
        [
            "Centro, Santiago, Chile",
            "Av. Libertador 123, Santiago",
            "Latitude 33.448890° S Longitude 70.669265° W",
        ]
    )
    assert sw_parsed.ocr_lat == pytest.approx(-33.448890, abs=1e-6)
    assert sw_parsed.ocr_lon == pytest.approx(-70.669265, abs=1e-6)


def test_ocr_real_engine_on_synthetic_stamp_and_batch_uniqueness() -> None:
    ref_stamp_bytes = _make_synthetic_gps_map_camera_image(
        title="Baroli, Madhya Pradesh, India",
        address="P59q+4r, Baroli, Madhya Pradesh 455221",
        lat_str="Lat 22.845123 Long 76.123456",
    )
    ocr_res = extract_stamp_from_image(ref_stamp_bytes)
    assert ocr_res.ocr_status == "ok"
    assert "Baroli" in ocr_res.extracted_title or "Baroli" in ocr_res.extracted_address
    assert ocr_res.ocr_lat == pytest.approx(22.845123, abs=1e-4)
    assert ocr_res.ocr_lon == pytest.approx(76.123456, abs=1e-4)

    # Multi-photo batch with synthetic GPS Map Camera targets + custom datetime/time gap
    client = TestClient(app)
    targets = [
        ("target_photos", (f"img_{i}.jpg", ref_stamp_bytes, "image/jpeg"))
        for i in range(5)
    ]
    res = client.post(
        "/api/process",
        files=[("reference_photo", ("ref.jpg", ref_stamp_bytes, "image/jpeg")), *targets],
        data={
            "location_title": "Baroli, Madhya Pradesh, India",
            "address": "P59q+4r, Baroli, Madhya Pradesh 455221, India",
            "start_datetime": "2026-12-17T09:15",
            "time_gap_minutes": "3",
            "gps_offset": "0.00008",
        },
    )
    assert res.status_code == 200
    assert res.headers["X-Coordinate-Source"] == "ocr_fallback"

    with zipfile.ZipFile(io.BytesIO(res.content), "r") as zf:
        csv_text = zf.read("processing_report.csv").decode("utf-8-sig")
        rows = list(csv.DictReader(io.StringIO(csv_text)))
        assert len(rows) == 5

        coord_pairs = {(r["applied_lat"], r["applied_lon"]) for r in rows}
        assert len(coord_pairs) == 5  # Every photo gets unique jittered coordinates

        expected_exif_times = [
            "2026:12:17 09:15:00",
            "2026:12:17 09:18:00",
            "2026:12:17 09:21:00",
            "2026:12:17 09:24:00",
            "2026:12:17 09:27:00",
        ]
        for idx, row in enumerate(rows):
            assert row["stamp_mode"] == "in_place"
            assert row["applied_title"] == "Baroli, Madhya Pradesh, India"
            assert row["applied_address"] == "P59q+4r, Baroli, Madhya Pradesh 455221, India"
            meta = read_reference_metadata(zf.read(row["output_filename"]))
            assert meta.datetime_original == expected_exif_times[idx]
            assert meta.latitude == pytest.approx(float(row["applied_lat"]), abs=1e-5)
            assert meta.longitude == pytest.approx(float(row["applied_lon"]), abs=1e-5)


def test_semi_transparent_gps_map_camera_card_in_place_and_weekday_format() -> None:
    assert (
        format_stamp_datetime(datetime(2026, 11, 4, 14, 52, 0), "GMT +05:30")
        == "Wednesday, 04/11/2026 02:52 PM GMT +05:30"
    )

    # Create a bright background where a semi-transparent card (~52% dark) has
    # luminance ~115 (too bright for dark-contour thresholding, requires OCR-guided box).
    base = Image.new("RGBA", (1000, 800), (225, 220, 200, 255))
    overlay = Image.new("RGBA", (1000, 800), (0, 0, 0, 0))
    ov_draw = ImageDraw.Draw(overlay)

    # Semi-transparent right-side card
    ov_draw.rounded_rectangle((226, 612, 980, 782), radius=16, fill=(18, 22, 28, 135))
    # Semi-transparent top-right 'GPS Map Camera' badge
    ov_draw.rounded_rectangle((760, 576, 980, 606), radius=8, fill=(18, 22, 28, 150))

    composited = Image.alpha_composite(base, overlay).convert("RGB")
    draw = ImageDraw.Draw(composited)

    # Left mini-map with 'Google' label inside (must remain untouched)
    draw.rectangle((20, 612, 210, 782), fill=(190, 220, 175))
    draw.line((20, 690, 210, 660), fill=(70, 130, 220), width=6)
    draw.text((28, 755), "Google", font=_load_font(14, bold=True), fill=(40, 40, 40))

    # Top-right badge text (must remain untouched)
    draw.text((775, 583), "GPS Map Camera", font=_load_font(16, bold=True), fill=(255, 255, 255))

    # Old text inside the semi-transparent card + bright marker at far right
    draw.text((246, 624), "Baroli, Madhya Pradesh, India", font=_load_font(24, bold=True), fill=(255, 255, 255))
    draw.text((246, 662), "P59q+4r, Baroli, Madhya Pradesh 455221, India", font=_load_font(17, bold=False), fill=(245, 245, 245))
    draw.rectangle((910, 624, 965, 650), fill=(250, 250, 250))
    draw.text((246, 704), "Lat 22.845123° Long 76.123456°", font=_load_font(18, bold=False), fill=(255, 255, 255))
    draw.text((246, 738), "Wednesday, 04/11/2026 02:52 PM GMT +05:30", font=_load_font(16, bold=False), fill=(230, 235, 240))

    buf = io.BytesIO()
    composited.save(buf, format="JPEG", quality=95)
    raw_bytes = buf.getvalue()
    with Image.open(io.BytesIO(raw_bytes)) as orig_img:
        orig_arr = np.array(orig_img)

    detected = detect_existing_stamp_box(orig_arr)
    assert detected is not None
    x1, y1, x2, y2 = detected
    assert x1 >= 210
    assert y1 >= 605

    stamped_bytes, _, _, stamp_mode = render_stamped_image(
        image_bytes=raw_bytes,
        location_title="Baroli, Madhya Pradesh, India",
        address="P59q+4r, Baroli, Madhya Pradesh 455221, India",
        lat=22.845180,
        lon=76.123410,
        dt=datetime(2026, 11, 4, 14, 54, 0),
        timezone_label="GMT +05:30",
    )
    assert stamp_mode == "in_place"

    with Image.open(io.BytesIO(stamped_bytes)) as out_img:
        out_arr = np.array(out_img)

    # Mini-map and top-right badge must be intact
    minimap_diff = np.abs(
        orig_arr[620:770, 25:205].astype(np.int16)
        - out_arr[620:770, 25:205].astype(np.int16)
    ).mean()
    assert minimap_diff < 3.0

    badge_diff = np.abs(
        orig_arr[578:604, 765:975].astype(np.int16)
        - out_arr[578:604, 765:975].astype(np.int16)
    ).mean()
    assert badge_diff < 3.0

    # Old bright marker at (910..965, 624..650) must be wiped clean back to original card tone (zero ghosting)
    wiped_marker = out_arr[624:650, 910:965]
    orig_quiet_card = orig_arr[624:650, 840:895]
    assert abs(float(wiped_marker.mean()) - float(orig_quiet_card.mean())) < 8.0
    assert wiped_marker.max() < 130
    assert float(wiped_marker.std()) < 3.5

    # Verify saffron Indian flag pixels are rendered in the Line 1 region of the card
    title_band = out_arr[y1 : y1 + int((y2 - y1) * 0.40), x1:x2]
    saffron_mask = (title_band[:, :, 0] > 210) & (title_band[:, :, 1] > 120) & (title_band[:, :, 1] < 185) & (title_band[:, :, 2] < 90)
    assert int(saffron_mask.sum()) >= 8


def test_extract_reference_minimap_returns_square_thumbnail() -> None:
    ref_bytes = _make_synthetic_gps_map_camera_image(
        title="Baroli, Madhya Pradesh, India",
        address="P59q+4r, Baroli, Madhya Pradesh 455221",
        lat_str="Lat 22.845123 Long 76.123456",
    )
    with Image.open(io.BytesIO(ref_bytes)) as img:
        minimap = extract_reference_minimap(np.array(img))

    assert minimap is not None
    mw, mh = minimap.size
    assert mw >= 100 and mh >= 100
    assert 0.70 <= (mw / mh) <= 1.30

    mm_arr = np.array(minimap)
    # Mini-map crop should contain the bright green map background (not the dark card)
    assert mm_arr.mean() > 140.0

    # Byte helper matches array helper
    minimap_from_bytes = extract_reference_minimap_from_bytes(ref_bytes)
    assert minimap_from_bytes is not None
    assert minimap_from_bytes.size == minimap.size


def test_target_without_minimap_composites_reference_minimap_side_by_side() -> None:
    ref_bytes = _make_synthetic_gps_map_camera_image(
        title="Baroli, Madhya Pradesh, India",
        address="P59q+4r, Baroli, Madhya Pradesh 455221",
        lat_str="Lat 22.845123 Long 76.123456",
    )
    plain_target = _make_jpeg_bytes((1000, 800), color=(215, 220, 225))

    client = TestClient(app)
    res = client.post(
        "/api/process",
        files=[
            ("reference_photo", ("ref.jpg", ref_bytes, "image/jpeg")),
            ("target_photos", ("plain.jpg", plain_target, "image/jpeg")),
        ],
        data={
            "location_title": "Baroli, Madhya Pradesh, India",
            "address": "P59q+4r, Baroli, Madhya Pradesh 455221, India",
            "start_datetime": "2026-11-04T14:52",
            "time_gap_minutes": "0",
            "gps_offset": "0.00005",
            "show_india_flag": "true",
        },
    )
    assert res.status_code == 200

    with zipfile.ZipFile(io.BytesIO(res.content), "r") as zf:
        out_bytes = zf.read("processed/plain.jpg")
    with Image.open(io.BytesIO(out_bytes)) as out_img:
        out_arr = np.array(out_img)

    # Bottom-left area should contain the green/blue composited mini-map (not dark card or plain gray)
    bottom_left = out_arr[650:760, 40:150]
    greenish_mask = (bottom_left[:, :, 1] > bottom_left[:, :, 0] + 10) & (bottom_left[:, :, 1] > 170)
    assert int(greenish_mask.sum()) > 500

    # Right-side dark card should sit strictly to the right of the mini-map
    right_card_sample = out_arr[650:760, 500:900]
    assert np.percentile(right_card_sample.mean(axis=2), 25) < 40.0


def test_indian_flag_not_clipped_on_very_long_title() -> None:
    plain_target = _make_jpeg_bytes((1000, 800), color=(215, 220, 225))
    long_title = "Baroli Industrial Estate Sector 42 Phase II Extension, Madhya Pradesh, India"
    stamped_bytes, w, h, stamp_mode = render_stamped_image(
        image_bytes=plain_target,
        location_title=long_title,
        address="P59q+4r, Baroli, Madhya Pradesh 455221, India",
        lat=22.845123,
        lon=76.123456,
        dt=datetime(2026, 11, 4, 14, 52, 0),
        show_india_flag=True,
    )
    assert (w, h) == (1000, 800)
    assert stamp_mode == "fallback_banner"

    with Image.open(io.BytesIO(stamped_bytes)) as out_img:
        out_arr = np.array(out_img)

    # Inspect the Line 1 region inside the right card (margin_x=18 -> 982);
    # saffron and green flag pixels must exist well inside the card bounds (not clipped at x2).
    line1_band = out_arr[624:700, 30:965]
    saffron_mask = (
        (line1_band[:, :, 0] > 210)
        & (line1_band[:, :, 1] > 120)
        & (line1_band[:, :, 1] < 185)
        & (line1_band[:, :, 2] < 90)
    )
    green_mask = (
        (line1_band[:, :, 1] > 110)
        & (line1_band[:, :, 0] < 70)
        & (line1_band[:, :, 2] < 70)
    )
    assert int(saffron_mask.sum()) >= 8
    assert int(green_mask.sum()) >= 8

    # Ensure outer right edge margin has no clipped flag bleeding outside the card
    right_margin_strip = out_arr[624:700, 984:1000]
    saffron_outside = (
        (right_margin_strip[:, :, 0] > 210)
        & (right_margin_strip[:, :, 1] > 120)
        & (right_margin_strip[:, :, 2] < 90)
    )
    assert int(saffron_outside.sum()) == 0


def test_devanagari_hindi_title_completely_wiped_in_place() -> None:
    import os
    from PIL import ImageFont

    base = Image.new("RGBA", (1000, 800), (210, 215, 220, 255))
    overlay = Image.new("RGBA", (1000, 800), (0, 0, 0, 0))
    ov_draw = ImageDraw.Draw(overlay)

    # Semi-transparent right-side card (y=600..780) & top-right badge (y=566..596)
    ov_draw.rounded_rectangle((226, 600, 980, 780), radius=16, fill=(22, 26, 32, 165))
    ov_draw.rounded_rectangle((760, 566, 980, 596), radius=8, fill=(22, 26, 32, 175))

    composited = Image.alpha_composite(base, overlay).convert("RGB")
    draw = ImageDraw.Draw(composited)

    # Left mini-map aligned at y=600..780
    draw.rectangle((20, 600, 210, 780), fill=(185, 218, 172))
    draw.line((20, 680, 210, 650), fill=(70, 130, 220), width=6)

    # Top-right badge
    draw.text((775, 573), "GPS Map Camera", font=_load_font(16, bold=True), fill=(255, 255, 255))

    # Hindi/Devanagari title at the very top of the card + bright old marker/flag spot
    hindi_font_path = r"C:\Windows\Fonts\Nirmala.ttc"
    hindi_font = (
        ImageFont.truetype(hindi_font_path, 26)
        if os.path.exists(hindi_font_path)
        else _load_font(26, bold=True)
    )
    draw.text((246, 608), "बारोली, मध्य प्रदेश, भारत", font=hindi_font, fill=(255, 255, 255))
    # Bright marker representing old title/flag far to the right on the top row
    draw.rectangle((860, 608, 945, 636), fill=(255, 255, 255))

    # Multi-line English address + Lat/Long + Weekday timestamp below the Hindi title
    draw.text((246, 648), "P59q+4r, Baroli Industrial Area,", font=_load_font(17, bold=False), fill=(240, 244, 248))
    draw.text((246, 672), "Madhya Pradesh 455221, India", font=_load_font(17, bold=False), fill=(240, 244, 248))
    draw.text((246, 706), "Lat 22.845123° Long 76.123456°", font=_load_font(18, bold=False), fill=(255, 255, 255))
    draw.text((246, 740), "Wednesday, 04/11/2026 02:52 PM GMT +05:30", font=_load_font(16, bold=False), fill=(225, 232, 240))

    buf = io.BytesIO()
    composited.save(buf, format="JPEG", quality=95)
    raw_bytes = buf.getvalue()
    with Image.open(io.BytesIO(raw_bytes)) as orig_img:
        orig_arr = np.array(orig_img)

    detected = detect_existing_stamp_box(orig_arr)
    assert detected is not None
    x1, y1, x2, y2 = detected
    # Must cover the full card height including the top Hindi title row (y=600)
    assert x1 >= 210
    assert y1 <= 606
    assert y2 >= 774

    stamped_bytes, _, _, stamp_mode = render_stamped_image(
        image_bytes=raw_bytes,
        location_title="Baroli, Madhya Pradesh, India",
        address="P59q+4r, Baroli, Madhya Pradesh 455221, India",
        lat=22.845190,
        lon=76.123410,
        dt=datetime(2026, 11, 4, 14, 52, 0),
        timezone_label="GMT +05:30",
        show_india_flag=True,
    )
    assert stamp_mode == "in_place"

    with Image.open(io.BytesIO(stamped_bytes)) as out_img:
        out_arr = np.array(out_img)

    # Top Hindi title + bright marker spot must be completely wiped back to original card background
    wiped_spot = out_arr[608:636, 860:945]
    orig_quiet = orig_arr[608:636, 780:840]
    assert abs(float(wiped_spot.mean()) - float(orig_quiet.mean())) < 8.0
    assert wiped_spot.max() < 115
    # Verify nothing above the new card still contains bright white Hindi strokes
    above_card = out_arr[598:y1 + 2, 235:740] if y1 > 598 else np.empty((0, 0, 3))
    if above_card.size > 0:
        assert int((above_card.mean(axis=2) > 230).sum()) == 0

    # Mini-map and top-right badge remain intact
    assert np.abs(orig_arr[610:770, 25:205].astype(np.int16) - out_arr[610:770, 25:205].astype(np.int16)).mean() < 3.0
    assert np.abs(orig_arr[568:594, 765:975].astype(np.int16) - out_arr[568:594, 765:975].astype(np.int16)).mean() < 3.0


def test_portrait_1200x1600_devanagari_title_locks_to_minimap_height() -> None:
    import os
    from PIL import ImageFont

    width, height = 1200, 1600
    rng = np.random.default_rng(123)
    # Textured/varied bright background (higher contrast near bottom stamp area)
    grad_y = np.linspace(145, 225, height, dtype=np.float32)[:, None, None]
    noise = rng.integers(-18, 19, size=(height, width, 3), dtype=np.int16)
    bg_arr = np.clip(grad_y + noise, 60, 248).astype(np.uint8)
    base = Image.fromarray(bg_arr, mode="RGB").convert("RGBA")

    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    ov_draw = ImageDraw.Draw(overlay)
    # Mini-map at (24, 1280, 274, 1558), right card at (294, 1280, 1176, 1558), badge at y=1244..1274
    ov_draw.rounded_rectangle((294, 1280, 1176, 1558), radius=24, fill=(24, 28, 34, 165))
    ov_draw.rounded_rectangle((910, 1244, 1176, 1274), radius=10, fill=(20, 24, 30, 180))

    composited = Image.alpha_composite(base, overlay).convert("RGB")
    draw = ImageDraw.Draw(composited)

    # Textured Google-style left mini-map at exact y=1280..1558
    draw.rectangle((24, 1280, 274, 1558), fill=(176, 212, 164))
    draw.rectangle((40, 1310, 140, 1390), fill=(215, 210, 195))
    draw.line((24, 1380, 274, 1345), fill=(70, 135, 230), width=10)
    draw.line((150, 1280, 135, 1558), fill=(245, 215, 95), width=7)
    draw.ellipse((136, 1400, 164, 1428), fill=(220, 45, 45))
    draw.text((34, 1524), "Google", font=_load_font(18, bold=True), fill=(45, 45, 45))

    # Top-right 'GPS Map Camera' badge
    draw.text((926, 1249), "GPS Map Camera", font=_load_font(20, bold=True), fill=(255, 255, 255))

    # Line 1: Devanagari/Hindi title + bright emoji flag box at top of card (y=1292..1332)
    hindi_font_path = r"C:\Windows\Fonts\Nirmala.ttc"
    hindi_font = (
        ImageFont.truetype(hindi_font_path, 34)
        if os.path.exists(hindi_font_path)
        else _load_font(34, bold=True)
    )
    draw.text((322, 1292), "बारोली, मध्य प्रदेश, भारत", font=hindi_font, fill=(255, 255, 255))
    draw.rectangle((860, 1294, 920, 1326), fill=(255, 153, 51))
    draw.rectangle((860, 1305, 920, 1315), fill=(255, 255, 255))

    # Lines 2-4: English address, Lat/Long, Weekday timestamp
    draw.text((322, 1348), "P59q+4r, Baroli Industrial Area,", font=_load_font(24, bold=False), fill=(245, 248, 252))
    draw.text((322, 1384), "Madhya Pradesh 455221, India", font=_load_font(24, bold=False), fill=(245, 248, 252))
    draw.text((322, 1442), "Lat 22.845123° Long 76.123456°", font=_load_font(25, bold=False), fill=(255, 255, 255))
    draw.text((322, 1492), "Wednesday, 04/11/2026 02:52 PM GMT +05:30", font=_load_font(22, bold=False), fill=(230, 236, 244))

    buf = io.BytesIO()
    composited.save(buf, format="JPEG", quality=78)
    raw_bytes = buf.getvalue()
    with Image.open(io.BytesIO(raw_bytes)) as orig_img:
        orig_arr = np.array(orig_img)

    detected = detect_existing_stamp_box(orig_arr)
    assert detected is not None
    x1, y1, x2, y2 = detected
    # Card y1/y2 must snap within 4px of mini-map's exact top (1280) and bottom (1558)
    assert abs(y1 - 1280) <= 4
    assert abs(y2 - 1558) <= 4
    assert x1 >= 278

    stamped_bytes, w, h, stamp_mode = render_stamped_image(
        image_bytes=raw_bytes,
        location_title="Baroli, Madhya Pradesh, India",
        address="P59q+4r, Baroli Industrial Area, Madhya Pradesh 455221, India",
        lat=22.845190,
        lon=76.123410,
        dt=datetime(2026, 11, 4, 14, 52, 0),
        timezone_label="GMT +05:30",
        show_india_flag=True,
    )
    assert (w, h) == (1200, 1600)
    assert stamp_mode == "in_place"

    with Image.open(io.BytesIO(stamped_bytes)) as out_img:
        out_arr = np.array(out_img)

    # Old Hindi title + flag marker at (860..920, 1294..1326) must be wiped back to original card background
    wiped_flag = out_arr[1294:1326, 860:920]
    orig_quiet_card = orig_arr[1294:1326, 940:1020]
    assert abs(float(wiped_flag.mean()) - float(orig_quiet_card.mean())) < 8.0
    assert int((wiped_flag[:, :, 0] > 200).sum()) == 0
    # Verify no leftover white Hindi strokes remain above the new card
    if y1 > 1278:
        above_strip = out_arr[1278:y1, 320:840]
        assert int((above_strip.mean(axis=2) > 240).sum()) == 0

    # Mini-map and top-right badge preserved cleanly
    assert np.abs(orig_arr[1292:1545, 36:262].astype(np.int16) - out_arr[1292:1545, 36:262].astype(np.int16)).mean() < 4.0
    assert np.abs(orig_arr[1246:1272, 915:1170].astype(np.int16) - out_arr[1246:1272, 915:1170].astype(np.int16)).mean() < 4.0


def test_landscape_1600x1200_semitransparent_card_alignment_and_zero_ghosting() -> None:
    width, height = 1600, 1200
    rng = np.random.default_rng(456)
    bg_arr = np.clip(175 + rng.integers(-15, 16, size=(height, width, 3), dtype=np.int16), 80, 235).astype(np.uint8)
    base = Image.fromarray(bg_arr, mode="RGB").convert("RGBA")

    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    ov_draw = ImageDraw.Draw(overlay)
    ov_draw.rounded_rectangle((330, 910, 1570, 1172), radius=24, fill=(24, 28, 34, 168))
    ov_draw.rounded_rectangle((1270, 870, 1570, 902), radius=10, fill=(22, 26, 32, 180))

    composited = Image.alpha_composite(base, overlay).convert("RGB")
    draw = ImageDraw.Draw(composited)

    # Left mini-map at (30, 910, 298, 1172)
    draw.rectangle((30, 910, 298, 1172), fill=(182, 215, 170))
    draw.line((30, 1040, 298, 995), fill=(75, 138, 225), width=10)
    draw.ellipse((150, 1020, 178, 1048), fill=(220, 45, 45))
    draw.text((42, 1140), "Google", font=_load_font(18, bold=True), fill=(40, 40, 40))

    draw.text((1288, 875), "GPS Map Camera", font=_load_font(20, bold=True), fill=(255, 255, 255))

    draw.text((362, 926), "Old Location Title, India", font=_load_font(34, bold=True), fill=(255, 255, 255))
    draw.rectangle((1410, 926, 1530, 964), fill=(250, 250, 250))
    draw.text((362, 982), "OLD-101, Very Long Street Address Line", font=_load_font(24, bold=False), fill=(242, 246, 250))
    draw.text((362, 1048), "Lat 22.845000° Long 76.123000°", font=_load_font(25, bold=False), fill=(255, 255, 255))
    draw.text((362, 1098), "Tuesday, 03/11/2026 11:46 AM GMT +05:30", font=_load_font(23, bold=False), fill=(230, 236, 244))

    buf = io.BytesIO()
    composited.save(buf, format="JPEG", quality=80)
    raw_bytes = buf.getvalue()
    with Image.open(io.BytesIO(raw_bytes)) as orig_img:
        orig_arr = np.array(orig_img)

    detected = detect_existing_stamp_box(orig_arr)
    assert detected is not None
    x1, y1, x2, y2 = detected
    assert abs(y1 - 910) <= 4
    assert abs(y2 - 1172) <= 4
    assert x1 >= 304

    stamped_bytes, w, h, stamp_mode = render_stamped_image(
        image_bytes=raw_bytes,
        location_title="Baroli, Madhya Pradesh, India",
        address="P59q+4r, Baroli, Madhya Pradesh 455221, India",
        lat=22.845190,
        lon=76.123410,
        dt=datetime(2026, 11, 4, 14, 52, 0),
        timezone_label="GMT +05:30",
        show_india_flag=True,
    )
    assert (w, h) == (1600, 1200)
    assert stamp_mode == "in_place"

    with Image.open(io.BytesIO(stamped_bytes)) as out_img:
        out_arr = np.array(out_img)

    # Old bright marker wiped uniformly with natural charcoal (not crushed pure black)
    wiped_marker = out_arr[926:964, 1410:1530]
    assert wiped_marker.max() < 95
    assert float(wiped_marker.mean()) >= 22.0
    assert float(wiped_marker.std()) < 3.5

    # Mini-map and top-right badge preserved cleanly
    assert np.abs(orig_arr[922:1160, 42:286].astype(np.int16) - out_arr[922:1160, 42:286].astype(np.int16)).mean() < 4.0
    assert np.abs(orig_arr[872:900, 1275:1565].astype(np.int16) - out_arr[872:900, 1275:1565].astype(np.int16)).mean() < 4.0

    # Saffron Indian flag pixels rendered cleanly inside Line 1
    title_band = out_arr[y1 : y1 + int((y2 - y1) * 0.40), x1:x2]
    saffron_mask = (title_band[:, :, 0] > 210) & (title_band[:, :, 1] > 120) & (title_band[:, :, 1] < 185) & (title_band[:, :, 2] < 90)
    assert int(saffron_mask.sum()) >= 12


def _make_textured_gps_stamp_photo(
    width: int,
    height: int,
    card_box: tuple[int, int, int, int],
    mm_box: tuple[int, int, int, int],
    card_rgba: tuple[int, int, int, int],
    jpeg_quality: int = 80,
    hindi_title: bool = False,
) -> np.ndarray:
    """Helper to synthesize a realistic textured GPS Map Camera photo."""
    import os
    from PIL import ImageFont

    rng = np.random.default_rng(width * 31 + height)
    grad = np.linspace(150, 225, height, dtype=np.float32)[:, None, None]
    noise = rng.integers(-16, 17, size=(height, width, 3), dtype=np.int16)
    bg_arr = np.clip(grad + noise, 65, 246).astype(np.uint8)
    base = Image.fromarray(bg_arr, mode="RGB").convert("RGBA")

    cx1, cy1, cx2, cy2 = card_box
    mx1, my1, mx2, my2 = mm_box
    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    ov_draw = ImageDraw.Draw(overlay)
    ov_draw.rounded_rectangle(card_box, radius=max(10, int((cy2 - cy1) * 0.10)), fill=card_rgba)
    badge_h = max(24, int(round((cy2 - cy1) * 0.14)))
    badge_w = max(160, int(round(width * 0.22)))
    ov_draw.rounded_rectangle(
        (cx2 - badge_w, cy1 - badge_h - 6, cx2, cy1 - 6),
        radius=8,
        fill=(22, 26, 32, 180),
    )

    composited = Image.alpha_composite(base, overlay).convert("RGB")
    draw = ImageDraw.Draw(composited)

    draw.rectangle(mm_box, fill=(180, 214, 168))
    draw.line((mx1, (my1 + my2) // 2, mx2, my1 + (my2 - my1) // 3), fill=(70, 132, 225), width=max(4, width // 140))
    draw.ellipse(((mx1 + mx2) // 2 - 10, (my1 + my2) // 2 - 10, (mx1 + mx2) // 2 + 10, (my1 + my2) // 2 + 10), fill=(220, 45, 45))

    draw.text(
        (cx2 - badge_w + 12, cy1 - badge_h - 3),
        "GPS Map Camera",
        font=_load_font(max(12, int(round(badge_h * 0.60))), bold=True),
        fill=(255, 255, 255),
    )

    card_h = cy2 - cy1
    tx = cx1 + max(14, int(round((cx2 - cx1) * 0.03)))
    if hindi_title:
        hindi_font_path = r"C:\Windows\Fonts\Nirmala.ttc"
        t_font = (
            ImageFont.truetype(hindi_font_path, max(16, int(round(card_h * 0.13))))
            if os.path.exists(hindi_font_path)
            else _load_font(max(16, int(round(card_h * 0.13))), bold=True)
        )
        draw.text((tx, cy1 + int(card_h * 0.05)), "बारोली, मध्य प्रदेश, भारत", font=t_font, fill=(255, 255, 255))
        draw.rectangle((cx2 - 90, cy1 + int(card_h * 0.06), cx2 - 42, cy1 + int(card_h * 0.17)), fill=(255, 153, 51))
    else:
        draw.text((tx, cy1 + int(card_h * 0.06)), "Old Town, India", font=_load_font(max(16, int(round(card_h * 0.13))), bold=True), fill=(255, 255, 255))

    body_sz = max(12, int(round(card_h * 0.095)))
    draw.text((tx, cy1 + int(card_h * 0.29)), "OLD-42, Market Road, Baroli,", font=_load_font(body_sz, bold=False), fill=(242, 246, 250))
    draw.text((tx, cy1 + int(card_h * 0.44)), "Madhya Pradesh 455221, India", font=_load_font(body_sz, bold=False), fill=(242, 246, 250))
    draw.text((tx, cy1 + int(card_h * 0.63)), "Lat 22.845123° Long 76.123456°", font=_load_font(body_sz, bold=False), fill=(255, 255, 255))
    draw.text((tx, cy1 + int(card_h * 0.80)), "Wednesday, 04/11/2026 02:52 PM GMT +05:30", font=_load_font(max(11, body_sz - 1), bold=False), fill=(230, 236, 244))

    buf = io.BytesIO()
    composited.save(buf, format="JPEG", quality=jpeg_quality)
    with Image.open(io.BytesIO(buf.getvalue())) as recompressed:
        return np.array(recompressed.convert("RGB"))


def test_devanagari_reference_extracts_full_minimap_and_style() -> None:
    arr = _make_textured_gps_stamp_photo(
        width=1200,
        height=1600,
        card_box=(294, 1280, 1176, 1558),
        mm_box=(24, 1280, 274, 1558),
        card_rgba=(24, 28, 34, 165),
        jpeg_quality=85,
        hindi_title=True,
    )
    detected = detect_existing_stamp_box(arr)
    assert detected is not None
    assert abs(detected[1] - 1280) <= 2
    assert abs(detected[3] - 1558) <= 2

    minimap, style = extract_reference_card_style(arr)
    assert minimap is not None
    assert isinstance(style, ReferenceCardStyle)
    # Cached mini-map height must not be top-cropped (< 2px error vs 278px tall)
    assert abs(minimap.size[1] - (1558 - 1280)) <= 2
    assert 0.80 <= style.minimap_width_ratio <= 1.15
    assert 0.08 <= style.corner_radius_ratio <= 0.14


def test_tall_portrait_9_16_stamp_above_065h_uses_in_place_no_double_title() -> None:
    # 9:16 portrait (900x1600) with a tall stamp starting at y=960 (0.60 * H < 0.65 * H)
    arr = _make_textured_gps_stamp_photo(
        width=900,
        height=1600,
        card_box=(258, 960, 882, 1568),
        mm_box=(18, 960, 240, 1568),
        card_rgba=(20, 24, 30, 175),
        jpeg_quality=82,
        hindi_title=True,
    )
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=85)

    stamped_bytes, w, h, stamp_mode = render_stamped_image(
        image_bytes=buf.getvalue(),
        location_title="Baroli, Madhya Pradesh, India",
        address="P59q+4r, Baroli, Madhya Pradesh 455221, India",
        lat=22.845190,
        lon=76.123410,
        dt=datetime(2026, 11, 4, 14, 52, 0),
    )
    assert (w, h) == (900, 1600)
    assert stamp_mode == "in_place"

    with Image.open(io.BytesIO(stamped_bytes)) as out_img:
        out_arr = np.array(out_img)
    # Top Hindi/flag band inside 960..1070 must be wiped clean
    assert out_arr[985:1060, 792:840].max() < 95


def test_whatsapp_recompressed_targets_remain_in_place() -> None:
    cases = [
        (720, 1280, (190, 1020, 704, 1254), (16, 1020, 176, 1254)),
        (1280, 960, (272, 728, 1254, 938), (22, 728, 254, 938)),
    ]
    for w, h, card_box, mm_box in cases:
        arr = _make_textured_gps_stamp_photo(
            width=w,
            height=h,
            card_box=card_box,
            mm_box=mm_box,
            card_rgba=(22, 26, 32, 155),
            jpeg_quality=55,
            hindi_title=False,
        )
        buf = io.BytesIO()
        Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=55)
        _, _, _, stamp_mode = render_stamped_image(
            image_bytes=buf.getvalue(),
            location_title="Baroli, Madhya Pradesh, India",
            address="P59q+4r, Baroli, Madhya Pradesh 455221, India",
            lat=22.845190,
            lon=76.123410,
            dt=datetime(2026, 11, 4, 14, 52, 0),
        )
        assert stamp_mode == "in_place"


def test_seamless_edge_alignment_and_unclamped_semitransparent_tone() -> None:
    # Bright semi-transparent card (~115 brightness) must align within 1px of mini-map
    # and _sample_card_dark_color must NOT hard-clip RGB at 85.
    arr = _make_textured_gps_stamp_photo(
        width=1200,
        height=900,
        card_box=(260, 680, 1174, 876),
        mm_box=(24, 680, 240, 876),
        card_rgba=(18, 22, 28, 132),
        jpeg_quality=90,
        hindi_title=False,
    )
    detected = detect_existing_stamp_box(arr)
    assert detected is not None
    x1, y1, x2, y2 = detected
    assert abs(y1 - 680) <= 1
    assert abs(y2 - 876) <= 1

    sampled_rgb = _sample_card_dark_color(arr, detected)
    assert max(sampled_rgb) > 85

    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=92)
    stamped_bytes, _, _, stamp_mode = render_stamped_image(
        image_bytes=buf.getvalue(),
        location_title="Baroli, Madhya Pradesh, India",
        address="P59q+4r, Baroli, Madhya Pradesh 455221, India",
        lat=22.845190,
        lon=76.123410,
        dt=datetime(2026, 11, 4, 14, 52, 0),
    )
    assert stamp_mode == "in_place"
    with Image.open(io.BytesIO(stamped_bytes)) as out_img:
        out_arr = np.array(out_img)
    # Original semi-transparent card tone and quiet pixels preserved untouched (no new box)
    quiet_patch = out_arr[690:725, 1040:1145]
    orig_quiet_patch = arr[690:725, 1040:1145]
    assert float(quiet_patch.mean()) > 85.0
    assert abs(float(quiet_patch.mean()) - float(orig_quiet_patch.mean())) < 5.0
    assert np.abs(quiet_patch.astype(np.int16) - orig_quiet_patch.astype(np.int16)).mean() < 4.0


def test_pure_in_place_preserves_card_borders_and_erases_5line_devanagari(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify _draw_aa_rounded_card is bypassed in in_place mode, outer borders/corners
    remain intact, and 5-line Devanagari + flag headers are cleanly inpainted on both
    portrait (1200x1600) and landscape (1600x1200) photos.
    """
    import app.image_stamp as stamp_mod

    draw_calls: list[tuple[int, int, int, int]] = []

    def fail_if_called(*args: object, **kwargs: object) -> None:
        draw_calls.append((0, 0, 0, 0))
        raise AssertionError("_draw_aa_rounded_card must NOT be called in in_place mode")

    monkeypatch.setattr(stamp_mod, "_draw_aa_rounded_card", fail_if_called)

    configs = [
        # Portrait 1200x1600 with 5-line Hindi + flag card
        (1200, 1600, (294, 1280, 1176, 1558), (24, 1280, 274, 1558), True),
        # Landscape 1600x1200 with 5-line Hindi + flag card
        (1600, 1200, (330, 910, 1570, 1172), (30, 910, 298, 1172), True),
    ]

    for w, h, card_box, mm_box, hindi in configs:
        arr = _make_textured_gps_stamp_photo(
            width=w,
            height=h,
            card_box=card_box,
            mm_box=mm_box,
            card_rgba=(22, 26, 32, 160),
            jpeg_quality=85,
            hindi_title=hindi,
        )
        buf = io.BytesIO()
        Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=92)
        raw_bytes = buf.getvalue()
        with Image.open(io.BytesIO(raw_bytes)) as src_img:
            orig_arr = np.array(src_img)

        stamped_bytes, out_w, out_h, stamp_mode = render_stamped_image(
            image_bytes=raw_bytes,
            location_title="Baroli, Madhya Pradesh, India",
            address="P59q+4r, Baroli, Madhya Pradesh 455221, India",
            lat=22.845190,
            lon=76.123410,
            dt=datetime(2026, 11, 4, 14, 52, 0),
            show_india_flag=True,
        )
        assert (out_w, out_h) == (w, h)
        assert stamp_mode == "in_place"
        assert draw_calls == []

        with Image.open(io.BytesIO(stamped_bytes)) as out_img:
            out_arr = np.array(out_img)

        cx1, cy1, cx2, cy2 = card_box
        card_h = cy2 - cy1

        # Outer 2px card borders & rounded corners must remain virtually unchanged
        top_border_diff = np.abs(orig_arr[cy1 : cy1 + 2, cx1 + 12 : cx2 - 12].astype(np.int16) - out_arr[cy1 : cy1 + 2, cx1 + 12 : cx2 - 12].astype(np.int16)).mean()
        bot_border_diff = np.abs(orig_arr[cy2 - 2 : cy2, cx1 + 12 : cx2 - 12].astype(np.int16) - out_arr[cy2 - 2 : cy2, cx1 + 12 : cx2 - 12].astype(np.int16)).mean()
        right_corner_diff = np.abs(orig_arr[cy1 : cy1 + 12, cx2 - 12 : cx2].astype(np.int16) - out_arr[cy1 : cy1 + 12, cx2 - 12 : cx2].astype(np.int16)).mean()
        assert top_border_diff < 3.0
        assert bot_border_diff < 3.0
        assert right_corner_diff < 3.0

        # Quiet card background away from text must preserve original texture/tone
        quiet_y1 = cy1 + int(card_h * 0.48)
        quiet_y2 = cy1 + int(card_h * 0.60)
        quiet_diff = np.abs(orig_arr[quiet_y1:quiet_y2, cx2 - 130 : cx2 - 25].astype(np.int16) - out_arr[quiet_y1:quiet_y2, cx2 - 130 : cx2 - 25].astype(np.int16)).mean()
        assert quiet_diff < 3.5

        # Old top-row Hindi flag spot (cx2-90..cx2-42, cy1+0.06*H..cy1+0.17*H) must be wiped clean
        old_flag_spot = out_arr[cy1 + int(card_h * 0.06) : cy1 + int(card_h * 0.17), cx2 - 90 : cx2 - 42]
        assert int((old_flag_spot[:, :, 0] > 200).sum()) == 0


def test_stale_exif_gps_subtags_and_offset_time_stripped() -> None:
    stale_exif = {
        "0th": {piexif.ImageIFD.Orientation: 6},
        "Exif": {
            piexif.ExifIFD.DateTimeOriginal: b"2020:01:01 01:02:03",
            piexif.ExifIFD.SubSecTimeOriginal: b"999",
            0x9011: b"-08:00",  # OffsetTimeOriginal
        },
        "GPS": {
            piexif.GPSIFD.GPSLatitudeRef: b"S",
            piexif.GPSIFD.GPSLatitude: ((33, 1), (52, 1), (0, 1)),
            piexif.GPSIFD.GPSLongitudeRef: b"W",
            piexif.GPSIFD.GPSLongitude: ((151, 1), (12, 1), (0, 1)),
            piexif.GPSIFD.GPSAltitude: (500, 1),
            piexif.GPSIFD.GPSTimeStamp: ((1, 1), (2, 1), (3, 1)),
            piexif.GPSIFD.GPSDateStamp: b"2020:01:01",
        },
        "1st": {},
        "thumbnail": None,
    }
    src_jpeg = _make_jpeg_bytes((640, 480), exif_bytes=piexif.dump(stale_exif))
    updated_exif = build_updated_exif_bytes(
        original_bytes=src_jpeg,
        lat=22.845190,
        lon=76.123410,
        dt=datetime(2026, 12, 17, 14, 30, 0),
        width=480,
        height=640,
        reset_orientation=True,
    )
    parsed = piexif.load(updated_exif)
    assert parsed["0th"][piexif.ImageIFD.Orientation] == 1
    assert piexif.GPSIFD.GPSAltitude not in parsed["GPS"]
    assert piexif.GPSIFD.GPSTimeStamp not in parsed["GPS"]
    assert piexif.GPSIFD.GPSDateStamp not in parsed["GPS"]
    assert piexif.ExifIFD.SubSecTimeOriginal not in parsed["Exif"]
    assert 0x9011 not in parsed["Exif"]
    assert parsed["GPS"][piexif.GPSIFD.GPSLatitudeRef] == b"N"
    assert parsed["GPS"][piexif.GPSIFD.GPSLongitudeRef] == b"E"


def test_ocr_excludes_dashboard_buttons_above_badge_and_minimap_google() -> None:
    width, height = 1000, 800
    img = Image.new("RGB", (width, height), (140, 175, 210))
    draw = ImageDraw.Draw(img)

    # Dashboard / panel button labels sitting inside bottom 45% ABOVE 'GPS Map Camera' badge
    draw.rectangle((60, 470, 560, 540), fill=(35, 42, 52))
    draw.text((80, 490), "DOWN MODE", font=_load_font(22, bold=True), fill=(255, 255, 255))
    draw.text((260, 490), "SET UP", font=_load_font(22, bold=True), fill=(255, 255, 255))
    draw.text((400, 490), "SET JP", font=_load_font(22, bold=True), fill=(255, 255, 255))

    # Left mini-map with 'Google' label inside
    draw.rectangle((20, 612, 210, 782), fill=(190, 220, 175))
    draw.line((20, 690, 210, 660), fill=(70, 130, 220), width=6)
    draw.text((34, 745), "Google", font=_load_font(18, bold=True), fill=(40, 40, 40))

    # Top-right 'GPS Map Camera' badge above main text card
    draw.rectangle((740, 576, 980, 606), fill=(20, 24, 30))
    draw.text((755, 582), "GPS Map Camera", font=_load_font(16, bold=True), fill=(255, 255, 255))

    # Right-side GPS Map Camera card
    draw.rectangle((226, 612, 980, 782), fill=(18, 22, 28))
    draw.text((246, 624), "Baroli, Madhya Pradesh, India", font=_load_font(24, bold=True), fill=(255, 255, 255))
    draw.text((246, 662), "P59q+4r, Baroli, Madhya Pradesh 455221", font=_load_font(18, bold=False), fill=(240, 244, 248))
    draw.text((246, 704), "Lat 22.845123 Long 76.123456", font=_load_font(18, bold=False), fill=(255, 255, 255))
    draw.text((246, 738), "Wednesday, 04/11/2026 02:52 PM GMT +05:30", font=_load_font(16, bold=False), fill=(225, 232, 240))

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    ocr_res = extract_stamp_from_image(buf.getvalue())

    assert ocr_res.ocr_status == "ok"
    combined = f"{ocr_res.extracted_title} {ocr_res.extracted_address}".upper()
    for forbidden in ("DOWN", "MODE", "SET", "UP", "JP", "GOOGLE"):
        assert forbidden not in combined

    assert "Baroli" in ocr_res.extracted_title
    assert "455221" in ocr_res.extracted_address
    assert ocr_res.ocr_lat == pytest.approx(22.845123, abs=1e-4)
    assert ocr_res.ocr_lon == pytest.approx(76.123456, abs=1e-4)


def test_is_garbled_location_text_detects_devanagari_fallback_garbage() -> None:
    assert _is_garbled_location_text("f, 455221, HR") is True
    assert _is_garbled_location_text("1, 455221, R") is True
    assert _is_garbled_location_text("Baroli, Madhya Pradesh, India") is False
    assert _is_garbled_location_text("P59q+4r, Baroli, Madhya Pradesh 455221, India") is False


def test_hindi_reference_clears_garbled_text_with_warning_and_keeps_coords() -> None:
    import os
    from PIL import ImageFont

    # 1. Direct parser check with exact ch_PP-OCR garbled Devanagari fallback string
    parsed = parse_gps_stamp_lines(
        [
            "GPS Map Camera",
            "f, 455221, HR",
            "Lat 22.715681° Long 76.186075°",
            "Wednesday, 04/11/2026 02:52 PM GMT +05:30",
        ]
    )
    assert parsed.extracted_title == ""
    assert parsed.extracted_address == ""
    assert parsed.ocr_warning != ""
    assert parsed.ocr_lat == pytest.approx(22.715681, abs=1e-6)
    assert parsed.ocr_lon == pytest.approx(76.186075, abs=1e-6)

    # 2. Full image extraction + /api/inspect-reference on Devanagari-titled reference photo
    width, height = 1000, 800
    img = Image.new("RGB", (width, height), (180, 195, 210))
    draw = ImageDraw.Draw(img)
    draw.rectangle((20, 600, 210, 780), fill=(185, 218, 172))
    draw.rectangle((740, 566, 980, 596), fill=(20, 24, 30))
    draw.text((755, 572), "GPS Map Camera", font=_load_font(16, bold=True), fill=(255, 255, 255))
    draw.rectangle((226, 600, 980, 780), fill=(20, 24, 30))

    hindi_font_path = r"C:\Windows\Fonts\Nirmala.ttc"
    hindi_t = ImageFont.truetype(hindi_font_path, 24) if os.path.exists(hindi_font_path) else _load_font(24, bold=True)
    hindi_a = ImageFont.truetype(hindi_font_path, 17) if os.path.exists(hindi_font_path) else _load_font(17, bold=False)
    draw.text((246, 610), "बारोली, मध्य प्रदेश, भारत", font=hindi_t, fill=(255, 255, 255))
    draw.text((246, 646), "नेमावर मार्ग, बारोली, मध्य प्रदेश 455221, भारत", font=hindi_a, fill=(240, 244, 248))
    draw.text((246, 704), "Lat 22.715681 Long 76.186075", font=_load_font(18, bold=False), fill=(255, 255, 255))
    draw.text((246, 738), "Wednesday, 04/11/2026 02:52 PM GMT +05:30", font=_load_font(16, bold=False), fill=(225, 232, 240))

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    ref_bytes = buf.getvalue()

    ocr_res = extract_stamp_from_image(ref_bytes)
    assert ocr_res.ocr_status == "ok"
    assert ocr_res.ocr_lat == pytest.approx(22.715681, abs=1e-4)
    assert ocr_res.ocr_lon == pytest.approx(76.186075, abs=1e-4)
    # Must either preserve genuine Devanagari or clear garbled text with warning (never garbage!)
    if ocr_res.ocr_warning:
        assert ocr_res.extracted_title == ""
        assert ocr_res.extracted_address == ""
    else:
        assert not _is_garbled_location_text(ocr_res.extracted_title)
        assert not _is_garbled_location_text(ocr_res.extracted_address)

    client = TestClient(app)
    res = client.post(
        "/api/inspect-reference",
        files={"reference_photo": ("hindi_ref.jpg", ref_bytes, "image/jpeg")},
    )
    assert res.status_code == 200
    payload = res.json()
    assert payload["ocr_lat"] == pytest.approx(22.715681, abs=1e-4)
    assert payload["ocr_lon"] == pytest.approx(76.186075, abs=1e-4)
    assert "ocr_warning" in payload


def test_devanagari_easyocr_fallback_invoked_on_warning_and_preserves_coords(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.ocr_utils as ocr_mod
    from app.ocr_utils import OcrTextBox

    # 1. English reference image must NEVER invoke the Devanagari fallback reader
    called_for_english = False

    def fail_if_called_on_english() -> tuple[object, None]:
        nonlocal called_for_english
        called_for_english = True
        return None, None

    monkeypatch.setattr(ocr_mod, "_get_devanagari_ocr_reader", fail_if_called_on_english)
    eng_bytes = _make_synthetic_gps_map_camera_image(
        title="Baroli, Madhya Pradesh, India",
        address="P59q+4r, Baroli, Madhya Pradesh 455221",
        lat_str="Lat 22.845123 Long 76.123456",
    )
    eng_res = extract_stamp_from_image(eng_bytes)
    assert eng_res.ocr_status == "ok"
    assert eng_res.ocr_warning == ""
    assert called_for_english is False

    # 2. When RapidOCR triggers ocr_warning on garbled Hindi text, mocked EasyOCR reader runs
    #    on the filtered card interior crop, clears ocr_warning, and keeps RapidOCR Lat/Long.
    garbled_rapid_boxes = [
        OcrTextBox(x1=755, y1=572, x2=960, y2=595, text="GPS Map Camera"),
        OcrTextBox(x1=80, y1=490, x2=220, y2=515, text="DOWN MODE"),
        OcrTextBox(x1=34, y1=745, x2=110, y2=770, text="Google"),
        OcrTextBox(x1=246, y1=612, x2=540, y2=638, text="f, 455221, HR"),
        OcrTextBox(x1=246, y1=704, x2=620, y2=728, text="Lat 22.715681 Long 76.186075"),
        OcrTextBox(x1=246, y1=738, x2=690, y2=762, text="Wednesday, 04/11/2026 02:52 PM GMT +05:30"),
    ]
    monkeypatch.setattr(
        ocr_mod,
        "run_bottom_crop_ocr",
        lambda rgb_arr, crop_ratio=0.45: ("ok", garbled_rapid_boxes, ""),
    )

    class FakeEasyOcrReader:
        def __init__(self) -> None:
            self.crop_shapes: list[tuple[int, ...]] = []

        def readtext(self, card_crop: np.ndarray, detail: int = 1) -> list[tuple[list[list[int]], str, float]]:
            self.crop_shapes.append(card_crop.shape)
            assert detail == 1
            # Coordinates relative to filtered card crop
            return [
                ([[10, 10], [420, 10], [420, 40], [10, 40]], "बारोली, मध्य प्रदेश, भारत 🇮🇳", 0.96),
                ([[10, 50], [580, 50], [580, 80], [10, 80]], "नेमावर मार्ग, बारोली, मध्य प्रदेश 455221, भारत", 0.95),
                ([[10, 96], [460, 96], [460, 122], [10, 122]], "Lat 22.715681 Long 76.186075", 0.98),
                ([[10, 132], [520, 132], [520, 156], [10, 156]], "Wednesday, 04/11/2026 02:52 PM GMT +05:30", 0.97),
            ]

    fake_reader = FakeEasyOcrReader()
    monkeypatch.setattr(ocr_mod, "_get_devanagari_ocr_reader", lambda: (fake_reader, None))

    hindi_ref_bytes = _make_jpeg_bytes((1000, 800))
    hindi_res = extract_stamp_from_image(hindi_ref_bytes)

    assert len(fake_reader.crop_shapes) == 1
    crop_h, crop_w, _ = fake_reader.crop_shapes[0]
    assert crop_h < 220 and crop_w <= 800  # Strictly cropped to card interior (not full image)
    assert hindi_res.ocr_status == "ok"
    assert hindi_res.ocr_warning == ""
    assert hindi_res.extracted_title == "बारोली, मध्य प्रदेश, भारत"
    assert hindi_res.extracted_address == "नेमावर मार्ग, बारोली, मध्य प्रदेश 455221, भारत"
    assert hindi_res.ocr_lat == pytest.approx(22.715681, abs=1e-6)
    assert hindi_res.ocr_lon == pytest.approx(76.186075, abs=1e-6)


def test_normalize_devanagari_digits_and_hindi_weekday_formatting() -> None:
    assert (
        _normalize_devanagari_digits("नेमावर मार्ग, बारोली, मध्य प्रदेश ४५५२२१, भारत")
        == "नेमावर मार्ग, बारोली, मध्य प्रदेश 455221, भारत"
    )
    assert (
        _normalize_devanagari_digits("०१२३४५६७८९ , पिन")
        == "0123456789, पिन"
    )

    # Thursday 2026-12-17 16:23 -> गुरुवार with ASCII date/time digits
    hindi_dt = format_stamp_datetime(
        datetime(2026, 12, 17, 16, 23, 0),
        "GMT +05:30",
        hindi_weekday=True,
    )
    assert hindi_dt == "गुरुवार, 17/12/2026 04:23 PM GMT +05:30"


def test_harfbuzz_shapes_devanagari_conjuncts_and_renders_cleanly() -> None:
    arr = _make_textured_gps_stamp_photo(
        width=1200,
        height=900,
        card_box=(260, 680, 1174, 876),
        mm_box=(24, 680, 240, 876),
        card_rgba=(22, 26, 32, 165),
        jpeg_quality=88,
        hindi_title=True,
    )
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=92)

    stamped_bytes, w, h, stamp_mode = render_stamped_image(
        image_bytes=buf.getvalue(),
        location_title="बारोली, मध्य प्रदेश, भारत",
        address="नेमावर मार्ग, बारोली, मध्य प्रदेश 455221, भारत",
        lat=22.715681,
        lon=76.186075,
        dt=datetime(2026, 12, 17, 16, 23, 0),
        timezone_label="GMT +05:30",
        show_india_flag=True,
    )
    assert (w, h) == (1200, 900)
    assert stamp_mode == "in_place"

    with Image.open(io.BytesIO(stamped_bytes)) as out_img:
        out_arr = np.array(out_img)

    # Verify crisp white Devanagari text strokes rendered inside card Line 1-2
    text_region = out_arr[690:790, 280:950]
    assert int((text_region.mean(axis=2) > 220).sum()) > 250


def test_indian_flag_icon_supersampled_tricolor_chakra_and_rounded_corners() -> None:
    from app.image_stamp import _draw_indian_flag_icon

    flag_w, flag_h = 36, 24
    canvas = Image.new("RGBA", (flag_w, flag_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    _draw_indian_flag_icon(draw, x=0, y_center=flag_h // 2, flag_w=flag_w, flag_h=flag_h)

    arr = np.array(canvas)
    assert arr.shape == (flag_h, flag_w, 4)

    # Rounded corners stay transparent while center interior is opaque
    assert int(arr[0, 0, 3]) < 128
    assert int(arr[0, flag_w - 1, 3]) < 128
    assert int(arr[flag_h - 1, 0, 3]) < 128
    assert int(arr[flag_h // 2, flag_w // 2, 3]) == 255

    # Zero harsh dark/grey outer border along top saffron edge (first opaque pixel stays saffron)
    top_opaque_y = next(y for y in range(flag_h) if int(arr[y, flag_w // 2, 3]) > 180)
    top_mid = arr[top_opaque_y, flag_w // 2]
    assert top_mid[0] > 180 and top_mid[2] < 110 and top_mid[3] > 180

    # Saffron top band, white middle band with navy Ashoka Chakra, green bottom band
    top_band = arr[: flag_h // 3, :, :]
    mid_band = arr[flag_h // 3 : (2 * flag_h) // 3, :, :]
    bot_band = arr[(2 * flag_h) // 3 :, :, :]

    assert int(((top_band[:, :, 0] > 200) & (top_band[:, :, 1] > 115) & (top_band[:, :, 2] < 90) & (top_band[:, :, 3] > 200)).sum()) > 50
    assert int(((mid_band[:, :, 0] > 200) & (mid_band[:, :, 1] > 200) & (mid_band[:, :, 2] > 200) & (mid_band[:, :, 3] > 200)).sum()) > 30
    assert int(((mid_band[:, :, 2] > mid_band[:, :, 0] + 25) & (mid_band[:, :, 2] > mid_band[:, :, 1] + 25) & (mid_band[:, :, 3] > 200)).sum()) >= 6
    assert int(((bot_band[:, :, 1] > 100) & (bot_band[:, :, 0] < 60) & (bot_band[:, :, 2] < 60) & (bot_band[:, :, 3] > 200)).sum()) > 50
