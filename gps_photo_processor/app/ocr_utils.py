"""Local OCR auto-extraction for GPS Map Camera reference photos."""

from __future__ import annotations

import io
import re
import threading
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

from .exif_utils import validate_coordinates

_OCR_LOCK = threading.Lock()
_OCR_ENGINE: Any = None
_OCR_INIT_ERROR: str | None = None
_OCR_INITIALIZED = False

_DEVANAGARI_OCR_LOCK = threading.Lock()
_DEVANAGARI_OCR_READER: Any = None
_DEVANAGARI_OCR_INIT_ERROR: str | None = None
_DEVANAGARI_OCR_INITIALIZED = False

_LAT_RE = re.compile(
    r"(?:lat(?:itude)?)\s*[:=]?\s*([+-]?\d{1,2}(?:\.\d+)?)\s*°?\s*([NS])?",
    re.IGNORECASE,
)
_LON_RE = re.compile(
    r"(?:lon(?:g(?:itude)?)?)\s*[:=]?\s*([+-]?\d{1,3}(?:\.\d+)?)\s*°?\s*([EW])?",
    re.IGNORECASE,
)
_DATE_LINE_RE = re.compile(
    r"(?:\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b|\b\d{4}[/-]\d{1,2}[/-]\d{1,2}\b|\bGMT\b|\bUTC\b|\b(?:AM|PM)\b)",
    re.IGNORECASE,
)
_BADGE_NOISE_RE = re.compile(
    r"^(?:gps\s*map\s*camera|google|maps?|map\s*data|powered\s*by.*)$",
    re.IGNORECASE,
)
_STAMP_BADGE_RE = re.compile(
    r"gps\s*map\s*camera",
    re.IGNORECASE,
)
_EDGE_PUNCT_CHARS = " |-_:;,.•~`'\"/\\"
_DEVANAGARI_DIGITS_TRANS = str.maketrans("०१२३४५६७८९", "0123456789")


def _normalize_devanagari_digits(text: str) -> str:
    """Convert Devanagari numerals (०-९) to ASCII digits (0-9) and tidy comma spacing."""
    translated = (text or "").translate(_DEVANAGARI_DIGITS_TRANS)
    translated = re.sub(r"\s+,", ",", translated)
    translated = re.sub(r",([^\s])", r", \1", translated)
    return " ".join(translated.split()).strip()


@dataclass(frozen=True)
class OcrTextBox:
    """Single OCR-detected text region in full oriented image coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float
    text: str


@dataclass(frozen=True)
class OcrExtractionResult:
    """Structured fields parsed from the bottom stamp area of a reference photo."""

    ocr_status: str  # "ok" | "unavailable" | "failed"
    extracted_title: str = ""
    extracted_address: str = ""
    ocr_lat: float | None = None
    ocr_lon: float | None = None
    raw_lines: tuple[str, ...] = ()
    error: str = ""
    ocr_warning: str = ""


_DEVANAGARI_OCR_WARNING = (
    "Devanagari / non-English stamp text could not be read reliably by default OCR. "
    "Please enter Title and Address manually."
)


def _get_ocr_engine() -> tuple[Any, str | None]:
    """Lazily initialize RapidOCR once in a thread-safe singleton."""
    global _OCR_ENGINE, _OCR_INIT_ERROR, _OCR_INITIALIZED
    if _OCR_INITIALIZED:
        return _OCR_ENGINE, _OCR_INIT_ERROR

    with _OCR_LOCK:
        if _OCR_INITIALIZED:
            return _OCR_ENGINE, _OCR_INIT_ERROR
        try:
            from rapidocr_onnxruntime import RapidOCR

            _OCR_ENGINE = RapidOCR()
            _OCR_INIT_ERROR = None
        except Exception as exc:  # pragma: no cover - depends on optional wheel state
            _OCR_ENGINE = None
            _OCR_INIT_ERROR = str(exc)
        finally:
            _OCR_INITIALIZED = True

    return _OCR_ENGINE, _OCR_INIT_ERROR


def _get_devanagari_ocr_reader() -> tuple[Any, str | None]:
    """Lazily initialize EasyOCR(['hi', 'en'], gpu=False) once inside a thread lock."""
    global _DEVANAGARI_OCR_READER, _DEVANAGARI_OCR_INIT_ERROR, _DEVANAGARI_OCR_INITIALIZED
    if _DEVANAGARI_OCR_INITIALIZED:
        return _DEVANAGARI_OCR_READER, _DEVANAGARI_OCR_INIT_ERROR

    with _DEVANAGARI_OCR_LOCK:
        if _DEVANAGARI_OCR_INITIALIZED:
            return _DEVANAGARI_OCR_READER, _DEVANAGARI_OCR_INIT_ERROR
        try:
            import easyocr  # type: ignore[import-not-found]

            _DEVANAGARI_OCR_READER = easyocr.Reader(["hi", "en"], gpu=False)
            _DEVANAGARI_OCR_INIT_ERROR = None
        except Exception as exc:  # pragma: no cover - optional dependency
            _DEVANAGARI_OCR_READER = None
            _DEVANAGARI_OCR_INIT_ERROR = str(exc)
        finally:
            _DEVANAGARI_OCR_INITIALIZED = True

    return _DEVANAGARI_OCR_READER, _DEVANAGARI_OCR_INIT_ERROR


def _parse_coord_match(match: re.Match[str], is_lat: bool) -> float | None:
    try:
        value = float(match.group(1))
    except (TypeError, ValueError):
        return None
    hemisphere = (match.group(2) or "").upper()
    if hemisphere in ("S", "W") and value > 0:
        value = -value
    if is_lat and not (-90.0 <= value <= 90.0):
        return None
    if not is_lat and not (-180.0 <= value <= 180.0):
        return None
    return value


def _group_ocr_boxes_into_lines(raw_result: list[Any]) -> list[str]:
    """Group OCR boxes sharing a visual horizontal row into clean ordered lines."""
    items: list[tuple[float, float, float, str]] = []
    for entry in raw_result:
        if not entry or len(entry) < 2:
            continue
        box = entry[0]
        text = str(entry[1] or "").strip()
        if not text:
            continue
        ys = [float(pt[1]) for pt in box]
        xs = [float(pt[0]) for pt in box]
        y_mid = (min(ys) + max(ys)) / 2.0
        box_h = max(8.0, max(ys) - min(ys))
        items.append((y_mid, min(xs), box_h, text))

    if not items:
        return []

    items.sort(key=lambda item: (item[0], item[1]))
    rows: list[list[tuple[float, float, float, str]]] = []
    for item in items:
        if not rows:
            rows.append([item])
            continue
        prev_row = rows[-1]
        avg_y = sum(r[0] for r in prev_row) / len(prev_row)
        avg_h = sum(r[2] for r in prev_row) / len(prev_row)
        if abs(item[0] - avg_y) <= max(10.0, avg_h * 0.65):
            prev_row.append(item)
        else:
            rows.append([item])

    lines: list[str] = []
    for row in rows:
        row.sort(key=lambda r: r[1])
        joined = " ".join(r[3] for r in row).strip()
        if joined:
            lines.append(joined)
    return lines


def _clean_ocr_header_text(text: str) -> str:
    """Strip stray edge punctuation and 1-2 char non-alphanumeric OCR artifacts."""
    tokens = []
    for tok in (text or "").split():
        # Keep tokens that contain at least one letter/digit (preserving e.g. 42, MP, St),
        # or drop isolated 1-2 char symbol/punctuation noise like '|', '-', '..'.
        has_alnum = any(ch.isalnum() for ch in tok)
        if not has_alnum and len(tok) <= 2:
            continue
        if has_alnum:
            tokens.append(tok)
    joined = " ".join(tokens).strip(_EDGE_PUNCT_CHARS).strip()
    return " ".join(joined.split())


def _is_garbled_location_text(text: str) -> bool:
    """Return True when parsed OCR text looks like garbled Devanagari fallback from ch_PP-OCR."""
    cleaned = " ".join((text or "").split()).strip()
    if not cleaned:
        return True

    # Genuine Devanagari text is not produced by ch_PP-OCR; allow if present.
    devanagari_chars = sum(1 for ch in cleaned if "\u0900" <= ch <= "\u097f")
    if devanagari_chars >= 3:
        return False

    # CJK characters inside an English/Indian GPS stamp indicate ch_PP-OCR misread Devanagari.
    if any("\u4e00" <= ch <= "\u9fff" for ch in cleaned):
        return True

    alpha_words = re.findall(r"[A-Za-z]+", cleaned)
    long_alpha_words = [w for w in alpha_words if len(w) >= 4]
    if not long_alpha_words:
        return True

    tokens = [
        tok.strip(_EDGE_PUNCT_CHARS)
        for tok in cleaned.split()
        if tok.strip(_EDGE_PUNCT_CHARS)
    ]
    if tokens:
        short_or_digit = sum(1 for tok in tokens if len(tok) <= 2 or tok.isdigit())
        if (short_or_digit / len(tokens)) >= 0.70 and len(long_alpha_words) < 2:
            return True

    return False


def parse_gps_stamp_lines(lines: list[str]) -> OcrExtractionResult:
    """Parse location title, full address, and fallback Lat/Long from OCR text lines."""
    cleaned_lines = [
        _normalize_devanagari_digits(line)
        for line in lines
        if line and line.strip()
    ]
    ocr_lat: float | None = None
    ocr_lon: float | None = None
    coord_line_idx: int | None = None
    date_line_idx: int | None = None

    for idx, line in enumerate(cleaned_lines):
        if _BADGE_NOISE_RE.match(line):
            continue
        lat_match = _LAT_RE.search(line)
        lon_match = _LON_RE.search(line)
        if lat_match and ocr_lat is None:
            ocr_lat = _parse_coord_match(lat_match, is_lat=True)
        if lon_match and ocr_lon is None:
            ocr_lon = _parse_coord_match(lon_match, is_lat=False)
        if (lat_match or lon_match) and coord_line_idx is None:
            coord_line_idx = idx
        if date_line_idx is None and _DATE_LINE_RE.search(line):
            date_line_idx = idx

    if ocr_lat is not None and ocr_lon is not None:
        try:
            ocr_lat, ocr_lon = validate_coordinates(ocr_lat, ocr_lon)
        except ValueError:
            ocr_lat, ocr_lon = None, None

    # Text before coordinate/date lines belongs to Location Title and Full Address.
    cutoff = len(cleaned_lines)
    if coord_line_idx is not None:
        cutoff = min(cutoff, coord_line_idx)
    if date_line_idx is not None:
        cutoff = min(cutoff, date_line_idx)

    header_lines: list[str] = []
    for line in cleaned_lines[:cutoff]:
        if _BADGE_NOISE_RE.match(line):
            continue
        cleaned = _clean_ocr_header_text(line)
        if len(cleaned) >= 3 and sum(ch.isalnum() for ch in cleaned) >= 2:
            header_lines.append(cleaned)

    extracted_title = ""
    extracted_address = ""
    if len(header_lines) == 1:
        extracted_title = _normalize_devanagari_digits(header_lines[0])
        extracted_address = extracted_title
    elif len(header_lines) >= 2:
        extracted_title = _normalize_devanagari_digits(header_lines[0])
        extracted_address = _normalize_devanagari_digits(
            _clean_ocr_header_text(" ".join(header_lines[1:]))
        )

    ocr_warning = ""
    if (extracted_title and _is_garbled_location_text(extracted_title)) or (
        extracted_address and _is_garbled_location_text(extracted_address)
    ):
        extracted_title = ""
        extracted_address = ""
        ocr_warning = _DEVANAGARI_OCR_WARNING
    elif not extracted_title and not extracted_address and (
        ocr_lat is not None or ocr_lon is not None or date_line_idx is not None
    ):
        ocr_warning = _DEVANAGARI_OCR_WARNING

    return OcrExtractionResult(
        ocr_status="ok",
        extracted_title=extracted_title,
        extracted_address=extracted_address,
        ocr_lat=ocr_lat,
        ocr_lon=ocr_lon,
        raw_lines=tuple(cleaned_lines),
        ocr_warning=ocr_warning,
    )


def run_bottom_crop_ocr(
    cv_rgb_img: np.ndarray, crop_ratio: float = 0.45
) -> tuple[str, list[OcrTextBox], str]:
    """Run RapidOCR on the bottom region of an oriented RGB image.

    Returns (status, boxes_in_full_image_coords, error_message) where status is
    'ok', 'unavailable', or 'failed'.
    """
    engine, init_err = _get_ocr_engine()
    if engine is None:
        return "unavailable", [], init_err or "OCR engine is not installed."

    try:
        height, width = cv_rgb_img.shape[:2]
        crop_top = max(0, int(round(height * (1.0 - crop_ratio))))
        crop_arr = cv_rgb_img[crop_top:height, 0:width]
        if crop_arr.size == 0:
            return "ok", [], ""

        scale = 1.0
        if crop_arr.shape[1] < 1400:
            scale = min(2.5, 1400.0 / max(1, crop_arr.shape[1]))
            crop_arr = cv2.resize(
                crop_arr,
                (0, 0),
                fx=scale,
                fy=scale,
                interpolation=cv2.INTER_CUBIC,
            )

        bgr_crop = cv2.cvtColor(crop_arr, cv2.COLOR_RGB2BGR)
        with _OCR_LOCK:
            result, _ = engine(bgr_crop)
        if not result:
            return "ok", [], ""

        boxes: list[OcrTextBox] = []
        for entry in result:
            if not entry or len(entry) < 2:
                continue
            pts = entry[0]
            text = str(entry[1] or "").strip()
            xs = [float(pt[0]) / scale for pt in pts]
            ys = [crop_top + (float(pt[1]) / scale) for pt in pts]
            boxes.append(
                OcrTextBox(
                    x1=min(xs),
                    y1=min(ys),
                    x2=max(xs),
                    y2=max(ys),
                    text=text,
                )
            )
        return "ok", boxes, ""
    except Exception as exc:
        return "failed", [], str(exc)


def _filter_in_card_ocr_boxes(
    boxes: list[OcrTextBox], img_width: int, img_height: int
) -> list[OcrTextBox]:
    """Keep only OCR boxes inside the GPS Map Camera card, removing dashboard/map noise."""
    non_empty = [b for b in boxes if b.text]
    if not non_empty:
        return []

    # 1. Locate 'GPS Map Camera' badge box first and enforce hard top cutoff.
    badge_boxes = [
        b
        for b in non_empty
        if _STAMP_BADGE_RE.search(b.text) and b.y2 < (img_height * 0.90)
    ]
    badge_bottom = max((b.y2 for b in badge_boxes), default=0.0)

    below_badge: list[OcrTextBox] = []
    for b in non_empty:
        if _BADGE_NOISE_RE.match(b.text):
            continue
        y_mid = (b.y1 + b.y2) * 0.5
        if badge_bottom > 0.0 and y_mid < (badge_bottom - 2.0):
            continue
        below_badge.append(b)

    if not below_badge:
        return []

    # 2. Enforce hard left cutoff when card text sits to the right of a left mini-map.
    anchor_boxes = [
        b
        for b in below_badge
        if _LAT_RE.search(b.text) or _LON_RE.search(b.text) or _DATE_LINE_RE.search(b.text)
    ]
    if anchor_boxes:
        card_starts_right = min(b.x1 for b in anchor_boxes) >= (img_width * 0.20)
    else:
        sorted_x1 = sorted(b.x1 for b in below_badge)
        card_starts_right = sorted_x1[len(sorted_x1) // 2] >= (img_width * 0.22)

    if card_starts_right:
        below_badge = [
            b
            for b in below_badge
            if ((b.x1 + b.x2) * 0.5) >= (img_width * 0.25)
        ]

    return below_badge


_EMOJI_NOISE_RE = re.compile(
    r"[\U0001F000-\U0001FAFF\u2600-\u27BF]+|\[IN\]",
    re.IGNORECASE,
)


def _strip_emoji_and_edge_noise(text: str) -> str:
    """Remove stray flag/emoji symbols and leading/trailing punctuation artifacts."""
    without_emoji = _EMOJI_NOISE_RE.sub(" ", text or "")
    return _clean_ocr_header_text(without_emoji)


def _compute_card_interior_crop(
    boxes: list[OcrTextBox],
    in_card_boxes: list[OcrTextBox],
    img_width: int,
    img_height: int,
) -> tuple[int, int, int, int]:
    """Compute safe card interior bounds below badge and right of left mini-map."""
    badge_boxes = [
        b
        for b in boxes
        if b.text and _STAMP_BADGE_RE.search(b.text) and b.y2 < (img_height * 0.90)
    ]
    badge_bottom = max((b.y2 for b in badge_boxes), default=0.0)

    if badge_bottom > 0.0:
        crop_y1 = max(0, int(round(badge_bottom - 2.0)))
    elif in_card_boxes:
        min_y1 = min(b.y1 for b in in_card_boxes)
        crop_y1 = max(int(round(img_height * 0.55)), int(round(min_y1 - img_height * 0.10)))
    else:
        crop_y1 = max(0, int(round(img_height * 0.55)))

    anchor_boxes = [
        b
        for b in in_card_boxes
        if b.text and (_LAT_RE.search(b.text) or _LON_RE.search(b.text) or _DATE_LINE_RE.search(b.text))
    ]
    if anchor_boxes and min(b.x1 for b in anchor_boxes) >= (img_width * 0.20):
        crop_x1 = max(
            int(round(img_width * 0.25)),
            int(round(min(b.x1 for b in in_card_boxes) - img_width * 0.03)),
        )
    elif in_card_boxes and sorted(b.x1 for b in in_card_boxes)[len(in_card_boxes) // 2] >= (img_width * 0.22):
        crop_x1 = max(
            int(round(img_width * 0.25)),
            int(round(min(b.x1 for b in in_card_boxes) - img_width * 0.03)),
        )
    else:
        crop_x1 = 0

    crop_x2 = img_width
    crop_y2 = (
        min(img_height, int(round(max(b.y2 for b in in_card_boxes) + 8.0)))
        if in_card_boxes
        else img_height
    )
    if crop_y2 <= crop_y1 + 12:
        crop_y2 = img_height
    if crop_x2 <= crop_x1 + 24:
        crop_x1 = 0
    return crop_x1, crop_y1, crop_x2, crop_y2


def _fallback_devanagari_ocr(
    rgb_arr: np.ndarray,
    all_boxes: list[OcrTextBox],
    in_card_boxes: list[OcrTextBox],
    rapid_res: OcrExtractionResult,
) -> OcrExtractionResult:
    """Run lazy EasyOCR(['hi', 'en']) on the filtered card crop when RapidOCR flags ocr_warning."""
    reader, _ = _get_devanagari_ocr_reader()
    if reader is None:
        return rapid_res

    img_height, img_width = rgb_arr.shape[:2]
    cx1, cy1, cx2, cy2 = _compute_card_interior_crop(
        all_boxes, in_card_boxes, img_width, img_height
    )
    card_crop = rgb_arr[cy1:cy2, cx1:cx2]
    if card_crop.size == 0:
        return rapid_res

    try:
        with _DEVANAGARI_OCR_LOCK:
            easy_raw = reader.readtext(card_crop, detail=1)
    except Exception:
        return rapid_res

    if not easy_raw:
        return rapid_res

    mapped_boxes: list[OcrTextBox] = []
    for entry in easy_raw:
        if not entry or len(entry) < 2:
            continue
        pts, raw_text = entry[0], str(entry[1] or "").strip()
        cleaned = _strip_emoji_and_edge_noise(raw_text)
        if not cleaned or _BADGE_NOISE_RE.match(cleaned):
            continue
        xs = [cx1 + float(pt[0]) for pt in pts]
        ys = [cy1 + float(pt[1]) for pt in pts]
        mapped_boxes.append(
            OcrTextBox(
                x1=min(xs),
                y1=min(ys),
                x2=max(xs),
                y2=max(ys),
                text=cleaned,
            )
        )

    filtered = _filter_in_card_ocr_boxes(mapped_boxes, img_width, img_height)
    if not filtered:
        return rapid_res

    raw_result = [
        ([(b.x1, b.y1), (b.x2, b.y1), (b.x2, b.y2), (b.x1, b.y2)], b.text, 1.0)
        for b in filtered
    ]
    lines = _group_ocr_boxes_into_lines(raw_result)
    easy_parsed = parse_gps_stamp_lines(lines)

    # Preserve numeric coordinates from RapidOCR as primary truth.
    final_lat = rapid_res.ocr_lat if rapid_res.ocr_lat is not None else easy_parsed.ocr_lat
    final_lon = rapid_res.ocr_lon if rapid_res.ocr_lon is not None else easy_parsed.ocr_lon

    if (
        (easy_parsed.extracted_title or easy_parsed.extracted_address)
        and not easy_parsed.ocr_warning
    ):
        clean_title = _normalize_devanagari_digits(easy_parsed.extracted_title)
        clean_addr = _normalize_devanagari_digits(easy_parsed.extracted_address)
        return OcrExtractionResult(
            ocr_status="ok",
            extracted_title=clean_title,
            extracted_address=clean_addr,
            ocr_lat=final_lat,
            ocr_lon=final_lon,
            raw_lines=easy_parsed.raw_lines,
            ocr_warning="",
        )

    return rapid_res


def extract_stamp_from_image(image_bytes: bytes) -> OcrExtractionResult:
    """Crop the bottom ~45% of an oriented reference photo and extract stamp fields via OCR."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as src:
            oriented = ImageOps.exif_transpose(src)
            if oriented.mode != "RGB":
                oriented = oriented.convert("RGB")
            rgb_arr = np.array(oriented)
    except Exception as exc:
        return OcrExtractionResult(ocr_status="failed", error=str(exc))

    img_height, img_width = rgb_arr.shape[:2]
    status, boxes, err = run_bottom_crop_ocr(rgb_arr, crop_ratio=0.45)
    if status != "ok":
        return OcrExtractionResult(ocr_status=status, error=err)
    if not boxes:
        return OcrExtractionResult(ocr_status="ok", raw_lines=())

    in_card_boxes = _filter_in_card_ocr_boxes(boxes, img_width, img_height)
    raw_result = [
        ([(b.x1, b.y1), (b.x2, b.y1), (b.x2, b.y2), (b.x1, b.y2)], b.text, 1.0)
        for b in in_card_boxes
    ]
    if not raw_result:
        return OcrExtractionResult(ocr_status="ok", raw_lines=())
    lines = _group_ocr_boxes_into_lines(raw_result)
    rapid_res = parse_gps_stamp_lines(lines)
    if rapid_res.ocr_warning:
        return _fallback_devanagari_ocr(rgb_arr, boxes, in_card_boxes, rapid_res)
    return rapid_res
