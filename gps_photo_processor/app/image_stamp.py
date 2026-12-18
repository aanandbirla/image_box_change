"""Responsive GPS Map Camera stamp detection and zero-ghosting replacement."""

from __future__ import annotations

import io
import math
import os
import re
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from PIL import features as pil_features

from .ocr_utils import OcrTextBox, run_bottom_crop_ocr

_HAS_RAQM = bool(pil_features.check("raqm"))
try:
    import freetype  # type: ignore[import-not-found]
    import uharfbuzz as hb  # type: ignore[import-not-found]

    _HAS_HARFBUZZ = True
except Exception:  # pragma: no cover - optional fallback when raqm is False
    freetype = None
    hb = None
    _HAS_HARFBUZZ = False


@dataclass(frozen=True)
class ReferenceCardStyle:
    """Visual layout and tone proportions extracted from a GPS Map Camera reference image."""

    minimap_width_ratio: float
    gap_ratio: float
    margin_right_ratio: float
    corner_radius_ratio: float
    card_tint_rgb: tuple[int, int, int]
    estimated_opacity: float

# Candidate geometric sans-serif TrueType fonts ordered by preference (Roboto -> Noto -> Segoe UI Semibold/Regular -> Arial -> DejaVu)
_BOLD_FONT_CANDIDATES = (
    r"C:\Windows\Fonts\Roboto-Medium.ttf",
    r"C:\Windows\Fonts\NotoSans-Medium.ttf",
    r"C:\Windows\Fonts\seguisb.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    "Roboto-Medium.ttf",
    "NotoSans-Medium.ttf",
    "seguisb.ttf",
    "/usr/share/fonts/truetype/roboto/unhinted/RobotoTTF/Roboto-Medium.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Medium.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "DejaVuSans-Bold.ttf",
)

_REGULAR_FONT_CANDIDATES = (
    r"C:\Windows\Fonts\Roboto-Regular.ttf",
    r"C:\Windows\Fonts\NotoSans-Regular.ttf",
    r"C:\Windows\Fonts\segoeui.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    "Roboto-Regular.ttf",
    "NotoSans-Regular.ttf",
    "segoeui.ttf",
    "arial.ttf",
    "/usr/share/fonts/truetype/roboto/unhinted/RobotoTTF/Roboto-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "DejaVuSans.ttf",
)

_DEVANAGARI_FONT_CANDIDATES = (
    r"C:\Windows\Fonts\Nirmala.ttc",
    "Nirmala.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
)

_BADGE_TEXT_RE = re.compile(
    r"(?:gps\s*map\s*camera|^(?:gps|map\s*camera)$)",
    re.IGNORECASE,
)
_MAP_NOISE_RE = re.compile(
    r"^(?:google|maps?|map\s*data|powered\s*by.*|\d+\s*(?:m|km|ft|mi))$",
    re.IGNORECASE,
)
_STAMP_ANCHOR_RE = re.compile(
    r"(?:\b(?:lat(?:itude)?|lon(?:g(?:itude)?)?|gmt|utc|am|pm)\b|"
    r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b|"
    r"\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{1,2}\.\d{4,}\s*°?)",
    re.IGNORECASE,
)


@lru_cache(maxsize=64)
def _load_font(
    size: int, bold: bool = False
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a TrueType system font at the requested pixel size with safe fallbacks."""
    size = max(9, int(size))
    candidates = _BOLD_FONT_CANDIDATES if bold else _REGULAR_FONT_CANDIDATES
    for path in candidates:
        if os.path.isabs(path) and not os.path.exists(path):
            continue
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _contains_devanagari(text: str) -> bool:
    """Return True when text contains any Unicode Devanagari character (U+0900-U+097F)."""
    return any("\u0900" <= ch <= "\u097f" for ch in (text or ""))


@lru_cache(maxsize=32)
def _load_devanagari_font(
    size: int, bold: bool = False
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a Devanagari-capable font (Nirmala.ttc on Windows) with safe fallback."""
    size = max(9, int(size))
    ttc_index = 1 if bold else 0
    for path in _DEVANAGARI_FONT_CANDIDATES:
        if os.path.isabs(path) and not os.path.exists(path):
            continue
        for idx in ((ttc_index, 0) if path.lower().endswith(".ttc") else (0,)):
            try:
                return ImageFont.truetype(path, size=size, index=idx)
            except OSError:
                continue
    return _load_font(size, bold=bold)


@lru_cache(maxsize=16)
def _get_hb_and_ft_handles(font_path: str, ttc_index: int) -> tuple[Any, Any]:
    """Cache HarfBuzz face and FreeType face handles for shaped Devanagari rendering."""
    blob = hb.Blob.from_file_path(font_path)
    hb_face = hb.Face(blob, ttc_index)
    ft_face = freetype.Face(font_path, index=ttc_index)
    return hb_face, ft_face


def _shape_devanagari_line(
    font: ImageFont.ImageFont, text: str
) -> tuple[list[Any], list[Any], Any] | None:
    """Shape a Unicode Devanagari string using HarfBuzz OpenType GSUB/GPOS rules."""
    if not (_HAS_HARFBUZZ and hasattr(font, "path") and hasattr(font, "size")):
        return None
    font_path = str(font.path)
    ttc_index = int(getattr(font, "index", 0) or 0)
    size = max(9, int(font.size))
    try:
        hb_face, ft_face = _get_hb_and_ft_handles(font_path, ttc_index)
        hb_font = hb.Font(hb_face)
        hb_font.scale = (size * 64, size * 64)
        buf = hb.Buffer()
        buf.add_str(text)
        buf.guess_segment_properties()
        hb.shape(hb_font, buf)
        return buf.glyph_infos, buf.glyph_positions, ft_face
    except Exception:
        return None


def _measure_text_width(font: ImageFont.ImageFont, text: str) -> float:
    if not text:
        return 0.0
    if _contains_devanagari(text) and not _HAS_RAQM:
        shaped = _shape_devanagari_line(font, text)
        if shaped is not None:
            _, positions, _ = shaped
            return float(sum(pos.x_advance for pos in positions) / 64.0)
    if hasattr(font, "getlength"):
        return float(font.getlength(text))
    bbox = font.getbbox(text)
    return float(bbox[2] - bbox[0])


def _measure_line_height(font: ImageFont.ImageFont, sample: str = "Ag°") -> int:
    bbox = font.getbbox(sample)
    return max(9, int(bbox[3] - bbox[1]))


def wrap_text_by_width(
    text: str, font: ImageFont.ImageFont, max_width: float
) -> list[str]:
    """Wrap text to fit within max_width pixels, splitting overlong tokens if needed."""
    cleaned = " ".join((text or "").split())
    if not cleaned:
        return []
    if max_width <= 20:
        return [cleaned]

    lines: list[str] = []
    current = ""

    for word in cleaned.split(" "):
        candidate = f"{current} {word}".strip() if current else word
        if _measure_text_width(font, candidate) <= max_width:
            current = candidate
            continue

        if current:
            lines.append(current)
            current = ""

        if _measure_text_width(font, word) <= max_width:
            current = word
        else:
            chunk = ""
            for ch in word:
                if _measure_text_width(font, chunk + ch) <= max_width:
                    chunk += ch
                else:
                    if chunk:
                        lines.append(chunk)
                    chunk = ch
            current = chunk

    if current:
        lines.append(current)

    return lines


def _truncate_lines(
    lines: list[str], font: ImageFont.ImageFont, max_lines: int, max_width: float
) -> list[str]:
    """Clamp wrapped lines to max_lines and append ellipsis if truncated."""
    if len(lines) <= max_lines:
        return lines
    trimmed = list(lines[:max_lines])
    last = trimmed[-1]
    while len(last) > 3 and _measure_text_width(font, last + "...") > max_width:
        last = last[:-1].rstrip()
    trimmed[-1] = f"{last}..."
    return trimmed


_WEEKDAY_NAMES = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)
_HINDI_WEEKDAY_NAMES = (
    "सोमवार",
    "मंगलवार",
    "बुधवार",
    "गुरुवार",
    "शुक्रवार",
    "शनिवार",
    "रविवार",
)


def format_stamp_datetime(
    dt: datetime,
    timezone_label: str = "GMT +05:30",
    hindi_weekday: bool = False,
) -> str:
    """Format timestamp with English or Hindi weekday name for Line 4 of the card."""
    tz = timezone_label.strip() or "GMT +05:30"
    weekday = (_HINDI_WEEKDAY_NAMES if hindi_weekday else _WEEKDAY_NAMES)[dt.weekday()]
    return f"{weekday}, {dt.strftime('%d/%m/%Y %I:%M %p')} {tz}"


def _contiguous_spans(mask_1d: np.ndarray) -> list[tuple[int, int]]:
    """Return (start, end_exclusive) spans of contiguous True entries."""
    spans: list[tuple[int, int]] = []
    start: int | None = None
    for idx, val in enumerate(mask_1d):
        if val and start is None:
            start = idx
        elif not val and start is not None:
            spans.append((start, idx))
            start = None
    if start is not None:
        spans.append((start, len(mask_1d)))
    return spans


def _compute_horizontal_edge_profile(
    rgb_img: np.ndarray,
    x1: int,
    x2: int,
    percentile: float = 40.0,
) -> np.ndarray:
    """Compute per-row 2px-step RGB L1 border strength across columns [x1:x2]."""
    height = rgb_img.shape[0]
    profile = np.zeros(height, dtype=np.float32)
    if x2 - x1 < 6 or height < 6:
        return profile

    strip = rgb_img[:, x1:x2].astype(np.float32)
    if strip.ndim == 2:
        strip = strip[:, :, None]
    above = 0.5 * (strip[0 : height - 4] + strip[1 : height - 3])
    below = 0.5 * (strip[2 : height - 2] + strip[3 : height - 1])
    pix_diff = np.abs(below - above).sum(axis=2)
    profile[2 : height - 2] = np.percentile(pix_diff, percentile, axis=1)
    return profile


def _compute_vertical_edge_profile(
    rgb_img: np.ndarray,
    y1: int,
    y2: int,
    percentile: float = 45.0,
) -> np.ndarray:
    """Compute per-column 2px-step RGB L1 border strength across rows [y1:y2]."""
    width = rgb_img.shape[1]
    profile = np.zeros(width, dtype=np.float32)
    if y2 - y1 < 6 or width < 6:
        return profile

    band = rgb_img[y1:y2, :].astype(np.float32)
    if band.ndim == 2:
        band = band[:, :, None]
    left = 0.5 * (band[:, 0 : width - 4] + band[:, 1 : width - 3])
    right = 0.5 * (band[:, 2 : width - 2] + band[:, 3 : width - 1])
    pix_diff = np.abs(right - left).sum(axis=2)
    profile[2 : width - 2] = np.percentile(pix_diff, percentile, axis=0)
    return profile


def _detect_left_minimap_bounds(
    cv_img: np.ndarray,
    tx1: int,
    card_x1: int,
    card_x2: int,
    ty1: int,
    ty2: int,
    min_allowed_y1: int,
) -> Optional[tuple[int, int, int, int]]:
    """Detect the bottom-left mini-map thumbnail's exact (x1, y1, x2, y2) bounds.

    Uses multi-channel RGB border profiles across the mini-map width and cross-checks
    horizontal card-top continuity so the vertical span (y1, y2) locks accurately even
    when OCR drops a Hindi/Devanagari Line 1 title above the English lines.
    """
    height, width = cv_img.shape[:2]
    if tx1 < max(48, int(round(width * 0.16))) or card_x1 < max(40, int(round(width * 0.14))):
        return None

    ov_y1 = max(min_allowed_y1, ty1)
    ov_y2 = min(height, ty2)
    if ov_y2 - ov_y1 < 16:
        return None

    col_edge = _compute_vertical_edge_profile(cv_img, ov_y1, ov_y2, percentile=45.0)

    # 1. Locate mini-map right border (mm_x2) just to the left of the right-side card.
    default_gap = max(6, int(round(width * 0.012)))
    mm_x2_lo = max(36, card_x1 - max(42, int(round(width * 0.045))))
    mm_x2_hi = max(mm_x2_lo + 1, card_x1 - 3)
    mm_x2 = card_x1 - default_gap
    if mm_x2_hi > mm_x2_lo:
        best_r = mm_x2_lo + int(np.argmax(col_edge[mm_x2_lo:mm_x2_hi]))
        if float(col_edge[best_r]) >= 22.0:
            mm_x2 = best_r

    # 2. Locate mini-map left border (mm_x1) near the outer left margin.
    right_margin = max(6, width - card_x2)
    default_mm_x1 = min(int(round(width * 0.035)), max(6, right_margin))
    mm_x1_lo = max(2, int(round(width * 0.005)))
    mm_x1_hi = min(int(round(width * 0.065)), mm_x2 - max(36, int(round(width * 0.08))))
    mm_x1 = default_mm_x1
    if mm_x1_hi > mm_x1_lo:
        best_l = mm_x1_lo + int(np.argmax(col_edge[mm_x1_lo:mm_x1_hi]))
        if float(col_edge[best_l]) >= 22.0:
            mm_x1 = best_l

    mm_w = mm_x2 - mm_x1
    if mm_w < max(36, int(round(width * 0.08))):
        return None

    inset = max(4, mm_w // 12)
    if (mm_x2 - inset) - (mm_x1 + inset) < 12:
        return None

    mm_row_edge = _compute_horizontal_edge_profile(
        cv_img, mm_x1 + inset, mm_x2 - inset, percentile=40.0
    )

    card_inset = max(8, (card_x2 - card_x1) // 16)
    card_ix1 = min(card_x2 - 4, card_x1 + card_inset)
    card_ix2 = max(card_ix1 + 6, card_x2 - card_inset)
    card_row_edge = _compute_horizontal_edge_profile(
        cv_img, card_ix1, card_ix2, percentile=30.0
    )
    combined_edge = mm_row_edge + (0.65 * card_row_edge)

    text_h = max(24, ty2 - ty1)

    # 3. Lock bottom edge (mm_y2) near the bottom of the English OCR lines.
    bot_lo = max(ty1 + 24, ty2 - max(10, int(round(text_h * 0.14))))
    bot_hi = min(height - 1, ty2 + max(30, int(round(text_h * 0.36))))
    if bot_hi <= bot_lo:
        return None
    bot_idx = bot_lo + int(np.argmax(combined_edge[bot_lo:bot_hi]))
    if float(mm_row_edge[bot_idx]) < 20.0:
        return None
    mm_y2 = max(ty2 - 2, bot_idx)

    # 4. Lock top edge (mm_y1) over a wide upward search so Hindi/Devanagari titles
    #    above English OCR lines are always included inside [mm_y1:mm_y2].
    top_lo = max(
        min_allowed_y1,
        min(
            ty1 - max(48, int(round(text_h * 0.95))),
            int(round(mm_y2 - mm_w * 1.38)),
        ),
    )
    top_hi = min(ty1 + 4, mm_y2 - max(36, int(round(mm_w * 0.62))))
    if top_hi <= top_lo:
        return None

    best_score = -1.0
    best_y1: int | None = None
    for y in range(top_lo, top_hi):
        if float(mm_row_edge[y]) < 20.0:
            continue
        aspect_h = (mm_y2 - y) / float(mm_w)
        # Mild square/near-square preference matching GPS Map Camera thumbnails.
        if 0.78 <= aspect_h <= 1.24:
            aspect_weight = 1.0
        elif 0.62 <= aspect_h <= 1.40:
            aspect_weight = 0.85
        else:
            aspect_weight = 0.65
        score = float(combined_edge[y]) * aspect_weight
        if score > best_score:
            best_score = score
            best_y1 = y

    if best_y1 is None:
        return None

    mm_y1 = min(ty1, best_y1)
    if (mm_y2 - mm_y1) < max(36, int(round(mm_w * 0.55))):
        return None
    return (int(mm_x1), int(mm_y1), int(mm_x2), int(mm_y2))


def _refine_card_vertical_bounds(
    cv_img: np.ndarray,
    x1: int,
    ty1: int,
    x2: int,
    ty2: int,
    badge_floor: float,
    minimap_box: Optional[tuple[int, int, int, int]] = None,
) -> tuple[int, int]:
    """Snap (ty1, ty2) to the left mini-map's exact vertical borders when present,
    or walk card luminance + bright/colored ink rows upward when no mini-map exists.
    """
    height, _ = cv_img.shape[:2]
    min_allowed_y1 = max(
        int(round(badge_floor)) if badge_floor > 0.0 else 0,
        int(round(height * 0.54)),
    )

    if minimap_box is not None:
        _, mm_y1, _, mm_y2 = minimap_box
        card_y1 = max(min_allowed_y1, min(ty1, mm_y1))
        card_y2 = min(height, max(ty2, mm_y2))
        return int(card_y1), int(card_y2)

    if cv_img.ndim == 3:
        gray = cv2.cvtColor(cv_img, cv2.COLOR_RGB2GRAY)
        rgb_strip = cv_img[:, :, :3].astype(np.int16)
        sat_map = rgb_strip.max(axis=2) - rgb_strip.min(axis=2)
    else:
        gray = cv_img
        sat_map = np.zeros_like(gray, dtype=np.int16)

    ix1 = min(x2 - 2, x1 + max(8, (x2 - x1) // 16))
    ix2 = max(ix1 + 4, x2 - max(8, (x2 - x1) // 16))
    text_h = max(24, ty2 - ty1)

    fallback_pad_top = max(10, int(round(text_h * 0.16)))
    fallback_pad_bottom = max(10, int(round(text_h * 0.16)))

    interior = gray[max(0, ty1) : min(height, ty2), ix1:ix2]
    if interior.size == 0:
        return max(min_allowed_y1, ty1 - fallback_pad_top), min(height, ty2 + fallback_pad_bottom)

    row_p30 = np.percentile(gray[:, ix1:ix2], 30, axis=1)
    row_p92 = np.percentile(gray[:, ix1:ix2], 92, axis=1)
    row_sat_p92 = np.percentile(sat_map[:, ix1:ix2], 92, axis=1)
    card_bg_p30 = float(np.median(row_p30[max(0, ty1) : min(height, ty2)]))

    # Walk upward across card background AND any bright/colored Devanagari/flag ink rows.
    luma_tol = 24.0
    max_up_search = max(min_allowed_y1, ty1 - max(int(round(height * 0.16)), int(round(text_h * 1.1))))
    card_y1 = ty1
    for y in range(ty1 - 1, max_up_search - 1, -1):
        bg_ok = float(row_p30[y]) <= card_bg_p30 + luma_tol
        has_ink_inside_card = (
            float(row_p30[y]) <= card_bg_p30 + 40.0
            and (
                float(row_p92[y]) >= card_bg_p30 + 55.0
                or float(row_sat_p92[y]) >= 55.0
            )
        )
        if not (bg_ok or has_ink_inside_card):
            break
        card_y1 = y

    max_down_search = min(height, ty2 + max(int(round(height * 0.08)), int(round(text_h * 0.5))))
    card_y2 = ty2
    for y in range(ty2, max_down_search):
        if float(row_p30[y]) > card_bg_p30 + luma_tol:
            break
        card_y2 = y + 1

    if (ty1 - card_y1) < 4:
        card_y1 = max(min_allowed_y1, ty1 - fallback_pad_top)
    if (card_y2 - ty2) < 4:
        card_y2 = min(height, ty2 + fallback_pad_bottom)

    card_y1 = max(min_allowed_y1, min(ty1, card_y1))
    card_y2 = min(height, max(ty2, card_y2))
    return int(card_y1), int(card_y2)


def _refine_card_horizontal_bounds(
    cv_img: np.ndarray,
    tx1: float,
    tx2: float,
    x1: int,
    x2: int,
    y1: int,
    y2: int,
    minimap_box: Optional[tuple[int, int, int, int]],
) -> tuple[int, int]:
    """Refine left/right card edges (x1, x2) across the full card height [y1:y2]."""
    height, width = cv_img.shape[:2]
    pad_v = max(4, (y2 - y1) // 10)
    band_y1 = min(y2 - 2, max(0, y1 + pad_v))
    band_y2 = max(band_y1 + 6, min(height, y2 - pad_v))
    col_edge = _compute_vertical_edge_profile(cv_img, band_y1, band_y2, percentile=40.0)

    # Scan leftward from tx1 without artificial 0.022*W cap so exact card edge is found.
    left_lo = max(0, int(round(tx1)) - max(60, int(round(width * 0.12))))
    if minimap_box is not None:
        mm_x2 = minimap_box[2]
        left_lo = max(left_lo, mm_x2 + max(3, int(round(width * 0.004))))
    left_hi = max(left_lo + 1, int(round(tx1)) - 2)
    if left_hi > left_lo:
        best_x1 = left_lo + int(np.argmax(col_edge[left_lo:left_hi]))
        if float(col_edge[best_x1]) >= 20.0:
            x1 = best_x1

    # Scan rightward from tx2 for the true outer right border of the card.
    right_lo = max(int(round(tx2)) + 2, int(round(width * 0.65)))
    right_hi = min(width - 2, width - 2)
    if right_hi > right_lo:
        best_x2 = right_lo + int(np.argmax(col_edge[right_lo:right_hi]))
        if float(col_edge[best_x2]) >= 20.0:
            x2 = best_x2

    return int(x1), int(x2)


def _detect_card_via_ocr(
    cv_img: np.ndarray,
) -> Optional[tuple[int, int, int, int]]:
    """Primary OCR-guided detection of the right-side GPS Map Camera text card.

    Includes all text boxes inside the right-side card region regardless of script
    (Hindi/Devanagari, English, or empty-text DBNet boxes) and locks vertical bounds
    directly to the left mini-map's exact top/bottom edges when present.
    """
    height, width = cv_img.shape[:2]
    status, boxes, _ = run_bottom_crop_ocr(cv_img, crop_ratio=0.45)
    if status != "ok" or len(boxes) < 2:
        return None

    badge_boxes: list[OcrTextBox] = []
    candidate_boxes: list[OcrTextBox] = []
    for box in boxes:
        if box.text and _BADGE_TEXT_RE.search(box.text):
            badge_boxes.append(box)
        elif box.text and _MAP_NOISE_RE.match(box.text):
            continue
        else:
            candidate_boxes.append(box)

    if len(candidate_boxes) < 2:
        return None

    # DBNet boxes dilate ~2-4 px vertically; guard the badge center/bottom minus tolerance
    # so the badge text itself is untouched without leaving a sliver above Hindi titles.
    badge_floor = max(
        (max((b.y1 + b.y2) * 0.5 + 2.0, b.y2 - max(4.0, (b.y2 - b.y1) * 0.18)) for b in badge_boxes),
        default=0.0,
    )
    anchor_boxes = [b for b in candidate_boxes if b.text and _STAMP_ANCHOR_RE.search(b.text)]

    if anchor_boxes:
        anchor_left = min(b.x1 for b in anchor_boxes)
        anchor_bottom = max(b.y2 for b in anchor_boxes)
        avg_lh = max(
            12.0, sum(b.y2 - b.y1 for b in anchor_boxes) / len(anchor_boxes)
        )
        left_tol = max(18.0, width * 0.045)
        card_top_floor = max(
            badge_floor if badge_floor > 0.0 else 0.0,
            height * 0.54,
        )

        # Include ALL text boxes aligned with the card (including empty/Hindi/non-ASCII boxes).
        card_boxes = [
            b
            for b in candidate_boxes
            if b.x1 >= (anchor_left - left_tol)
            and b.y1 >= card_top_floor
            and b.y2 <= (anchor_bottom + avg_lh * 2.5)
        ]
    else:
        # Fallback when OCR finds text lines on the right card without anchor keywords
        # (common on low-res WhatsApp recompression).
        card_boxes = [
            b
            for b in candidate_boxes
            if ((b.x1 + b.x2) * 0.5) >= width * 0.28
            and (badge_floor <= 0.0 or b.y1 >= badge_floor)
        ]
        if len(card_boxes) < 2:
            return None

    if len(card_boxes) < 2:
        return None

    tx1 = min(b.x1 for b in card_boxes)
    ty1 = min(b.y1 for b in card_boxes)
    tx2 = max(b.x2 for b in card_boxes)
    ty2 = max(b.y2 for b in card_boxes)

    text_w = tx2 - tx1
    text_h = ty2 - ty1
    if text_w < width * 0.22 or text_h < 20.0:
        return None

    pad_x = max(12, int(round(width * 0.025)))
    pad_x_left = max(8, int(round(width * 0.016)))
    right_margin = max(6, int(round(width * 0.020)))
    x1 = max(0, int(round(tx1)) - pad_x_left)
    x2 = min(
        width,
        max(int(round(tx2)) + pad_x, width - right_margin)
        if tx2 > width * 0.55
        else int(round(tx2)) + pad_x,
    )

    minimap_box = _detect_left_minimap_bounds(
        cv_img=cv_img,
        tx1=int(round(tx1)),
        card_x1=x1,
        card_x2=x2,
        ty1=int(round(ty1)),
        ty2=int(round(ty2)),
        min_allowed_y1=max(
            int(round(badge_floor)) if badge_floor > 0.0 else 0,
            int(round(height * 0.54)),
        ),
    )

    y1, y2 = _refine_card_vertical_bounds(
        cv_img=cv_img,
        x1=x1,
        ty1=int(round(ty1)),
        x2=x2,
        ty2=int(round(ty2)),
        badge_floor=badge_floor,
        minimap_box=minimap_box,
    )
    x1, x2 = _refine_card_horizontal_bounds(
        cv_img=cv_img,
        tx1=tx1,
        tx2=tx2,
        x1=x1,
        x2=x2,
        y1=y1,
        y2=y2,
        minimap_box=minimap_box,
    )

    if (x2 - x1) < int(width * 0.35) or (y2 - y1) < 38:
        return None

    return (int(x1), int(y1), int(x2), int(y2))


def _detect_card_via_contours(
    cv_img: np.ndarray,
) -> Optional[tuple[int, int, int, int]]:
    """Secondary adaptive-contrast contour heuristic when OCR yields insufficient boxes."""
    height, width = cv_img.shape[:2]
    roi_top = max(0, int(round(height * 0.55)))
    roi = cv_img[roi_top:height, 0:width]

    if roi.ndim == 3:
        gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
        full_gray = cv2.cvtColor(cv_img, cv2.COLOR_RGB2GRAY)
    else:
        gray = roi
        full_gray = cv_img

    best_box: tuple[int, int, int, int] | None = None
    best_score = -1.0

    min_w = int(round(width * 0.38))
    min_h = max(44, int(round(height * 0.08)))
    max_h = int(round(height * 0.38))
    close_kx = max(5, min(25, (width // 70) | 1))
    close_ky = max(5, min(21, (height // 100) | 1))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (close_kx, close_ky))

    # Try dark mask first (115), then higher threshold (148) for semi-transparent
    # cards over bright backgrounds validated via local adaptive contrast drop.
    for thresh in (115, 148):
        dark_mask = (gray < thresh).astype(np.uint8) * 255
        closed = cv2.morphologyEx(dark_mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue

        for cnt in contours:
            cx, cy, cw, ch = cv2.boundingRect(cnt)
            if cw < min_w or ch < min_h:
                continue

            sub_closed = closed[cy : cy + ch, cx : cx + cw] > 0
            row_spans = _contiguous_spans(sub_closed.mean(axis=1) >= 0.58)
            if not row_spans:
                continue

            r_start, r_end = max(row_spans, key=lambda s: s[1] - s[0])
            refined_h = r_end - r_start
            if refined_h < min_h or refined_h > max_h:
                continue

            card_band = sub_closed[r_start:r_end, :]
            col_spans = _contiguous_spans(card_band.mean(axis=0) >= 0.58)
            if not col_spans:
                continue

            c_start, c_end = max(col_spans, key=lambda s: s[1] - s[0])
            refined_w = c_end - c_start
            if refined_w < min_w:
                continue

            x1 = cx + c_start
            y1 = roi_top + cy + r_start
            x2 = cx + c_end
            y2 = roi_top + cy + r_end

            if y2 < int(height * 0.80) or x2 < int(width * 0.76):
                continue

            patch_gray = gray[cy + r_start : cy + r_end, cx + c_start : cx + c_end]
            p35 = float(np.percentile(patch_gray, 35))
            dark_bg_vals = patch_gray[patch_gray <= p35]
            if dark_bg_vals.size == 0:
                continue

            bg_med = float(np.median(dark_bg_vals))
            bg_std = float(np.std(dark_bg_vals))

            # Verify presence of bright text strokes relative to card background.
            text_ratio = float((patch_gray >= (bg_med + 35.0)).mean())
            if text_ratio < 0.002 or text_ratio > 0.48:
                continue

            # Compare card interior against the strip immediately above it (adaptive contrast).
            inset = max(6, refined_w // 14)
            above_y1 = max(0, y1 - max(16, refined_h // 4))
            above_y2 = max(above_y1 + 2, y1 - 3)
            above_strip = full_gray[above_y1:above_y2, x1 + inset : max(x1 + inset + 4, x2 - inset)]
            contrast_drop = (
                float(np.median(above_strip)) - bg_med
                if above_strip.size > 0
                else 0.0
            )

            if contrast_drop >= 14.0:
                if bg_med > 138.0 or bg_std > 48.0:
                    continue
            else:
                if bg_med > 98.0 or bg_std > 34.0:
                    continue
                if float((patch_gray >= 135).mean()) < 0.002:
                    continue

            fill_ratio = float((patch_gray <= bg_med + 25.0).mean())
            score = float(refined_w * refined_h) * (1.0 + fill_ratio) * (1.0 + max(0.0, contrast_drop) / 60.0)
            if score > best_score:
                best_score = score
                best_box = (int(x1), int(y1), int(x2), int(y2))

        if best_box is not None:
            break

    return best_box


def detect_existing_stamp_box(
    cv_img: np.ndarray,
) -> Optional[tuple[int, int, int, int]]:
    """Locate the right-side GPS Map Camera text card in the bottom ~35% region.

    Uses OCR-guided bounding box detection first (works even on semi-transparent
    cards over bright backgrounds) and falls back to dark-contour projection only
    if OCR yields no card boxes.
    """
    if cv_img is None or cv_img.ndim < 2:
        return None

    height, width = cv_img.shape[:2]
    if width < 200 or height < 150:
        return None

    ocr_box = _detect_card_via_ocr(cv_img)
    if ocr_box is not None:
        return ocr_box

    return _detect_card_via_contours(cv_img)


def _estimate_card_opacity(
    img_arr: np.ndarray, box: tuple[int, int, int, int], card_rgb: tuple[int, int, int]
) -> float:
    """Estimate card overlay opacity from contrast against the photo strip above it."""
    x1, y1, x2, y2 = box
    card_h = max(1, y2 - y1)
    inset = max(6, (x2 - x1) // 16)
    above_y1 = max(0, y1 - max(14, card_h // 5))
    above_y2 = max(above_y1 + 2, y1 - 3)
    if y1 < 8 or (x2 - inset) <= (x1 + inset):
        return 0.78

    above_strip = img_arr[above_y1:above_y2, x1 + inset : x2 - inset]
    if above_strip.size == 0:
        return 0.78

    above_luma = float(np.median(above_strip.mean(axis=2)))
    card_luma = sum(card_rgb) / 3.0
    if above_luma <= card_luma + 14.0:
        return 0.80
    est = 1.0 - (card_luma / max(40.0, above_luma))
    return float(np.clip(est, 0.58, 0.88))


def extract_reference_card_style(
    cv_img: np.ndarray,
) -> tuple[Optional[Image.Image], Optional[ReferenceCardStyle]]:
    """Extract both the left mini-map thumbnail and ReferenceCardStyle proportions."""
    if cv_img is None or cv_img.ndim < 2:
        return None, None

    height, width = cv_img.shape[:2]
    card_box = detect_existing_stamp_box(cv_img)
    if card_box is None:
        return None, None

    cx1, cy1, cx2, cy2 = card_box
    card_h = cy2 - cy1
    if card_h < 36:
        return None, None

    rgb_img = (
        cv2.cvtColor(cv_img, cv2.COLOR_GRAY2RGB)
        if cv_img.ndim == 2
        else cv_img
    )
    card_tint = _sample_card_dark_color(rgb_img, card_box)
    est_opacity = _estimate_card_opacity(rgb_img, card_box, card_tint)
    radius_ratio = float(np.clip(max(8, min(28, int(round(card_h * 0.10)))) / max(1, card_h), 0.06, 0.16))
    margin_right_ratio = max(0.008, (width - cx2) / max(1, width))

    minimap_img: Optional[Image.Image] = None
    mm_width_ratio = 1.0
    gap_ratio = 0.012

    if cx1 >= max(40, int(round(width * 0.14))):
        right_margin = max(6, width - cx2)
        outer_margin = min(int(round(width * 0.035)), max(6, right_margin))
        gap_x = max(4, int(round(width * 0.012)))
        mx2 = cx1 - gap_x
        if mx2 - outer_margin >= max(36, int(round(width * 0.10))):
            available_w = mx2 - outer_margin
            if available_w > int(round(card_h * 1.18)):
                mx1 = max(outer_margin, mx2 - int(round(card_h * 1.05)))
            else:
                mx1 = outer_margin

            if mx2 > mx1 and cy2 > cy1:
                minimap_arr = rgb_img[cy1:cy2, mx1:mx2]
                if minimap_arr.size > 0:
                    minimap_img = Image.fromarray(minimap_arr, mode="RGB")
                    mm_width_ratio = float((mx2 - mx1) / max(1, card_h))
                    gap_ratio = float(max(4, cx1 - mx2) / max(1, width))

    style = ReferenceCardStyle(
        minimap_width_ratio=mm_width_ratio,
        gap_ratio=gap_ratio,
        margin_right_ratio=margin_right_ratio,
        corner_radius_ratio=radius_ratio,
        card_tint_rgb=card_tint,
        estimated_opacity=est_opacity,
    )
    return minimap_img, style


def extract_reference_card_style_from_bytes(
    image_bytes: bytes,
) -> tuple[Optional[Image.Image], Optional[ReferenceCardStyle]]:
    """Decode and EXIF-transpose reference image bytes, then extract mini-map and style."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as src:
            oriented = ImageOps.exif_transpose(src)
            if oriented.mode != "RGB":
                oriented = oriented.convert("RGB")
            return extract_reference_card_style(np.array(oriented))
    except Exception:
        return None, None


def extract_reference_minimap(cv_img: np.ndarray) -> Optional[Image.Image]:
    """Extract the bottom-left mini-map thumbnail from a GPS Map Camera reference image."""
    minimap, _ = extract_reference_card_style(cv_img)
    return minimap


def extract_reference_minimap_from_bytes(image_bytes: bytes) -> Optional[Image.Image]:
    """Decode and EXIF-transpose reference image bytes, then extract its mini-map."""
    minimap, _ = extract_reference_card_style_from_bytes(image_bytes)
    return minimap


def _make_aa_rounded_mask(width: int, height: int, radius: int) -> Image.Image:
    """Create a 4x supersampled anti-aliased rounded-rectangle alpha mask."""
    target_w = max(1, int(width))
    target_h = max(1, int(height))
    scale = 4
    r = max(4, min(radius, min(target_w, target_h) // 2))
    hi_mask = Image.new("L", (target_w * scale, target_h * scale), 0)
    hi_draw = ImageDraw.Draw(hi_mask)
    hi_draw.rounded_rectangle(
        (0, 0, target_w * scale - 1, target_h * scale - 1),
        radius=r * scale,
        fill=255,
    )
    return hi_mask.resize((target_w, target_h), Image.Resampling.LANCZOS)


def _build_text_and_flag_mask(patch: np.ndarray) -> np.ndarray:
    """Build a dilated foreground mask covering all old text strokes and flag colors."""
    patch_h, patch_w = patch.shape[:2]
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY).astype(np.float32)
    sat = (patch.astype(np.int16).max(axis=2) - patch.astype(np.int16).min(axis=2)).astype(np.float32)

    # Estimate spatially varying card background via downsampled morphological opening,
    # capped by row-wise median so wide markers/flags never pull the background estimate up.
    small_w = max(8, patch_w // 4)
    small_h = max(8, patch_h // 4)
    small_gray = cv2.resize(gray, (small_w, small_h), interpolation=cv2.INTER_AREA)
    open_k = max(5, min(15, (min(small_w, small_h) // 3) | 1))
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k))
    opened_small = cv2.morphologyEx(small_gray, cv2.MORPH_OPEN, open_kernel)
    local_bg = cv2.resize(opened_small, (patch_w, patch_h), interpolation=cv2.INTER_LINEAR)

    row_med = np.percentile(gray, 50, axis=1, keepdims=True).astype(np.float32)
    card_bg_ref = np.minimum(local_bg, row_med + 10.0)

    # TopHat highlights thin Devanagari/Latin strokes even on low-contrast JPEG compression.
    tophat_k = max(7, min(15, (patch_h // 16) | 1))
    tophat_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (tophat_k, tophat_k))
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, tophat_kernel)

    bright_text = (gray - card_bg_ref) >= 22.0
    thin_strokes = (tophat >= 16.0) & (gray >= card_bg_ref + 10.0)
    flag_colors = (sat >= 56.0) & (gray >= card_bg_ref - 12.0)

    fg_mask = (bright_text | thin_strokes | flag_colors).astype(np.uint8) * 255
    dilate_k = max(3, min(7, (patch_h // 45) | 1))
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_k, dilate_k))
    return cv2.dilate(fg_mask, dilate_kernel, iterations=2)


def _erase_text_in_place(
    img_arr: np.ndarray, card_box: tuple[int, int, int, int]
) -> np.ndarray:
    """Step 2 of pure in-place replacement: erase only text/flag pixels inside card_box.

    Shrinks card_box by 2-4px inner padding so outer card borders and rounded corners
    remain untouched, then inpaints only the dilated text+flag mask using TELEA.
    """
    result = img_arr.copy()
    x1, y1, x2, y2 = card_box
    card_w = x2 - x1
    card_h = y2 - y1
    if card_w < 16 or card_h < 16:
        return result

    inset = max(2, min(4, int(round(min(card_w, card_h) * 0.018))))
    tx1 = x1 + inset
    ty1 = y1 + inset
    tx2 = x2 - inset
    ty2 = y2 - inset
    if tx2 <= tx1 + 4 or ty2 <= ty1 + 4:
        return result

    patch = result[ty1:ty2, tx1:tx2]
    mask = _build_text_and_flag_mask(patch)
    if not np.any(mask):
        return result

    # Exclude the 4 rounded-corner arcs so photo pixels outside the card's curved
    # corners are never mistaken for bright text and painted over.
    p_h, p_w = patch.shape[:2]
    corner_r = max(6, min(28, int(round(card_h * 0.10))) - inset)
    corner_pil = Image.new("L", (p_w, p_h), 0)
    corner_draw = ImageDraw.Draw(corner_pil)
    corner_draw.rounded_rectangle((0, 0, p_w - 1, p_h - 1), radius=corner_r, fill=255)
    interior_mask = np.array(corner_pil, dtype=np.uint8)
    mask = cv2.bitwise_and(mask, interior_mask)
    if not np.any(mask):
        return result

    inpainted = cv2.inpaint(patch, mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
    smoothed = cv2.GaussianBlur(inpainted, (9, 9), 0)

    mask_bool = mask > 0
    cleaned_patch = patch.copy()
    cleaned_patch[mask_bool] = smoothed[mask_bool]
    result[ty1:ty2, tx1:tx2] = cleaned_patch
    return result


def _draw_aa_rounded_card(
    canvas: Image.Image,
    box: tuple[int, int, int, int],
    radius: int,
    fill_rgb: tuple[int, int, int],
) -> None:
    """Composite an anti-aliased RGBA rounded card onto canvas (fallback_banner only)."""
    x1, y1, x2, y2 = box
    card_w = max(1, x2 - x1)
    card_h = max(1, y2 - y1)
    aa_mask = _make_aa_rounded_mask(card_w, card_h, radius=max(6, radius))
    card_rgba = Image.new("RGBA", (card_w, card_h), (*fill_rgb, 240))
    r_alpha = aa_mask.point(lambda a: int(round(a * 0.94)))
    card_rgba.putalpha(r_alpha)

    canvas_rgba = canvas.convert("RGBA")
    overlay_layer = Image.new("RGBA", canvas_rgba.size, (0, 0, 0, 0))
    overlay_layer.paste(card_rgba, (x1, y1))
    composited = Image.alpha_composite(canvas_rgba, overlay_layer).convert("RGB")
    canvas.paste(composited)


def _paste_rounded_minimap(
    canvas: Image.Image,
    minimap: Image.Image,
    dest_box: tuple[int, int, int, int],
    radius: int,
) -> None:
    """Resize and composite a mini-map thumbnail with smooth rounded corners."""
    dx1, dy1, dx2, dy2 = dest_box
    target_w = max(1, dx2 - dx1)
    target_h = max(1, dy2 - dy1)
    resized = minimap.convert("RGB").resize((target_w, target_h), Image.Resampling.LANCZOS)
    mask = _make_aa_rounded_mask(target_w, target_h, radius=max(4, radius))
    canvas.paste(resized, (dx1, dy1), mask)


def _sample_card_dark_color(
    img_arr: np.ndarray, box: tuple[int, int, int, int]
) -> tuple[int, int, int]:
    """Sample median RGB of non-text background pixels inside the original card."""
    x1, y1, x2, y2 = box
    patch = img_arr[y1:y2, x1:x2]
    if patch.size == 0:
        return (26, 30, 36)

    brightness = patch.mean(axis=2)
    # Exclude bright white text / flag pixels to capture the card's actual semi-transparent
    # tone without hard-clipping at 85.
    bg_cutoff = min(160.0, float(np.percentile(brightness, 65)))
    bg_pixels = patch[brightness <= bg_cutoff]
    if bg_pixels.size == 0:
        threshold = float(np.percentile(brightness, 45))
        bg_pixels = patch[brightness <= threshold]
    if bg_pixels.size == 0:
        return (26, 30, 36)

    median_rgb = np.median(bg_pixels, axis=0)
    return (
        int(np.clip(round(float(median_rgb[0])), 16, 155)),
        int(np.clip(round(float(median_rgb[1])), 16, 155)),
        int(np.clip(round(float(median_rgb[2])), 16, 155)),
    )


_INDIA_FLAG_ASSET_PATH = (
    Path(__file__).resolve().parent / "assets" / "india_flag.png"
)
_INDIA_FLAG_ASSET_CACHE: Optional[Image.Image] = None
_INDIA_FLAG_ASSET_MTIME_NS: Optional[int] = None


def _load_indian_flag_asset() -> Optional[Image.Image]:
    """Load and cache app/assets/india_flag.png as RGBA, refreshing if the file mtime changes."""
    global _INDIA_FLAG_ASSET_CACHE, _INDIA_FLAG_ASSET_MTIME_NS
    if not _INDIA_FLAG_ASSET_PATH.is_file():
        _INDIA_FLAG_ASSET_CACHE = None
        _INDIA_FLAG_ASSET_MTIME_NS = None
        return None

    try:
        mtime_ns = _INDIA_FLAG_ASSET_PATH.stat().st_mtime_ns
    except OSError:
        return _INDIA_FLAG_ASSET_CACHE

    if _INDIA_FLAG_ASSET_CACHE is not None and _INDIA_FLAG_ASSET_MTIME_NS == mtime_ns:
        return _INDIA_FLAG_ASSET_CACHE

    try:
        with Image.open(_INDIA_FLAG_ASSET_PATH) as asset:
            _INDIA_FLAG_ASSET_CACHE = asset.convert("RGBA")
        _INDIA_FLAG_ASSET_MTIME_NS = mtime_ns
    except OSError:
        _INDIA_FLAG_ASSET_CACHE = None
        _INDIA_FLAG_ASSET_MTIME_NS = None
    return _INDIA_FLAG_ASSET_CACHE


def _render_indian_flag_rgba(flag_w: int, flag_h: int) -> Image.Image:
    """Render the Indian flag RGBA icon, preferring the cached PNG asset at natural aspect ratio."""
    flag_w = max(12, int(flag_w))
    flag_h = max(9, int(flag_h))

    asset = _load_indian_flag_asset()
    if asset is not None:
        src_w, src_h = asset.size
        scale_factor = min(flag_w / max(1, src_w), flag_h / max(1, src_h))
        fit_w = max(1, int(round(src_w * scale_factor)))
        fit_h = max(1, int(round(src_h * scale_factor)))
        resized = asset.resize((fit_w, fit_h), Image.Resampling.LANCZOS)
        if fit_w == flag_w and fit_h == flag_h:
            return resized
        slot = Image.new("RGBA", (flag_w, flag_h), (0, 0, 0, 0))
        slot.paste(resized, ((flag_w - fit_w) // 2, (flag_h - fit_h) // 2))
        return slot

    scale = 6
    hi_w = flag_w * scale
    hi_h = flag_h * scale
    hi_img = Image.new("RGBA", (hi_w, hi_h), (0, 0, 0, 0))
    hi_draw = ImageDraw.Draw(hi_img)

    b1 = int(round(hi_h / 3.0))
    b2 = int(round((2.0 * hi_h) / 3.0))

    hi_draw.rectangle((0, 0, hi_w, b1), fill=(255, 153, 51, 255))       # Saffron #FF9933
    hi_draw.rectangle((0, b1, hi_w, b2), fill=(255, 255, 255, 255))     # White #FFFFFF
    hi_draw.rectangle((0, b2, hi_w, hi_h), fill=(19, 136, 8, 255))      # Green #138808

    # Ashoka Chakra (#000080): outer ring, center hub, and 24 fine spokes.
    cx = hi_w / 2.0
    cy = (b1 + b2) / 2.0
    r = max(4.0, (b2 - b1) * 0.40)
    ring_w = max(2, int(round(r * 0.17)))
    hi_draw.ellipse(
        (cx - r, cy - r, cx + r, cy + r),
        outline=(0, 0, 128, 255),
        width=ring_w,
    )
    hub_r = max(1.5, r * 0.18)
    hi_draw.ellipse(
        (cx - hub_r, cy - hub_r, cx + hub_r, cy + hub_r),
        fill=(0, 0, 128, 255),
    )
    spoke_r = max(2.0, r - ring_w * 0.5)
    spoke_w = max(1, int(round(scale * 0.42)))
    for k in range(24):
        angle = k * (2.0 * math.pi / 24.0)
        sx = cx + spoke_r * math.cos(angle)
        sy = cy + spoke_r * math.sin(angle)
        hi_draw.line((cx, cy, sx, sy), fill=(0, 0, 128, 255), width=spoke_w)

    # Subtle 3D waving highlight/shadow gradient across the flag width.
    arr = np.array(hi_img, dtype=np.float32)
    wave = (1.0 + 0.08 * np.sin(np.linspace(0.0, 2.0 * math.pi, hi_w, dtype=np.float32) + 0.4))[None, :, None]
    arr[:, :, :3] = np.clip(arr[:, :, :3] * wave, 0.0, 255.0)
    waved = Image.fromarray(arr.astype(np.uint8), mode="RGBA")

    # Soft rounded corner mask (~9% of flag height) with zero harsh outer border.
    corner_r = max(scale, int(round(hi_h * 0.09)))
    corner_mask = Image.new("L", (hi_w, hi_h), 0)
    mask_draw = ImageDraw.Draw(corner_mask)
    mask_draw.rounded_rectangle((0, 0, hi_w - 1, hi_h - 1), radius=corner_r, fill=255)
    waved.putalpha(corner_mask)

    return waved.resize((flag_w, flag_h), Image.Resampling.LANCZOS)


def _draw_indian_flag_icon(
    draw: ImageDraw.ImageDraw,
    x: int,
    y_center: int,
    flag_w: int,
    flag_h: int,
) -> None:
    """Composite a supersampled anti-aliased Indian Flag tricolor icon with 24-spoke Chakra."""
    flag_w = max(12, int(flag_w))
    flag_h = max(9, int(flag_h))
    y0 = int(round(y_center - flag_h / 2.0))
    flag_rgba = _render_indian_flag_rgba(flag_w, flag_h)

    target_img = getattr(draw, "_image", None)
    if isinstance(target_img, Image.Image):
        tw, th = target_img.size
        if x >= tw or y0 >= th or (x + flag_w) <= 0 or (y0 + flag_h) <= 0:
            return
        src_x0 = max(0, -x)
        src_y0 = max(0, -y0)
        src_x1 = min(flag_w, tw - x)
        src_y1 = min(flag_h, th - y0)
        if src_x1 <= src_x0 or src_y1 <= src_y0:
            return
        cropped = (
            flag_rgba
            if (src_x0 == 0 and src_y0 == 0 and src_x1 == flag_w and src_y1 == flag_h)
            else flag_rgba.crop((src_x0, src_y0, src_x1, src_y1))
        )
        dest_x = max(0, x)
        dest_y = max(0, y0)
        if target_img.mode == "RGBA":
            target_img.alpha_composite(cropped, dest=(dest_x, dest_y))
        else:
            target_img.paste(cropped.convert("RGB"), (dest_x, dest_y), cropped.split()[3])
        return

    # Minimal fallback if draw wraps an abstract canvas without _image.
    x1 = x + flag_w
    y1 = y0 + flag_h
    b1 = y0 + max(3, flag_h // 3)
    b2 = y0 + max(6, (2 * flag_h) // 3)
    draw.rectangle((x, y0, x1, b1), fill=(255, 153, 51))
    draw.rectangle((x, b1, x1, b2), fill=(255, 255, 255))
    draw.rectangle((x, b2, x1, y1), fill=(19, 136, 8))
    cx = (x + x1) // 2
    cy = (b1 + b2) // 2
    r = max(1, (b2 - b1) // 3)
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(0, 0, 128))


def _draw_text_line(
    draw: ImageDraw.ImageDraw,
    text_layer: Image.Image,
    pos_xy: tuple[int, int],
    text: str,
    font: ImageFont.ImageFont,
    fill_rgba: tuple[int, int, int, int],
    shadow_rgba: tuple[int, int, int, int],
) -> None:
    """Render a text line with drop shadow, using HarfBuzz shaping for Devanagari."""
    x, y = pos_xy
    if _contains_devanagari(text):
        if _HAS_RAQM:
            draw.text((x + 1, y + 1), text, font=font, fill=shadow_rgba, layout_engine=ImageFont.Layout.RAQM)
            draw.text((x, y), text, font=font, fill=fill_rgba, layout_engine=ImageFont.Layout.RAQM)
            return
        shaped = _shape_devanagari_line(font, text)
        if shaped is not None:
            infos, positions, ft_face = shaped
            size = max(9, int(getattr(font, "size", 16)))
            ascent, _ = font.getmetrics() if hasattr(font, "getmetrics") else (size, 4)
            ft_face.set_pixel_sizes(0, size)
            layer_w, layer_h = text_layer.size

            # Rasterize shaped glyphs into a tight line alpha mask once, then composite shadow + fill.
            glyph_runs: list[tuple[int, int, np.ndarray]] = []
            pen_x = 0.0
            for info, pos in zip(infos, positions):
                ft_face.load_glyph(info.codepoint, freetype.FT_LOAD_RENDER | freetype.FT_LOAD_TARGET_NORMAL)
                slot = ft_face.glyph
                bm = slot.bitmap
                if bm.rows > 0 and bm.width > 0:
                    gx = int(round(pen_x + (pos.x_offset / 64.0) + slot.bitmap_left))
                    gy = int(round(ascent - (pos.y_offset / 64.0) - slot.bitmap_top))
                    arr = np.array(bm.buffer, dtype=np.uint8).reshape((bm.rows, bm.width))
                    glyph_runs.append((gx, gy, arr))
                pen_x += pos.x_advance / 64.0

            if glyph_runs:
                min_gx = min(gx for gx, _, _ in glyph_runs)
                min_gy = min(gy for _, gy, _ in glyph_runs)
                max_gx = max(gx + arr.shape[1] for gx, _, arr in glyph_runs)
                max_gy = max(gy + arr.shape[0] for _, gy, arr in glyph_runs)
                mask_w = max(1, max_gx - min_gx)
                mask_h = max(1, max_gy - min_gy)
                alpha_arr = np.zeros((mask_h, mask_w), dtype=np.uint8)
                for gx, gy, arr in glyph_runs:
                    rx = gx - min_gx
                    ry = gy - min_gy
                    bh, bw = arr.shape
                    alpha_arr[ry : ry + bh, rx : rx + bw] = np.maximum(
                        alpha_arr[ry : ry + bh, rx : rx + bw], arr
                    )
                mask_img = Image.fromarray(alpha_arr, mode="L")

                for dx, dy, rgba in ((1, 1, shadow_rgba), (0, 0, fill_rgba)):
                    dest_x = x + min_gx + dx
                    dest_y = y + min_gy + dy
                    if dest_x >= layer_w or dest_y >= layer_h or (dest_x + mask_w) <= 0 or (dest_y + mask_h) <= 0:
                        continue
                    scaled_alpha = (
                        mask_img.point(lambda a, s=rgba[3]: int(round(a * s / 255.0)))
                        if rgba[3] < 255
                        else mask_img
                    )
                    tile = Image.new("RGBA", (mask_w, mask_h), (*rgba[:3], 255))
                    tile.putalpha(scaled_alpha)
                    paste_layer = Image.new("RGBA", (layer_w, layer_h), (0, 0, 0, 0))
                    paste_layer.paste(tile, (dest_x, dest_y))
                    text_layer.alpha_composite(paste_layer)
                return

    draw.text((x + 1, y + 1), text, font=font, fill=shadow_rgba)
    draw.text((x, y), text, font=font, fill=fill_rgba)


def _render_card_text(
    pil_img: Image.Image,
    box: tuple[int, int, int, int],
    location_title: str,
    address: str,
    lat: float,
    lon: float,
    dt: datetime,
    timezone_label: str,
    show_india_flag: bool = True,
) -> None:
    """Render the 4-line GPS Map Camera layout inside (x1, y1, x2, y2) cleanly."""
    x1, y1, x2, y2 = box
    box_w = max(80, x2 - x1)
    box_h = max(44, y2 - y1)

    pad_x = max(12, min(30, int(round(box_w * 0.028))))
    pad_y = max(6, min(18, int(round(box_h * 0.055))))
    text_x = x1 + pad_x
    text_max_w = max(60, box_w - (2 * pad_x))
    avail_h = max(32, box_h - (2 * pad_y))

    title_text = (location_title or "").strip()
    addr_text = (address or "").strip()
    if not title_text and addr_text:
        title_text = addr_text.split(",")[0].strip() or addr_text
    if not title_text:
        title_text = "Location Stamp"
    if not addr_text:
        addr_text = title_text

    draw_flag = bool(
        show_india_flag
        or ("india" in title_text.lower())
        or ("india" in addr_text.lower())
        or ("भारत" in title_text)
        or ("भारत" in addr_text)
    )

    title_is_devanagari = _contains_devanagari(title_text)
    addr_is_devanagari = _contains_devanagari(addr_text)
    use_hindi_weekday = title_is_devanagari or addr_is_devanagari

    coord_line = f"Lat {lat:.6f}° Long {lon:.6f}°"
    date_line = format_stamp_datetime(dt, timezone_label, hindi_weekday=use_hindi_weekday)

    # Iteratively size fonts to match native GPS Map Camera proportions; shrink title
    # width first if needed so body lines remain large, crisp, and evenly spaced.
    load_title_font = _load_devanagari_font if title_is_devanagari else _load_font
    load_addr_font = _load_devanagari_font if addr_is_devanagari else _load_font
    load_date_font = _load_devanagari_font if _contains_devanagari(date_line) else _load_font

    scale = 1.0
    title_font = load_title_font(20, bold=True)
    addr_font = load_addr_font(15, bold=False)
    coord_font = _load_font(15, bold=False)
    date_font = load_date_font(14, bold=False)
    title_lines: list[str] = [title_text]
    addr_lines: list[str] = [addr_text]

    title_lh = addr_lh = coord_lh = date_lh = 15
    gap_1 = gap_2 = gap_3 = 2
    flag_w = 18
    flag_h = 12
    flag_gap = 6

    for attempt in range(10):
        body_size = max(9, int(round(min(box_h * 0.146, box_w * 0.038) * scale)))
        t_base = body_size * 1.40
        a_size = body_size
        c_size = body_size
        d_size = body_size

        # Fit title onto 1 line independently before shrinking body fonts.
        t_size = max(11, int(round(t_base)))
        title_font = load_title_font(t_size, bold=True)
        for _ in range(4):
            flag_w = max(14, int(round(t_size * 1.15))) if draw_flag else 0
            flag_h = max(9, int(round(flag_w * 0.66))) if draw_flag else 0
            flag_gap = max(5, int(round(t_size * 0.35))) if draw_flag else 0
            flag_reserve = (flag_w + flag_gap) if draw_flag else 0
            title_max_w = max(36.0, text_max_w - flag_reserve)
            wrapped_title = wrap_text_by_width(title_text, title_font, title_max_w)
            title_fits_single_line = (
                len(wrapped_title) <= 1
                and (_measure_text_width(title_font, wrapped_title[0] if wrapped_title else "") + flag_reserve) <= text_max_w
            )
            if title_fits_single_line or t_size <= max(11, int(round(a_size * 1.08))):
                break
            t_size = max(11, int(round(t_size * 0.90)))
            title_font = load_title_font(t_size, bold=True)

        flag_w = max(14, int(round(t_size * 1.15))) if draw_flag else 0
        flag_h = max(9, int(round(flag_w * 0.66))) if draw_flag else 0
        flag_gap = max(5, int(round(t_size * 0.35))) if draw_flag else 0
        flag_reserve = (flag_w + flag_gap) if draw_flag else 0
        title_max_w = max(36.0, text_max_w - flag_reserve)

        wrapped_title = wrap_text_by_width(title_text, title_font, title_max_w)
        title_fits_single_line = (
            len(wrapped_title) <= 1
            and (_measure_text_width(title_font, wrapped_title[0] if wrapped_title else "") + flag_reserve) <= text_max_w
        )
        title_lines = _truncate_lines(
            wrapped_title,
            title_font,
            max_lines=1,
            max_width=title_max_w,
        )

        addr_font = load_addr_font(a_size, bold=False)
        coord_font = _load_font(c_size, bold=False)
        date_font = load_date_font(d_size, bold=False)

        addr_lines = _truncate_lines(
            wrap_text_by_width(addr_text, addr_font, text_max_w),
            addr_font,
            max_lines=2,
            max_width=text_max_w,
        )

        title_lh = int(round(_measure_line_height(title_font) * 1.15))
        addr_lh = int(round(_measure_line_height(addr_font) * 1.15))
        coord_lh = int(round(_measure_line_height(coord_font) * 1.15))
        date_lh = int(round(_measure_line_height(date_font) * 1.15))

        gap_1 = max(3, int(round(body_size * 0.22)))
        gap_2 = max(2, int(round(body_size * 0.16)))
        gap_3 = max(2, int(round(body_size * 0.16)))

        single_line_ok = (
            (title_fits_single_line or attempt >= 4)
            and _measure_text_width(coord_font, coord_line) <= text_max_w
            and _measure_text_width(date_font, date_line) <= text_max_w
        )

        total_h = (
            len(title_lines) * title_lh
            + gap_1
            + len(addr_lines) * addr_lh
            + gap_2
            + coord_lh
            + gap_3
            + date_lh
        )
        if (total_h <= avail_h and single_line_ok) or attempt == 9:
            break
        scale *= 0.90

    total_h = (
        len(title_lines) * title_lh
        + gap_1
        + len(addr_lines) * addr_lh
        + gap_2
        + coord_lh
        + gap_3
        + date_lh
    )
    cursor_y = y1 + max(pad_y, (box_h - total_h) // 2)

    text_layer = Image.new("RGBA", pil_img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(text_layer)
    shadow_rgba = (0, 0, 0, 72)

    for idx, line in enumerate(title_lines):
        _draw_text_line(draw, text_layer, (text_x, cursor_y), line, title_font, (255, 255, 255, 255), shadow_rgba)
        if draw_flag and idx == len(title_lines) - 1:
            line_w = int(round(_measure_text_width(title_font, line)))
            max_flag_x = max(text_x, x2 - pad_x - flag_w)
            flag_x = min(max_flag_x, text_x + line_w + flag_gap)
            line_bbox = title_font.getbbox(line or "Ag")
            line_mid_y = cursor_y + int(round((line_bbox[1] + line_bbox[3]) / 2.0))
            _draw_indian_flag_icon(draw, flag_x, line_mid_y, flag_w, flag_h)
        cursor_y += title_lh
    cursor_y += gap_1

    for line in addr_lines:
        _draw_text_line(draw, text_layer, (text_x, cursor_y), line, addr_font, (246, 248, 252, 248), shadow_rgba)
        cursor_y += addr_lh
    cursor_y += gap_2

    _draw_text_line(draw, text_layer, (text_x, cursor_y), coord_line, coord_font, (255, 255, 255, 255), shadow_rgba)
    cursor_y += coord_lh + gap_3

    _draw_text_line(draw, text_layer, (text_x, cursor_y), date_line, date_font, (238, 242, 248, 242), shadow_rgba)

    composited = Image.alpha_composite(pil_img.convert("RGBA"), text_layer).convert("RGB")
    pil_img.paste(composited)


def render_stamped_image(
    image_bytes: bytes,
    address: str,
    lat: float,
    lon: float,
    dt: datetime,
    location_title: str = "",
    timezone_label: str = "GMT +05:30",
    jpeg_quality: int = 95,
    reference_minimap: Optional[Image.Image] = None,
    show_india_flag: bool = True,
    reference_style: Optional[ReferenceCardStyle] = None,
) -> tuple[bytes, int, int, str]:
    """Apply EXIF orientation transpose and replace or render the GPS Map Camera card.

    In 'in_place' mode, erases only old text/flag pixels inside the existing card
    interior via inpainting (preserving the original card's background, borders,
    corners, and left mini-map intact with no new box drawn). Uses a full card
    banner only in 'fallback_banner' mode when no stamp card exists.
    Returns (rgb_jpeg_bytes_without_exif, width, height, stamp_mode).
    """
    with Image.open(io.BytesIO(image_bytes)) as src:
        transposed = ImageOps.exif_transpose(src)
        if transposed.mode == "RGBA":
            bg = Image.new("RGB", transposed.size, (0, 0, 0))
            bg.paste(transposed, mask=transposed.split()[3])
            rgb_img = bg
        elif transposed.mode != "RGB":
            rgb_img = transposed.convert("RGB")
        else:
            rgb_img = transposed.copy()

    width, height = rgb_img.size
    img_arr = np.array(rgb_img)

    detected_box = detect_existing_stamp_box(img_arr)

    gap_ratio = reference_style.gap_ratio if reference_style is not None else 0.012
    radius_ratio = reference_style.corner_radius_ratio if reference_style is not None else 0.10
    gap_x = max(6, int(round(width * gap_ratio)))
    min_card_w = max(140, int(round(width * 0.45)))

    if detected_box is not None:
        stamp_mode = "in_place"
        x1, y1, x2, y2 = detected_box
        card_h = y2 - y1
        radius = max(8, min(28, int(round(card_h * radius_ratio))))

        # Step 2: Erase only old text & flag pixels inside the detected card interior.
        cleaned_arr = _erase_text_in_place(img_arr, detected_box)
        stamped_img = Image.fromarray(cleaned_arr, mode="RGB")

        # If target card spans all the way left (no target mini-map) and we have a
        # reference mini-map, place reference mini-map on the left and shift text box right.
        if reference_minimap is not None and x1 < max(40, int(round(width * 0.14))):
            mm_orig_w, mm_orig_h = reference_minimap.size
            mm_ratio = (
                reference_style.minimap_width_ratio
                if reference_style is not None
                else (mm_orig_w / max(1, mm_orig_h))
            )
            mm_w = min(
                max(36, int(round(card_h * mm_ratio))),
                int(round(width * 0.28)),
            )
            margin_left = max(8, int(round(width * 0.018)))
            if (x2 - (margin_left + mm_w + gap_x)) >= min_card_w:
                _paste_rounded_minimap(
                    stamped_img,
                    reference_minimap,
                    (margin_left, y1, margin_left + mm_w, y2),
                    radius=radius,
                )
                x1 = margin_left + mm_w + gap_x

        render_box = (x1, y1, x2, y2)
    else:
        stamp_mode = "fallback_banner"
        stamped_img = Image.fromarray(img_arr, mode="RGB")
        banner_h = max(84, int(round(height * 0.20)))
        margin_x = max(8, int(round(width * 0.018)))
        margin_bottom = max(8, int(round(height * 0.02)))
        y0 = max(0, height - banner_h - margin_bottom)
        y_end = height - margin_bottom
        card_h = y_end - y0
        radius = max(8, min(26, int(round(card_h * radius_ratio))))

        card_x1 = margin_x
        if reference_minimap is not None:
            mm_orig_w, mm_orig_h = reference_minimap.size
            mm_ratio = (
                reference_style.minimap_width_ratio
                if reference_style is not None
                else (mm_orig_w / max(1, mm_orig_h))
            )
            mm_w = min(
                max(36, int(round(card_h * mm_ratio))),
                int(round(width * 0.28)),
            )
            if (width - margin_x - (margin_x + mm_w + gap_x)) >= min_card_w:
                _paste_rounded_minimap(
                    stamped_img,
                    reference_minimap,
                    (margin_x, y0, margin_x + mm_w, y_end),
                    radius=radius,
                )
                card_x1 = margin_x + mm_w + gap_x

        render_box = (card_x1, y0, width - margin_x, y_end)
        fallback_fill = (
            reference_style.card_tint_rgb
            if reference_style is not None and sum(reference_style.card_tint_rgb) / 3.0 <= 85.0
            else (24, 28, 34)
        )
        _draw_aa_rounded_card(stamped_img, render_box, radius=radius, fill_rgb=fallback_fill)

    _render_card_text(
        pil_img=stamped_img,
        box=render_box,
        location_title=location_title,
        address=address,
        lat=lat,
        lon=lon,
        dt=dt,
        timezone_label=timezone_label,
        show_india_flag=show_india_flag,
    )

    out_buf = io.BytesIO()
    stamped_img.save(
        out_buf, format="JPEG", quality=jpeg_quality, subsampling=0, optimize=True
    )
    return out_buf.getvalue(), width, height, stamp_mode
