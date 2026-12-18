# Bulk GPS Map Camera Photo Batch Processor

A 100% local, zero-cost web application built with **Python, FastAPI, Pillow, piexif, OpenCV**, and a single-page **HTML/CSS/JS** UI to batch-stamp visible GPS Map Camera overlays and rewrite EXIF GPS & DateTime metadata across large batches of photos (10–500+ images) without cloud dependencies or paid APIs.

## Features

- **Reference Photo GPS Extraction**: Reads EXIF GPS Latitude/Longitude (`DMS -> Decimal` with N/S/E/W handling) and orientation/resolution from 1 reference photo.
- **Manual Fallback Coordinates**: Used automatically if the reference photo contains no EXIF GPS tags.
- **Controlled Coordinate Jitter**: Generates unique per-photo coordinates within `±offset` decimal degrees (e.g., `±0.00008° ≈ 5–8 m`), or `0` to keep identical coordinates.
- **Sequential Timestamps**: Increments `DateTime`, `DateTimeOriginal`, and `DateTimeDigitized` sequentially by a configurable gap in minutes (`0` keeps the same time).
- **Orientation-Safe GPS Map Camera Stamp**: Applies `ImageOps.exif_transpose` before rendering a responsive frosted-dark bottom overlay (~17% height) with:
  - Line 1: Common Address (automatic pixel-width word wrapping)
  - Line 2: `Lat {lat:.6f}°  Long {lon:.6f}°`
  - Line 3: Formatted Date & Time + Timezone (`GMT +05:30`)
- **Resilient Batch Export & Cleanup**:
  - Streams uploads to isolated temporary staging directories (originals are never overwritten).
  - Isolates per-file failures so a single corrupted or unsupported file never aborts the batch.
  - Produces a downloadable ZIP with `processed/`, optional `originals/`, `processing_report.csv`, and optional `processing_summary.json`, then deletes temporary files automatically after streaming.

## Project Structure

```text
gps_photo_processor/
├── app/
│   ├── __init__.py
│   ├── main.py          # FastAPI routes, async jobs, ZIP streaming, temp cleanup
│   ├── exif_utils.py    # DMS <-> Decimal conversion, resilient EXIF R/W via piexif
│   ├── image_stamp.py   # EXIF transpose, text wrapping, Pillow + OpenCV overlay
│   └── processor.py     # Batch orchestrator, unique coordinate jitter, CSV/JSON/ZIP builder
├── static/
│   └── index.html       # Responsive single-page drag-and-drop UI
├── tests/
│   └── test_pipeline.py # pytest suite for DMS math, EXIF R/W, stamp rendering, and API
├── requirements.txt
└── README.md
```

## Setup & Running on Windows

1. Open a terminal inside `gps_photo_processor`:
   ```powershell
   cd gps_photo_processor
   ```
2. Activate the virtual environment (or create one with `python -m venv .venv` and `pip install -r requirements.txt`):
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
3. Start the local FastAPI server:
   ```powershell
   uvicorn app.main:app --host 127.0.0.1 --port 8000
   ```
4. Open your browser at **http://127.0.0.1:8000**.

## Running Tests

```powershell
cd gps_photo_processor
.\.venv\Scripts\python.exe -m pytest -v
```
