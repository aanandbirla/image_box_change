"""FastAPI application for the Bulk GPS Map Camera Photo Batch Processor."""

from __future__ import annotations

import shutil
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from starlette.background import BackgroundTask
from starlette.datastructures import UploadFile as StarletteUploadFile

from .exif_utils import read_reference_metadata, validate_coordinates
from .ocr_utils import extract_stamp_from_image
from .processor import (
    BatchConfig,
    BatchResult,
    InputPhotoItem,
    process_batch,
    sanitize_filename,
)

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"
INDEX_HTML = STATIC_DIR / "index.html"

CHUNK_SIZE = 1024 * 1024  # 1 MiB streaming write chunks
MAX_REFERENCE_BYTES = 50 * 1024 * 1024
JOB_TTL_SECONDS = 30 * 60

app = FastAPI(
    title="Bulk GPS Map Camera Photo Batch Processor",
    description="100% local batch EXIF GPS/DateTime updater and GPS Map Camera stamp renderer.",
    version="1.0.0",
)


@dataclass
class JobState:
    """In-memory progress state for an asynchronous batch processing job."""

    job_id: str
    temp_dir: Path
    zip_path: Path
    config: BatchConfig
    total: int
    processed: int = 0
    succeeded: int = 0
    failed: int = 0
    current_file: str = ""
    status: str = "queued"  # queued | processing | completed | failed
    error: str = ""
    created_at: float = field(default_factory=time.time)
    completed_at: float | None = None
    sample_rows: list[dict[str, str]] = field(default_factory=list)


_JOBS: dict[str, JobState] = {}
_JOBS_LOCK = threading.Lock()


def _cleanup_dir(path: Path) -> None:
    """Safely remove a temporary directory tree."""
    shutil.rmtree(path, ignore_errors=True)


def _cleanup_job(job_id: str) -> None:
    """Remove job state and delete its temporary directory after ZIP download."""
    with _JOBS_LOCK:
        job = _JOBS.pop(job_id, None)
    if job is not None:
        _cleanup_dir(job.temp_dir)


def _reap_stale_jobs() -> None:
    """Delete expired jobs whose ZIPs were never downloaded."""
    now = time.time()
    expired: list[JobState] = []
    with _JOBS_LOCK:
        for job_id, job in list(_JOBS.items()):
            if now - job.created_at > JOB_TTL_SECONDS and job.status in ("completed", "failed"):
                expired.append(_JOBS.pop(job_id))
    for job in expired:
        _cleanup_dir(job.temp_dir)


def _parse_bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("true", "1", "yes", "on"):
        return True
    if text in ("false", "0", "no", "off"):
        return False
    return default


def _parse_float(value: Any, field_name: str, default: float | None = None) -> float:
    if value is None or str(value).strip() == "":
        if default is not None:
            return default
        raise HTTPException(status_code=400, detail=f"Missing required field: {field_name}")
    try:
        return float(str(value).strip())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid number for {field_name}.") from exc


def _parse_optional_float(value: Any, field_name: str) -> float | None:
    if value is None or str(value).strip() == "":
        return None
    return _parse_float(value, field_name)


def _parse_datetime(value: Any) -> datetime:
    if value is None or not str(value).strip():
        raise HTTPException(status_code=400, detail="Start Date & Time is required.")
    raw = str(value).strip()
    try:
        return datetime.fromisoformat(raw)
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail="Invalid Start Date & Time format. Expected ISO datetime (YYYY-MM-DDTHH:MM).",
        ) from exc


async def _save_upload_stream(upload: StarletteUploadFile, dest_path: Path) -> None:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    with dest_path.open("wb") as out_file:
        while True:
            chunk = await upload.read(CHUNK_SIZE)
            if not chunk:
                break
            out_file.write(chunk)
    await upload.close()


async def _stage_batch_request(
    request: Request,
) -> tuple[Path, list[InputPhotoItem], BatchConfig]:
    """Parse multipart form data, resolve coordinates, and stage target photos on disk."""
    temp_dir = Path(tempfile.mkdtemp(prefix="gps_batch_"))
    try:
        form = await request.form(max_files=5000, max_fields=5000)

        ref_upload = form.get("reference_photo")
        if not isinstance(ref_upload, StarletteUploadFile) or not ref_upload.filename:
            raise HTTPException(status_code=400, detail="Please upload 1 Reference Photo.")

        ref_bytes = await ref_upload.read(MAX_REFERENCE_BYTES + 1)
        await ref_upload.close()
        if not ref_bytes:
            raise HTTPException(status_code=400, detail="Reference photo is empty.")
        if len(ref_bytes) > MAX_REFERENCE_BYTES:
            raise HTTPException(status_code=400, detail="Reference photo exceeds 50 MB limit.")

        try:
            ref_meta = read_reference_metadata(ref_bytes)
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Could not read Reference Photo as a valid image: {exc}",
            ) from exc

        fallback_lat = _parse_optional_float(form.get("fallback_lat"), "fallback_lat")
        fallback_lon = _parse_optional_float(form.get("fallback_lon"), "fallback_lon")

        if ref_meta.has_gps and ref_meta.latitude is not None and ref_meta.longitude is not None:
            base_lat, base_lon = ref_meta.latitude, ref_meta.longitude
            coord_source = "reference_exif"
        elif fallback_lat is not None and fallback_lon is not None:
            try:
                base_lat, base_lon = validate_coordinates(fallback_lat, fallback_lon)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            coord_source = "manual_fallback"
        else:
            ocr_res = await run_in_threadpool(extract_stamp_from_image, ref_bytes)
            if ocr_res.ocr_lat is not None and ocr_res.ocr_lon is not None:
                base_lat, base_lon = ocr_res.ocr_lat, ocr_res.ocr_lon
                coord_source = "ocr_fallback"
            else:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "Reference photo has no EXIF or OCR GPS coordinates. "
                        "Please enter valid Manual Fallback Latitude and Longitude."
                    ),
                )

        raw_targets = form.getlist("target_photos")
        target_uploads = [
            f for f in raw_targets if isinstance(f, StarletteUploadFile) and f.filename
        ]
        if not target_uploads:
            raise HTTPException(
                status_code=400, detail="Please upload at least one Target Photo."
            )

        location_title = str(form.get("location_title") or "").strip()
        address = str(form.get("address") or "").strip()
        if not address:
            raise HTTPException(status_code=400, detail="Full Address is required.")

        start_dt = _parse_datetime(form.get("start_datetime"))
        time_gap = _parse_float(form.get("time_gap_minutes"), "time_gap_minutes", default=2.0)
        gps_offset = _parse_float(form.get("gps_offset"), "gps_offset", default=0.00008)
        if gps_offset < 0 or gps_offset > 10:
            raise HTTPException(
                status_code=400,
                detail="GPS Variation Range must be between 0 and 10 degrees.",
            )

        timezone_label = str(form.get("timezone_label") or "GMT +05:30").strip() or "GMT +05:30"
        preserve_originals = _parse_bool(form.get("preserve_originals"), True)
        include_json_summary = _parse_bool(form.get("include_json_summary"), True)
        show_india_flag = _parse_bool(form.get("show_india_flag"), True)

        ref_path = temp_dir / "reference_photo"
        ref_path.write_bytes(ref_bytes)

        input_dir = temp_dir / "inputs"
        staged_items: list[InputPhotoItem] = []
        for idx, upload in enumerate(target_uploads):
            safe_name = sanitize_filename(upload.filename or f"photo_{idx + 1}.jpg")
            staged_path = input_dir / f"{idx:05d}_{safe_name}"
            await _save_upload_stream(upload, staged_path)
            staged_items.append(
                InputPhotoItem(original_filename=upload.filename or safe_name, source_path=staged_path)
            )

        config = BatchConfig(
            address=address,
            location_title=location_title,
            start_datetime=start_dt,
            time_gap_minutes=time_gap,
            gps_offset=gps_offset,
            base_lat=base_lat,
            base_lon=base_lon,
            coordinate_source=coord_source,
            timezone_label=timezone_label,
            preserve_originals=preserve_originals,
            include_json_summary=include_json_summary,
            show_india_flag=show_india_flag,
            reference_photo_path=ref_path,
        )
        return temp_dir, staged_items, config
    except Exception:
        _cleanup_dir(temp_dir)
        raise


@app.get("/", include_in_schema=False)
async def serve_index() -> FileResponse:
    """Serve the single-page frontend UI."""
    if not INDEX_HTML.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(INDEX_HTML)


@app.get("/api/health")
async def health_check() -> dict[str, str]:
    """Health check endpoint."""
    return {"status": "ok"}


@app.post("/api/inspect-reference")
async def inspect_reference(reference_photo: UploadFile = File(...)) -> JSONResponse:
    """Inspect a reference photo and return extracted GPS, EXIF datetime, and dimensions."""
    data = await reference_photo.read(MAX_REFERENCE_BYTES + 1)
    await reference_photo.close()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded reference photo is empty.")
    if len(data) > MAX_REFERENCE_BYTES:
        raise HTTPException(status_code=400, detail="Reference photo exceeds 50 MB limit.")

    try:
        meta = await run_in_threadpool(read_reference_metadata, data)
    except Exception as exc:
        raise HTTPException(
            status_code=400, detail=f"Unable to decode reference image: {exc}"
        ) from exc

    ocr_res = await run_in_threadpool(extract_stamp_from_image, data)
    # Only expose OCR Lat/Long as fallback when EXIF GPS metadata is missing.
    ocr_lat = round(ocr_res.ocr_lat, 6) if (not meta.has_gps and ocr_res.ocr_lat is not None) else None
    ocr_lon = round(ocr_res.ocr_lon, 6) if (not meta.has_gps and ocr_res.ocr_lon is not None) else None

    return JSONResponse(
        {
            "filename": reference_photo.filename,
            "has_gps": meta.has_gps,
            "latitude": round(meta.latitude, 6) if meta.latitude is not None else None,
            "longitude": round(meta.longitude, 6) if meta.longitude is not None else None,
            "datetime_original": meta.datetime_original,
            "width": meta.width,
            "height": meta.height,
            "orientation": meta.orientation,
            "image_format": meta.image_format,
            "ocr_status": ocr_res.ocr_status,
            "extracted_title": ocr_res.extracted_title,
            "extracted_address": ocr_res.extracted_address,
            "ocr_lat": ocr_lat,
            "ocr_lon": ocr_lon,
            "ocr_error": ocr_res.error,
            "ocr_warning": ocr_res.ocr_warning,
        }
    )


@app.post("/api/process")
async def process_batch_sync(request: Request) -> FileResponse:
    """Process uploaded photos synchronously and stream the output ZIP archive."""
    temp_dir, staged_items, config = await _stage_batch_request(request)
    zip_path = temp_dir / "gps_stamped_batch.zip"

    try:
        result: BatchResult = await run_in_threadpool(
            process_batch, staged_items, config, zip_path
        )
    except Exception as exc:
        _cleanup_dir(temp_dir)
        raise HTTPException(status_code=500, detail=f"Batch processing failed: {exc}") from exc

    timestamp_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    headers = {
        "X-Total-Files": str(result.total_files),
        "X-Succeeded-Files": str(result.succeeded),
        "X-Failed-Files": str(result.failed),
        "X-Coordinate-Source": config.coordinate_source,
        "X-Base-Lat": f"{config.base_lat:.6f}",
        "X-Base-Lon": f"{config.base_lon:.6f}",
    }
    return FileResponse(
        path=result.zip_path,
        media_type="application/zip",
        filename=f"gps_stamped_photos_{timestamp_tag}.zip",
        headers=headers,
        background=BackgroundTask(_cleanup_dir, temp_dir),
    )


def _run_job_worker(job_id: str, staged_items: list[InputPhotoItem]) -> None:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if job is None:
            return
        job.status = "processing"

    def on_progress(done: int, total: int, filename: str, row_status: str) -> None:
        with _JOBS_LOCK:
            current = _JOBS.get(job_id)
            if current is None:
                return
            current.processed = done
            current.current_file = filename
            if row_status == "success":
                current.succeeded += 1
            else:
                current.failed += 1

    try:
        result = process_batch(
            items=staged_items,
            config=job.config,
            output_zip_path=job.zip_path,
            progress_callback=on_progress,
        )
        # Remove staged raw inputs immediately to reclaim disk space while ZIP awaits download.
        _cleanup_dir(job.temp_dir / "inputs")
        with _JOBS_LOCK:
            current = _JOBS.get(job_id)
            if current is not None:
                current.status = "completed"
                current.completed_at = time.time()
                current.sample_rows = [
                    {
                        "original_filename": r.original_filename,
                        "output_filename": r.output_filename,
                        "applied_title": r.applied_title,
                        "applied_address": r.applied_address,
                        "applied_lat": r.applied_lat,
                        "applied_lon": r.applied_lon,
                        "applied_datetime": r.applied_datetime,
                        "stamp_mode": r.stamp_mode,
                        "status": r.status,
                        "error_message": r.error_message,
                    }
                    for r in result.rows[:100]
                ]
    except Exception as exc:
        with _JOBS_LOCK:
            current = _JOBS.get(job_id)
            if current is not None:
                current.status = "failed"
                current.error = str(exc)
                current.completed_at = time.time()


@app.post("/api/jobs")
async def create_processing_job(request: Request) -> JSONResponse:
    """Create an asynchronous batch processing job for live UI progress tracking."""
    _reap_stale_jobs()
    temp_dir, staged_items, config = await _stage_batch_request(request)
    job_id = uuid.uuid4().hex
    zip_path = temp_dir / "gps_stamped_batch.zip"

    job = JobState(
        job_id=job_id,
        temp_dir=temp_dir,
        zip_path=zip_path,
        config=config,
        total=len(staged_items),
    )
    with _JOBS_LOCK:
        _JOBS[job_id] = job

    worker = threading.Thread(
        target=_run_job_worker,
        args=(job_id, staged_items),
        daemon=True,
        name=f"gps-batch-{job_id[:8]}",
    )
    worker.start()

    return JSONResponse(
        {
            "job_id": job_id,
            "total": job.total,
            "coordinate_source": config.coordinate_source,
            "base_latitude": round(config.base_lat, 6),
            "base_longitude": round(config.base_lon, 6),
        },
        status_code=202,
    )


@app.get("/api/jobs/{job_id}")
async def get_job_status(job_id: str) -> JSONResponse:
    """Return live progress and summary stats for a batch job."""
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found or already downloaded.")
        payload = {
            "job_id": job.job_id,
            "status": job.status,
            "total": job.total,
            "processed": job.processed,
            "succeeded": job.succeeded,
            "failed": job.failed,
            "current_file": job.current_file,
            "error": job.error,
            "coordinate_source": job.config.coordinate_source,
            "base_latitude": round(job.config.base_lat, 6),
            "base_longitude": round(job.config.base_lon, 6),
            "sample_rows": job.sample_rows if job.status == "completed" else [],
        }
    return JSONResponse(payload)


@app.get("/api/jobs/{job_id}/download")
async def download_job_zip(job_id: str) -> FileResponse:
    """Stream the completed ZIP archive and clean up temporary files afterwards."""
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found or already downloaded.")
        if job.status != "completed" or not job.zip_path.exists():
            raise HTTPException(status_code=409, detail="Job is not ready for download.")
        zip_path = job.zip_path

    timestamp_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    return FileResponse(
        path=zip_path,
        media_type="application/zip",
        filename=f"gps_stamped_photos_{timestamp_tag}.zip",
        background=BackgroundTask(_cleanup_job, job_id),
    )
