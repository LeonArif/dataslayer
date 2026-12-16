"""Endpoint HTTP. Logika berat ada di `app.services`, di sini hanya validasi dan penyusunan respons."""
from __future__ import annotations

import asyncio
import logging
import re
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse

from app.config import Settings
from app.schemas import Health, ModelInfo, Prediction, SampleItem
from app.services import frames as frame_service
from app.services.frames import InputError, UploadedFile
from app.services.inference import run

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api")

_SAMPLE_ID = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")


def _settings(request: Request) -> Settings:
    return request.app.state.settings


def _sample_dirs(settings: Settings) -> dict[str, Path]:
    root = settings.samples_dir
    if not root.is_dir():
        return {}
    return {
        d.name: d
        for d in sorted(root.iterdir())
        if d.is_dir() and _SAMPLE_ID.match(d.name) and len(list(d.glob("*.jpg"))) == frame_service.CLIP_LEN
    }


async def _predict(request: Request, frames) -> Prediction:
    state = request.app.state
    async with state.inference_slots:  # antrean: satu inferensi per slot GPU
        return await asyncio.to_thread(run, state.predictor, frames, state.settings.decision_threshold)


@router.get("/health", response_model=Health)
def health(request: Request) -> Health:
    predictor = request.app.state.predictor
    info = predictor.info()
    return Health(status="ok", model_loaded=True, backend=info.backend, is_mock=info.is_mock)


@router.get("/model", response_model=ModelInfo)
def model_info(request: Request) -> ModelInfo:
    return request.app.state.predictor.info()


@router.get("/samples", response_model=list[SampleItem])
def list_samples(request: Request) -> list[SampleItem]:
    return [
        SampleItem(
            id=sid,
            n_frames=frame_service.CLIP_LEN,
            thumbnail_url=f"/api/samples/{sid}/frames/1",
            frames_url=f"/api/samples/{sid}/frames/{{n}}",
        )
        for sid in _sample_dirs(_settings(request))
    ]


@router.get("/samples/{sample_id}/frames/{n}")
def sample_frame(sample_id: str, n: int, request: Request) -> FileResponse:
    folder = _sample_dirs(_settings(request)).get(sample_id)
    if folder is None or not 1 <= n <= frame_service.CLIP_LEN:
        raise HTTPException(404, "Sampel tidak ditemukan.")
    return FileResponse(folder / f"{n:02d}.jpg", media_type="image/jpeg", headers={"Cache-Control": "public, max-age=86400"})


@router.post("/predict/sample/{sample_id}", response_model=Prediction)
async def predict_sample(sample_id: str, request: Request) -> Prediction:
    folder = _sample_dirs(_settings(request)).get(sample_id)
    if folder is None:
        raise HTTPException(404, "Sampel tidak ditemukan.")
    try:
        frames = await asyncio.to_thread(frame_service.load_sample, folder)
    except InputError as e:
        raise HTTPException(422, str(e)) from e
    return await _predict(request, frames)


@router.post("/predict", response_model=Prediction)
async def predict_upload(
    request: Request,
    files: list[UploadFile] = File(..., description="Satu video, atau gambar-gambar frame"),
    start: float = Form(0.0, ge=0, description="Detik mulai (khusus video)"),
) -> Prediction:
    settings = _settings(request)
    if len(files) > settings.max_image_files:
        raise HTTPException(413, f"Maksimal {settings.max_image_files} file per permintaan.")

    uploaded: list[UploadedFile] = []
    total = 0
    for f in files:
        data = await f.read(settings.max_upload_bytes - total + 1)
        total += len(data)
        if total > settings.max_upload_bytes:
            raise HTTPException(413, f"Ukuran total melebihi {settings.max_upload_mb} MB.")
        uploaded.append(UploadedFile(f.filename or "file", data))

    try:
        frames = await asyncio.to_thread(frame_service.load_clip, uploaded, start)
    except InputError as e:
        raise HTTPException(422, str(e)) from e
    return await _predict(request, frames)
