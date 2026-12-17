"""Pintu masuk aplikasi.

Jalankan dari folder `backend/`:  uvicorn app.main:app --host 0.0.0.0 --port 8000
Satu proses menyajikan API (/api/*) sekaligus frontend statis (/), jadi deploy cukup satu servis.
"""
from __future__ import annotations

import asyncio
import json
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import router
from app.config import Settings, get_settings
from app.services.analysis import JobStore
from app.services.inference import build_predictor


class RevalidatingStaticFiles(StaticFiles):
    """File statis selalu dicek ulang ke server (ETag), supaya browser tidak memakai JS/CSS lama setelah frontend diubah."""

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    logging.basicConfig(level=settings.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log = logging.getLogger("app")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = settings
        app.state.jobs = JobStore()
        app.state.inference_slots = asyncio.Semaphore(settings.max_concurrent_inference)
        app.state.predictor = await asyncio.to_thread(build_predictor, settings)  # model dimuat sekali saat startup
        log.info("siap: %s", app.state.predictor.info().name)
        yield

    app = FastAPI(title="Data Slayer 4.0 - Demo Inferensi", version="1.0.0", lifespan=lifespan, docs_url="/api/docs", openapi_url="/api/openapi.json")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list or ["*"],
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )
    app.include_router(router)

    @app.get("/config.js", include_in_schema=False)
    def runtime_config() -> PlainTextResponse:
        """Konfigurasi runtime untuk frontend, dibuat dari env sehingga image yang sama bisa dipakai di mana saja."""
        payload = {"apiBase": settings.public_api_base.rstrip("/"), "maxUploadMb": settings.max_upload_mb}
        return PlainTextResponse(
            f"window.APP_CONFIG = {json.dumps(payload)};", media_type="application/javascript", headers={"Cache-Control": "no-store"}
        )

    @app.exception_handler(Exception)
    async def unhandled(_, exc: Exception) -> JSONResponse:
        log.exception("kesalahan tak terduga", exc_info=exc)
        return JSONResponse({"detail": "Terjadi kesalahan di server."}, status_code=500)

    if settings.frontend_dir.is_dir():
        app.mount("/", RevalidatingStaticFiles(directory=settings.frontend_dir, html=True), name="frontend")
    else:
        log.warning("frontend_dir %s tidak ada, hanya API yang disajikan", settings.frontend_dir)
    return app


app = create_app()
