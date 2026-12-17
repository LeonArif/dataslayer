"""Semua konfigurasi aplikasi dibaca dari environment variable (atau file .env).

Tidak ada path atau nilai yang ditulis langsung di kode lain: untuk deploy cukup
mengubah variabel di bawah ini (lihat `.env.example`).
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEMO_ROOT = Path(__file__).resolve().parents[2]  # .../leon/demo


class Settings(BaseSettings):
    # .env dicari di demo/ (bukan di folder tempat server dijalankan); di Docker variabel datang dari environment
    model_config = SettingsConfigDict(env_file=DEMO_ROOT / ".env", env_prefix="", extra="ignore", case_sensitive=False)

    # --- server -----------------------------------------------------------------------------------
    app_env: Literal["development", "production"] = "development"
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "info"
    # Daftar origin yang boleh memanggil API (dipisah koma). "*" = semua. Tidak perlu diisi bila
    # frontend dan API disajikan dari satu server (default).
    cors_origins: str = "*"
    # Base URL API untuk frontend. Kosong = origin yang sama. Isi bila frontend di-host terpisah.
    public_api_base: str = ""

    # --- file statis & sampel ---------------------------------------------------------------------
    frontend_dir: Path = DEMO_ROOT / "frontend"
    samples_dir: Path = DEMO_ROOT / "samples"

    # --- batas upload -----------------------------------------------------------------------------
    max_upload_mb: int = Field(default=60, ge=1)
    max_image_files: int = Field(default=300, ge=1)
    max_concurrent_inference: int = Field(default=1, ge=1)
    # Analisis seluruh video: batas detik yang diproses dalam satu pekerjaan (tiap detik = satu klip 30 frame)
    max_analysis_seconds: int = Field(default=60, ge=1)

    # --- model ------------------------------------------------------------------------------------
    # auto  : pakai DINOv3 bila bobot ada, kalau tidak jatuh ke mock (simulasi) dan beri peringatan
    # blend : gabungan penuh 18 model (butuh GPU dan folder models/blend), sama dengan submission
    # dinov3: wajib bobot asli, gagal saat startup bila tidak ada
    # mock  : selalu simulasi (untuk uji UI / deploy tanpa GPU)
    model_backend: Literal["auto", "blend", "dinov3", "mock"] = "auto"
    # Folder berisi <tag>_weights.pt dan <tag>_head.pt dari notebook fine-tune Kaggle (varian EMA).
    model_dir: Path = DEMO_ROOT / "models"
    model_tag: str = "k12_15fps_aug_full"
    model_k: int = Field(default=12, ge=1, le=32)  # jumlah blok teratas yang di-fine-tune
    timm_model: str = "vit_huge_plus_patch16_dinov3.lvd1689m"
    # False = bangun arsitektur tanpa mengunduh bobot DINOv3 (hanya untuk uji; hasil tidak bermakna).
    timm_pretrained: bool = True
    img_h: int = 224
    img_w: int = 400
    device: str = "auto"  # auto | cuda | cpu
    # Token Hugging Face (DINOv3 adalah model gated); dibaca juga dari HF_TOKEN oleh huggingface_hub.
    hf_token: str | None = None
    # Ambang keputusan pada probabilitas cheating model B (jumlah probabilitas 4 aksi cheat).
    decision_threshold: float = Field(default=0.5, gt=0, lt=1)

    @field_validator("cors_origins")
    @classmethod
    def _strip(cls, v: str) -> str:
        return v.strip()

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def weights_path(self) -> Path:
        return self.model_dir / f"{self.model_tag}_weights.pt"

    @property
    def head_path(self) -> Path:
        return self.model_dir / f"{self.model_tag}_head.pt"


@lru_cache
def get_settings() -> Settings:
    return Settings()
