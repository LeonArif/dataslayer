from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402


def make_jpg(i: int, w: int = 640, h: int = 360) -> bytes:
    img = np.full((h, w, 3), 40 + i * 5, np.uint8)
    cv2.rectangle(img, (10 + i * 8, 50), (110 + i * 8, 150), (200, 90, 30), -1)
    return cv2.imencode(".jpg", img)[1].tobytes()


@pytest.fixture
def samples_dir(tmp_path: Path) -> Path:
    d = tmp_path / "samples" / "clip_a"
    d.mkdir(parents=True)
    for i in range(1, 31):
        (d / f"{i:02d}.jpg").write_bytes(make_jpg(i))
    return tmp_path / "samples"


@pytest.fixture
def settings(tmp_path: Path, samples_dir: Path) -> Settings:
    return Settings(model_backend="mock", samples_dir=samples_dir, frontend_dir=tmp_path / "none", max_upload_mb=5, _env_file=None)


@pytest.fixture
def client(settings: Settings):
    with TestClient(create_app(settings)) as c:
        yield c


@pytest.fixture
def video_bytes(tmp_path: Path) -> bytes:
    path = tmp_path / "v.mp4"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (320, 180))
    for i in range(75):  # 3 detik @ 25 fps
        out.write(cv2.imdecode(np.frombuffer(make_jpg(i % 30, 320, 180), np.uint8), cv2.IMREAD_COLOR))
    out.release()
    return path.read_bytes()
