"""Sampel kompetisi dibaca apa adanya; masukan lain tetap lewat format test (640x360 + JPEG q90)."""
from __future__ import annotations

import cv2
import numpy as np
import pytest
from conftest import make_jpg

from app.services import frames as fs


def _sample_folder(tmp_path, jpgs):
    folder = tmp_path / "clip"
    folder.mkdir()
    for i, data in enumerate(jpgs, start=1):
        (folder / f"{i:02d}.jpg").write_bytes(data)
    return folder


def test_load_sample_reads_test_jpegs_without_recompression(tmp_path):
    jpgs = [make_jpg(i) for i in range(1, 31)]
    frames = fs.load_sample(_sample_folder(tmp_path, jpgs))
    assert len(frames) == 30
    for frame, data in zip(frames, jpgs):
        expected = cv2.cvtColor(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        assert frame.shape == (360, 640, 3)
        assert np.array_equal(frame, expected)


def test_load_sample_resizes_frames_that_are_not_test_size(tmp_path):
    jpgs = [make_jpg(i, 320, 180) for i in range(1, 31)]
    frames = fs.load_sample(_sample_folder(tmp_path, jpgs))
    assert all(f.shape == (360, 640, 3) for f in frames)


def test_load_sample_needs_all_30_frames(tmp_path):
    with pytest.raises(fs.InputError):
        fs.load_sample(_sample_folder(tmp_path, [make_jpg(1)]))
