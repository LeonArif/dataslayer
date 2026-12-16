"""Uji jalur model asli (DinoV3Predictor) dengan checkpoint palsu berinisialisasi acak.

Bobot Kaggle tidak ikut repo, jadi uji ini hanya membuktikan bahwa format file, pemuatan bobot, bentuk
tensor dan postprocess benar, BUKAN kualitas prediksi. Dilewati bila torch/timm tidak terpasang.
"""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
timm = pytest.importorskip("timm")

from app.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402
from app.services.inference import build_predictor, run  # noqa: E402

K = 2  # K kecil supaya uji cepat; arsitektur lain sama dengan ViT-H+


def _fake_checkpoint(tmp_path, tag):
    base = timm.create_model("vit_huge_plus_patch16_dinov3.lvd1689m", pretrained=False, num_classes=0, img_size=(224, 400))
    n = len(base.blocks)
    weights = {"K": K, "blocks": {i: base.blocks[i].state_dict() for i in range(n - K, n)}, "norm": base.norm.state_dict()}
    dim = 2 * base.num_features
    head = {"0.running_mean": torch.zeros(dim), "0.running_var": torch.ones(dim), "2.weight": torch.randn(8, dim) * 0.02, "2.bias": torch.zeros(8)}
    torch.save(weights, tmp_path / f"{tag}_weights.pt")
    torch.save(head, tmp_path / f"{tag}_head.pt")


@pytest.fixture(scope="module")
def predictor(tmp_path_factory):
    d = tmp_path_factory.mktemp("ckpt")
    _fake_checkpoint(d, "fake")
    s = Settings(model_backend="dinov3", model_dir=d, model_tag="fake", model_k=K, timm_pretrained=False, device="cpu", _env_file=None)
    return build_predictor(s), s


@pytest.mark.slow
def test_output_shape_and_normalisation(predictor):
    p, s = predictor
    frames = [np.random.default_rng(i).integers(0, 255, (360, 640, 3), dtype=np.uint8) for i in range(30)]
    lp = p.frame_log_probs(frames)
    assert lp.shape == (30, 8) and np.isfinite(lp).all()
    assert np.allclose(np.exp(lp).sum(1), 1, atol=1e-4)
    out = run(p, frames, s.decision_threshold)
    assert not out.is_mock and out.n_frames == 30


def test_missing_weights_fail_fast(tmp_path):
    s = Settings(model_backend="dinov3", model_dir=tmp_path, _env_file=None)
    with pytest.raises(FileNotFoundError):
        build_predictor(s)


def test_auto_falls_back_to_mock(tmp_path):
    s = Settings(model_backend="auto", model_dir=tmp_path, _env_file=None)
    assert build_predictor(s).is_mock
