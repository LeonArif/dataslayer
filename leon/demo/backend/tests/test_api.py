from __future__ import annotations

from conftest import make_jpg


def test_health_and_model(client):
    assert client.get("/api/health").json() == {"status": "ok", "model_loaded": True, "backend": "mock", "is_mock": True}
    info = client.get("/api/model").json()
    assert info["is_mock"] and len(info["actions"]) == 8 and info["frames_per_clip"] == 30


def test_runtime_config(client):
    r = client.get("/config.js")
    assert r.status_code == 200 and "APP_CONFIG" in r.text and "maxUploadMb" in r.text


def test_samples_listing_and_predict(client):
    items = client.get("/api/samples").json()
    assert [i["id"] for i in items] == ["clip_a"]
    assert client.get("/api/samples/clip_a/frames/1").headers["content-type"] == "image/jpeg"
    assert client.get("/api/samples/clip_a/frames/31").status_code == 404
    assert client.get("/api/samples/..%2Fx/frames/1").status_code == 404

    r = client.post("/api/predict/sample/clip_a")
    assert r.status_code == 200
    body = r.json()
    assert body["n_frames"] == 30 and len(body["frame_cheat_probability"]) == 30
    assert abs(sum(a["probability"] for a in body["actions"]) - 1) < 1e-6
    assert body["verdict"] in {"cheat", "normal"} and body["is_mock"] is True
    assert client.post("/api/predict/sample/nope").status_code == 404


def test_predict_is_deterministic(client):
    files = [("files", (f"{i:02d}.jpg", make_jpg(i), "image/jpeg")) for i in range(1, 31)]
    a = client.post("/api/predict", files=files).json()
    b = client.post("/api/predict", files=files).json()
    assert a["cheat_probability"] == b["cheat_probability"]


def test_predict_images_any_count(client):
    files = [("files", (f"{i}.jpg", make_jpg(i), "image/jpeg")) for i in range(7)]
    assert client.post("/api/predict", files=files).json()["n_frames"] == 30


def test_predict_video_with_start_and_fps_resampling(client, video_bytes):
    for start in (0, 1.5, 99):  # 99 diklip ke akhir video
        r = client.post("/api/predict", files=[("files", ("a.mp4", video_bytes, "video/mp4"))], data={"start": str(start)})
        assert r.status_code == 200, r.text


def test_rejects_bad_input(client):
    assert client.post("/api/predict", files=[("files", ("x.txt", b"hello", "text/plain"))]).status_code == 422
    assert client.post("/api/predict", files=[("files", ("x.jpg", b"not an image", "image/jpeg"))]).status_code == 422
    assert client.post("/api/predict", files=[("files", ("x.mp4", b"not a video", "video/mp4"))]).status_code == 422
    assert client.post("/api/predict").status_code == 422


def test_upload_size_limit(client):
    big = b"0" * (6 * 1024 * 1024)
    assert client.post("/api/predict", files=[("files", ("x.mp4", big, "video/mp4"))]).status_code == 413
