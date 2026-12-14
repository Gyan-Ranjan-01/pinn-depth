"""
Unit and integration tests for FastAPI backend.
"""

import base64
import os
import io
import pytest
from fastapi.testclient import TestClient
from PIL import Image
import numpy as np

from api.app import app
from api.utils import detect_sky_mask, encode_hologram_data_png, depth_to_point_cloud_json

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "device" in data


def test_index_html_serving():
    response = client.get("/")
    assert response.status_code == 200
    assert "PINN Relative Depth" in response.text


def test_samples_endpoint():
    response = client.get("/api/samples")
    assert response.status_code == 200
    samples = response.json()
    assert isinstance(samples, list)
    assert len(samples) > 0


def test_predict_with_sample():
    response = client.post("/api/predict", data={"sample_id": "urban_street", "colormap": "turbo"})
    if response.status_code != 200:
        print("ERROR DETAIL:", response.json())
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert "depth_map_png" in data
    assert "original_image" in data
    assert "probe_grid" in data
    assert "physics" in data
    assert "hologram_data_png" in data
    assert "hologram_grid_size" in data
    assert "sky_coverage" in data

    hw, hh = data["hologram_grid_size"]
    assert hw * hh <= 58000
    assert data["hologram_data_png"].startswith("data:image/png;base64,")
    raw_bytes = base64.b64decode(data["hologram_data_png"].split(",", 1)[1])
    packed_im = Image.open(io.BytesIO(raw_bytes))
    assert packed_im.size == (hw, hh)


def test_mesh_3d_sky_filter_and_depth_range():
    resp_all = client.post(
        "/api/mesh-3d",
        data={"sample_id": "urban_street", "filter_sky": "false", "depth_min": "0.0", "depth_max": "1.0"},
    )
    assert resp_all.status_code == 200
    all_cloud = resp_all.json()

    resp_filtered = client.post(
        "/api/mesh-3d",
        data={"sample_id": "urban_street", "filter_sky": "true", "depth_min": "0.0", "depth_max": "0.85"},
    )
    assert resp_filtered.status_code == 200
    filtered_cloud = resp_filtered.json()

    assert all_cloud["num_points"] > filtered_cloud["num_points"] > 0
    assert filtered_cloud["sky_filtered_count"] > 0
    assert len(filtered_cloud["positions"]) == filtered_cloud["num_points"] * 3
    assert len(filtered_cloud["colors"]) == filtered_cloud["num_points"] * 3


def test_sky_detection_preserves_close_foreground():
    H, W = 100, 120
    rgb = np.zeros((H, W, 3), dtype=np.uint8)
    # Upper half: smooth bright blue sky
    rgb[:45, :, :] = [145, 200, 248]
    # Lower half: textured close foreground white flower / bright object
    rgb[55:, 30:90, :] = [245, 245, 240]
    depth = np.linspace(0.95, 0.15, H, dtype=np.float32)[:, None] * np.ones((1, W), dtype=np.float32)

    sky = detect_sky_mask(depth, rgb, airlight=[0.85, 0.90, 0.96])
    assert sky[:40, :].mean() > 0.8
    assert sky[60:, :].mean() == 0.0


def test_compare_points():
    # 3x3 dummy grid where row 0 is far (1.0) and row 2 is near (0.2)
    dummy_grid = [
        [0.9, 0.9, 0.9],
        [0.5, 0.5, 0.5],
        [0.2, 0.2, 0.2],
    ]
    payload = {
        "point_a": [1, 2],  # Bottom (near, 0.2)
        "point_b": [1, 0],  # Top (far, 0.9)
        "depth_grid": dummy_grid,
    }
    response = client.post("/api/compare", json=payload)
    assert response.status_code == 200
    res = response.json()
    assert "Point A" in res["closer"]


def test_predict_cache_reuses_depth_across_colormaps():
    r1 = client.post("/api/predict", data={"sample_id": "garden", "colormap": "thermal_ironbow"})
    r2 = client.post("/api/predict", data={"sample_id": "garden", "colormap": "viridis"})
    r3 = client.post("/api/predict", data={"sample_id": "garden", "colormap": "viridis"})

    assert r1.status_code == 200
    assert r2.status_code == 200
    assert r3.status_code == 200

    d1 = r1.json()
    d2 = r2.json()
    d3 = r3.json()
    assert d1["probe_grid"] == d2["probe_grid"]
    assert d1["hologram_data_png"] == d2["hologram_data_png"]
    assert d1["depth_map_png"] != d2["depth_map_png"]
    assert d2["depth_map_png"] == d3["depth_map_png"]
