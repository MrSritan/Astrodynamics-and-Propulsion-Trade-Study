"""
Sprint 5 Test Suite: Publication-Grade Engineering Charts & Vizard 3D Export.
"""

from __future__ import annotations

import base64
from pathlib import Path

import pytest

from app import app as flask_app
from engine.plotting import generate_report_charts
from engine.sim_runner import run_basilisk_verification

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


@pytest.fixture(scope="module")
def client():
    flask_app.config["TESTING"] = True
    with flask_app.test_client() as c:
        yield c


def _decode_data_uri(uri: str) -> bytes:
    assert uri.startswith("data:image/png;base64,")
    return base64.b64decode(uri.split(",", 1)[1])


def test_all_four_core_charts_render_valid_pngs_and_save_to_disk(client, tmp_path: Path):
    rep = client.post(
        "/api/analyze",
        json={
            "class_code": "C3",
            "payload_kg": 30.0,
            "sort_by": "isp",
            "mission": {"mode": "preset", "preset_key": "S4_ORBIT_RAISE"},
        },
    ).get_json()

    out = generate_report_charts(rep, save_dir=tmp_path)
    uris = out["data_uris"]
    saved = out["saved_files"]

    for key in ("orbit_geometry", "dv_breakdown", "mass_composition", "pareto_prop_time"):
        raw = _decode_data_uri(uris[key])
        assert raw.startswith(PNG_MAGIC)
        assert len(raw) > 5000
        p = Path(saved[key])
        assert p.is_file()
        assert p.read_bytes().startswith(PNG_MAGIC)


def test_charts_handle_empty_shortlist_and_large_geo_scale_cleanly(client):
    # C5 / 300 kg / S2 GTO->GEO produces 0 single-module CubeSat survivors & GEO-scale radii
    rep = client.post(
        "/api/analyze",
        json={
            "class_code": "C5",
            "payload_kg": 300.0,
            "sort_by": "isp",
            "mission": {"mode": "preset", "preset_key": "S2_GTO_TO_GEO"},
        },
    ).get_json()
    assert rep["screening"]["conditional_family_count"] == 0

    out = generate_report_charts(rep)
    for key in ("orbit_geometry", "dv_breakdown", "mass_composition", "pareto_prop_time"):
        raw = _decode_data_uri(out["data_uris"][key])
        assert raw.startswith(PNG_MAGIC)


def test_charts_include_basilisk_3dof_altitude_plot_after_stage2(client):
    rep = client.post(
        "/api/analyze",
        json={
            "class_code": "C3",
            "payload_kg": 20.0,
            "sort_by": "isp",
            "mission": {"mode": "preset", "preset_key": "S1_LEO_SK"},
        },
    ).get_json()
    ver = run_basilisk_verification(rep, max_candidates=2)

    resp = client.post(
        "/api/charts",
        json={"report": rep, "basilisk_results": ver["results"]},
    )
    assert resp.status_code == 200
    data = resp.get_json()
    assert "basilisk_altitude" in data["charts"]
    assert _decode_data_uri(data["charts"]["basilisk_altitude"]).startswith(PNG_MAGIC)
    assert _decode_data_uri(data["charts"]["orbit_geometry"]).startswith(PNG_MAGIC)


def test_api_vizard_export_writes_real_bin_file(client, tmp_path: Path):
    rep = client.post(
        "/api/analyze",
        json={
            "class_code": "C3",
            "payload_kg": 30.0,
            "sort_by": "isp",
            "mission": {"mode": "preset", "preset_key": "S4_ORBIT_RAISE"},
        },
    ).get_json()

    top_variant = rep["screening"]["shortlist_top5"][0]["variant_name"]
    resp = client.post(
        "/api/vizard/export",
        json={
            "variant_name": top_variant,
            "report": rep,
            "output_dir": str(tmp_path),
            "sim_days": 1.0,
        },
    )
    assert resp.status_code == 200
    data = resp.get_json()
    bin_file = Path(data["bin_path"])
    assert bin_file.is_file()
    assert bin_file.suffix == ".bin"
    assert bin_file.stat().st_size > 1024
    assert "-loadFile" in data["vizard_cmd_linux"]
    assert "-loadFile" in data["vizard_cmd_windows"]
