"""
Sprint 3 Test Suite: Flask Web Backend & Technical Analysis Report Endpoints.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from app import app as flask_app


@pytest.fixture(scope="module")
def client():
    flask_app.config["TESTING"] = True
    with flask_app.test_client() as c:
        yield c


def test_index_html_renders_report_layout(client):
    resp = client.get("/")
    assert resp.status_code == 200
    html = resp.data.decode("utf-8")
    assert "Satellite Properties" in html
    assert "Mission Details" in html
    assert "Input Specification &amp; Spacecraft Envelope" in html
    assert "Mission Requirements &amp; Astrodynamics Analysis" in html
    assert "Propulsion Trade Study &amp; Shortlist Analysis" in html
    assert "Transfer Technique" in html
    assert "Burns / Transfer Orbits" in html
    assert 'data-sort="isp"' in html
    assert 'data-sort="wet_mass"' in html
    assert 'data-sort="time"' in html


def test_api_config_returns_metadata_classes_and_presets(client):
    resp = client.get("/api/config")
    assert resp.status_code == 200
    data = resp.get_json()
    assert len(data["classes"]) == 5
    assert len(data["presets"]) == 14
    assert data["workbook"]["filename"] == "satellite_propulsion_database_v6.xlsx"
    assert len(data["workbook"]["sha256_short"]) == 12
    assert "available" in data["basilisk"]


def test_api_analyze_c1_leo_reference_case(client):
    resp = client.post(
        "/api/analyze",
        json={
            "class_code": "C1",
            "payload_kg": 0.5,
            "sort_by": "isp",
            "mission": {"mode": "preset", "preset_key": "AXIS1_LEO"},
        },
    )
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["mission"]["onboard_dv_impulsive_mps"] == pytest.approx(199.5, abs=0.05)
    assert data["mission"]["design_dv_mps"] == pytest.approx(219.45, abs=0.05)
    assert data["screening"]["conditional_family_count"] == 7
    top5 = data["screening"]["shortlist_top5"]
    assert len(top5) == 5
    assert top5[0]["variant_name"] == "11a FEEP - In"
    assert top5[0]["trajectory"]["transfer_technique"]
    assert top5[0]["trajectory"]["burns_or_revs_display"]
    assert len(data["screening"]["all_variants"]) == 37
    assert len(data["screening"]["propellantless"]) == 3


def test_api_analyze_custom_orbit_transfer_and_sort_toggles(client):
    base_req = {
        "class_code": "C3",
        "payload_kg": 30.0,
        "mission": {
            "mode": "custom",
            "hp1_km": 400.0,
            "ha1_km": 400.0,
            "inc1_deg": 0.0,
            "hp2_km": 1100.0,
            "ha2_km": 1100.0,
            "inc2_deg": 0.0,
            "lv_delivery": "onboard_full",
            "sk_mode": "none",
            "mission_years": 0.0,
            "disposal": "auto",
            "mission_window_days": 400.0,
            "apply_spiral_dv_penalty": True,
        },
    }

    r_isp = client.post("/api/analyze", json={**base_req, "sort_by": "isp"}).get_json()
    r_mass = client.post("/api/analyze", json={**base_req, "sort_by": "wet_mass"}).get_json()
    r_time = client.post("/api/analyze", json={**base_req, "sort_by": "time"}).get_json()

    assert r_isp["mission"]["transfer_dv_impulsive_mps"] == pytest.approx(367.5, abs=1.5)
    assert r_isp["screening"]["shortlist_top5"][0]["isp_s"] >= r_isp["screening"]["shortlist_top5"][-1]["isp_s"]

    masses = [x["satellite_wet_kg"] for x in r_mass["screening"]["shortlist_top5"]]
    assert masses == sorted(masses)

    times = [x["elapsed_burn_days"] for x in r_time["screening"]["shortlist_top5"]]
    assert times == sorted(times)


def test_api_analyze_rejects_invalid_inputs(client):
    r1 = client.post("/api/analyze", json={"class_code": "C1", "payload_kg": -2.0})
    assert r1.status_code == 400
    assert "error" in r1.get_json()

    r2 = client.post("/api/analyze", json={"class_code": "C99", "payload_kg": 1.0})
    assert r2.status_code == 400


def test_api_export_csv_writes_to_chosen_folder(client, tmp_path: Path):
    resp = client.post(
        "/api/export-csv",
        json={
            "class_code": "C1",
            "payload_kg": 0.5,
            "sort_by": "isp",
            "output_dir": str(tmp_path),
            "mission": {"mode": "preset", "preset_key": "AXIS1_LEO"},
        },
    )
    assert resp.status_code == 200
    data = resp.get_json()
    saved = Path(data["saved_path"])
    assert saved.is_file()
    text = saved.read_text(encoding="utf-8")
    assert "transfer_technique" in text
    assert "11a FEEP - In" in text
