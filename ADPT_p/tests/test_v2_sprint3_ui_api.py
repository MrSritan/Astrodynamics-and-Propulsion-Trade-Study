"""
Workbench V2 — Sprint 3 Verification Suite:
  1. Dark-Mode Multi-Tab Workbench HTML Shell & Minimal Tab-Only Sidebar
  2. Per-Tab Live Preview Endpoints (`/api/preview/{satellite,mission,assumptions}`)
     including live Dark-Mode 3-Axis Orthogonal Orbit Projections on Tab 2
  3. Organized JSON Preset REST API (`/api/presets/<category>`)
  4. Full `/api/analyze` support for `mode="planner"` + explicit Payload Battery
"""

from __future__ import annotations

import base64
import io
import re
from pathlib import Path

import pytest
from PIL import Image

from app import app as flask_app


@pytest.fixture(scope="module")
def client():
    flask_app.config["TESTING"] = True
    with flask_app.test_client() as c:
        yield c


def _data_uri_luminance(uri: str) -> float:
    assert uri.startswith("data:image/png;base64,")
    raw = base64.b64decode(uri.split(",", 1)[1])
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    r, g, b = img.getpixel((4, 4))
    return 0.299 * r + 0.587 * g + 0.114 * b


def test_v2_workbench_shell_dark_mode_minimal_sidebar_and_light_report(client):
    resp = client.get("/")
    assert resp.status_code == 200
    html = resp.data.decode("utf-8")

    # Dark mode root shell
    assert 'class="workbench-dark"' in html

    # Extract sidebar HTML and verify it contains all 4 tabs and NO numeric/orbit input fields
    m_sb = re.search(r"<aside[^>]*class=\"wb-sidebar[^\"]*\"[^>]*>(.*?)</aside>", html, re.S)
    assert m_sb is not None
    sb_html = m_sb.group(1)
    assert 'data-tab="satellite"' in sb_html
    assert 'data-tab="mission"' in sb_html
    assert 'data-tab="assumptions"' in sb_html
    assert 'data-tab="report"' in sb_html
    assert "<input" not in sb_html

    # Every input tab has all 3 buttons (Save Preset, Save, Save & Confirm) + Zone B live output box
    for tab in ("satellite", "mission", "assumptions"):
        assert f'class="btn-dark-ghost btn-save-preset" data-tab="{tab}"' in html
        assert f'class="btn-dark-secondary btn-save-tab" data-tab="{tab}"' in html
        assert f'class="btn-dark-primary btn-confirm-tab" data-tab="{tab}"' in html
        assert f'id="live-{tab}-body"' in html

    # Light-mode report sheet strictly inside Tab 4
    assert 'id="report-paper"' in html
    assert 'class="report-paper"' in html
    assert "MechJeb Maneuver Planner" in html


def test_api_config_exposes_v2_catalogs_and_defaults(client):
    resp = client.get("/api/config")
    assert resp.status_code == 200
    cfg = resp.get_json()
    assert len(cfg["maneuver_catalog"]) == 14
    assert len(cfg["time_refs"]) == 11
    assert set(cfg["preset_categories"]) == {"satellite", "mission", "assumptions", "full_config"}
    assert cfg["default_assumptions"]["array_w_per_m2"] == 280.0
    assert cfg["default_assumptions"]["payload_battery_mode"] == "bundled"


def test_api_preview_satellite_explicit_payload_battery(client):
    resp = client.post(
        "/api/preview/satellite",
        json={
            "class_code": "C3",
            "payload_kg": 25.0,
            "drag_area_m2": 0.3,
            "assumptions": {
                "payload_battery_mode": "explicit",
                "payload_eclipse_power_w": 300.0,
                "payload_eclipse_hours": 0.80,
                "payload_batt_dod": 0.80,
                "battery_wh_per_kg": 200.0,
            },
        },
    )
    assert resp.status_code == 200
    d = resp.get_json()
    assert d["class_code"] == "C3"
    # 300 W * 0.8 h = 240 Wh / (200 * 0.8) = 1.5 kg
    assert d["payload_battery"]["mass_kg"] == pytest.approx(1.5, rel=1e-4)
    assert d["baseline_non_prop_fixed_kg"] == pytest.approx(26.5, rel=1e-4)
    assert d["feasible_before_prop"] is True


def test_api_preview_mission_planner_returns_dark_mode_3axis_projection(client):
    resp = client.post(
        "/api/preview/mission",
        json={
            "theme": "dark",
            "mission": {
                "mode": "planner",
                "hp1_km": 400.0,
                "ha1_km": 400.0,
                "inc1_deg": 28.5,
                "raan1_deg": 35.0,
                "lv_delivery": "onboard_full",
                "sk_mode": "none",
                "mission_years": 0.0,
                "disposal": "none",
                "maneuver_plan": [
                    {
                        "op": "COMBINED_TRANSFER_PLANE",
                        "time_ref": "OPTIMAL",
                        "target_alt_km": 35786.0,
                        "target_inc_deg": 0.0,
                        "target_raan_deg": 0.0,
                    }
                ],
            },
        },
    )
    assert resp.status_code == 200
    d = resp.get_json()
    assert d["mode"] == "planner"
    assert d["onboard_dv_impulsive_mps"] == pytest.approx(4196.3, abs=10.0)
    assert d["maneuver_plan_result"]["total_savings_vs_separate_mps"] > 500.0
    assert len(d["maneuvers"]) == 2
    assert _data_uri_luminance(d["orbit_projections_3axis_uri"]) < 40.0


def test_api_preview_assumptions_power_scaling(client):
    resp = client.post(
        "/api/preview/assumptions",
        json={
            "class_code": "C3",
            "assumptions": {
                "dv_multiplier": 1.15,
                "duty_fraction": 0.50,
                "array_w_per_kg": 80.0,
                "array_w_per_m2": 320.0,
                "battery_wh_per_kg": 200.0,
                "battery_hours": 0.60,
                "prop_batt_dod": 0.80,
                "override_upper_mass_kg": 180.0,
            },
        },
    )
    assert resp.status_code == 200
    d = resp.get_json()
    assert d["effective_limits"]["has_overrides"] is True
    assert d["effective_limits"]["upper_mass_kg"] == 180.0
    # 50 W avg / 320 W/m^2 = 0.15625 m^2 per 100 W firing (rounded to 4 decimals)
    assert d["power_scaling_per_100w"]["solar_array_m2"] == pytest.approx(50.0 / 320.0, abs=1e-3)


def test_api_presets_crud_organized_subfolders(client, tmp_path: Path):
    out_str = str(tmp_path)
    # Save satellite preset
    r_save = client.post(
        "/api/presets/satellite",
        json={
            "name": "C3 EO Platform",
            "description": "40 kg optical payload",
            "output_dir": out_str,
            "data": {"class_code": "C3", "payload_kg": 40.0, "drag_area_m2": 0.35},
        },
    )
    assert r_save.status_code == 200
    meta = r_save.get_json()["saved"]
    assert meta["relative_path"] == "presets/satellite/C3_EO_Platform.json"
    assert (tmp_path / "presets" / "satellite" / "C3_EO_Platform.json").is_file()

    # List & load
    r_list = client.get(f"/api/presets/satellite?output_dir={out_str}")
    assert r_list.status_code == 200
    assert len(r_list.get_json()["presets"]) == 1

    r_load = client.get(f"/api/presets/satellite/C3_EO_Platform.json?output_dir={out_str}")
    assert r_load.status_code == 200
    assert r_load.get_json()["data"]["payload_kg"] == 40.0

    # Delete
    r_del = client.delete(f"/api/presets/satellite/C3_EO_Platform.json?output_dir={out_str}")
    assert r_del.status_code == 200
    assert r_del.get_json()["presets"] == []


def test_api_analyze_planner_mode_with_explicit_payload_battery(client):
    resp = client.post(
        "/api/analyze",
        json={
            "class_code": "C3",
            "payload_kg": 25.0,
            "drag_area_m2": 0.25,
            "sort_by": "isp",
            "assumptions": {
                "array_w_per_m2": 300.0,
                "payload_battery_mode": "explicit",
                "payload_battery_direct_kg": 2.0,
            },
            "mission": {
                "mode": "planner",
                "hp1_km": 400.0,
                "ha1_km": 400.0,
                "inc1_deg": 28.5,
                "raan1_deg": 15.0,
                "lv_delivery": "onboard_full",
                "sk_mode": "none",
                "mission_years": 0.0,
                "disposal": "none",
                "mission_window_days": 365.0,
                "maneuver_plan": [
                    {"op": "HOHMANN", "time_ref": "OPTIMAL", "target_alt_km": 1000.0},
                ],
            },
        },
    )
    assert resp.status_code == 200
    rep = resp.get_json()
    assert rep["mission"]["maneuver_plan_result"]["burn_count"] == 2
    assert len(rep["screening"]["shortlist_top5"]) > 0
    top = rep["screening"]["shortlist_top5"][0]
    assert top["payload_battery_mass_kg"] == pytest.approx(2.0, rel=1e-4)
    assert top["prop_array_area_m2"] > 0.0
    assert top["sc_tw_wet"] > 0.0
