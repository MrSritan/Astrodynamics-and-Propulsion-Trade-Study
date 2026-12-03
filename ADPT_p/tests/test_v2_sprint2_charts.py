"""
Workbench V2 — Sprint 2 Verification Suite:
  1. 3-Axis Node-Aligned Orthogonal Orbit Projections (Dark Mode Tab 2 & Light Mode Tab 4)
  2. Figure 3.1A — 8-Component Stacked Spacecraft Mass Distribution (Payload Battery strictly separate)
  3. Figure 3.1B — Top-Ranked Candidate Subsystem Breakdown + Solar Array Area & T/W Card
  4. Full `generate_report_charts` backward-compatible + V2 file/URI output
"""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from PIL import Image

from app import serialize_report
from engine import (
    MissionSpec,
    ScreeningAssumptions,
    analyze_mission,
    generate_report_charts,
    load_database,
    mission_spec_from_preset,
    render_mass_distribution_8comp_png,
    render_orbit_projections_3axis_png,
    render_top_subsystem_breakdown_png,
)

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


@pytest.fixture(scope="module")
def db():
    return load_database()


def _corner_luminance(png_bytes: bytes) -> float:
    img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    r, g, b = img.getpixel((4, 4))
    return 0.299 * r + 0.587 * g + 0.114 * b


def _img_size(png_bytes: bytes) -> tuple[int, int]:
    img = Image.open(io.BytesIO(png_bytes))
    return img.size


def test_3axis_orbit_projections_dark_and_light_modes(db):
    # LEO 400 km 28.5° -> GEO 35,786 km 0° (tests log-compression + plane inclination view)
    spec = MissionSpec(
        mode="custom",
        label="LEO 400 km (28.5°, Ω=35°) → GEO (0°)",
        hp1_km=400.0,
        ha1_km=400.0,
        inc1_deg=28.5,
        raan1_deg=35.0,
        hp2_km=35786.0,
        ha2_km=35786.0,
        inc2_deg=0.0,
        raan2_deg=0.0,
        lv_delivery="partial_lv",
        lv_dv_pct=45.0,
        sk_mode="geo_nssk_ewsk",
        mission_years=5.0,
        disposal="graveyard",
        mission_window_days=365.0,
    )
    rep_obj = analyze_mission(db, "C4", 100.0, spec)
    rep = serialize_report(rep_obj, db, 10.0)

    png_light = render_orbit_projections_3axis_png(rep, theme="light")
    png_dark = render_orbit_projections_3axis_png(rep, theme="dark")

    assert png_light.startswith(PNG_MAGIC)
    assert png_dark.startswith(PNG_MAGIC)

    w_l, h_l = _img_size(png_light)
    w_d, h_d = _img_size(png_dark)
    assert w_l > 1200 and h_l > 450
    assert w_d > 1200 and h_d > 450

    # Light mode canvas is bright white; Dark mode canvas is genuinely dark slate-navy
    assert _corner_luminance(png_light) > 240.0
    assert _corner_luminance(png_dark) < 40.0


def test_3axis_orbit_projections_planner_and_linear_scale(db):
    # Linear-scale LEO multi-burn MechJeb plan with inclination + RAAN + apsis changes
    spec = MissionSpec(
        mode="planner",
        label="MechJeb Multi-Burn LEO Transfer",
        hp1_km=400.0,
        ha1_km=400.0,
        inc1_deg=51.6,
        raan1_deg=20.0,
        argp1_deg=0.0,
        lv_delivery="onboard_full",
        sk_mode="none",
        mission_years=0.0,
        disposal="none",
        mission_window_days=180.0,
        maneuver_plan=(
            {"op": "CHANGE_AP", "target_ha_km": 1400.0, "time_ref": "PERIAPSIS"},
            {"op": "COMBINED_APSIDAL_PLANE", "target_ha_km": 1400.0, "target_inc_deg": 35.0, "time_ref": "APOAPSIS"},
        ),
    )
    rep_obj = analyze_mission(db, "C3", 30.0, spec)
    rep = serialize_report(rep_obj, db, 12.0)

    png = render_orbit_projections_3axis_png(rep, theme="dark")
    assert png.startswith(PNG_MAGIC)
    assert len(png) > 30_000


def test_figures_3_1a_and_3_1b_with_explicit_payload_battery(db):
    spec = mission_spec_from_preset("S4_ORBIT_RAISE")
    assump = ScreeningAssumptions(
        payload_battery_mode="explicit",
        payload_eclipse_power_w=350.0,
        payload_eclipse_hours=1.2,
        payload_batt_dod=0.80,
        array_w_per_m2=280.0,
    )
    rep_obj = analyze_mission(db, "C3", 25.0, spec, assumptions=assump)
    rep = serialize_report(rep_obj, db, 15.0)

    # Verify serialized V2 fields are present on Top-1 candidate
    top = rep["screening"]["shortlist_top5"][0]
    assert top["payload_battery_mass_kg"] > 2.0
    assert top["prop_battery_mass_kg"] is not None
    assert top["tank_mass_kg"] is not None
    assert top["prop_array_area_m2"] is not None and top["prop_array_area_m2"] > 0.0
    assert top["sc_tw_wet"] is not None and top["sc_tw_wet"] > 0.0

    fig_3_1a_light = render_mass_distribution_8comp_png(rep, theme="light")
    fig_3_1a_dark = render_mass_distribution_8comp_png(rep, theme="dark")
    fig_3_1b_light = render_top_subsystem_breakdown_png(rep, theme="light")
    fig_3_1b_dark = render_top_subsystem_breakdown_png(rep, variant_name=top["variant_name"], theme="dark")

    for blob in (fig_3_1a_light, fig_3_1a_dark, fig_3_1b_light, fig_3_1b_dark):
        assert blob.startswith(PNG_MAGIC)
        assert len(blob) > 25_000

    assert _corner_luminance(fig_3_1a_light) > 240.0
    assert _corner_luminance(fig_3_1a_dark) < 40.0
    assert _corner_luminance(fig_3_1b_light) > 240.0
    assert _corner_luminance(fig_3_1b_dark) < 40.0


def test_generate_report_charts_includes_all_v1_and_v2_figures(db, tmp_path: Path):
    spec = mission_spec_from_preset("S1_LEO_SK")
    rep_obj = analyze_mission(db, "C1", 1.5, spec)
    rep = serialize_report(rep_obj, db, 8.0)

    res = generate_report_charts(rep, save_dir=tmp_path)
    expected_keys = {
        "orbit_geometry",
        "orbit_projections_3axis",
        "dv_breakdown",
        "mass_composition",
        "mass_distribution_8comp",
        "top_subsystem_breakdown",
        "pareto_prop_time",
    }
    assert expected_keys.issubset(set(res["data_uris"].keys()))
    assert expected_keys.issubset(set(res["saved_files"].keys()))
    for key in expected_keys:
        assert res["data_uris"][key].startswith("data:image/png;base64,")
        p = Path(res["saved_files"][key])
        assert p.is_file() and p.stat().st_size > 15_000


def test_v2_charts_handle_empty_shortlist_gracefully(db):
    # Impossible payload for C1 (2-6 kg ceiling) -> empty shortlist
    spec = mission_spec_from_preset("AXIS1_LEO")
    rep_obj = analyze_mission(db, "C1", 5.9, spec)
    rep = serialize_report(rep_obj, db, 5.0)
    assert rep["screening"]["shortlist_top5"] == []

    b1 = render_mass_distribution_8comp_png(rep, theme="light")
    b2 = render_top_subsystem_breakdown_png(rep, theme="dark")
    assert b1.startswith(PNG_MAGIC)
    assert b2.startswith(PNG_MAGIC)
