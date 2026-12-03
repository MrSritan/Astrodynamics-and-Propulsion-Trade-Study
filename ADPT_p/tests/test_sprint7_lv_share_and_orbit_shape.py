"""Tests for 3-way Launch Vehicle Share, Option A LV Handover Orbit, Circular/Elliptical UI, and Dual LV/SAT Report Blocks."""

from __future__ import annotations

from pathlib import Path
import pytest

from app import app as flask_app
from engine.mission_math import (
    CIRCULAR_ALT_TOL_KM,
    CIRCULAR_ECC_TOL,
    MissionSpec,
    compute_lv_handover_orbit,
    compute_mission_analysis,
)
from engine.plotting import generate_report_charts
from engine.sim_runner import run_basilisk_verification


def test_option_a_vis_viva_handover_orbit_progression():
    """Verify Option A handover orbit progresses monotonically from Initial -> Sub-GTO -> GTO -> Super-GTO -> Target."""
    # LEO 400 km (28.5 deg) -> GEO 35,786 km (0 deg) impulsive transfer ~ 4,196 m/s
    full = compute_mission_analysis(
        MissionSpec(
            mode="custom",
            hp1_km=400.0,
            ha1_km=400.0,
            inc1_deg=28.5,
            hp2_km=35786.0,
            ha2_km=35786.0,
            inc2_deg=0.0,
            lv_delivery="onboard_full",
            sk_mode="none",
            mission_years=0.0,
            disposal="none",
        )
    )
    dv_tot = full.transfer_dv_impulsive_mps

    from engine.mission_math import R_EARTH, combined_hohmann_plane_change
    import math
    comb = combined_hohmann_plane_change(R_EARTH + 400e3, R_EARTH + 35786e3, math.radians(28.5))
    gto_pct = (comb["dv1"] / comb["dv"]) * 100.0  # ~57.6%

    ho_0 = compute_lv_handover_orbit(400, 400, 28.5, 35786, 35786, 0.0, 0.0, dv_tot)
    ho_30 = compute_lv_handover_orbit(400, 400, 28.5, 35786, 35786, 0.0, 30.0, dv_tot)
    ho_gto = compute_lv_handover_orbit(400, 400, 28.5, 35786, 35786, 0.0, gto_pct, dv_tot)
    ho_80 = compute_lv_handover_orbit(400, 400, 28.5, 35786, 35786, 0.0, 80.0, dv_tot)
    ho_100 = compute_lv_handover_orbit(400, 400, 28.5, 35786, 35786, 0.0, 100.0, dv_tot)

    # 0% = initial circular LEO
    assert ho_0.is_circular and ho_0.hp_km == pytest.approx(400.0, abs=0.5)
    # 30% = sub-GTO elliptical (perigee stays 400 km, apogee partway up)
    assert ho_30.hp_km == pytest.approx(400.0, abs=0.5)
    assert 3000.0 < ho_30.ha_km < 25000.0
    assert not ho_30.is_circular
    # exact Burn-1 share = exact GTO (400 x 35,786 km)
    assert ho_gto.hp_km == pytest.approx(400.0, abs=2.0)
    assert ho_gto.ha_km == pytest.approx(35786.0, abs=25.0)
    # 80% = super-GTO (apogee at 35,786 km, perigee raised significantly above 400 km)
    assert ho_80.ha_km == pytest.approx(35786.0, abs=1.0)
    assert 5000.0 < ho_80.hp_km < 35000.0
    assert 0.0 < ho_80.inc_deg < 28.5
    # 100% = direct GEO target
    assert ho_100.is_circular and ho_100.hp_km == pytest.approx(35786.0, abs=0.5)
    assert ho_100.inc_deg == pytest.approx(0.0, abs=0.1)


def test_api_three_way_lv_share_dual_blocks_and_orbit_shapes():
    """Verify /api/analyze supports 3-way LV share, circular/elliptical shapes, tolerance metadata, and LV+SAT blocks."""
    client = flask_app.test_client()

    # 1. Part LV / Part Sat (60% LV) on Circular 400 km -> Circular 1,100 km
    resp = client.post(
        "/api/analyze",
        json={
            "class_code": "C3",
            "payload_kg": 30.0,
            "sort_by": "isp",
            "mission": {
                "mode": "custom",
                "orbit1_shape": "circular",
                "hp1_km": 400.0,
                "ha1_km": 9999.0,  # should be ignored when orbit1_shape == circular!
                "inc1_deg": 51.6,
                "orbit2_shape": "circular",
                "hp2_km": 1100.0,
                "ha2_km": 1100.0,
                "inc2_deg": 51.6,
                "lv_delivery": "partial_lv",
                "lv_dv_pct": 60.0,
                "sk_mode": "leo_drag",
                "mission_years": 2.0,
                "disposal": "deorbit",
                "mission_window_days": 400.0,
                "apply_spiral_dv_penalty": True,
            },
        },
    )
    assert resp.status_code == 200
    rep = resp.get_json()

    # Circular shape enforcement & tolerance echo
    assert rep["inputs"]["orbit1_shape"] == "circular"
    assert rep["inputs"]["hp1_km"] == 400.0
    assert rep["inputs"]["ha1_km"] == 400.0
    assert rep["inputs"]["circular_tolerance"]["alt_km"] == CIRCULAR_ALT_TOL_KM
    assert rep["inputs"]["circular_tolerance"]["ecc"] == CIRCULAR_ECC_TOL

    # LV share & Option A handover orbit
    assert rep["mission"]["effective_lv_delivery"] == "partial_lv"
    assert rep["mission"]["lv_share_pct"] == pytest.approx(60.0, abs=0.1)
    ho = rep["mission"]["handover_orbit"]
    assert ho is not None
    assert ho["lv_share_pct"] == pytest.approx(60.0, abs=0.1)
    assert ho["sat_share_pct"] == pytest.approx(40.0, abs=0.1)
    assert 400.0 <= ho["hp_km"] <= ho["ha_km"] <= 1100.0

    # LV pays 60% of transfer ONLY (never SK or disposal!)
    xfer_dv = rep["mission"]["transfer_dv_impulsive_mps"]
    assert rep["mission"]["lv_contribution_dv_mps"] == pytest.approx(0.60 * xfer_dv, rel=0.01)
    # Spacecraft pays 40% of transfer + SK + Disposal
    expected_sat = 0.40 * xfer_dv + rep["mission"]["sk_dv_total_mps"] + rep["mission"]["disposal_dv_mps"]
    assert rep["mission"]["onboard_dv_impulsive_mps"] == pytest.approx(expected_sat, rel=0.01)

    # Dual Executive Blocks: LV Requirements + SAT Recommendation
    lv_req = rep["lv_requirements"]
    assert lv_req["mode"] == "partial_lv"
    assert lv_req["lv_dv_required_mps"] == pytest.approx(0.60 * xfer_dv, rel=0.01)
    assert lv_req["required_throw_mass_kg"] is not None and lv_req["required_throw_mass_kg"] > 30.0
    assert "separation" in lv_req["separation_orbit_text"].lower() or "km" in lv_req["separation_orbit_text"]

    sat_rec = rep["sat_recommendation"]
    assert sat_rec["has_feasible_candidate"] is True
    assert sat_rec["recommended_thruster"] is not None
    assert sat_rec["recommended_thruster"]["isp_s"] > 0

    # 2. LV Transfer Only (100% LV -> spacecraft only pays SK + disposal)
    resp_lv = client.post(
        "/api/analyze",
        json={
            "class_code": "C3",
            "payload_kg": 30.0,
            "mission": {
                "mode": "custom",
                "orbit1_shape": "circular",
                "hp1_km": 400.0,
                "ha1_km": 400.0,
                "inc1_deg": 51.6,
                "orbit2_shape": "circular",
                "hp2_km": 1100.0,
                "ha2_km": 1100.0,
                "inc2_deg": 51.6,
                "lv_delivery": "lv_to_target",
                "sk_mode": "leo_drag",
                "mission_years": 2.0,
                "disposal": "deorbit",
                "mission_window_days": 400.0,
            },
        },
    )
    assert resp_lv.status_code == 200
    rep_lv = resp_lv.get_json()
    assert rep_lv["mission"]["lv_share_pct"] == 100.0
    assert rep_lv["mission"]["onboard_dv_impulsive_mps"] == pytest.approx(
        rep_lv["mission"]["sk_dv_total_mps"] + rep_lv["mission"]["disposal_dv_mps"], rel=0.01
    )

    # 3. Invalid partial_lv percentage rejected cleanly (400)
    bad = client.post(
        "/api/analyze",
        json={
            "class_code": "C3",
            "payload_kg": 30.0,
            "mission": {
                "mode": "custom",
                "hp1_km": 400.0,
                "ha1_km": 400.0,
                "inc1_deg": 51.6,
                "hp2_km": 1100.0,
                "ha2_km": 1100.0,
                "inc2_deg": 51.6,
                "lv_delivery": "partial_lv",
                "lv_dv_pct": 100.0,
                "sk_mode": "none",
                "mission_years": 0.0,
                "disposal": "none",
                "mission_window_days": 400.0,
            },
        },
    )
    assert bad.status_code == 400


def test_basilisk_3dof_and_figure_2_1_with_partial_lv_handover(tmp_path: Path):
    """Verify Basilisk 3-DOF starts from Option A LV separation orbit and Fig 2.1 renders cleanly."""
    client = flask_app.test_client()
    rep = client.post(
        "/api/analyze",
        json={
            "class_code": "C3",
            "payload_kg": 30.0,
            "sort_by": "isp",
            "mission": {
                "mode": "custom",
                "orbit1_shape": "circular",
                "hp1_km": 400.0,
                "ha1_km": 400.0,
                "inc1_deg": 51.6,
                "orbit2_shape": "circular",
                "hp2_km": 1100.0,
                "ha2_km": 1100.0,
                "inc2_deg": 51.6,
                "lv_delivery": "partial_lv",
                "lv_dv_pct": 50.0,
                "sk_mode": "none",
                "mission_years": 0.0,
                "disposal": "none",
                "mission_window_days": 400.0,
                "apply_spiral_dv_penalty": True,
            },
        },
    ).get_json()

    # Run Basilisk 3-DOF on top candidate starting from Option A separation orbit
    ver = run_basilisk_verification(rep, max_candidates=1, max_sim_days=60.0)
    assert len(ver["results"]) == 1
    first = next(iter(ver["results"].values()))
    assert first["provenance"] == "SIMULATED (Basilisk)"
    # Because LV already paid 50% (~184 m/s), Basilisk transfer Δv should be ~180-230 m/s (far below full ~390 m/s!)
    assert 120.0 < first["sim_dv_mps"] < 260.0

    # Render charts including Option A handover ellipse + Basilisk 3-DOF overlay
    charts = generate_report_charts(rep, basilisk_results=ver["results"], save_dir=tmp_path)
    fig21 = Path(charts["saved_files"]["orbit_geometry"])
    assert fig21.exists() and fig21.stat().st_size > 15_000
