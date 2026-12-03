"""
V2 Sprint 5 Tests — Basilisk 3-DOF 6-Element Keplerian Init, Edelbaum Optimal Yaw,
Optimal Plane-Change Split, 5th Kernel ManeuverChainExecutorFSW, 3D ECI Overlay,
and 6-Element Vizard Export.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from app import get_database, serialize_report
from engine import (
    MissionSpec,
    ScreeningAssumptions,
    analyze_mission,
    basilisk_info,
    export_vizard_bin,
    render_orbit_projections_3axis_png,
    run_basilisk_verification,
)
from engine.sim_runner import (
    _choose_sim_mode,
    _edelbaum_optimal_yaw_rad,
    _init_rv_from_mission,
    _optimal_plane_split_fraction,
    _rv_to_oe_safe,
)


def test_6element_init_rv_roundtrip_and_v1_parity():
    # V1 parity when raan = argp = nu = 0
    r0, v0 = _init_rv_from_mission(400.0, 400.0, 28.5)
    assert r0[0] > 6.7e6 and abs(r0[1]) < 1e-6 and abs(r0[2]) < 1e-6
    assert abs(v0[0]) < 1e-6 and v0[1] > 0.0 and v0[2] > 0.0

    # Non-zero 6-element orbit round-trip
    r6, v6 = _init_rv_from_mission(
        hp_km=500.0,
        ha_km=1800.0,
        inc_deg=42.0,
        raan_deg=115.0,
        argp_deg=60.0,
        nu_deg=35.0,
    )
    oe = _rv_to_oe_safe(r6, v6)
    assert math.degrees(oe["inc"]) == pytest.approx(42.0, abs=0.05)
    assert math.degrees(oe["raan"]) == pytest.approx(115.0, abs=0.05)
    assert math.degrees(oe["argp"]) == pytest.approx(60.0, abs=0.05)
    assert math.degrees(oe["f"]) == pytest.approx(35.0, abs=0.05)


def test_optimal_plane_split_and_edelbaum_yaw_helpers():
    r_leo = 6378.137e3 + 400e3
    r_geo = 6378.137e3 + 35786e3
    frac = _optimal_plane_split_fraction(r_leo, r_geo, math.radians(28.5))
    # Classical LEO->GEO 28.5 deg optimal split puts ~7-10% (~2.2 deg) at perigee
    assert 0.04 < frac < 0.14

    # Edelbaum optimal yaw boundary & monotonicity checks
    assert _edelbaum_optimal_yaw_rad(7600.0, 3075.0, 0.0, False) == 0.0
    assert _edelbaum_optimal_yaw_rad(3075.0, 3075.0, math.radians(10.0), True) == pytest.approx(0.5 * math.pi)
    b_small = _edelbaum_optimal_yaw_rad(7600.0, 3075.0, math.radians(5.0), False)
    b_large = _edelbaum_optimal_yaw_rad(7600.0, 3075.0, math.radians(28.5), False)
    assert 0.0 < b_small < b_large < 0.5 * math.pi


@pytest.mark.skipif(not basilisk_info()["available"], reason="Basilisk not installed")
def test_maneuver_chain_executor_3dof_and_3axis_overlay():
    db = get_database()
    spec = MissionSpec(
        mode="planner",
        hp1_km=400.0,
        ha1_km=400.0,
        inc1_deg=28.5,
        raan1_deg=35.0,
        argp1_deg=0.0,
        nu1_deg=0.0,
        lv_delivery="onboard_full",
        sk_mode="none",
        disposal="none",
        maneuver_plan=[
            {
                "op": "COMBINED_TRANSFER_PLANE",
                "time_ref": "ASCENDING_NODE",
                "target_hp_km": 900.0,
                "target_ha_km": 900.0,
                "target_inc_deg": 32.5,
            }
        ],
    )
    rep_obj = analyze_mission(
        db=db,
        class_code="C3",
        payload_kg=20.0,
        spec=spec,
        assumptions=ScreeningAssumptions(),
        sort_by="time",  # Put high-thrust impulsive chemical candidate at #1
    )
    report = serialize_report(rep_obj, db, 5.0)
    shortlist = report["screening"]["shortlist_top5"]
    assert shortlist, "Expected surviving candidates for C3 planner mission"

    # Find an impulsive candidate so _choose_sim_mode selects maneuver_chain
    imp_cand = next(
        (c for c in shortlist if _choose_sim_mode(report, c) == "maneuver_chain"),
        None,
    )
    assert imp_cand is not None, "Expected at least one impulsive candidate to route to maneuver_chain"

    # Run Basilisk 3-DOF ManeuverChainExecutorFSW on just that candidate for fast test
    report_one = {
        **report,
        "screening": {**report["screening"], "shortlist_top5": [imp_cand]},
    }
    ver = run_basilisk_verification(report_one, max_sim_days=4.0)
    assert ver["verified_count"] == 1
    res = ver["results"][imp_cand["variant_name"]]
    assert res["provenance"] == "SIMULATED (Basilisk)"
    assert res["sim_mode"] == "maneuver_chain"
    assert res["completed_target"] is True
    assert res["sim_dv_mps"] > 200.0
    # Confirm 3D node-gated finite burns actually reach both target altitude and inclination
    assert abs(res["final_inc_deg"] - 32.5) < 0.6
    assert 820.0 <= res["final_hp_km"] <= 950.0
    assert 820.0 <= res["final_ha_km"] <= 950.0
    # Verify true 3D ECI telemetry including z_km
    tel = res["telemetry"]
    assert len(tel["x_km"]) >= 8 and len(tel["z_km"]) == len(tel["x_km"])
    assert max(abs(z) for z in tel["z_km"]) > 1000.0  # genuinely 3D inclined ECI

    # Verify 3-axis projection chart cleanly overlays the 3D Basilisk telemetry
    png = render_orbit_projections_3axis_png(report_one, basilisk_results=ver["results"], theme="light")
    assert png[:8] == b"\x89PNG\r\n\x1a\n" and len(png) > 25_000


@pytest.mark.skipif(not basilisk_info()["available"], reason="Basilisk not installed")
def test_spiral_edelbaum_yaw_and_vizard_6el_export(tmp_path: Path):
    db = get_database()
    spec = MissionSpec(
        mode="custom",
        hp1_km=450.0,
        ha1_km=450.0,
        inc1_deg=28.5,
        raan1_deg=45.0,
        argp1_deg=10.0,
        nu1_deg=20.0,
        hp2_km=850.0,
        ha2_km=850.0,
        inc2_deg=31.0,
        lv_delivery="onboard_full",
        sk_mode="none",
        disposal="none",
    )
    rep_obj = analyze_mission(
        db=db,
        class_code="C3",
        payload_kg=25.0,
        spec=spec,
        assumptions=ScreeningAssumptions(),
        sort_by="isp",
    )
    report = serialize_report(rep_obj, db, 5.0)
    shortlist = report["screening"]["shortlist_top5"]
    spiral_cand = next(
        (c for c in shortlist if _choose_sim_mode(report, c) == "orbit_transfer_spiral"),
        shortlist[0],
    )
    report_one = {
        **report,
        "screening": {**report["screening"], "shortlist_top5": [spiral_cand]},
    }
    ver = run_basilisk_verification(report_one, max_sim_days=3.0)
    assert ver["verified_count"] == 1
    res = ver["results"][spiral_cand["variant_name"]]
    assert res["provenance"] == "SIMULATED (Basilisk)"
    assert res["sim_mode"] == "orbit_transfer_spiral"
    assert len(res["telemetry"]["z_km"]) == len(res["telemetry"]["x_km"])
    assert max(abs(z) for z in res["telemetry"]["z_km"]) > 1000.0

    # 6-element Vizard .bin export
    viz = export_vizard_bin(
        report=report_one,
        variant_name=spiral_cand["variant_name"],
        output_dir=tmp_path / "vizard",
        sim_days=0.15,
    )
    assert Path(viz["bin_path"]).is_file()
    assert Path(viz["bin_path"]).stat().st_size > 1000
