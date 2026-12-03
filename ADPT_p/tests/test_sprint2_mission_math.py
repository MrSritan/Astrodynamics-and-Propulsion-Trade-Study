"""
Sprint 2 Test Suite: Dynamic Orbital Mechanics, Strategy Comparisons & Transfer Technique Engine.

Verifies closed-form astrodynamics against scenarios/missionBudget.py, scenarios/missionDv.py,
and paper/verifyResults.py benchmarks, plus per-candidate transfer technique classification,
burn/spiral-revolution counts, spiral delta-v penalty mode, and end-to-end orchestration.
"""

from __future__ import annotations

import math

import pytest

from engine.database import DEFAULT_DB_PATH, load_database
from engine.mission_math import (
    PRESETS,
    R_EARTH,
    MissionSpec,
    analyze_mission,
    bielliptic_best,
    combined_hohmann_plane_change,
    compute_mission_analysis,
    deorbit_dv,
    edelbaum_spiral_dv,
    escape_dv,
    graveyard_dv,
    leo_sk_dv_per_year,
    lunar_capture_dv,
    mars_transfer_dv,
    mission_spec_from_preset,
    spiral_revolutions,
    tli_dv,
)


@pytest.fixture(scope="module")
def db():
    return load_database(DEFAULT_DB_PATH)


def test_leo_to_geo_28_5_deg_optimal_plane_change_split():
    """Exact verification against missionDv.py & guide.html benchmarks."""
    r1 = R_EARTH + 400e3
    r2 = R_EARTH + 35786e3
    c = combined_hohmann_plane_change(r1, r2, math.radians(28.5))

    assert c["raise_only"] == pytest.approx(3854.0, abs=0.5)
    assert c["plane_at_target"] == pytest.approx(1513.7, abs=0.5)
    assert c["raise_only"] + c["plane_at_target"] == pytest.approx(5367.6, abs=0.5)
    assert c["all_at_apogee"] == pytest.approx(4221.5, abs=0.5)
    assert c["all_at_perigee"] == pytest.approx(6401.8, abs=0.5)
    assert c["dv"] == pytest.approx(4196.3, abs=0.5)
    assert math.degrees(c["di1"]) == pytest.approx(2.23, abs=0.05)
    assert math.degrees(c["di2"]) == pytest.approx(26.27, abs=0.05)

    # Coplanar Edelbaum continuous spiral LEO 400 -> GEO = 4,593.0 m/s (+19.2% vs Hohmann)
    sp = edelbaum_spiral_dv(r1, r2, 0.0)
    assert sp == pytest.approx(4593.0, abs=1.0)


def test_bielliptic_threshold_detection():
    """Bi-elliptic loses below r2/r1 = 11.94 (LEO->GEO) and wins above (400 km -> 100,000 km)."""
    # LEO -> GEO (ratio ~6.22): Hohmann wins
    spec_geo = MissionSpec(
        mode="custom",
        label="LEO to GEO coplanar",
        hp1_km=400.0,
        ha1_km=400.0,
        inc1_deg=0.0,
        hp2_km=35786.0,
        ha2_km=35786.0,
        inc2_deg=0.0,
        lv_delivery="onboard_full",
        sk_mode="none",
        mission_years=0.0,
        disposal="none",
    )
    m_geo = compute_mission_analysis(spec_geo)
    assert "Hohmann" in m_geo.recommended_impulsive_strategy
    assert m_geo.transfer_dv_impulsive_mps == pytest.approx(3854.0, abs=0.5)

    # Very high ratio (400 km -> 100,000 km, r2/r1 = 15.7 > 11.94): Bi-elliptic wins
    spec_high = MissionSpec(
        mode="custom",
        label="High ratio transfer",
        hp1_km=400.0,
        ha1_km=400.0,
        inc1_deg=0.0,
        hp2_km=100000.0,
        ha2_km=100000.0,
        inc2_deg=0.0,
        lv_delivery="onboard_full",
        sk_mode="none",
        mission_years=0.0,
        disposal="none",
    )
    m_high = compute_mission_analysis(spec_high)
    assert "Bi-Elliptic" in m_high.recommended_impulsive_strategy
    bi = bielliptic_best(R_EARTH + 400e3, R_EARTH + 100000e3)
    assert m_high.transfer_dv_impulsive_mps == pytest.approx(bi["dv"], abs=1.0)


def test_table_3_1_closed_form_benchmarks():
    """Verify every Table 3-1 benchmark number matches missionBudget.py."""
    # LEO SK + de-orbit at 400 / 600 / 800 km (5 yr)
    assert leo_sk_dv_per_year(400.0) == pytest.approx(6.13, abs=0.01)
    assert leo_sk_dv_per_year(600.0) == pytest.approx(0.30, abs=0.01)
    assert leo_sk_dv_per_year(800.0) == pytest.approx(0.03, abs=0.005)
    assert deorbit_dv(R_EARTH + 400e3) == pytest.approx(93.3, abs=0.2)
    assert deorbit_dv(R_EARTH + 600e3) == pytest.approx(147.7, abs=0.2)
    assert deorbit_dv(R_EARTH + 800e3) == pytest.approx(199.4, abs=0.2)
    assert graveyard_dv(R_EARTH + 35786e3) == pytest.approx(10.9, abs=0.2)

    # Lunar, Mars, Escape
    assert tli_dv(200.0) == pytest.approx(3131.3, abs=0.5)
    assert lunar_capture_dv() == pytest.approx(811.3, abs=0.5)
    assert tli_dv(200.0) + lunar_capture_dv() == pytest.approx(3942.7, abs=0.5)
    dep, cap = mars_transfer_dv()
    assert dep == pytest.approx(3569.2, abs=0.5)
    assert cap == pytest.approx(2230.1, abs=0.5)
    assert escape_dv(200.0) == pytest.approx(3224.3, abs=0.5)


def test_all_presets_compute_cleanly_and_axis1_keeps_exact_parity(db):
    """Every S1-S5 and Axis-1 preset runs cleanly; Axis-1 presets match v6 workbook exact onboard dv."""
    assert len(PRESETS) == 14  # 5 Basilisk scenarios + 9 Axis-1 benchmarks
    for key, p in PRESETS.items():
        spec = mission_spec_from_preset(key)
        ma = compute_mission_analysis(spec, db=db)
        assert ma.onboard_dv_impulsive_mps > 0.0
        assert len(ma.maneuvers) >= 1
        assert len(ma.strategies) >= 1
        if p.axis1_mission_key:
            expected_dv = db.missions[p.axis1_mission_key].onboard_dv_mps
            assert ma.onboard_dv_impulsive_mps == pytest.approx(expected_dv, rel=1e-6)


def test_s2_gto_to_geo_and_s5_geo_sk_presets(db):
    """Verify S2 (GTO->GEO) and S5 (GEO SK 15 yr + graveyard) match Basilisk scenario physics."""
    # S2: GTO 250 x 35,786 km, 6 deg -> GEO
    s2 = compute_mission_analysis(mission_spec_from_preset("S2_GTO_TO_GEO"), db=db)
    assert s2.is_elliptic_start is True
    assert s2.is_elliptic_target is False
    # Coplanar apogee burn is 1,472.0 m/s; combined 6 deg vector burn is 1,490.3 m/s (+18.2 m/s,
    # saving >300 m/s vs. separate circularise + 6 deg plane change at 1,793.9 m/s!)
    assert s2.onboard_dv_impulsive_mps == pytest.approx(1490.26, abs=0.5)
    assert s2.plane_change_penalty_mps == pytest.approx(18.22, abs=0.2)
    assert s2.onboard_dv_spiral_mps > s2.onboard_dv_impulsive_mps

    # S5: GEO 15 yr SK + graveyard
    s5 = compute_mission_analysis(mission_spec_from_preset("S5_GEO_SK"), db=db)
    assert s5.sk_dv_per_year_mps == pytest.approx(50.19, abs=0.05)
    assert s5.sk_dv_total_mps == pytest.approx(752.85, abs=0.5)
    assert s5.disposal_dv_mps == pytest.approx(10.9, abs=0.2)
    assert s5.onboard_dv_impulsive_mps == pytest.approx(763.7, abs=0.6)


def test_spiral_revolution_integral_is_physically_accurate():
    """LEO 400 km -> GEO over 360 days of thrusting should span ~2,000-2,500 revolutions."""
    r1 = R_EARTH + 400e3
    r2 = R_EARTH + 35786e3
    n_revs = spiral_revolutions(r1, r2, 360.0 * 86400.0)
    assert 2000 <= n_revs <= 2500

    # Same radius (pure circular orbit) over 10 orbits should equal exactly 10
    t_orb = 2.0 * math.pi * math.sqrt((r1 ** 3) / 3.986004418e14)
    assert spiral_revolutions(r1, r1, 10.0 * t_orb) == 10


def test_end_to_end_transfer_technique_and_burn_rev_classification(db):
    """
    Custom LEO 400 -> MEO 1,100 km raise (+ auto de-orbit):
      - Low-thrust Hall / Gridded Ion classified as Continuous Low-Thrust Spiral with N_rev > 10
      - Chemical Hydrazine classified as Hohmann / Multi-Burn Apsis Kicks with discrete burn count
      - Solid classified as Single-Burn Solid Kick Motor (non-restartable)
      - Spiral delta-v penalty mode charges electric engines slightly higher effective dv
    """
    spec = MissionSpec(
        mode="custom",
        label="LEO 400 -> 1,100 km + auto de-orbit",
        hp1_km=400.0,
        ha1_km=400.0,
        inc1_deg=0.0,
        hp2_km=1100.0,
        ha2_km=1100.0,
        inc2_deg=0.0,
        lv_delivery="onboard_full",
        sk_mode="none",
        mission_years=0.0,
        disposal="auto",
        mission_window_days=400.0,
        apply_spiral_dv_penalty=True,
    )
    report = analyze_mission(db, class_code="C3", payload_kg=30.0, spec=spec, sort_by="isp")

    # Raise ~367.5 m/s + de-orbit from 1,100 km ~272 m/s = ~639.5 m/s
    assert report.mission.transfer_dv_impulsive_mps == pytest.approx(367.5, abs=1.5)
    assert report.mission.disposal_dv_mps == pytest.approx(272.0, abs=2.0)
    assert report.mission.disposal_resolved == "deorbit"

    ion_plan = report.trajectory_plans["10a Gridded ion - Xe"]
    assert ion_plan.regime == "low_thrust"
    assert "Spiral" in ion_plan.transfer_technique
    assert ion_plan.burns_or_revs_unit == "spiral revs"
    assert ion_plan.burns_or_revs_count is not None and ion_plan.burns_or_revs_count > 100

    hall_plan = report.trajectory_plans["9d Hall - I2"]
    assert hall_plan.regime == "low_thrust"
    assert hall_plan.effective_onboard_dv_mps >= report.mission.onboard_dv_impulsive_mps

    hydro_plan = report.trajectory_plans["2a Monoprop - hydrazine"]
    assert hydro_plan.regime in ("impulsive", "low_thrust")
    assert hydro_plan.burns_or_revs_count is not None and hydro_plan.burns_or_revs_count >= 2

    solid_plan = report.trajectory_plans["5a Solid - AP/HTPB composite"]
    assert "Solid" in solid_plan.transfer_technique
    assert solid_plan.burns_or_revs_count == 1

    # Automated engineering trade commentary populated
    assert len(report.trade_commentary) >= 1
    assert any("Isp" in line or "survivor" in line for line in report.trade_commentary)


def test_lv_delivery_split_separates_total_and_onboard_dv(db):
    """Ensure LV-to-GTO split reduces on-board delta-v properly vs. full on-board transfer."""
    base = MissionSpec(
        mode="custom",
        label="LEO 400 -> GEO 28.5 deg",
        hp1_km=400.0,
        ha1_km=400.0,
        inc1_deg=28.5,
        hp2_km=35786.0,
        ha2_km=35786.0,
        inc2_deg=0.0,
        lv_delivery="onboard_full",
        sk_mode="geo_nssk_ewsk",
        mission_years=15.0,
        disposal="graveyard",
        mission_window_days=365.0,
    )
    gto_split = MissionSpec(
        **{**base.__dict__, "lv_delivery": "lv_to_gto"}
    )
    m_full = compute_mission_analysis(base, db=db)
    m_gto = compute_mission_analysis(gto_split, db=db)

    # Full mission total matches Table 3-1 GEO (~4,960 m/s)
    assert m_full.total_mission_dv_mps == pytest.approx(4960.0, abs=2.0)
    assert m_full.lv_contribution_dv_mps == 0.0
    assert m_full.onboard_dv_impulsive_mps == pytest.approx(4960.0, abs=2.0)

    # LV-to-GTO pays perigee burn (~2,400 m/s), leaving ~2,560 m/s on board (matches Axis-1 GEO ~2,600!)
    assert m_gto.total_mission_dv_mps == pytest.approx(4960.0, abs=2.0)
    assert m_gto.lv_contribution_dv_mps > 2000.0
    assert 2450.0 <= m_gto.onboard_dv_impulsive_mps <= 2650.0
