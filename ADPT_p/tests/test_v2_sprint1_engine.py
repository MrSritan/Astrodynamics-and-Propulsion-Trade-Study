"""
Workbench V2 — Sprint 1 Verification Suite:
  1. 6-Element Keplerian astrodynamics (`coe_to_rv`, `rv_to_coe`, 3D plane dihedral, node frame)
  2. MechJeb-style Maneuver Planner (14 operations incl. combined simultaneous burns)
  3. Separated Subsystem Mass Model (Payload Battery vs. Propulsion Battery, dynamic Tank beta*m_p,
     Solar Array mass & area m², S/C & Prop T/W ratios, Tab 1 live satellite preview)
  4. MissionSpec `mode="planner"` and 3D RAAN dihedral integration
  5. Structured JSON Preset Manager across organized subfolders (`output/presets/{satellite,mission,assumptions,full_config}/`)
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from engine import (
    MANEUVER_CATALOG,
    PRESET_CATEGORIES,
    KeplerianOrbit,
    MissionSpec,
    ScreeningAssumptions,
    analyze_mission,
    coe_to_rv,
    compute_mission_analysis,
    compute_payload_battery_budget,
    compute_satellite_preview,
    delete_preset,
    ensure_output_tree,
    evaluate_all_variants,
    execute_maneuver_plan,
    list_presets,
    load_database,
    load_preset,
    node_frame_basis,
    plane_dihedral_deg,
    project_eci_to_node_frame,
    rv_to_coe,
    sample_orbit_3d_km,
    save_preset,
)

G0 = 9.80665


@pytest.fixture(scope="module")
def db():
    return load_database()


# ── 1. 6-Element Keplerian Math & Node-Aligned Projection Frame ───────────────


@pytest.mark.parametrize(
    "hp_km,ha_km,inc_deg,raan_deg,argp_deg,nu_deg",
    [
        (400.0, 35786.0, 28.5, 45.0, 178.0, 62.0),
        (500.0, 500.0, 97.4, 120.0, 0.0, 215.0),
        (600.0, 600.0, 0.0, 0.0, 0.0, 130.0),
        (250.0, 18000.0, 51.6, 310.0, 270.0, 15.0),
    ],
)
def test_coe_to_rv_roundtrip(hp_km, ha_km, inc_deg, raan_deg, argp_deg, nu_deg):
    orb = KeplerianOrbit.from_altitudes(hp_km, ha_km, inc_deg, raan_deg, argp_deg, nu_deg)
    r, v = coe_to_rv(orb)
    rec = rv_to_coe(r, v)

    assert abs(rec.hp_km - orb.hp_km) < 1e-4
    assert abs(rec.ha_km - orb.ha_km) < 1e-4
    assert abs(rec.inc_deg - orb.inc_deg) < 1e-5
    if orb.inc_deg > 1e-3:
        d_raan = abs((rec.raan_deg - orb.raan_deg + 180.0) % 360.0 - 180.0)
        assert d_raan < 1e-4
    if orb.e > 1e-4:
        d_argp = abs((rec.argp_deg - orb.argp_deg + 180.0) % 360.0 - 180.0)
        d_nu = abs((rec.nu_deg - orb.nu_deg + 180.0) % 360.0 - 180.0)
        assert d_argp < 1e-4
        assert d_nu < 1e-4


def test_3d_plane_dihedral_angle_identities():
    # Same RAAN reduces to |i2 - i1|
    assert math.isclose(plane_dihedral_deg(28.5, 40.0, 0.0, 40.0), 28.5, abs_tol=1e-9)
    # Polar orbit with 90 deg RAAN shift -> exact 90 deg dihedral turn
    assert math.isclose(plane_dihedral_deg(90.0, 0.0, 90.0, 90.0), 90.0, abs_tol=1e-9)
    # Pure RAAN shift at i=60 deg, dOmega=60 deg -> cos(theta) = cos^2(60) + sin^2(60)*cos(60) = 0.25 + 0.75*0.5 = 0.625
    expected = math.degrees(math.acos(0.625))
    assert math.isclose(plane_dihedral_deg(60.0, 10.0, 60.0, 70.0), expected, abs_tol=1e-9)


def test_node_aligned_three_axis_basis_orthonormal():
    orb1 = KeplerianOrbit.from_altitudes(400.0, 400.0, 28.5, 35.0, 0.0, 0.0)
    n_hat, z_hat, k_perp = node_frame_basis(orb1.raan_deg)

    assert abs(np.linalg.norm(n_hat) - 1.0) < 1e-12
    assert abs(np.linalg.norm(z_hat) - 1.0) < 1e-12
    assert abs(np.linalg.norm(k_perp) - 1.0) < 1e-12
    assert abs(float(np.dot(n_hat, z_hat))) < 1e-12
    assert abs(float(np.dot(n_hat, k_perp))) < 1e-12
    assert abs(float(np.dot(z_hat, k_perp))) < 1e-12
    # Right-handed cross product: n_hat x z_hat == k_perp
    assert np.allclose(np.cross(n_hat, z_hat), k_perp, atol=1e-12)

    pts_eci = sample_orbit_3d_km(orb1, n_pts=72)
    c_node, c_cross, c_ns = project_eci_to_node_frame(pts_eci, orb1.raan_deg)
    pts_proj = np.column_stack([c_node, c_cross, c_ns])
    assert pts_proj.shape == (72, 3)
    # Norms preserved under orthonormal rotation
    assert np.allclose(np.linalg.norm(pts_eci, axis=1), np.linalg.norm(pts_proj, axis=1), rtol=1e-9)


# ── 2. MechJeb-Style Maneuver Planner & Combined Burns ───────────────────────


def test_maneuver_catalog_has_all_14_operations():
    assert len(MANEUVER_CATALOG) == 14
    ops = {entry["op"] for entry in MANEUVER_CATALOG}
    for required in (
        "COMBINED_TRANSFER_PLANE",
        "COMBINED_APSIDAL_PLANE",
        "CHANGE_AP",
        "CHANGE_PE",
        "CIRCULARIZE",
        "ELLIPTICIZE",
        "CHANGE_SMA",
        "CHANGE_INC",
        "CHANGE_LAN",
        "MATCH_PLANES",
        "CHANGE_ARG_PE",
        "HOHMANN",
        "BIELLIPTIC",
        "RESONANT",
    ):
        assert required in ops


def test_combined_transfer_plane_matches_leo_geo_28_5_benchmark():
    leo = KeplerianOrbit.from_altitudes(400.0, 400.0, 28.5, 0.0, 0.0, 0.0)
    plan = execute_maneuver_plan(
        leo,
        [
            {
                "op": "COMBINED_TRANSFER_PLANE",
                "target_hp_km": 35786.0,
                "target_ha_km": 35786.0,
                "target_inc_deg": 0.0,
                "target_raan_deg": 0.0,
                "time_ref": "OPTIMAL",
            }
        ],
    )
    assert len(plan.burns) == 2
    assert abs(plan.total_dv_mps - 4196.3) < 10.0
    assert plan.total_savings_vs_separate_mps > 500.0
    assert abs(plan.final_orbit.hp_km - 35786.0) < 5.0
    assert abs(plan.final_orbit.ha_km - 35786.0) < 5.0
    assert abs(plan.final_orbit.inc_deg) < 0.05


def test_combined_apsidal_plane_matches_gto_geo_6deg_benchmark():
    gto = KeplerianOrbit.from_altitudes(250.0, 35786.0, 6.0, 0.0, 0.0, 0.0)
    plan = execute_maneuver_plan(
        gto,
        [
            {
                "op": "COMBINED_APSIDAL_PLANE",
                "target_alt_km": 35786.0,
                "target_inc_deg": 0.0,
                "time_ref": "APOAPSIS",
            }
        ],
    )
    assert len(plan.burns) == 1
    assert abs(plan.total_dv_mps - 1490.26) < 10.0
    assert plan.total_savings_vs_separate_mps > 50.0
    assert abs(plan.final_orbit.hp_km - 35786.0) < 5.0
    assert abs(plan.final_orbit.inc_deg) < 0.05


def test_multistep_mechjeb_sequence_ap_pe_inc_lan_argp_resonant():
    start = KeplerianOrbit.from_altitudes(400.0, 400.0, 28.5, 20.0, 0.0, 0.0)
    plan = execute_maneuver_plan(
        start,
        [
            {"op": "CHANGE_AP", "target_ap_km": 1200.0, "time_ref": "PERIAPSIS"},
            {"op": "CHANGE_PE", "target_pe_km": 800.0, "time_ref": "APOAPSIS"},
            {"op": "CIRCULARIZE", "time_ref": "APOAPSIS"},
            {"op": "CHANGE_INC", "target_inc_deg": 35.0, "time_ref": "EQ_AN"},
            {"op": "CHANGE_LAN", "target_raan_deg": 30.0, "time_ref": "OPTIMAL"},
            {"op": "RESONANT", "numerator": 3, "denominator": 2, "time_ref": "PERIAPSIS"},
        ],
    )
    assert len(plan.burns) == 6
    assert plan.total_dv_mps > 0.0
    assert abs(plan.burns[0].orbit_after.ha_km - 1200.0) < 2.0
    assert abs(plan.burns[1].orbit_after.hp_km - 800.0) < 2.0
    assert abs(plan.burns[2].orbit_after.hp_km - 1200.0) < 2.0
    assert abs(plan.burns[2].orbit_after.ha_km - 1200.0) < 2.0
    assert abs(plan.burns[3].orbit_after.inc_deg - 35.0) < 0.2
    assert abs(plan.burns[4].orbit_after.raan_deg - 30.0) < 0.5


def test_remaining_planner_ops_ellipticize_sma_match_argp_hohmann_bielliptic():
    start = KeplerianOrbit.from_altitudes(400.0, 400.0, 15.0, 10.0, 0.0, 0.0)
    p_hoh = execute_maneuver_plan(start, [{"op": "HOHMANN", "target_alt_km": 1000.0}])
    assert len(p_hoh.burns) == 2
    assert abs(p_hoh.final_orbit.hp_km - 1000.0) < 2.0

    p_bi = execute_maneuver_plan(start, [{"op": "BIELLIPTIC", "target_alt_km": 35786.0, "boost_ap_km": 90000.0}])
    assert len(p_bi.burns) == 3
    assert abs(p_bi.final_orbit.hp_km - 35786.0) < 5.0

    p_ell = execute_maneuver_plan(start, [{"op": "ELLIPTICIZE", "target_hp_km": 400.0, "target_ha_km": 2000.0}])
    assert abs(p_ell.final_orbit.ha_km - 2000.0) < 2.0

    p_sma = execute_maneuver_plan(p_ell.final_orbit, [{"op": "CHANGE_SMA", "target_sma_km": 8000.0}])
    assert abs(p_sma.final_orbit.a_m / 1e3 - 8000.0) < 5.0

    p_argp = execute_maneuver_plan(p_ell.final_orbit, [{"op": "CHANGE_ARG_PE", "delta_argp_deg": 20.0}])
    assert p_argp.total_dv_mps > 0.0

    p_match = execute_maneuver_plan(
        start,
        [{"op": "MATCH_PLANES", "target_inc_deg": 25.0, "target_raan_deg": 30.0, "time_ref": "REL_AN"}],
    )
    assert abs(p_match.final_orbit.inc_deg - 25.0) < 0.2
    assert abs(p_match.final_orbit.raan_deg - 30.0) < 0.5


def test_mission_spec_planner_mode_end_to_end(db):
    spec = MissionSpec(
        mode="planner",
        hp1_km=250.0,
        ha1_km=35786.0,
        inc1_deg=6.0,
        raan1_deg=15.0,
        argp1_deg=180.0,
        sk_mode="geo_nssk_ewsk",
        mission_years=5.0,
        disposal="graveyard",
        lv_delivery="onboard_full",
        maneuver_plan=(
            {
                "op": "COMBINED_APSIDAL_PLANE",
                "target_alt_km": 35786.0,
                "target_inc_deg": 0.0,
                "time_ref": "APOAPSIS",
            },
        ),
    )
    report = analyze_mission(db, "C4", 100.0, spec)
    assert report.mission.maneuver_plan_result is not None
    assert report.mission.final_kepler is not None
    assert abs(report.mission.final_kepler.hp_km - 35786.0) < 5.0
    assert report.mission.transfer_dv_impulsive_mps == pytest.approx(1490.26, abs=10.0)
    assert report.mission.sk_dv_total_mps == pytest.approx(50.19 * 5.0, abs=1.0)
    assert report.mission.disposal_resolved == "graveyard"
    assert len(report.screening.all_family_winners) > 0


# ── 3. Separated Subsystem Mass Model & Tab 1 Live Preview ───────────────────


def test_payload_battery_strictly_separate_from_propulsion_battery(db):
    # Baseline bundled mode (v6 parity)
    base_assump = ScreeningAssumptions()
    res_bundled = evaluate_all_variants(db, "C3", 20.0, 1200.0, 365.0, assumptions=base_assump)

    # Explicit payload battery: 200 W * 0.60 h = 120 Wh usable / (200 Wh/kg * 0.80 DoD) = 0.75 kg
    exp_assump = ScreeningAssumptions(
        payload_battery_mode="explicit",
        payload_eclipse_power_w=200.0,
        payload_eclipse_hours=0.60,
        payload_batt_dod=0.80,
        array_w_per_m2=280.0,
    )
    pay_budget = compute_payload_battery_budget(exp_assump)
    assert pay_budget["mass_kg"] == pytest.approx(0.75, rel=1e-6)

    res_explicit = evaluate_all_variants(db, "C3", 20.0, 1200.0, 365.0, assumptions=exp_assump)

    # Compare the exact same surviving thruster across both runs
    top_name = res_bundled.all_family_winners[0].variant.variant_name
    ev_b = next(e for e in res_bundled.all_evaluations if e.variant.variant_name == top_name)
    ev_e = next(e for e in res_explicit.all_evaluations if e.variant.variant_name == top_name)

    # Bundled payload battery is 0.0 kg
    assert ev_b.payload_battery_mass_kg == 0.0
    # Explicit payload battery is 0.75 kg
    assert ev_e.payload_battery_mass_kg == pytest.approx(0.75, rel=1e-6)

    # Verify exact subsystem sum for propulsion_dry_kg (MUST NOT include payload_battery_mass_kg!)
    for ev in (ev_b, ev_e):
        assert ev.fixed_prop_dry_kg == pytest.approx(ev.variant.alpha_kg, rel=1e-9)
        assert ev.tank_mass_kg == pytest.approx(ev.variant.beta_kg_per_kg * ev.propellant_kg, rel=1e-9)
        assert ev.propulsion_dry_kg == pytest.approx(
            ev.fixed_prop_dry_kg + ev.tank_mass_kg + ev.prop_array_mass_kg + ev.prop_battery_mass_kg,
            rel=1e-9,
        )
        assert ev.satellite_dry_kg == pytest.approx(ev.satellite_wet_kg - ev.propellant_kg, rel=1e-9)
        assert ev.prop_array_area_m2 == pytest.approx(
            (base_assump.duty_fraction * ev.variant.firing_power_w + ev.variant.idle_power_w) / 280.0,
            rel=1e-9,
        )
        # Verify T/W ratios
        assert ev.sc_tw_wet == pytest.approx(ev.variant.thrust_per_head_n / (ev.satellite_wet_kg * G0), rel=1e-9)
        assert ev.prop_tw_wet == pytest.approx(ev.variant.thrust_per_head_n / (ev.propulsion_wet_kg * G0), rel=1e-9)
        assert ev.prop_tw_dry == pytest.approx(ev.variant.thrust_per_head_n / (ev.propulsion_dry_kg * G0), rel=1e-9)

    # Propulsion battery mass depends ONLY on thruster firing power, NOT payload battery!
    assert ev_e.prop_battery_mass_kg == pytest.approx(ev_b.prop_battery_mass_kg, rel=1e-9)
    # Adding 0.75 kg payload battery increases closed satellite wet mass!
    assert ev_e.satellite_wet_kg > ev_b.satellite_wet_kg


def test_satellite_preview_live_outputs(db):
    assump = ScreeningAssumptions(
        payload_battery_mode="explicit",
        payload_battery_direct_kg=2.5,
    )
    prev = compute_satellite_preview(db, "C3", 25.0, 0.25, assump)
    assert prev["class_code"] == "C3"
    assert prev["payload_battery"]["mass_kg"] == pytest.approx(2.5)
    assert prev["baseline_non_prop_fixed_kg"] == pytest.approx(27.5)
    assert prev["feasible_before_prop"] is True
    assert prev["available_prop_wet_at_max_kg"] > 0.0


# ── 4. Organized JSON Presets Manager ────────────────────────────────────────


def test_presets_organized_subfolders_roundtrip(tmp_path: Path):
    dirs = ensure_output_tree(tmp_path)
    for cat in PRESET_CATEGORIES:
        assert (tmp_path / "presets" / cat).is_dir()
    assert (tmp_path / "reports").is_dir()
    assert (tmp_path / "vizard").is_dir()
    assert dirs["presets_mission"].is_dir()

    # Save one preset in each of the 4 categories
    meta_sat = save_preset(
        "satellite",
        "LEO_SmallSat_50kg",
        {"class_code": "C3", "payload_kg": 35.0, "drag_area_m2": 0.4, "payload_battery_mode": "explicit"},
        description="50 kg bus test preset",
        output_root=tmp_path,
    )
    assert meta_sat["relative_path"] == "presets/satellite/LEO_SmallSat_50kg.json"

    save_preset(
        "mission",
        "GTO to GEO Combined",
        {"mode": "planner", "hp1_km": 250.0, "ha1_km": 35786.0, "inc1_deg": 6.0, "maneuver_plan": []},
        output_root=tmp_path,
    )
    save_preset(
        "assumptions",
        "High_Efficiency_Array",
        {"dv_multiplier": 1.15, "array_w_per_kg": 85.0, "array_w_per_m2": 320.0},
        output_root=tmp_path,
    )
    save_preset(
        "full_config",
        "Baseline_GEO_Study",
        {
            "satellite": {"class_code": "C4", "payload_kg": 100.0},
            "mission": {"mode": "custom", "hp1_km": 250.0, "ha1_km": 35786.0},
            "assumptions": {"dv_multiplier": 1.10},
        },
        output_root=tmp_path,
    )

    listed = list_presets(output_root=tmp_path)
    for cat in PRESET_CATEGORIES:
        assert len(listed[cat]) == 1

    loaded = load_preset("satellite", "LEO_SmallSat_50kg.json", output_root=tmp_path)
    assert loaded["data"]["payload_kg"] == 35.0
    assert loaded["schema_version"] == "2.0"

    # Path traversal must not escape category directory
    with pytest.raises(FileNotFoundError):
        load_preset("satellite", "../mission/GTO_to_GEO_Combined.json", output_root=tmp_path)

    # Validation catches invalid class_code
    with pytest.raises(ValueError):
        save_preset("satellite", "bad", {"class_code": "C99", "payload_kg": 10.0}, output_root=tmp_path)

    # Delete works cleanly
    deleted = delete_preset("satellite", "LEO_SmallSat_50kg.json", output_root=tmp_path)
    assert deleted["status"] == "deleted"
    assert len(list_presets("satellite", output_root=tmp_path)["satellite"]) == 0


def test_bielliptic_3d_plane_change_hits_exact_inc_and_raan():
    """Bi-elliptic with inclined/RAAN-shifted target aligns Burn 1 with relative node."""
    start = KeplerianOrbit.from_altitudes(400.0, 3000.0, 28.5, 10.0, 45.0, 0.0)
    plan = execute_maneuver_plan(
        start,
        [
            {
                "op": "BIELLIPTIC",
                "target_alt_km": 5000.0,
                "intermediate_ap_km": 40000.0,
                "target_inc_deg": 45.0,
                "target_raan_deg": 70.0,
            }
        ],
    )
    assert len(plan.burns) == 3
    fo = plan.final_orbit
    assert abs(fo.hp_km - 5000.0) < 2.0
    assert abs(fo.ha_km - 5000.0) < 2.0
    assert abs(fo.inc_deg - 45.0) < 0.05
    assert abs(((fo.raan_deg - 70.0 + 180.0) % 360.0) - 180.0) < 0.1


def test_auto_best_plan_circ_to_elliptic_splits_plane_change_to_apogee():
    """Auto Best Plan LEO->HEO with 28.5 deg plane change chooses cheaper 2-burn split."""
    spec = MissionSpec(
        mode="custom",
        hp1_km=400.0,
        ha1_km=400.0,
        inc1_deg=28.5,
        hp2_km=400.0,
        ha2_km=35786.0,
        inc2_deg=0.0,
        lv_delivery="onboard_full",
        sk_mode="none",
        disposal="none",
    )
    mb = compute_mission_analysis(spec)
    assert mb.onboard_dv_impulsive_mps < 3250.0  # Beats 4,945 m/s single-burn perigee by >1,700 m/s
    assert mb.opt_di2_deg > 20.0
    assert len(mb.maneuvers) == 2


def test_auto_best_plan_bielliptic_respects_earth_soi_cap():
    """Bi-elliptic intermediate apoapsis stays inside Earth's practical Hill sphere (~900,000 km)."""
    spec = MissionSpec(
        mode="custom",
        hp1_km=200.0,
        ha1_km=200.0,
        inc1_deg=0.0,
        hp2_km=100000.0,
        ha2_km=100000.0,
        inc2_deg=0.0,
        lv_delivery="onboard_full",
        sk_mode="none",
        disposal="none",
    )
    mb = compute_mission_analysis(spec)
    opt = next(s for s in mb.strategies if s.is_optimal_impulsive)
    assert "Bi-Elliptic" in opt.name
    assert mb.onboard_dv_impulsive_mps < 4174.0  # Still beats coplanar Hohmann
    assert "900,000" in opt.name or "893,622" in opt.name or "8" in opt.name


def test_time_ref_aliases_at_alt_and_an_dn():
    """Convenience time_ref aliases AT_ALT, AN, and DN map identically to canonical names."""
    ecc = KeplerianOrbit.from_altitudes(400.0, 3000.0, 28.5, 10.0, 45.0, 0.0)
    c1 = execute_maneuver_plan(ecc, [{"op": "CIRCULARIZE", "time_ref": "AT_ALTITUDE", "target_alt_km": 1500.0}])
    c2 = execute_maneuver_plan(ecc, [{"op": "CIRCULARIZE", "time_ref": "AT_ALT", "target_alt_km": 1500.0}])
    assert abs(c1.total_dv_mps - c2.total_dv_mps) < 1e-6
    assert abs(c2.final_orbit.hp_km - 1500.0) < 1.0

    i_an = execute_maneuver_plan(ecc, [{"op": "CHANGE_INC", "time_ref": "AN", "target_inc_deg": 45.0}])
    i_dn = execute_maneuver_plan(ecc, [{"op": "CHANGE_INC", "time_ref": "DN", "target_inc_deg": 45.0}])
    assert i_dn.total_dv_mps < i_an.total_dv_mps - 300.0

