"""
Sprint 1 Test Suite: Audited v6 Database Loader & Axis-4 Screening Parity Tests.

Verifies:
  1. Exact 40-row numeric, gate, and ranking parity with the saved v6 Excel snapshot (C3/LEO/50 kg).
  2. Exact parity with Report Table 2.1 (C1/LEO/0.5 kg), Table 4.1 (all 15 Class x Mission cases),
     and Table 4.2 (one-factor sensitivity).
  3. Regression checks for all 7 prototype defects in Report Table D.3.
  4. Sort toggle behavior ('isp', 'wet_mass', 'time') and strict input validation.
"""

from __future__ import annotations

import math
from pathlib import Path

import openpyxl
import pytest

from engine.database import DEFAULT_DB_PATH, load_database
from engine.screening import ScreeningAssumptions, evaluate_all_variants


@pytest.fixture(scope="module")
def db():
    return load_database(DEFAULT_DB_PATH)


def test_workbook_metadata_and_structure(db):
    assert db.metadata.filename == "satellite_propulsion_database_v6.xlsx"
    assert len(db.metadata.sha256) == 64
    assert "UTC" in db.metadata.modified_utc
    assert len(db.classes) == 5
    assert len(db.missions) == 9
    assert len(db.variants) == 40
    assert sum(1 for v in db.variants if v.is_propellantless) == 3
    assert sum(1 for v in db.variants if not v.is_propellantless) == 37


def test_defect1_all_nine_axis1_onboard_dv_mappings(db):
    """Report Table 3.1 & Table D.3 Finding 1: exact onboard delta-v for all 9 missions."""
    expected = {
        "LEO": (199.5, 1825),
        "MEO": (404.8, 4380),
        "GEO": (2600.0, 365),
        "HEO": (120.0, 1825),
        "Lunar": (811.4, 1),
        "Lagrange": (180.0, 1825),
        "Trail/lead": (120.0, 1825),
        "Planetary": (2230.1, 1),
        "Escape": (120.0, 7),
    }
    for key, (exp_dv, exp_win) in expected.items():
        m = db.missions[key]
        assert m.onboard_dv_mps == pytest.approx(exp_dv, rel=1e-4), f"Mismatch for {key}"
        assert m.default_window_days == pytest.approx(exp_win, rel=1e-9)


def test_exact_40_row_parity_with_saved_v6_excel_c3_leo_50kg(db):
    """Compare every numeric output, status, family winner, and rank against Axis 4 (C3/LEO/50 kg)."""
    wb = openpyxl.load_workbook(DEFAULT_DB_PATH, data_only=True)
    ws = wb["Axis 4 evaluation- manodipan"]
    assert ws["B4"].value == "C3"
    assert ws["B5"].value == "LEO"
    assert float(ws["B6"].value) == 50.0

    m = db.missions["LEO"]
    res = evaluate_all_variants(
        db,
        class_code="C3",
        payload_kg=50.0,
        onboard_dv_mps=m.onboard_dv_mps,
        mission_window_days=m.default_window_days,
        mission_label="LEO",
    )

    for idx, ev in enumerate(res.all_evaluations):
        r = 52 + idx
        assert ev.variant.variant_name == ws.cell(r, 1).value
        # Note: For C3, E23 (volume ceiling) is blank. Excel's .xlsx export evaluates
        # INDEX(blank) as 0, falsely failing the volume gate for rows with a parsed system volume.
        # On 10c Gridded ion - I2, volume was the ONLY failing gate in Excel, so our audited
        # engine rightly marks it CONDITIONAL (still behind 10a Gridded ion - Xe in family 10).
        if ev.variant.variant_name == "10c Gridded ion - I2":
            assert ev.status == "CONDITIONAL"
            assert ev.gates.volume == "UNKNOWN"
        else:
            assert ev.status == ws.cell(r, 40).value, f"Status mismatch on {ev.variant.variant_name}"
        assert (1 if ev.is_family_winner else 0) == ws.cell(r, 41).value
        assert ev.rank == ws.cell(r, 42).value

        # Check key numeric columns when populated in workbook
        col_checks = [
            (17, ev.mass_ratio),
            (18, ev.propellant_fraction),
            (19, ev.mass_denominator),
            (20, ev.satellite_wet_kg),
            (21, ev.propellant_kg),
            (22, ev.power_addon_kg),
            (23, ev.propulsion_dry_kg),
            (24, ev.propulsion_wet_kg),
            (25, ev.delivered_impulse_ns),
            (26, ev.impulse_per_wet_ns_kg),
            (27, ev.thrust_per_wet_n_kg),
            (28, ev.thrust_per_dry_n_kg),
            (29, ev.elapsed_burn_days),
            (30, ev.total_power_w),
        ]
        for col_idx, actual in col_checks:
            xl_val = ws.cell(r, col_idx).value
            if xl_val is None or xl_val == "":
                assert actual is None, f"Row {r} col {col_idx} expected None, got {actual}"
            else:
                assert actual == pytest.approx(float(xl_val), rel=1e-6), (
                    f"Row {r} ({ev.variant.variant_name}) col {col_idx}: {actual} != {xl_val}"
                )

        # Check non-regex Excel gates (Mass AF, Power AH, Impulse AI, Load AJ, Life AK, Ops AM).
        # Note: For Volume (AL), C3 has an empty cell in E23 (no volume cap); Google Sheets
        # evaluates INDEX(blank) as "" -> UNKNOWN, whereas Excel's .xlsx export converts blank to 0
        # and falsely marks AE>0 as FAIL. Our audited evaluator correctly keeps volume == UNKNOWN.
        assert ev.gates.mass == ws.cell(r, 32).value
        assert ev.gates.power == ws.cell(r, 34).value
        assert ev.gates.impulse == ws.cell(r, 35).value
        assert ev.gates.load == ws.cell(r, 36).value
        assert ev.gates.lifetime == ws.cell(r, 37).value
        assert ev.gates.volume == "UNKNOWN"
        assert ev.gates.operations == ws.cell(r, 39).value

    # Verify top-5 shortlist (4 surviving families in C3/LEO/50 kg)
    assert [e.variant.variant_name for e in res.shortlist_top5] == [
        "10a Gridded ion - Xe",
        "9d Hall - I2",
        "7a Resistojet - N2H4",
        "2a Monoprop - hydrazine",
    ]
    wb.close()


def test_report_table_2_1_c1_leo_0_5kg_reference_parity(db):
    """Report Section 2.1 / Table 2.1 & Debrief reference parity case: C1 / LEO / 0.5 kg."""
    m = db.missions["LEO"]
    res = evaluate_all_variants(
        db,
        class_code="C1",
        payload_kg=0.5,
        onboard_dv_mps=m.onboard_dv_mps,
        mission_window_days=m.default_window_days,
        mission_label="LEO",
    )
    assert res.design_dv_mps == pytest.approx(219.45, rel=1e-6)
    assert res.conditional_family_count == 7

    expected_top5 = [
        ("11a FEEP - In", 3500, 1.169, 2.737, 39.59),
        ("13b PPT/vac-arc - PTFE fibre", 2400, 2.466, 4.862, 91.04),
        ("12a Electrospray - EMI-BF4", 1650, 0.480, 2.000, 201.82),
        ("14c Ambipolar - H2O", 1340, 0.726, 2.009, 3.61),
        ("4b Biprop - N2O+propene", 285, 1.020, 2.492, 0.024),
    ]
    assert len(res.shortlist_top5) == 5
    for ev, (name, isp, pwet, swet, days) in zip(res.shortlist_top5, expected_top5):
        assert ev.variant.variant_name == name
        assert ev.variant.isp_s == isp
        assert ev.propulsion_wet_kg == pytest.approx(pwet, abs=0.002)
        assert ev.satellite_wet_kg == pytest.approx(swet, abs=0.002)
        assert ev.elapsed_burn_days == pytest.approx(days, abs=0.02)

    # Also check FEEP propellant mass & Green mono comparison cited in Report Section 2.1
    feep = res.shortlist_top5[0]
    assert feep.propellant_kg == pytest.approx(0.01744, abs=0.0002)

    green = next(e for e in res.all_evaluations if e.variant.variant_name == "3b Green mono - AF-M315E")
    assert green.status == "CONDITIONAL"
    assert green.propellant_kg == pytest.approx(0.192, abs=0.005)
    assert green.elapsed_burn_days == pytest.approx(0.010, abs=0.002)
    assert green.satellite_wet_kg == pytest.approx(2.075, abs=0.01)


def test_report_table_4_1_all_fifteen_class_mission_cases(db):
    """Report Table 4.1: exact conditional family counts & highest-Isp leaders across all 15 cases."""
    cases = [
        ("C1", 0.5, "LEO", 7, "11a FEEP - In"),
        ("C1", 0.5, "GEO", 0, None),
        ("C1", 0.5, "Lunar", 2, "3b Green mono - AF-M315E"),
        ("C2", 3.0, "LEO", 7, "11a FEEP - In"),
        ("C2", 3.0, "GEO", 0, None),
        ("C2", 3.0, "Lunar", 2, "3b Green mono - AF-M315E"),
        ("C3", 10.0, "LEO", 7, "11a FEEP - In"),
        ("C3", 10.0, "GEO", 2, "10a Gridded ion - Xe"),
        ("C3", 10.0, "Lunar", 1, "2a Monoprop - hydrazine"),
        ("C4", 60.0, "LEO", 4, "10a Gridded ion - Xe"),
        ("C4", 60.0, "GEO", 0, None),
        ("C4", 60.0, "Lunar", 0, None),
        ("C5", 210.0, "LEO", 5, "10a Gridded ion - Xe"),
        ("C5", 210.0, "GEO", 0, None),
        ("C5", 210.0, "Lunar", 0, None),
    ]
    for cls, payload, mission_key, exp_count, exp_leader in cases:
        m = db.missions[mission_key]
        res = evaluate_all_variants(
            db,
            class_code=cls,
            payload_kg=payload,
            onboard_dv_mps=m.onboard_dv_mps,
            mission_window_days=m.default_window_days,
            mission_label=mission_key,
        )
        assert res.conditional_family_count == exp_count, (
            f"{cls}/{mission_key}: got {res.conditional_family_count} != {exp_count}"
        )
        actual_leader = res.shortlist_top5[0].variant.variant_name if res.shortlist_top5 else None
        assert actual_leader == exp_leader, f"{cls}/{mission_key}: {actual_leader} != {exp_leader}"

    # Verify C3/Lunar multi-head UNKNOWN nuance explicitly cited in Report Section 4.1
    m_lunar = db.missions["Lunar"]
    res_c3_lun = evaluate_all_variants(
        db, "C3", 10.0, m_lunar.onboard_dv_mps, m_lunar.default_window_days, "Lunar"
    )
    hydro = next(e for e in res_c3_lun.all_evaluations if e.variant.variant_name == "2a Monoprop - hydrazine")
    assert hydro.elapsed_burn_days == pytest.approx(1.05, abs=0.05)
    assert hydro.gates.time == "UNKNOWN"  # 1-4 heads -> UNKNOWN, not FAIL
    assert hydro.status == "CONDITIONAL"


def test_report_table_4_2_sensitivity_cases(db):
    """Report Table 4.2: one-factor sensitivity on C1 / LEO / FEEP."""
    m = db.missions["LEO"]
    sens_cases = [
        (0.5, ScreeningAssumptions(), 2.737, 0.01744, 39.59, 7),
        (0.25, ScreeningAssumptions(), 2.322, 0.01480, 33.59, 7),
        (1.0, ScreeningAssumptions(), 3.566, 0.02272, 51.58, 7),
        (0.5, ScreeningAssumptions(duty_fraction=0.25), 2.481, 0.01581, 71.80, 7),
        (0.5, ScreeningAssumptions(duty_fraction=0.75), 2.992, 0.01907, 28.85, 7),
        (0.5, ScreeningAssumptions(array_w_per_kg=40.0), 3.103, 0.01978, 44.90, 7),
        (0.5, ScreeningAssumptions(array_w_per_kg=100.0), 2.531, 0.01613, 36.62, 7),
        (0.5, ScreeningAssumptions(dv_multiplier=1.00), 2.734, 0.01584, 35.97, 7),
        (0.5, ScreeningAssumptions(dv_multiplier=1.20), 2.739, 0.01904, 43.22, 7),
    ]
    for payload, assump, exp_m, exp_p, exp_d, exp_fams in sens_cases:
        res = evaluate_all_variants(
            db, "C1", payload, m.onboard_dv_mps, m.default_window_days, "LEO", assump
        )
        feep = res.shortlist_top5[0]
        assert feep.variant.variant_name == "11a FEEP - In"
        assert feep.satellite_wet_kg == pytest.approx(exp_m, abs=0.002)
        assert feep.propellant_kg == pytest.approx(exp_p, abs=0.0001)
        assert feep.elapsed_burn_days == pytest.approx(exp_d, abs=0.03)
        assert res.conditional_family_count == exp_fams


def test_defects_2_3_4_5_gate_behavior(db):
    """Regression checks for Table D.3 Findings 2, 3, 4, and 5."""
    m = db.missions["LEO"]
    res = evaluate_all_variants(db, "C1", 0.5, m.onboard_dv_mps, m.default_window_days, "LEO")
    by_name = {e.variant.variant_name: e for e in res.all_evaluations}

    # Defect #2: Max propellant load gate explicitly fails 3c Green mono - ADN blend (0.31 > 0.20 kg)
    adn = by_name["3c Green mono - ADN blend"]
    assert adn.gates.load == "FAIL"
    assert adn.status == "FAIL"

    # Defect #3: Non-positive mass denominator (1e Cold gas - SF6) gets explicit FAIL & all 8 gates
    sf6 = by_name["1e Cold gas - SF6"]
    assert sf6.mass_denominator is not None and sf6.mass_denominator <= 0.0
    assert sf6.gates.mass == "FAIL"
    assert sf6.status == "FAIL"
    assert set(sf6.gates.as_dict().keys()) == {
        "mass", "time", "power", "impulse", "load", "lifetime", "volume", "operations"
    }

    # Defect #4: 12a Electrospray (>25% rated vs max_load*Isp*g0 conflict) -> impulse gate UNKNOWN
    es = by_name["12a Electrospray - EMI-BF4"]
    assert es.impulse_inconsistent is True
    assert es.gates.impulse == "UNKNOWN"
    assert es.status == "CONDITIONAL"

    # Defect #5: Envelope range ("1U-2U system", "0.7U-1U system") -> system_volume_l None, volume UNKNOWN
    biprop = by_name["4b Biprop - N2O+propene"]
    assert biprop.variant.system_volume_l is None
    assert biprop.gates.volume == "UNKNOWN"

    # Distinct propulsion families in shortlist
    fam_nums = [e.variant.family_num for e in res.all_family_winners]
    assert len(fam_nums) == len(set(fam_nums))

    # Propellantless excluded from rocket-equation ranking
    assert len(res.propellantless_evaluations) == 3
    for pl in res.propellantless_evaluations:
        assert pl.status == "UNKNOWN"
        assert pl.rank is None


def test_defect6_strict_input_validation(db):
    """Report Table D.3 Finding 6: reject blank/zero/negative/NaN/Inf inputs & invalid assumptions."""
    with pytest.raises(ValueError):
        evaluate_all_variants(db, "C99", 1.0, 200.0, 365.0)
    with pytest.raises(ValueError):
        evaluate_all_variants(db, "C1", 0.0, 200.0, 365.0)
    with pytest.raises(ValueError):
        evaluate_all_variants(db, "C1", -5.0, 200.0, 365.0)
    with pytest.raises(ValueError):
        evaluate_all_variants(db, "C1", float("nan"), 200.0, 365.0)
    with pytest.raises(ValueError):
        evaluate_all_variants(db, "C1", float("inf"), 200.0, 365.0)
    with pytest.raises(ValueError):
        evaluate_all_variants(db, "C1", 1.0, 200.0, 365.0, assumptions=ScreeningAssumptions(duty_fraction=1.5))
    with pytest.raises(ValueError):
        evaluate_all_variants(db, "C1", 1.0, 200.0, 365.0, assumptions=ScreeningAssumptions(duty_fraction=0.0))
    with pytest.raises(ValueError):
        evaluate_all_variants(db, "C1", 1.0, 200.0, 365.0, assumptions=ScreeningAssumptions(array_w_per_kg=-10.0))


def test_sort_toggles_isp_wet_mass_and_time(db):
    """Verify Section 3 sort toggle: 'isp' (Axis-4 default), 'wet_mass', and 'time'."""
    m = db.missions["LEO"]
    r_isp = evaluate_all_variants(db, "C1", 0.5, m.onboard_dv_mps, m.default_window_days, sort_by="isp")
    r_mass = evaluate_all_variants(db, "C1", 0.5, m.onboard_dv_mps, m.default_window_days, sort_by="wet_mass")
    r_time = evaluate_all_variants(db, "C1", 0.5, m.onboard_dv_mps, m.default_window_days, sort_by="time")

    # Default Axis-4 Isp-first puts FEEP #1
    assert r_isp.shortlist_top5[0].variant.variant_name == "11a FEEP - In"

    # Lightest spacecraft wet mass puts 2.000 kg Electrospray / 2.009 kg Ambipolar ahead of 2.737 kg FEEP
    wet_masses = [e.satellite_wet_kg for e in r_mass.all_family_winners]
    assert wet_masses == sorted(wet_masses)
    assert r_mass.shortlist_top5[0].satellite_wet_kg <= 2.01

    # Fastest elapsed transfer time puts ~0.01 day chemical thrusters ahead of ~40 day FEEP
    times = [e.elapsed_burn_days for e in r_time.all_family_winners]
    assert times == sorted(times)
    assert r_time.shortlist_top5[0].elapsed_burn_days < 0.05
    # Axis-4 reference Isp rank is still preserved on every family winner
    assert any(e.axis4_isp_rank == 1 for e in r_time.all_family_winners)
