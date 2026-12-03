"""
V2 Sprint 4 Tests — Expanded Light-Mode Final Report, Print/PDF CSS & Organized Export Bundles.
"""

from __future__ import annotations

from pathlib import Path

from app import app, get_database, serialize_report
from engine import (
    MissionSpec,
    ScreeningAssumptions,
    analyze_mission,
    build_complete_analysis_csv,
    build_standalone_report_html,
    export_analysis_bundle,
)


def _sample_planner_report() -> dict:
    db = get_database()
    spec = MissionSpec(
        mode="planner",
        hp1_km=400.0,
        ha1_km=400.0,
        inc1_deg=28.5,
        raan1_deg=15.0,
        argp1_deg=0.0,
        nu1_deg=0.0,
        lv_delivery="onboard_full",
        sk_mode="none",
        disposal="none",
        maneuver_plan=[
            {
                "op": "COMBINED_TRANSFER_PLANE",
                "time_ref": "ASCENDING_NODE",
                "target_hp_km": 1200.0,
                "target_ha_km": 1200.0,
                "target_inc_deg": 35.0,
            }
        ],
    )
    assumptions = ScreeningAssumptions(
        array_w_per_m2=280.0,
        payload_battery_mode="explicit",
        payload_battery_direct_kg=1.25,
    )
    rep = analyze_mission(
        db=db,
        class_code="C3",
        payload_kg=25.0,
        spec=spec,
        assumptions=assumptions,
    )
    return serialize_report(rep, db, 12.0)


def test_v2_complete_analysis_csv_has_expanded_columns():
    rep = _sample_planner_report()
    csv_text = build_complete_analysis_csv(rep)

    # Section 1 V2 parameters
    for token in (
        "assumption_array_w_per_m2",
        "assumption_payload_battery_mode",
        "assumption_prop_batt_dod",
        "RAAN 15.0 deg",
    ):
        assert token in csv_text, f"Missing V2 input key {token} in CSV"

    # Section 2 V2 maneuver columns
    for token in ("time_ref", "dv_rtn_mps", "savings_vs_separate_mps", "post_orbit_summary"):
        assert token in csv_text, f"Missing V2 maneuver column {token} in CSV"

    # Section 3 V2 shortlist columns
    for token in (
        "delivered_impulse_kns",
        "sc_tw_wet",
        "prop_tw_wet",
        "prop_tw_dry",
        "fixed_prop_dry_kg",
        "tank_mass_kg",
        "prop_array_mass_kg",
        "prop_array_area_m2",
        "prop_battery_mass_kg",
        "payload_battery_mass_kg",
    ):
        assert token in csv_text, f"Missing V2 shortlist column {token} in CSV"


def test_standalone_report_html_and_organized_bundle(tmp_path: Path):
    rep = _sample_planner_report()
    bundle = export_analysis_bundle(
        rep,
        output_dir=tmp_path,
        include_charts=True,
        organize_subfolders=True,
    )

    run_dir = Path(bundle["folder_path"])
    assert run_dir.parent == (tmp_path / "reports").resolve()
    assert (run_dir / "complete_analysis.csv").is_file()
    assert (run_dir / "report_summary.json").is_file()
    assert (run_dir / "run_info.txt").is_file()

    html_path = Path(bundle["html_path"])
    assert html_path.is_file() and html_path.name == "report.html"
    html_text = html_path.read_text(encoding="utf-8")
    assert "ADPT — ASTRODYNAMICS &amp; PROPULSION TRADE-STUDY" in html_text
    assert "LAUNCH VEHICLE REQUIREMENTS" in html_text
    assert "SPACECRAFT PROPULSION RECOMMENDATION" in html_text
    assert "data:image/png;base64," in html_text

    # Light-mode V2 figures should be saved in the bundle
    assert "orbit_projections_3axis" in bundle["chart_files"]
    assert "mass_distribution_8comp" in bundle["chart_files"]
    assert "top_subsystem_breakdown" in bundle["chart_files"]
    for fp in bundle["chart_files"].values():
        assert Path(fp).is_file()


def test_api_export_bundle_organized_subfolders_and_vizard(tmp_path: Path):
    client = app.test_client()
    payload = {
        "class_code": "C3",
        "payload_kg": 25.0,
        "mission_mode": "preset",
        "preset_key": "S4_ORBIT_RAISE",
        "output_dir": str(tmp_path),
        "include_charts": True,
        "organize_subfolders": True,
    }
    resp = client.post("/api/export-bundle", json=payload)
    assert resp.status_code == 200, resp.get_data(as_text=True)
    data = resp.get_json()
    folder = Path(data["folder_path"])
    assert folder.parent == (tmp_path / "reports").resolve()
    assert Path(data["html_path"]).is_file()

    # Verify Vizard export organizes into <output_dir>/vizard/ when requested
    rep_resp = client.post("/api/analyze", json=payload)
    top_name = rep_resp.get_json()["screening"]["shortlist_top5"][0]["variant_name"]
    viz_resp = client.post(
        "/api/vizard/export",
        json={
            **payload,
            "variant_name": top_name,
            "sim_days": 0.05,
            "organize_subfolders": True,
        },
    )
    assert viz_resp.status_code == 200, viz_resp.get_data(as_text=True)
    viz_data = viz_resp.get_json()
    viz_bin = Path(viz_data["bin_path"])
    viz_folder = Path(viz_data["folder_path"])
    assert viz_bin.is_file()
    assert viz_folder.parent == (tmp_path / "vizard").resolve()


def test_tab4_html_and_print_css_contract():
    client = app.test_client()
    html = client.get("/").get_data(as_text=True)
    for token in (
        "RTN [R, T, N]",
        "Tot. Imp. (kN·s)",
        "Fixed α (kg)",
        "Tank β·m_p",
        "Prop T/W (W/D)",
        "Pay. Batt",
        "Glossary of Engineering Abbreviations",
        "Right Ascension of the Ascending Node",
    ):
        assert token in html, f"Missing expanded Tab 4 header or glossary token {token}"

    css = client.get("/static/style.css").get_data(as_text=True)
    assert "@media print" in css
    assert "size: landscape" in css
    assert ".report-paper" in css
    # GTK3 Valyrian Steel + Muted Sage default theme & 5 switchable palettes
    assert "#111317" in css
    assert "--accent-primary: #24736c" in css
    assert "#1f242d" in css
    for theme_hex in ("#a84218", "#26768f", "#24736c", "#45589e", "#2a6f52", "#6d4c87"):
        assert theme_hex in css
    assert 'id="wb-theme-select"' in html
    assert '<option value="muted-sage" selected>' in html
    # Quiet settled checkmark + active Changed/Saved status lights
    assert ".wb-tab-dot.changed" in css
    assert ".wb-tab-dot.saved" in css
    assert ".wb-tab-dot.confirmed" in css
    assert ".wb-tab-dot.confirmed::after" in css
    assert "--status-changed: #eab308" in css
    assert "--status-saved: #ea580c" in css
    assert "--status-confirmed: #22c55e" in css
    # Explicit 6-element Keplerian labels, progressive accordions, compact single-row planner, sticky Table 3.1 + col pills
    for ui_tok in (
        "kepler-grid-6",
        "Perigee Altitude",
        "Apogee Altitude",
        "RAAN (Ascending Node)",
        "Argument of Perigee",
        "True Anomaly at Epoch",
        "acc-payload-batt",
        "acc-mission-ops",
        "acc-class-overrides",
        "tbl-shortlist-colpills",
        "rpt-sec2-rationale",
        "rpt-sec1-orbits",
        "Save Draft",
        "wb-env-line",
    ):
        assert ui_tok in html, f"Missing refined UI element {ui_tok}"
    assert ".maneuver-row" in css
    assert "#tbl-shortlist th:first-child" in css
    # Matching Light-Mode Report tokens across all 6 themes (Muted Sage default)
    for rpt_hex in (
        "#0f3330", "#1c5c56", "#f4f9f8", "#e9f2f0", "#c6d9d6",  # Muted Sage (default)
        "#10323e", "#1e5f74", "#f4f8fa", "#eaf1f5", "#c7d6de",  # Nordic Ice
        "#192247", "#364680", "#f5f6fa", "#ebedf5", "#c9cedf",  # Dusk Indigo
        "#123325", "#215941", "#f4f9f6", "#e9f2ed", "#c6d9ce",  # Deep Forest
        "#2b1c38", "#573c6c", "#f8f5fa", "#efeaf4", "#d5cbe0",  # Smoked Amethyst
        "#0f2747",                                               # Molten Steel classic navy
    ):
        assert rpt_hex in css
    assert "--rpt-ink: #111111" in css


def test_build_standalone_report_html_handles_empty_shortlist():
    rep = _sample_planner_report()
    rep["sat_recommendation"]["recommended_thruster"] = None
    rep["screening"]["shortlist_top5"] = []
    out = build_standalone_report_html(rep)
    assert "No propulsion variant survived all 8 gates." in out
    assert "Glossary of Engineering Abbreviations" in out
    assert "#0f3330" in out  # Muted Sage default report heading
    out_indigo = build_standalone_report_html(rep, theme="dusk-indigo")
    assert "#192247" in out_indigo and "#364680" in out_indigo
    csv_text = build_complete_analysis_csv(rep)
    assert "SECTION 4: GLOSSARY OF ABBREVIATIONS" in csv_text
