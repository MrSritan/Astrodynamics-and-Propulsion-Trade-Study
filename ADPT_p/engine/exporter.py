"""
Sprint 6: Cross-Platform Output Directory Browser & Complete Engineering Export Bundle
(engine/exporter.py).

Produces a self-contained, traceable export folder inside the user's chosen Output
Destination Directory containing:
  1. complete_analysis.csv    — Structured engineering report CSV covering:
                                  Section 1 (Inputs & Spacecraft Envelope),
                                  Section 2 (Mission Requirements, Maneuvers & Strategies),
                                  Section 3A (Top-5 Shortlist, Trade Commentary & Basilisk 3-DOF),
                                  Section 3B (All 37 Rocket Variants 8-Gate Audit + 3 Propellantless)
  2. run_info.txt             — Provenance record (timestamp, workbook SHA-256, Python/OS/Basilisk,
                                  inputs summary, and file manifest)
  3. report_summary.json      — Machine-readable JSON snapshot of the report & Basilisk verification
  4. fig_*.png                — Publication-grade PNG charts (Figures 2.1, 2.2, 3.1, 3.2, and 3.3
                                  when Stage 2 Basilisk verification ran)

Also provides cross-platform local filesystem directory listing & folder creation
(Linux, macOS, and Windows including drive-root enumeration).
"""

from __future__ import annotations

import csv
import io
import json
import os
import platform
import string
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .plotting import generate_report_charts
from .sim_runner import basilisk_info


# =============================================================================
# Cross-Platform Local Directory Browser Helpers (Windows & Linux/macOS)
# =============================================================================

def _windows_drives() -> List[Dict[str, str]]:
    """Enumerate available drive letters on Windows (e.g., C:\\, D:\\)."""
    drives: List[Dict[str, str]] = []
    for letter in string.ascii_uppercase:
        root = Path(f"{letter}:\\")
        if root.exists():
            drives.append({"name": f"{letter}:\\", "path": str(root)})
    return drives


def _is_dir_writable(path: Path) -> bool:
    """Best-effort writability check without leaving artifacts behind."""
    try:
        if path.exists():
            return os.access(path, os.W_OK)
        parent = path.parent
        return parent.exists() and os.access(parent, os.W_OK)
    except OSError:
        return False


def get_quick_shortcuts(default_output_dir: Path) -> List[Dict[str, str]]:
    """Build cross-platform quick-jump folder chips for the directory browser modal."""
    home = Path.home()
    candidates = [
        ("Project Output", default_output_dir),
        ("Home", home),
        ("Desktop", home / "Desktop"),
        ("Documents", home / "Documents"),
        ("Downloads", home / "Downloads"),
    ]
    shortcuts: List[Dict[str, str]] = []
    seen: set[str] = set()
    for label, p in candidates:
        try:
            resolved = p.resolve()
        except OSError:
            continue
        if resolved.is_dir() and str(resolved) not in seen:
            seen.add(str(resolved))
            shortcuts.append({"label": label, "path": str(resolved)})
    return shortcuts


def list_local_directories(
    path_str: Optional[str],
    default_output_dir: Path,
) -> Dict[str, Any]:
    """
    List subdirectories inside `path_str` (falling back to `default_output_dir`
    if empty or nonexistent). Safe & cross-platform on Windows and Linux.
    """
    raw = (path_str or "").strip()
    if not raw:
        target = default_output_dir.resolve()
    elif os.name == "nt" and raw.upper() == "__DRIVES__":
        return {
            "current_path": "",
            "parent_path": None,
            "is_writable": False,
            "directories": _windows_drives(),
            "shortcuts": get_quick_shortcuts(default_output_dir),
            "platform": platform.system(),
            "warning": None,
        }
    else:
        target = Path(raw).expanduser()
        try:
            target = target.resolve()
        except OSError:
            pass

    warning: Optional[str] = None
    if not target.exists() or not target.is_dir():
        warning = f"Path '{raw}' was not found; showing default output folder instead."
        target = default_output_dir.resolve()
        target.mkdir(parents=True, exist_ok=True)

    dirs: List[Dict[str, str]] = []
    try:
        for entry in sorted(target.iterdir(), key=lambda e: e.name.lower()):
            if entry.name.startswith("."):
                continue
            try:
                if entry.is_dir():
                    dirs.append({"name": entry.name, "path": str(entry)})
            except OSError:
                continue
    except PermissionError:
        warning = f"Permission denied reading '{target}'."

    parent_path: Optional[str]
    if target.parent == target:
        parent_path = "__DRIVES__" if os.name == "nt" else None
    else:
        parent_path = str(target.parent)

    return {
        "current_path": str(target),
        "parent_path": parent_path,
        "is_writable": _is_dir_writable(target),
        "directories": dirs,
        "shortcuts": get_quick_shortcuts(default_output_dir),
        "platform": platform.system(),
        "warning": warning,
    }


def create_local_subdirectory(parent_path_str: str, folder_name: str) -> Dict[str, Any]:
    """Create a single clean child folder inside `parent_path_str`."""
    name = (folder_name or "").strip()
    if not name or name in (".", ".."):
        raise ValueError("Folder name must not be empty or '.' / '..'.")
    bad_chars = '<>:"/\\|?*'
    if any(c in bad_chars for c in name):
        raise ValueError(f"Folder name contains invalid characters ({bad_chars}).")

    parent = Path(parent_path_str).expanduser().resolve()
    if not parent.exists() or not parent.is_dir():
        raise ValueError(f"Parent directory does not exist: {parent}")

    new_dir = (parent / name).resolve()
    if new_dir.parent != parent:
        raise ValueError("Invalid subfolder name.")

    new_dir.mkdir(parents=True, exist_ok=True)
    return {"created_path": str(new_dir), "name": new_dir.name}


# =============================================================================
# Complete Engineering Export Bundle (CSV + run_info.txt + JSON + PNG Charts)
# =============================================================================

def _safe_slug(text: str, max_len: int = 32) -> str:
    slug = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(text or "custom"))
    while "__" in slug:
        slug = slug.replace("__", "_")
    return slug.strip("_")[:max_len] or "custom"


def _make_unique_run_dir(out_root: Path, class_code: str, mission_tag: str) -> Path:
    out_root.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")
    base_name = f"Report_{class_code}_{_safe_slug(mission_tag)}_{ts}"
    run_dir = out_root / base_name
    n = 2
    while run_dir.exists():
        run_dir = out_root / f"{base_name}_({n})"
        n += 1
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def _fmt_num(val: Any, digits: int = 4) -> str:
    if val is None or val == "":
        return ""
    try:
        return str(round(float(val), digits))
    except (TypeError, ValueError):
        return str(val)


def build_complete_analysis_csv(
    report: Dict[str, Any],
    basilisk_results: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Build a complete, self-documenting engineering report CSV containing:
      - Provenance header
      - Section 1: Satellite Inputs, Class Envelope & Model Assumptions
      - Section 2: Mission Requirements, Maneuvers & Transfer Strategies
      - Section 3A: Top-5 Shortlist, Trade Commentary & Basilisk 3-DOF Verification
      - Section 3B: Complete 40-Variant Gate Audit Matrix (37 Rocket + 3 Propellantless)
    """
    bsk_map = basilisk_results or {}
    inp = report["inputs"]
    mission = report["mission"]
    screening = report["screening"]
    wb = report["workbook"]
    bsk_env = basilisk_info()

    buf = io.StringIO()
    w = csv.writer(buf)

    # ── HEADER / PROVENANCE ──────────────────────────────────────────────────
    w.writerow(["=== ADPT — ASTRODYNAMICS & PROPULSION TRADE-STUDY REPORT ==="])
    w.writerow(["generated_utc", datetime.now(timezone.utc).isoformat(timespec="seconds")])
    w.writerow(["workbook_file", wb["filename"]])
    w.writerow(["workbook_sha256", wb.get("sha256") or wb.get("sha256_short", "")])
    w.writerow(["workbook_modified_utc", wb["modified_utc"]])
    w.writerow(["active_sort_mode", screening["sort_by"]])
    w.writerow(["basilisk_installed", bsk_env["available"], bsk_env.get("version") or ""])
    sim_count = sum(1 for v in bsk_map.values() if v.get("provenance") == "SIMULATED (Basilisk)")
    w.writerow(["basilisk_3dof_verified_candidates", sim_count])
    w.writerow(["screening_scope_notice", "Preliminary engineering screen; surviving candidates carry status CONDITIONAL pending packaging, thermal, and operational verification."])
    w.writerow([])

    # ── SECTION 1: INPUT SPECIFICATION & SPACECRAFT ENVELOPE ─────────────────
    w.writerow(["=== SECTION 1: INPUT SPECIFICATION & SPACECRAFT ENVELOPE ==="])
    w.writerow(["parameter", "value", "units_or_notes"])
    m_min, m_max = inp["mass_range_kg"]
    w.writerow(["spacecraft_class", inp["class_code"], inp["class_description"]])
    w.writerow(["payload_mass", _fmt_num(inp["payload_kg"], 3), "kg"])
    w.writerow(["class_mass_envelope", f"{m_min} to {m_max if m_max is not None else 'unbounded'}", "kg"])
    w.writerow(["class_power_ceiling", _fmt_num(inp["power_limit_w"], 1), "W"])
    w.writerow(["class_volume_ceiling", _fmt_num(inp["volume_limit_l"], 2) if inp["volume_limit_l"] is not None else "Not bounded", "L"])
    w.writerow(["non_prop_bus_mass_fraction", _fmt_num(inp["non_prop_bus_fraction"], 4), "fraction of wet mass"])
    w.writerow(["mission_mode", inp["mission_mode"], inp.get("preset_key") or "custom"])
    w.writerow(["mission_label", inp["mission_label"], ""])
    circ_tol = (inp.get("circular_tolerance") or {}).get("label", "e = 0 exact input · tol. e < 0.001 (±1 km)")
    w.writerow(["initial_orbit", f"{inp['hp1_km']} x {inp['ha1_km']} km @ {inp['inc1_deg']} deg (RAAN {inp.get('raan1_deg', 0)} deg, argp {inp.get('argp1_deg', 0)} deg, nu {inp.get('nu1_deg', 0)} deg)", f"{inp.get('orbit1_shape', 'circular')} ({circ_tol})"])
    w.writerow(["target_orbit", f"{inp['hp2_km']} x {inp['ha2_km']} km @ {inp['inc2_deg']} deg (RAAN {inp.get('raan2_deg', 0)} deg, argp {inp.get('argp2_deg', 0)} deg, nu {inp.get('nu2_deg', 0)} deg)", f"{inp.get('orbit2_shape', 'circular')} ({circ_tol})"])
    w.writerow(["lv_delivery_split", inp["lv_delivery"], f"LV transfer share: {inp.get('lv_dv_pct', 0)}%"])
    lv_req = report.get("lv_requirements") or {}
    if lv_req:
        w.writerow(["lv_requirements_mode", lv_req.get("mode_label", ""), ""])
        w.writerow(["lv_required_dv_mps", _fmt_num(lv_req.get("lv_dv_required_mps"), 2), "m/s above LEO parking"])
        w.writerow(["lv_separation_orbit", lv_req.get("separation_orbit_text", ""), lv_req.get("burn_profile", "")])
        w.writerow(["lv_required_throw_mass", lv_req.get("required_throw_mass_note", ""), lv_req.get("staging_requirement", "")])
    sat_rec = report.get("sat_recommendation") or {}
    top_thr = sat_rec.get("recommended_thruster")
    if top_thr:
        w.writerow([
            "sat_recommended_thruster",
            top_thr["variant_name"],
            f"{top_thr['propulsion_type']} ({top_thr['propellant']}); Isp={top_thr['isp_s']} s; M_wet={top_thr['satellite_wet_kg']} kg; m_p={top_thr['propellant_kg']} kg",
        ])
    w.writerow(["station_keeping_mode", inp["sk_mode"], f"{inp['mission_years']} yr"])
    w.writerow(["disposal_rule", inp["disposal_resolved"], f"requested: {inp['disposal']}"])
    w.writerow(["mission_time_window", _fmt_num(inp["mission_window_days"], 2), "days"])
    w.writerow(["spiral_dv_penalty_applied", inp["apply_spiral_dv_penalty"], ""])
    assump = inp["assumptions"]
    w.writerow(["assumption_dv_multiplier", assump["dv_multiplier"], "design margin factor"])
    w.writerow(["assumption_duty_fraction", assump["duty_fraction"], "firing duty factor"])
    w.writerow(["assumption_array_w_per_kg", assump["array_w_per_kg"], "W/kg"])
    w.writerow(["assumption_array_w_per_m2", assump.get("array_w_per_m2", 280.0), "W/m^2"])
    w.writerow(["assumption_battery_wh_per_kg", assump["battery_wh_per_kg"], "Wh/kg"])
    w.writerow(["assumption_battery_hours", assump["battery_hours"], "h (propulsion firing buffer)"])
    w.writerow(["assumption_prop_batt_dod", assump.get("prop_batt_dod", 1.0), "propulsion battery DoD"])
    w.writerow(["assumption_payload_battery_mode", assump.get("payload_battery_mode", "bundled"), "strictly separate from propulsion battery"])
    w.writerow(["assumption_g0", assump["g0"], "m/s^2"])
    w.writerow([])

    # ── SECTION 2: MISSION REQUIREMENTS & ASTRODYNAMICS ──────────────────────
    w.writerow(["=== SECTION 2: MISSION REQUIREMENTS & ASTRODYNAMICS ANALYSIS ==="])
    w.writerow(["metric", "value", "units"])
    w.writerow(["onboard_dv_impulsive", _fmt_num(mission["onboard_dv_impulsive_mps"], 2), "m/s"])
    w.writerow(["onboard_dv_spiral", _fmt_num(mission["onboard_dv_spiral_mps"], 2), "m/s"])
    w.writerow(["design_dv_with_margin", _fmt_num(mission["design_dv_mps"], 2), "m/s"])
    w.writerow(["total_mission_dv_incl_lv", _fmt_num(mission["total_mission_dv_mps"], 2), "m/s"])
    w.writerow(["lv_contribution_dv", _fmt_num(mission["lv_contribution_dv_mps"], 2), "m/s"])
    w.writerow(["transfer_dv_impulsive", _fmt_num(mission["transfer_dv_impulsive_mps"], 2), "m/s"])
    w.writerow(["transfer_dv_spiral", _fmt_num(mission["transfer_dv_spiral_mps"], 2), "m/s"])
    w.writerow(["sk_dv_total", _fmt_num(mission["sk_dv_total_mps"], 2), "m/s"])
    w.writerow(["disposal_dv", _fmt_num(mission["disposal_dv_mps"], 2), "m/s"])
    w.writerow(["recommended_impulsive_strategy", mission["recommended_impulsive_strategy"], ""])
    w.writerow([])

    w.writerow(["TABLE 2.1: MISSION MANEUVER BREAKDOWN"])
    w.writerow(["code", "phase", "description", "time_ref", "dv_mps", "dv_rtn_mps", "savings_vs_separate_mps", "impulsive_burns", "paid_by", "post_orbit_summary", "source"])
    for mv in mission.get("maneuvers") or []:
        rtn_str = (
            "[" + ", ".join(_fmt_num(x, 2) for x in mv["dv_rtn_mps"]) + "]"
            if mv.get("dv_rtn_mps")
            else ""
        )
        w.writerow([
            mv["code"],
            mv["phase"],
            mv["description"],
            mv.get("time_ref", ""),
            _fmt_num(mv["dv_mps"], 2),
            rtn_str,
            _fmt_num(mv.get("savings_vs_separate_mps"), 2),
            mv["burns_impulsive"],
            mv["paid_by"],
            mv.get("post_orbit_summary", ""),
            mv["source"],
        ])
    w.writerow([])

    w.writerow(["TABLE 2.2: TRANSFER STRATEGY COMPARISON"])
    w.writerow(["strategy", "dv_mps", "maneuver_mode", "transfer_tof_days", "delta_vs_optimal_pct", "is_optimal_impulsive", "notes"])
    for st in mission.get("strategies") or []:
        w.writerow([
            st["name"],
            _fmt_num(st["dv_mps"], 2),
            st["burns"],
            _fmt_num(st["transfer_tof_days"], 3) if st["transfer_tof_days"] is not None else "Engine-dependent",
            _fmt_num(st["delta_vs_optimal_pct"], 2),
            st["is_optimal_impulsive"],
            st["notes"],
        ])
    w.writerow([])

    # ── SECTION 3: PROPULSION TRADE STUDY & SHORTLIST ────────────────────────
    w.writerow(["=== SECTION 3: PROPULSION TRADE STUDY & SHORTLIST ANALYSIS ==="])
    w.writerow(["surviving_families", screening["conditional_family_count"], "surviving_variants", screening["conditional_variant_count"], "failed_variants", screening["fail_count"]])
    for idx, line in enumerate(report.get("trade_commentary") or [], start=1):
        w.writerow([f"trade_commentary_{idx}", line])
    w.writerow([])

    w.writerow(["TABLE 3.1: TOP-5 SHORTLIST & COMPLETE 40-VARIANT GATE AUDIT"])
    w.writerow([
        "section",
        "rank",
        "axis4_isp_rank",
        "variant_name",
        "propulsion_type",
        "propellant",
        "status",
        "provenance",
        "transfer_technique",
        "burns_or_revs",
        "onboard_dv_mps",
        "design_dv_mps",
        "isp_s",
        "thrust_n",
        "delivered_impulse_kns",
        "sc_tw_wet",
        "prop_tw_wet",
        "prop_tw_dry",
        "active_burn_days",
        "elapsed_days",
        "propellant_kg",
        "fixed_prop_dry_kg",
        "tank_mass_kg",
        "prop_array_mass_kg",
        "prop_array_area_m2",
        "prop_battery_mass_kg",
        "payload_battery_mass_kg",
        "propulsion_dry_kg",
        "propulsion_wet_kg",
        "satellite_dry_kg",
        "satellite_wet_kg",
        "power_w",
        "basilisk_sim_mode",
        "basilisk_scope",
        "basilisk_dv_mps",
        "basilisk_burns_or_revs",
        "basilisk_gravity_loss_pct",
        "basilisk_final_orbit_km",
        "basilisk_wall_s",
        "gate_mass",
        "gate_time",
        "gate_power",
        "gate_impulse",
        "gate_load",
        "gate_lifetime",
        "gate_volume",
        "gate_operations",
        "notes",
    ])

    shortlist_names = {r["variant_name"] for r in (screening.get("shortlist_top5") or [])}
    # Write Top-5 shortlist first in active sort order, then all remaining rocket variants
    ordered_rows: List[tuple[str, Dict[str, Any]]] = []
    for row in screening.get("shortlist_top5") or []:
        ordered_rows.append(("SHORTLIST_TOP5", row))
    for row in screening.get("all_variants") or []:
        if row["variant_name"] not in shortlist_names:
            ordered_rows.append(("ALL_40_AUDIT", row))

    for sec_tag, row in ordered_rows:
        vname = row["variant_name"]
        traj = row.get("trajectory") or {}
        vr = bsk_map.get(vname) or row.get("basilisk_verification") or {}
        prov = vr.get("provenance") or traj.get("provenance") or "ANALYTIC"
        orbit_str = (
            f"{vr['final_hp_km']} x {vr['final_ha_km']} km @ {vr['final_inc_deg']} deg"
            if vr.get("final_hp_km") is not None and vr.get("final_ha_km") is not None
            else ""
        )
        g = row["gates"]
        w.writerow([
            sec_tag,
            row.get("rank") or "",
            row.get("axis4_isp_rank") or "",
            vname,
            row["propulsion_type"],
            row["propellant"],
            row["status"],
            prov,
            traj.get("transfer_technique", ""),
            traj.get("burns_or_revs_display", ""),
            _fmt_num(row.get("onboard_dv_mps"), 2),
            _fmt_num(row.get("design_dv_mps"), 2),
            _fmt_num(row.get("isp_s"), 1),
            _fmt_num(row.get("thrust_n"), 6),
            _fmt_num(row["delivered_impulse_ns"] / 1000.0 if row.get("delivered_impulse_ns") is not None else None, 3),
            _fmt_num(row.get("sc_tw_wet"), 7),
            _fmt_num(row.get("prop_tw_wet"), 6),
            _fmt_num(row.get("prop_tw_dry"), 6),
            _fmt_num(row.get("active_burn_days"), 4),
            _fmt_num(row.get("elapsed_burn_days"), 4),
            _fmt_num(row.get("propellant_kg"), 4),
            _fmt_num(row.get("fixed_prop_dry_kg"), 4),
            _fmt_num(row.get("tank_mass_kg"), 4),
            _fmt_num(row.get("prop_array_mass_kg"), 4),
            _fmt_num(row.get("prop_array_area_m2"), 4),
            _fmt_num(row.get("prop_battery_mass_kg"), 4),
            _fmt_num(row.get("payload_battery_mass_kg"), 4),
            _fmt_num(row.get("propulsion_dry_kg"), 4),
            _fmt_num(row.get("propulsion_wet_kg"), 4),
            _fmt_num(
                row.get("satellite_dry_kg")
                if row.get("satellite_dry_kg") is not None
                else (
                    row["satellite_wet_kg"] - row["propellant_kg"]
                    if row.get("satellite_wet_kg") is not None and row.get("propellant_kg") is not None
                    else None
                ),
                3,
            ),
            _fmt_num(row.get("satellite_wet_kg"), 3),
            _fmt_num(row.get("total_power_w"), 2),
            vr.get("sim_mode", ""),
            vr.get("verification_scope", ""),
            _fmt_num(vr.get("sim_dv_mps"), 2),
            vr.get("sim_burns_or_revs", ""),
            _fmt_num(vr.get("gravity_loss_pct"), 2),
            orbit_str,
            _fmt_num(vr.get("sim_wall_time_s"), 3),
            g["mass"],
            g["time"],
            g["power"],
            g["impulse"],
            g["load"],
            g["lifetime"],
            g["volume"],
            g["operations"],
            vr.get("summary_note") or row.get("note") or "",
        ])

    # Append 3 propellantless concepts
    w.writerow([])
    w.writerow(["TABLE 3.2: PROPELLANTLESS CONCEPTS (EXCLUDED FROM ROCKET-EQUATION RANKING)"])
    w.writerow(["variant_name", "status", "operating_principle", "nominal_thrust_n", "power_w", "envelope", "notes"])
    for p_row in screening.get("propellantless") or []:
        ptraj = p_row.get("trajectory") or {}
        w.writerow([
            p_row["variant_name"],
            p_row["status"],
            ptraj.get("transfer_technique", ""),
            _fmt_num(p_row.get("thrust_n"), 6),
            _fmt_num(p_row.get("total_power_w"), 2),
            p_row.get("raw_envelope", ""),
            ptraj.get("rationale", ""),
        ])

    # Section 4: Glossary of Abbreviations, Symbols & Short Forms
    w.writerow([])
    w.writerow(["=== SECTION 4: GLOSSARY OF ABBREVIATIONS, SYMBOLS & SHORT FORMS ==="])
    w.writerow(["category", "term", "meaning"])
    for cat, items in REPORT_GLOSSARY_GROUPS:
        for term, desc in items:
            w.writerow([cat, term, desc])

    return buf.getvalue()


REPORT_GLOSSARY_GROUPS: List[Tuple[str, List[Tuple[str, str]]]] = [
    (
        "Orbital Mechanics & 6-Element Keplerian Terms",
        [
            ("LEO / MEO / GEO", "Low Earth Orbit (~160-2,000 km), Medium Earth Orbit (~2,000-35,786 km), Geostationary Earth Orbit (35,786 km circular, 0 deg)."),
            ("GTO / HEO / SSO", "Geostationary Transfer Orbit, Highly Elliptical Orbit (e.g., Molniya), Sun-Synchronous Orbit."),
            ("LLO / TLI / LOI", "Low Lunar Orbit, Trans-Lunar Injection, Lunar Orbit Insertion."),
            ("TMI / MOI", "Trans-Mars Injection, Mars Orbit Insertion."),
            ("h_p / h_a (hp / ha)", "Perigee altitude (km) and apogee altitude (km) above Earth surface."),
            ("a, e, i", "Semi-major axis (km), orbital eccentricity, and orbital inclination (deg)."),
            ("RAAN (Omega)", "Right Ascension of the Ascending Node (deg)."),
            ("argp (omega)", "Argument of Perigee — angle from ascending node to perigee (deg)."),
            ("nu0 / u", "Initial True Anomaly (from perigee) and Argument of Latitude (u = omega + nu, from ascending node)."),
            ("Dihedral (theta)", "Exact 3D spherical angle between two orbital planes combining both delta-i and delta-RAAN."),
            ("AN / DN", "Ascending Node and Descending Node (equatorial plane crossings)."),
            ("dv / TOF", "Delta-v velocity-change budget (m/s) and Time of Flight (days)."),
            ("SK / NSSK / EWSK", "Station Keeping, North-South Station Keeping, East-West Station Keeping."),
            ("SRP / EOL / PMD", "Solar Radiation Pressure, End of Life, Post-Mission Disposal (de-orbit or +300 km graveyard)."),
            ("R_E / mu / g0", "Earth equatorial radius (6,378.137 km), Earth mu (3.986004e14 m^3/s^2), standard gravity (9.80665 m/s^2)."),
        ],
    ),
    (
        "Coordinate Frames, Vehicle Split & Basilisk Simulation",
        [
            ("ECI", "Earth-Centered Inertial 3D Cartesian coordinate frame (X, Y, Z)."),
            ("RTN [R, T, N]", "Local orbital Radial, Transverse/Tangential, and Normal (out-of-plane) frame."),
            ("AN-DN / N-S", "Line of Nodes axis (n-hat) and North-South polar axis (z-hat) in 3-Axis Orbit Projections."),
            ("LV / S/C (SAT)", "Launch Vehicle (rocket upper stage) and Spacecraft / Satellite."),
            ("3-DOF / FSW", "Three-Degree-of-Freedom translational dynamics and Flight Software guidance module."),
            ("BSK / Vizard (.bin)", "Basilisk astrodynamics framework and its 3D Unity playback binary format."),
            ("PWM / SMA", "Pulse-Width Modulation (LEO drag controller) and Semi-Major Axis."),
            ("SSE / CSV / JSON", "Server-Sent Events streaming, Comma-Separated Values, JavaScript Object Notation."),
        ],
    ),
    (
        "Propulsion Performance, Mass & Power Metrics",
        [
            ("Isp", "Specific Impulse (s) — propellant efficiency metric (v_e = Isp * g0)."),
            ("Tot. Imp. (kN*s)", "Delivered Total Impulse = integral(F dt) approx m_p * Isp * g0 (kN*s)."),
            ("S/C T/W", "Spacecraft Wet Thrust-to-Weight ratio = Thrust / (M_wet * g0)."),
            ("Prop T/W (W/D)", "Propulsion-subsystem Thrust-to-Weight ratio on Propulsion Wet (W) and Propulsion Dry (D) mass."),
            ("m_p", "Usable propellant mass (kg) from the Tsiolkovsky rocket equation with design margin."),
            ("Fixed alpha (kg)", "Fixed propulsion dry hardware mass (thruster, PPU, valves, feed lines)."),
            ("Tank beta*m_p", "Propellant-scaled tank and pressurant structural mass (kg)."),
            ("Array (kg / m^2)", "Propulsion-dedicated solar array mass (kg) and surface area (m^2)."),
            ("Prop Batt / Pay. Batt", "Propulsion firing buffer battery (kg), kept strictly separate from Payload/Bus eclipse battery (kg)."),
            ("Prop. Dry", "Total propulsion dry mass = Fixed alpha + Tank beta*m_p + Prop Solar Array + Prop Battery (kg)."),
            ("S/C Dry / S/C Wet", "Total spacecraft dry mass and launch wet mass (S/C Dry + m_p, kg)."),
            ("DoD / Wh/kg / W/m^2", "Battery Depth of Discharge, specific energy (Wh/kg), and solar array areal power density (W/m^2)."),
        ],
    ),
    (
        "Thruster Technologies, Propellants, Classes & Gates",
        [
            ("FEEP / PPT / VAT", "Field-Emission Electric Propulsion, Pulsed Plasma Thruster, Vacuum Arc Thruster."),
            ("MPD / Hall / Gridded", "Magnetoplasmadynamic, Hall-effect, and Gridded electrostatic ion electric thrusters."),
            ("N2H4 / ADN / HAN", "Hydrazine, Ammonium Dinitramide (green), and Hydroxylammonium Nitrate (green) monopropellants."),
            ("Xe / Kr / I2 / N2O", "Xenon, Krypton, Iodine (electric propellants), and Nitrous Oxide."),
            ("C1 - C5 Classes", "Spacecraft wet-mass classes from C1 Nano (2-6 kg) through C5 Large (>500 kg)."),
            ("CONDITIONAL", "Passed all 8 quantitative gates; pending packaging, thermal, and operational verification."),
            ("PASS / FAIL / UNKNOWN", "Per-gate screening outcomes across Mass, Time, Power, Impulse, Load, Lifetime, Volume, Operations."),
            ("ANALYTIC / SIMULATED", "Provenance separating Stage 1 closed-form screening from Stage 2 Basilisk 3-DOF integration."),
        ],
    ),
]


def _build_run_info_txt(
    report: Dict[str, Any],
    run_dir: Path,
    files_manifest: List[Dict[str, Any]],
    basilisk_results: Optional[Dict[str, Any]] = None,
) -> str:
    inp = report["inputs"]
    mission = report["mission"]
    screening = report["screening"]
    wb = report["workbook"]
    bsk = basilisk_info()
    bsk_map = basilisk_results or {}
    sim_count = sum(1 for v in bsk_map.values() if v.get("provenance") == "SIMULATED (Basilisk)")

    lines = [
        "Satellite Propulsion Trade-Study & Basilisk Mission Analysis — Run Record",
        "=" * 74,
        f"Exported (UTC)   : {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        f"Output Folder    : {run_dir}",
        "",
        "Workbook Provenance",
        "-" * 74,
        f"Database File    : {wb['filename']}",
        f"SHA-256          : {wb.get('sha256') or wb.get('sha256_short', '')}",
        f"Modified (UTC)   : {wb['modified_utc']}",
        "",
        "Mission & Spacecraft Summary",
        "-" * 74,
        f"Spacecraft Class : {inp['class_code']} ({inp['class_description']})",
        f"Payload Mass     : {inp['payload_kg']} kg",
        f"Mission          : {inp['mission_label']} ({inp['mission_mode']})",
        f"Initial Orbit    : {inp['hp1_km']} x {inp['ha1_km']} km @ {inp['inc1_deg']} deg",
        f"Target Orbit     : {inp['hp2_km']} x {inp['ha2_km']} km @ {inp['inc2_deg']} deg",
        f"On-Board dv      : {mission['onboard_dv_impulsive_mps']} m/s (impulsive) | {mission['onboard_dv_spiral_mps']} m/s (spiral)",
        f"Design dv        : {mission['design_dv_mps']} m/s (k_dv = {inp['assumptions']['dv_multiplier']})",
        f"Sort Order       : {screening['sort_by']}",
        f"Surviving Result : {screening['conditional_family_count']} families ({screening['conditional_variant_count']}/37 variants CONDITIONAL)",
        f"Basilisk 3-DOF   : {sim_count} shortlisted candidate(s) verified",
        "",
        "Runtime Environment",
        "-" * 74,
        f"Python           : {sys.version.split()[0]} ({sys.executable})",
        f"Platform         : {platform.platform()}",
        f"Basilisk (bsk)   : {'available (' + str(bsk['version']) + ')' if bsk['available'] else 'not installed (analytic mode)'}",
        "",
        "Files Written in This Bundle",
        "-" * 74,
    ]
    for item in files_manifest:
        lines.append(f"  - {item['filename']:36s} ({item['size_kb']:7.1f} KB)")

    lines += [
        "",
        "Engineering Scope Notice",
        "-" * 74,
        "This bundle is a preliminary engineering screen based on the audited v6",
        "4-Axis workbook, closed-form astrodynamics, and (when enabled) 3-DOF",
        "Basilisk orbital verification. All shortlisted candidates remain",
        "CONDITIONAL pending volume packaging, thermal rejection, attitude",
        "dynamics, and operational sequencing verification.",
        "",
    ]
    return "\n".join(lines)


REPORT_THEMES: Dict[str, Dict[str, str]] = {
    "muted-sage": {
        "bg": "#ffffff",
        "subtle": "#f4f9f8",
        "th": "#e9f2f0",
        "border": "#c6d9d6",
        "navy": "#0f3330",
        "accent": "#1c5c56",
        "ink": "#111111",
        "muted": "#4b5563",
    },
    "nordic-ice": {
        "bg": "#ffffff",
        "subtle": "#f4f8fa",
        "th": "#eaf1f5",
        "border": "#c7d6de",
        "navy": "#10323e",
        "accent": "#1e5f74",
        "ink": "#111111",
        "muted": "#4b5563",
    },
    "dusk-indigo": {
        "bg": "#ffffff",
        "subtle": "#f5f6fa",
        "th": "#ebedf5",
        "border": "#c9cedf",
        "navy": "#192247",
        "accent": "#364680",
        "ink": "#111111",
        "muted": "#4b5563",
    },
    "deep-forest": {
        "bg": "#ffffff",
        "subtle": "#f4f9f6",
        "th": "#e9f2ed",
        "border": "#c6d9ce",
        "navy": "#123325",
        "accent": "#215941",
        "ink": "#111111",
        "muted": "#4b5563",
    },
    "smoked-amethyst": {
        "bg": "#ffffff",
        "subtle": "#f8f5fa",
        "th": "#efeaf4",
        "border": "#d5cbe0",
        "navy": "#2b1c38",
        "accent": "#573c6c",
        "ink": "#111111",
        "muted": "#4b5563",
    },
    "molten-steel": {
        "bg": "#ffffff",
        "subtle": "#f5f7fa",
        "th": "#eef2f6",
        "border": "#cbd2d9",
        "navy": "#0f2747",
        "accent": "#0f2747",
        "ink": "#111111",
        "muted": "#4b5563",
    },
}


def build_standalone_report_html(
    report: Dict[str, Any],
    charts_data_uris: Optional[Dict[str, str]] = None,
    theme: str = "muted-sage",
) -> str:
    """
    Generate a self-contained, Light-Mode publication HTML report (`report.html`)
    ready for offline archival or browser Print → Save as PDF.
    """
    import html as _h

    pal = REPORT_THEMES.get(str(theme or "muted-sage").strip().lower(), REPORT_THEMES["muted-sage"])

    esc = lambda v: _h.escape(str(v if v is not None else ""))
    fmt = lambda v, d=2: "—" if v is None else f"{float(v):,.{d}f}"
    fmt_sci = lambda v: "—" if v is None else (f"{float(v):.4f}" if abs(float(v)) >= 0.01 else f"{float(v):.2e}")

    inp = report["inputs"]
    m = report["mission"]
    s = report["screening"]
    lv = report.get("lv_requirements") or {}
    sat = report.get("sat_recommendation") or {}
    wb = report["workbook"]
    uris = charts_data_uris or {}

    top = sat.get("recommended_thruster")
    if top:
        sat_html = (
            f"<div><strong>Mission Δv Needed (Spacecraft):</strong> {fmt(sat.get('onboard_dv_impulsive_mps'), 1)} m/s impulsive · "
            f"<strong>{fmt(sat.get('design_dv_mps'), 1)} m/s design</strong></div>"
            f"<div><strong>Top Thruster (#1):</strong> {esc(top['variant_name'])} ({esc(top['propulsion_type'])} · {esc(top['propellant'])})</div>"
            f"<div><strong>Performance:</strong> Isp = {fmt(top.get('isp_s'), 0)} s · Total Impulse = {fmt((top.get('delivered_impulse_ns') or 0)/1000.0, 2)} kN·s · "
            f"S/C Wet T/W = {fmt_sci(top.get('sc_tw_wet'))}</div>"
            f"<div><strong>Mass &amp; Power:</strong> Wet {fmt(top.get('satellite_wet_kg'), 2)} kg · Dry {fmt(top.get('satellite_dry_kg'), 2)} kg · "
            f"Prop. Dry {fmt(top.get('propulsion_dry_kg'), 2)} kg · Solar Array {fmt(top.get('prop_array_mass_kg'), 2)} kg ({fmt(top.get('prop_array_area_m2'), 3)} m²)</div>"
        )
    else:
        sat_html = (
            f"<div><strong>Mission Δv Needed (Spacecraft):</strong> {fmt(sat.get('onboard_dv_impulsive_mps'), 1)} m/s</div>"
            f"<div style='color:#111111;font-weight:700;'>No propulsion variant survived all 8 gates.</div>"
        )

    man_rows = "".join(
        f"<tr><td><strong>{esc(mv['code'])}</strong></td>"
        f"<td>{esc(mv['phase'])} — {esc(mv['description'])}</td>"
        f"<td>{esc(mv.get('time_ref') or '—')}</td>"
        f"<td class='num'><strong>{fmt(mv['dv_mps'], 1)}</strong></td>"
        f"<td>{esc(mv['paid_by'])}</td>"
        f"<td>{esc(mv.get('post_orbit_summary') or mv['source'])}</td></tr>"
        for mv in (m.get("maneuvers") or [])
    )

    sl_rows = "".join(
        f"<tr><td><strong>#{r.get('rank')}</strong></td>"
        f"<td><strong>{esc(r['variant_name'])}</strong><br/><span class='muted'>{esc(r['propulsion_type'])} · {esc(r['propellant'])}</span></td>"
        f"<td class='num'>{fmt(r.get('isp_s'), 0)}</td>"
        f"<td class='num'>{fmt((r.get('delivered_impulse_ns') or 0)/1000.0, 2)}</td>"
        f"<td>{esc((r.get('trajectory') or {}).get('transfer_technique', ''))}</td>"
        f"<td>{esc((r.get('trajectory') or {}).get('burns_or_revs_display', ''))}</td>"
        f"<td class='num'>{fmt(r.get('propellant_kg'), 3)}</td>"
        f"<td class='num'>{fmt(r.get('fixed_prop_dry_kg'), 2)}</td>"
        f"<td class='num'>{fmt(r.get('tank_mass_kg'), 2)}</td>"
        f"<td class='num'>{fmt(r.get('prop_array_mass_kg'), 2)} / {fmt(r.get('prop_array_area_m2'), 3)}</td>"
        f"<td class='num'>{fmt(r.get('prop_battery_mass_kg'), 2)}</td>"
        f"<td class='num'>{fmt(r.get('propulsion_dry_kg'), 2)}</td>"
        f"<td class='num'>{fmt(r.get('satellite_dry_kg'), 2)}</td>"
        f"<td class='num'><strong>{fmt(r.get('satellite_wet_kg'), 2)}</strong></td>"
        f"<td class='num'>{fmt_sci(r.get('sc_tw_wet'))}</td>"
        f"<td class='num'>{fmt_sci(r.get('prop_tw_wet'))}</td>"
        f"<td class='num'>{fmt(r.get('elapsed_burn_days'), 2)}</td></tr>"
        for r in (s.get("shortlist_top5") or [])
    )

    def _fig_block(key: str, caption: str) -> str:
        src = uris.get(key)
        if not src:
            return ""
        return f"<figure class='fig'><figcaption>{esc(caption)}</figcaption><img src='{src}' alt='{esc(caption)}'/></figure>"

    glossary_cards = "".join(
        f"<div class='card'><h4>{esc(cat)}</h4><dl class='gdl'>"
        + "".join(f"<dt>{esc(term)}</dt><dd>{esc(desc)}</dd>" for term, desc in items)
        + "</dl></div>"
        for cat, items in REPORT_GLOSSARY_GROUPS
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>{esc(inp['mission_label'])} — {esc(inp['class_code'])} Propulsion Report</title>
<style>
  body {{ font-family: "Inter", "Segoe UI", Arial, sans-serif; color: {pal['ink']}; background: {pal['bg']}; margin: 24px auto; max-width: 1120px; padding: 0 18px; font-size: 12.5px; line-height: 1.48; }}
  h1 {{ color: {pal['navy']}; margin: 0 0 4px; font-size: 21px; }}
  h2 {{ color: {pal['navy']}; border-bottom: 1.5px solid {pal['border']}; padding-bottom: 5px; margin: 22px 0 10px; font-size: 15px; }}
  h4 {{ color: {pal['navy']}; margin: 0 0 7px; font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.05em; }}
  .kicker {{ font-size: 10px; font-weight: 800; letter-spacing: 0.1em; color: {pal['accent']}; }}
  .dual {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin: 16px 0; }}
  .card {{ background: {pal['subtle']}; border: 1px solid {pal['border']}; border-top: 3px solid {pal['navy']}; border-radius: 8px; padding: 11px 14px; }}
  .card.sat {{ border-top-color: {pal['accent']}; }}
  .gdl {{ margin: 0; display: grid; grid-template-columns: minmax(95px, auto) 1fr; column-gap: 10px; row-gap: 4px; font-size: 11px; }}
  .gdl dt {{ font-weight: 700; color: {pal['navy']}; font-family: ui-monospace, monospace; font-size: 10.4px; }}
  .gdl dd {{ margin: 0; color: {pal['ink']}; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 11px; margin: 8px 0 14px; }}
  th, td {{ border-bottom: 1px solid {pal['border']}; padding: 5px 6px; text-align: left; }}
  th {{ background: {pal['th']}; color: {pal['navy']}; font-weight: 700; text-transform: uppercase; font-size: 9.8px; }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
  .muted {{ color: {pal['muted']}; font-size: 10px; }}
  .fig {{ margin: 12px 0; padding: 10px; border: 1px solid {pal['border']}; border-radius: 8px; page-break-inside: avoid; }}
  .fig figcaption {{ font-weight: 700; color: {pal['navy']}; font-size: 11.5px; margin-bottom: 6px; }}
  .fig img {{ max-width: 100%; height: auto; display: block; margin: 0 auto; }}
  @media print {{ body {{ margin: 0; max-width: none; }} .fig, .card {{ break-inside: avoid; }} }}
</style>
</head>
<body>
  <div class="kicker">ADPT — ASTRODYNAMICS &amp; PROPULSION TRADE-STUDY · TECHNICAL REPORT ARCHIVE</div>
  <h1>{esc(inp['mission_label'])} — {esc(inp['class_code'])} Propulsion Trade Study</h1>
  <div class="muted">Generated: {esc(report.get('generated_utc'))} · Workbook: {esc(wb['filename'])} ({esc(wb.get('sha256_short'))}) · Provenance: {esc(report.get('provenance_mode'))}</div>

  <div class="dual">
    <div class="card">
      <div class="kicker">LAUNCH VEHICLE REQUIREMENTS</div>
      <div><strong>Delivery Mode:</strong> {esc(lv.get('mode_label', ''))}</div>
      <div><strong>Required LV Δv:</strong> {fmt(lv.get('lv_dv_required_mps'), 1)} m/s ({fmt(lv.get('lv_share_pct'), 1)}% of transfer Δv)</div>
      <div><strong>Separation Orbit:</strong> {esc(lv.get('separation_orbit_text', ''))}</div>
      <div><strong>Required Throw Mass:</strong> {esc(lv.get('required_throw_mass_note', ''))}</div>
    </div>
    <div class="card sat">
      <div class="kicker">SPACECRAFT PROPULSION RECOMMENDATION</div>
      {sat_html}
    </div>
  </div>

  <h2>1. Mission Requirements &amp; Astrodynamics Analysis</h2>
  {_fig_block('orbit_projections_3axis', 'Figure 2.1 — 3-Axis Node-Aligned Orthogonal Orbit Projections (AN–DN, North–South, Cross)')}
  {_fig_block('dv_breakdown', 'Figure 2.2 — Mission Δv Budget Allocation & Transfer Strategy Comparison')}
  <table>
    <thead><tr><th>Code</th><th>Phase &amp; Maneuver</th><th>Timing / Node</th><th class="num">Δv (m/s)</th><th>Paid By</th><th>Post-Burn Orbit / Source</th></tr></thead>
    <tbody>{man_rows}</tbody>
  </table>

  <h2>2. Propulsion Trade Study &amp; Subsystem Mass Breakdown</h2>
  <table>
    <thead>
      <tr>
        <th>#</th><th>Thruster</th><th class="num">Isp (s)</th><th class="num">Tot Imp (kN·s)</th>
        <th>Transfer Technique</th><th>Burns / Revs</th><th class="num">m_p (kg)</th>
        <th class="num">α (kg)</th><th class="num">Tank β·m_p</th><th class="num">Array (kg/m²)</th>
        <th class="num">Prop Batt</th><th class="num">Prop Dry</th><th class="num">S/C Dry</th>
        <th class="num">S/C Wet</th><th class="num">S/C T/W</th><th class="num">Prop T/W</th><th class="num">Time (d)</th>
      </tr>
    </thead>
    <tbody>{sl_rows}</tbody>
  </table>
  {_fig_block('mass_distribution_8comp', 'Figure 3.1A — 8-Component Spacecraft Mass Distribution (Top-5 Shortlist)')}
  {_fig_block('top_subsystem_breakdown', 'Figure 3.1B — #1 Candidate Subsystem Breakdown & Propulsion Metrics')}
  {_fig_block('pareto_prop_time', 'Figure 3.2 — Propellant Mass vs. Elapsed Time Pareto Trade-Off')}
  {_fig_block('basilisk_altitude', 'Figure 3.3 — Basilisk 3-DOF Simulated Perigee & Apogee Altitude Evolution')}

  <h2>3. Glossary of Engineering Abbreviations, Symbols &amp; Short Forms</h2>
  <div class="dual">{glossary_cards}</div>
</body>
</html>
"""


def export_analysis_bundle(
    report: Dict[str, Any],
    output_dir: str | Path,
    *,
    basilisk_results: Optional[Dict[str, Any]] = None,
    include_charts: bool = True,
    organize_subfolders: bool = False,
    theme: str = "muted-sage",
) -> Dict[str, Any]:
    """
    Write a complete timestamped engineering export bundle into `output_dir`
    (or `output_dir/reports/` when `organize_subfolders=True`):
      - complete_analysis.csv
      - report_summary.json
      - report.html             (standalone Light-Mode archive & print/PDF ready)
      - fig_*.png               (when include_charts=True)
      - run_info.txt
    """
    out_root = Path(str(output_dir)).expanduser()
    if organize_subfolders:
        out_root = out_root / "reports"
        out_root.mkdir(parents=True, exist_ok=True)
    inp = report["inputs"]
    mission_tag = inp.get("preset_key") or ("planner" if inp.get("mission_mode") == "planner" else "custom")
    run_dir = _make_unique_run_dir(out_root, inp["class_code"], mission_tag)

    # 1. complete_analysis.csv
    csv_text = build_complete_analysis_csv(report, basilisk_results=basilisk_results)
    csv_path = run_dir / "complete_analysis.csv"
    csv_path.write_text(csv_text, encoding="utf-8")

    # 2. report_summary.json (structured snapshot without base64 blobs)
    json_path = run_dir / "report_summary.json"
    summary_doc = {
        "exported_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "report": report,
        "basilisk_results": basilisk_results or {},
    }
    json_path.write_text(json.dumps(summary_doc, indent=2), encoding="utf-8")

    # 3. High-DPI PNG Figures (Light Mode for formal report archive)
    chart_files: Dict[str, str] = {}
    chart_uris: Dict[str, str] = {}
    if include_charts:
        charts_out = generate_report_charts(
            report,
            basilisk_results=basilisk_results,
            save_dir=run_dir,
            theme="light",
        )
        chart_files = charts_out["saved_files"]
        chart_uris = charts_out["data_uris"]

    # 4. Standalone Light-Mode HTML Report (`report.html`) matching active theme
    html_path = run_dir / "report.html"
    html_path.write_text(
        build_standalone_report_html(report, charts_data_uris=chart_uris, theme=theme),
        encoding="utf-8",
    )

    # Build manifest of written files before writing run_info.txt
    written_paths: List[Path] = [csv_path, json_path, html_path] + [Path(p) for p in chart_files.values()]
    files_manifest = [
        {"filename": p.name, "path": str(p), "size_kb": round(p.stat().st_size / 1024.0, 1)}
        for p in written_paths
    ]

    # 5. run_info.txt
    run_info_path = run_dir / "run_info.txt"
    run_info_text = _build_run_info_txt(
        report,
        run_dir,
        files_manifest + [{"filename": "run_info.txt", "path": str(run_info_path), "size_kb": 1.2}],
        basilisk_results=basilisk_results,
    )
    run_info_path.write_text(run_info_text, encoding="utf-8")
    files_manifest.append(
        {"filename": run_info_path.name, "path": str(run_info_path), "size_kb": round(run_info_path.stat().st_size / 1024.0, 1)}
    )

    return {
        "saved_path": str(csv_path),
        "folder_path": str(run_dir),
        "html_path": str(html_path),
        "filename": csv_path.name,
        "run_info_path": str(run_info_path),
        "json_path": str(json_path),
        "chart_files": chart_files,
        "files_created": files_manifest,
        "csv_content": csv_text,
    }
