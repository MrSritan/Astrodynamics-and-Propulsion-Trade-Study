"""
Sprint 3: Flask Web Backend for the Satellite Propulsion Trade-Study & Basilisk App.

Cross-platform (Windows & Linux) local web server exposing:
  GET  /              -> Formal Engineering Analysis Report HTML interface
  GET  /api/config    -> Classes, presets, workbook metadata, default assumptions, Basilisk status
  POST /api/analyze   -> Runs dynamic MissionAnalysis + audited Axis-4 Screening + Trajectory Plans
  POST /api/export    -> Quick CSV export of current report to chosen local output folder
                         (expanded into full bundle + directory browser in Sprint 6)

Run:
  Linux/macOS:  ./run.sh
  Windows:      run.bat
"""

from __future__ import annotations

import csv
import importlib.util
import io
import json
import math
import os
import queue
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from flask import Flask, Response, jsonify, render_template, request, stream_with_context

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from engine.database import DEFAULT_DB_PATH, PropulsionDatabase, load_database
from engine.kepler import MANEUVER_CATALOG, TIME_REFS
from engine.mission_math import (
    CIRCULAR_ALT_TOL_KM,
    CIRCULAR_ECC_TOL,
    PRESETS,
    MissionSpec,
    TradeStudyReport,
    analyze_mission,
    compute_mission_analysis,
    mission_spec_from_preset,
)
from engine.exporter import (
    create_local_subdirectory,
    export_analysis_bundle,
    list_local_directories,
)
from engine.plotting import (
    _png_to_data_uri,
    generate_report_charts,
    render_orbit_projections_3axis_png,
)
from engine.presets import (
    PRESET_CATEGORIES,
    delete_preset,
    ensure_output_tree,
    list_presets,
    load_preset,
    save_preset,
)
from engine.screening import (
    ScreeningAssumptions,
    SortMode,
    VALID_SORT_MODES,
    compute_payload_battery_budget,
    compute_satellite_preview,
)
from engine.sim_runner import (
    basilisk_info,
    export_vizard_bin,
    merge_verification_into_report,
    run_basilisk_verification,
)

app = Flask(
    __name__,
    template_folder=str(APP_DIR / "templates"),
    static_folder=str(APP_DIR / "static"),
)

DEFAULT_OUTPUT_DIR = APP_DIR / "output"
ensure_output_tree(DEFAULT_OUTPUT_DIR)

_DB_CACHE: tuple[float, PropulsionDatabase] | None = None


def get_database() -> PropulsionDatabase:
    """Load the workbook read-only, reloading automatically if the Excel file changes on disk."""
    global _DB_CACHE
    mtime = DEFAULT_DB_PATH.stat().st_mtime
    if _DB_CACHE is None or _DB_CACHE[0] != mtime:
        _DB_CACHE = (mtime, load_database(DEFAULT_DB_PATH))
    return _DB_CACHE[1]


def detect_basilisk() -> dict[str, Any]:
    """Check whether Basilisk is importable in the active Python environment."""
    spec = importlib.util.find_spec("Basilisk")
    if spec is None:
        return {"available": False, "version": None}
    try:
        import Basilisk  # type: ignore[import-not-found]

        return {"available": True, "version": getattr(Basilisk, "__version__", "installed")}
    except Exception as exc:
        return {"available": False, "version": None, "error": str(exc)}


def _safe_float(val: Any, default: float | None = None) -> float | None:
    if val is None or val == "":
        return default
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _parse_assumptions(data: dict[str, Any], db: PropulsionDatabase) -> ScreeningAssumptions:
    """Parse ScreeningAssumptions (including V2 solar array W/m², DoD, and separate Payload Battery)."""
    a_in = data.get("assumptions") or {}
    # Also accept top-level payload_battery_* fields sent directly from Tab 1 (Satellite Properties)
    def _pick(key: str, default: Any = None) -> Any:
        if key in a_in and a_in[key] not in (None, ""):
            return a_in[key]
        if key in data and data[key] not in (None, ""):
            return data[key]
        return default

    defaults = db.default_assumptions
    pay_mode_raw = str(_pick("payload_battery_mode", "bundled")).strip().lower()
    pay_mode = "explicit" if pay_mode_raw == "explicit" else "bundled"

    return ScreeningAssumptions(
        dv_multiplier=_safe_float(_pick("dv_multiplier"), defaults["dv_multiplier"]) or defaults["dv_multiplier"],
        duty_fraction=_safe_float(_pick("duty_fraction"), defaults["duty_fraction"]) or defaults["duty_fraction"],
        array_w_per_kg=_safe_float(_pick("array_w_per_kg"), defaults["array_w_per_kg"]) or defaults["array_w_per_kg"],
        array_w_per_m2=_safe_float(_pick("array_w_per_m2"), 280.0) or 280.0,
        battery_wh_per_kg=_safe_float(_pick("battery_wh_per_kg"), defaults["battery_wh_per_kg"]) or defaults["battery_wh_per_kg"],
        battery_hours=(
            _safe_float(_pick("battery_hours"), defaults["battery_hours"])
            if _pick("battery_hours") is not None
            else defaults["battery_hours"]
        ),
        prop_batt_dod=_safe_float(_pick("prop_batt_dod"), 1.0) or 1.0,
        g0=_safe_float(_pick("g0"), defaults["g0"]) or defaults["g0"],
        payload_battery_mode=pay_mode,  # type: ignore[arg-type]
        payload_eclipse_power_w=_safe_float(_pick("payload_eclipse_power_w"), 0.0) or 0.0,
        payload_eclipse_hours=_safe_float(_pick("payload_eclipse_hours"), 0.60) or 0.60,
        payload_batt_dod=_safe_float(_pick("payload_batt_dod"), 0.80) or 0.80,
        payload_battery_direct_wh=_safe_float(_pick("payload_battery_direct_wh")),
        payload_battery_direct_kg=_safe_float(_pick("payload_battery_direct_kg")),
        override_lower_mass_kg=_safe_float(_pick("override_lower_mass_kg")),
        override_upper_mass_kg=_safe_float(_pick("override_upper_mass_kg")),
        override_power_limit_w=_safe_float(_pick("override_power_limit_w")),
        override_volume_limit_l=_safe_float(_pick("override_volume_limit_l")),
    )


def _parse_mission_payload(data: dict[str, Any], db: PropulsionDatabase) -> tuple[str, float, MissionSpec, ScreeningAssumptions, SortMode]:
    """Parse and strictly validate JSON request body into engine inputs."""
    class_code = str(data.get("class_code", "C1")).strip()
    if class_code not in db.classes:
        raise ValueError(f"Unknown satellite size class: {class_code!r}")

    payload_kg = _safe_float(data.get("payload_kg"))
    if payload_kg is None or payload_kg <= 0.0:
        raise ValueError("Payload / residual mass must be a positive number (kg).")

    sort_by_raw = str(data.get("sort_by", "isp")).strip()
    if sort_by_raw not in VALID_SORT_MODES:
        raise ValueError(f"Invalid sort_by value: {sort_by_raw!r}")
    sort_by: SortMode = sort_by_raw  # type: ignore[assignment]

    assumptions = _parse_assumptions(data, db)

    m_in = data.get("mission") or {}
    mode = str(m_in.get("mode", "preset")).strip()
    drag_area_m2 = _safe_float(data.get("drag_area_m2"), 0.05)
    if drag_area_m2 is None or drag_area_m2 <= 0.0:
        raise ValueError("Drag / solar area must be a positive number (m^2).")

    raan1 = _safe_float(m_in.get("raan1_deg"), 0.0) or 0.0
    argp1 = _safe_float(m_in.get("argp1_deg"), 0.0) or 0.0
    nu1 = _safe_float(m_in.get("nu1_deg"), 0.0) or 0.0
    raan2 = _safe_float(m_in.get("raan2_deg"), 0.0) or 0.0
    argp2 = _safe_float(m_in.get("argp2_deg"), 0.0) or 0.0
    nu2 = _safe_float(m_in.get("nu2_deg"), 0.0) or 0.0

    if mode == "preset":
        preset_key = str(m_in.get("preset_key", "AXIS1_LEO")).strip()
        base = mission_spec_from_preset(preset_key, drag_area_m2=drag_area_m2)
        # Allow user overrides on window, spiral penalty, years, disposal, LV delivery
        win_override = _safe_float(m_in.get("mission_window_days"), base.mission_window_days)
        years_override = _safe_float(m_in.get("mission_years"), base.mission_years)
        spiral_flag = (
            bool(m_in["apply_spiral_dv_penalty"])
            if "apply_spiral_dv_penalty" in m_in and m_in["apply_spiral_dv_penalty"] is not None
            else base.apply_spiral_dv_penalty
        )
        lv_delivery = str(m_in.get("lv_delivery") or base.lv_delivery)
        lv_dv_pct = _safe_float(m_in.get("lv_dv_pct"), base.lv_dv_pct)
        if lv_dv_pct is None:
            lv_dv_pct = base.lv_dv_pct
        disposal = str(m_in.get("disposal") or base.disposal)
        sk_mode = str(m_in.get("sk_mode") or base.sk_mode)

        # If user changed core orbit/LV/SK/disposal away from an Axis-1 benchmark, drop strict Axis-1 lock
        # so dynamic astrodynamics responds faithfully to their edits.
        axis1_key = base.axis1_mission_key
        if (
            axis1_key is not None
            and (
                lv_delivery != base.lv_delivery
                or (lv_delivery == "partial_lv" and abs(lv_dv_pct - base.lv_dv_pct) > 0.25)
                or disposal != base.disposal
                or sk_mode != base.sk_mode
                or (years_override is not None and abs(years_override - base.mission_years) > 1e-6)
            )
        ):
            axis1_key = None

        spec = MissionSpec(
            mode="preset",
            preset_key=base.preset_key,
            label=base.label,
            hp1_km=base.hp1_km,
            ha1_km=base.ha1_km,
            inc1_deg=base.inc1_deg,
            hp2_km=base.hp2_km,
            ha2_km=base.ha2_km,
            inc2_deg=base.inc2_deg,
            lv_delivery=lv_delivery,  # type: ignore[arg-type]
            lv_dv_pct=lv_dv_pct,
            orbit1_shape=base.orbit1_shape,
            orbit2_shape=base.orbit2_shape,
            sk_mode=sk_mode,  # type: ignore[arg-type]
            mission_years=years_override if years_override is not None else base.mission_years,
            disposal=disposal,  # type: ignore[arg-type]
            mission_window_days=win_override if win_override is not None else base.mission_window_days,
            drag_area_m2=drag_area_m2,
            apply_spiral_dv_penalty=spiral_flag,
            deep_space_type=base.deep_space_type,
            axis1_mission_key=axis1_key,
            basilisk_scenario_id=base.basilisk_scenario_id,
        )
    elif mode == "custom":
        o1_shape_raw = str(m_in.get("orbit1_shape") or "").strip().lower()
        o2_shape_raw = str(m_in.get("orbit2_shape") or "").strip().lower()
        hp1 = _safe_float(m_in.get("hp1_km"))
        ha1 = _safe_float(m_in.get("ha1_km"))
        if o1_shape_raw == "circular" and hp1 is not None:
            ha1 = hp1
        inc1 = _safe_float(m_in.get("inc1_deg"), 0.0)
        hp2 = _safe_float(m_in.get("hp2_km"))
        ha2 = _safe_float(m_in.get("ha2_km"))
        if o2_shape_raw == "circular" and hp2 is not None:
            ha2 = hp2
        inc2 = _safe_float(m_in.get("inc2_deg"), 0.0)
        win_d = _safe_float(m_in.get("mission_window_days"), 365.0)
        yrs = _safe_float(m_in.get("mission_years"), 0.0)
        lv_delivery_c = str(m_in.get("lv_delivery", "onboard_full")).strip()
        lv_dv_pct_c = _safe_float(m_in.get("lv_dv_pct"), 50.0)
        if lv_dv_pct_c is None:
            lv_dv_pct_c = 50.0
        if any(x is None for x in (hp1, ha1, inc1, hp2, ha2, inc2, win_d, yrs)):
            raise ValueError("All custom orbit altitudes, inclinations, duration, and time window must be valid numbers.")
        o1_shape = "circular" if (o1_shape_raw == "circular" or abs(ha1 - hp1) <= CIRCULAR_ALT_TOL_KM) else "elliptical"  # type: ignore[operator]
        o2_shape = "circular" if (o2_shape_raw == "circular" or abs(ha2 - hp2) <= CIRCULAR_ALT_TOL_KM) else "elliptical"  # type: ignore[operator]
        o1_txt = f"{hp1:g} km circ @ {inc1:g}°" if o1_shape == "circular" else f"{hp1:g}×{ha1:g} km @ {inc1:g}°"
        o2_txt = f"{hp2:g} km circ @ {inc2:g}°" if o2_shape == "circular" else f"{hp2:g}×{ha2:g} km @ {inc2:g}°"
        label = str(m_in.get("label") or "").strip() or f"Custom Transfer ({o1_txt} → {o2_txt})"
        spec = MissionSpec(
            mode="custom",
            preset_key=None,
            label=label,
            hp1_km=hp1,  # type: ignore[arg-type]
            ha1_km=ha1,  # type: ignore[arg-type]
            inc1_deg=inc1,  # type: ignore[arg-type]
            hp2_km=hp2,  # type: ignore[arg-type]
            ha2_km=ha2,  # type: ignore[arg-type]
            inc2_deg=inc2,  # type: ignore[arg-type]
            lv_delivery=lv_delivery_c,  # type: ignore[arg-type]
            lv_dv_pct=lv_dv_pct_c,
            orbit1_shape=o1_shape,  # type: ignore[arg-type]
            orbit2_shape=o2_shape,  # type: ignore[arg-type]
            sk_mode=str(m_in.get("sk_mode", "auto")),  # type: ignore[arg-type]
            mission_years=yrs,  # type: ignore[arg-type]
            disposal=str(m_in.get("disposal", "auto")),  # type: ignore[arg-type]
            mission_window_days=win_d,  # type: ignore[arg-type]
            drag_area_m2=drag_area_m2,
            apply_spiral_dv_penalty=bool(m_in.get("apply_spiral_dv_penalty", True)),
            deep_space_type="none",
            axis1_mission_key=None,
            basilisk_scenario_id="S4",
            raan1_deg=raan1,
            argp1_deg=argp1,
            nu1_deg=nu1,
            raan2_deg=raan2,
            argp2_deg=argp2,
            nu2_deg=nu2,
        )
    elif mode == "planner":
        o1_shape_raw = str(m_in.get("orbit1_shape") or "").strip().lower()
        hp1 = _safe_float(m_in.get("hp1_km"), 400.0)
        ha1 = _safe_float(m_in.get("ha1_km"), hp1)
        if o1_shape_raw == "circular" and hp1 is not None:
            ha1 = hp1
        inc1 = _safe_float(m_in.get("inc1_deg"), 28.5)
        win_d = _safe_float(m_in.get("mission_window_days"), 365.0)
        yrs = _safe_float(m_in.get("mission_years"), 0.0)
        lv_delivery_p = str(m_in.get("lv_delivery", "onboard_full")).strip()
        lv_dv_pct_p = _safe_float(m_in.get("lv_dv_pct"), 50.0)
        if lv_dv_pct_p is None:
            lv_dv_pct_p = 50.0
        raw_plan = m_in.get("maneuver_plan") or []
        if not isinstance(raw_plan, list):
            raise ValueError("maneuver_plan must be a list of maneuver operation objects.")
        if any(x is None for x in (hp1, ha1, inc1, win_d, yrs)):
            raise ValueError("Initial orbit altitudes, inclination, duration, and time window must be valid numbers.")
        o1_shape = "circular" if (o1_shape_raw == "circular" or abs(ha1 - hp1) <= CIRCULAR_ALT_TOL_KM) else "elliptical"  # type: ignore[operator]
        label = str(m_in.get("label") or "").strip() or (
            f"Maneuver Plan ({len(raw_plan)} step{'s' if len(raw_plan) != 1 else ''} from {hp1:g}×{ha1:g} km @ {inc1:g}°)"
        )
        spec = MissionSpec(
            mode="planner",
            preset_key=None,
            label=label,
            hp1_km=hp1,  # type: ignore[arg-type]
            ha1_km=ha1,  # type: ignore[arg-type]
            inc1_deg=inc1,  # type: ignore[arg-type]
            hp2_km=hp1,  # type: ignore[arg-type]
            ha2_km=ha1,  # type: ignore[arg-type]
            inc2_deg=inc1,  # type: ignore[arg-type]
            lv_delivery=lv_delivery_p,  # type: ignore[arg-type]
            lv_dv_pct=lv_dv_pct_p,
            orbit1_shape=o1_shape,  # type: ignore[arg-type]
            sk_mode=str(m_in.get("sk_mode", "none")),  # type: ignore[arg-type]
            mission_years=yrs,  # type: ignore[arg-type]
            disposal=str(m_in.get("disposal", "none")),  # type: ignore[arg-type]
            mission_window_days=win_d,  # type: ignore[arg-type]
            drag_area_m2=drag_area_m2,
            apply_spiral_dv_penalty=bool(m_in.get("apply_spiral_dv_penalty", True)),
            deep_space_type="none",
            axis1_mission_key=None,
            basilisk_scenario_id="S4",
            raan1_deg=raan1,
            argp1_deg=argp1,
            nu1_deg=nu1,
            maneuver_plan=tuple(raw_plan),
        )
    else:
        raise ValueError(f"Unknown mission mode: {mode!r}")

    return class_code, payload_kg, spec, assumptions, sort_by


def _round(val: float | None, digits: int = 4) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    return round(val, digits)


def serialize_report(
    report: TradeStudyReport,
    db: PropulsionDatabase,
    elapsed_wall_ms: float,
) -> dict[str, Any]:
    """Convert TradeStudyReport into a clean JSON payload for the HTML report UI."""
    m = report.mission
    s = report.screening
    cls = s.class_spec

    def _ev_dict(ev) -> dict[str, Any]:
        plan = report.trajectory_plans[ev.variant.variant_name]
        return {
            "variant_name": ev.variant.variant_name,
            "family_num": ev.variant.family_num,
            "propulsion_type": ev.variant.propulsion_type,
            "propellant": ev.variant.propellant,
            "is_propellantless": ev.variant.is_propellantless,
            "status": ev.status,
            "rank": ev.rank,
            "axis4_isp_rank": ev.axis4_isp_rank,
            "is_family_winner": ev.is_family_winner,
            "isp_s": _round(ev.variant.isp_s, 1),
            "thrust_n": ev.variant.thrust_per_head_n,
            "onboard_dv_mps": _round(ev.onboard_dv_mps, 2),
            "design_dv_mps": _round(ev.design_dv_mps, 2),
            "propellant_fraction_pct": _round(
                ev.propellant_fraction * 100.0 if ev.propellant_fraction is not None else None, 2
            ),
            "mass_denominator": _round(ev.mass_denominator, 4),
            "propellant_kg": _round(ev.propellant_kg, 4),
            "power_addon_kg": _round(ev.power_addon_kg, 4),
            "fixed_prop_dry_kg": _round(ev.fixed_prop_dry_kg, 4),
            "tank_mass_kg": _round(ev.tank_mass_kg, 4),
            "prop_array_mass_kg": _round(ev.prop_array_mass_kg, 4),
            "prop_array_area_m2": _round(ev.prop_array_area_m2, 4),
            "prop_battery_mass_kg": _round(ev.prop_battery_mass_kg, 4),
            "payload_battery_mass_kg": _round(ev.payload_battery_mass_kg, 4),
            "propulsion_dry_kg": _round(ev.propulsion_dry_kg, 4),
            "propulsion_wet_kg": _round(ev.propulsion_wet_kg, 4),
            "satellite_dry_kg": _round(
                ev.satellite_dry_kg
                if ev.satellite_dry_kg is not None
                else (
                    ev.satellite_wet_kg - ev.propellant_kg
                    if (ev.satellite_wet_kg is not None and ev.propellant_kg is not None)
                    else None
                ),
                3,
            ),
            "satellite_wet_kg": _round(ev.satellite_wet_kg, 3),
            "unallocated_residual_kg": _round(ev.unallocated_residual_kg, 3),
            "delivered_impulse_ns": _round(ev.delivered_impulse_ns, 1),
            "rated_impulse_ns": _round(ev.variant.rated_impulse_ns, 1),
            "impulse_per_wet_ns_kg": _round(ev.impulse_per_wet_ns_kg, 1),
            "thrust_per_wet_n_kg": _round(ev.thrust_per_wet_n_kg, 5),
            "thrust_per_dry_n_kg": _round(ev.thrust_per_dry_n_kg, 5),
            "sc_tw_wet": _round(ev.sc_tw_wet, 7),
            "prop_tw_wet": _round(ev.prop_tw_wet, 6),
            "prop_tw_dry": _round(ev.prop_tw_dry, 6),
            "active_burn_days": _round(ev.active_burn_days, 4),
            "elapsed_burn_days": _round(ev.elapsed_burn_days, 4),
            "elapsed_mission_days": _round(plan.elapsed_mission_days, 4),
            "total_power_w": _round(ev.total_power_w, 2),
            "system_volume_l": _round(ev.variant.system_volume_l, 3),
            "impulse_inconsistent": ev.impulse_inconsistent,
            "note": ev.note,
            "gates": ev.gates.as_dict(),
            "gate_reasons": ev.gates.reasons,
            "fail_gates": ev.gates.fail_gates(),
            "unknown_gates": ev.gates.unknown_gates(),
            "data_flags": list(ev.variant.data_flags),
            "raw_envelope": ev.variant.raw_envelope,
            "raw_thrust": ev.variant.raw_thrust,
            "raw_heritage_cost": ev.variant.raw_heritage_cost,
            # Sprint 2 trajectory & maneuver metadata
            "trajectory": {
                "regime": plan.regime,
                "transfer_technique": plan.transfer_technique,
                "burns_or_revs_count": plan.burns_or_revs_count,
                "burns_or_revs_unit": plan.burns_or_revs_unit,
                "burns_or_revs_display": plan.burns_or_revs_display,
                "spiral_penalty_pct": _round(plan.spiral_penalty_pct, 1),
                "provenance": plan.provenance,
                "rationale": plan.rationale,
            },
        }

    ho = m.handover_orbit
    handover_dict = (
        {
            "hp_km": _round(ho.hp_km, 2),
            "ha_km": _round(ho.ha_km, 2),
            "inc_deg": _round(ho.inc_deg, 2),
            "ecc": _round(ho.ecc, 5),
            "is_circular": ho.is_circular,
            "lv_share_pct": _round(ho.lv_share_pct, 1),
            "sat_share_pct": _round(ho.sat_share_pct, 1),
            "lv_transfer_dv_mps": _round(ho.lv_transfer_dv_mps, 2),
            "sat_transfer_dv_mps": _round(ho.sat_transfer_dv_mps, 2),
            "regime_label": ho.regime_label,
            "burn_profile": ho.burn_profile,
            "injection_c3_km2_s2": _round(ho.injection_c3_km2_s2, 3),
        }
        if ho is not None
        else None
    )

    shortlist_serialized = [_ev_dict(e) for e in s.shortlist_top5]
    top_sat = shortlist_serialized[0] if shortlist_serialized else None
    runner_up = shortlist_serialized[1] if len(shortlist_serialized) > 1 else None

    o1_shape = m.spec.orbit1_shape or ("elliptical" if m.is_elliptic_start else "circular")
    o2_shape = m.spec.orbit2_shape or ("elliptical" if m.is_elliptic_target else "circular")

    # LV Delivery Mode display label
    lv_mode_labels = {
        "onboard_full": "Full Transfer On-Board (0% LV Transfer Δv)",
        "partial_lv": f"Part LV / Part Sat ({m.lv_share_pct:.1f}% LV / {100.0 - m.lv_share_pct:.1f}% SAT)",
        "lv_to_target": "LV Transfer Only (100% LV Transfer Δv)",
    }
    lv_mode_label = lv_mode_labels.get(m.effective_lv_delivery, m.effective_lv_delivery)

    # Required throw-mass to separation orbit (top spacecraft wet mass if feasible, else class mass envelope)
    if top_sat and top_sat.get("satellite_wet_kg") is not None:
        req_throw_mass_kg = top_sat["satellite_wet_kg"]
        req_throw_mass_note = f"{req_throw_mass_kg:.2f} kg (Top-ranked {top_sat['variant_name']} spacecraft wet mass)"
    else:
        lo_m = s.effective_lower_mass_kg
        hi_m = s.effective_upper_mass_kg
        req_throw_mass_kg = None
        req_throw_mass_note = f"{lo_m:g}–{hi_m:g} kg ({cls.code} envelope)" if hi_m else f">{lo_m:g} kg ({cls.code} envelope)"

    # Separation orbit text
    if ho is not None:
        if m.spec.deep_space_type != "none" and m.effective_lv_delivery != "onboard_full":
            sep_orbit_txt = f"{ho.regime_label} (parking {m.spec.hp1_km:,.0f} km @ {m.spec.inc1_deg:g}°)"
        elif ho.is_circular:
            sep_orbit_txt = (
                f"{ho.hp_km:,.0f} km circular @ {ho.inc_deg:.1f}° "
                f"(e = {ho.ecc:.4f}; tol. e < {CIRCULAR_ECC_TOL} / ±{CIRCULAR_ALT_TOL_KM:g} km)"
            )
        else:
            sep_orbit_txt = f"{ho.hp_km:,.0f} × {ho.ha_km:,.0f} km @ {ho.inc_deg:.1f}° (e = {ho.ecc:.4f})"
    else:
        sep_orbit_txt = f"{m.spec.hp1_km:,.0f} × {m.spec.ha1_km:,.0f} km @ {m.spec.inc1_deg:.1f}°"

    # Typical LV class hint from throw mass & required orbital Δv
    eff_mass_ref = req_throw_mass_kg if req_throw_mass_kg is not None else s.effective_lower_mass_kg
    if m.lv_contribution_dv_mps <= 1.0 and eff_mass_ref <= 150.0:
        lv_staging_hint = "Standard LEO rideshare / small-launcher parking insertion; no dedicated upper-stage transfer kick required."
    elif m.lv_contribution_dv_mps > 2500.0 or m.spec.deep_space_type != "none":
        lv_staging_hint = "High-energy restartable upper stage (or kick stage / ESPA-class transfer vehicle) required for high-Δv / escape injection."
    elif m.lv_contribution_dv_mps > 500.0:
        lv_staging_hint = "Dedicated small/medium launcher upper stage or orbital transfer vehicle (OTV) required to reach separation orbit."
    else:
        lv_staging_hint = "Rideshare deployer or restartable upper-stage trim burn to deliver spacecraft to separation orbit."

    lv_requirements = {
        "mode": m.effective_lv_delivery,
        "mode_label": lv_mode_label,
        "lv_share_pct": _round(m.lv_share_pct, 1),
        "sat_share_pct": _round(100.0 - m.lv_share_pct, 1),
        "lv_dv_required_mps": _round(m.lv_contribution_dv_mps, 2),
        "total_mission_dv_mps": _round(m.total_mission_dv_mps, 2),
        "transfer_dv_total_mps": _round(m.transfer_dv_impulsive_mps, 2),
        "separation_orbit_text": sep_orbit_txt,
        "handover_orbit": handover_dict,
        "required_throw_mass_kg": _round(req_throw_mass_kg, 3),
        "required_throw_mass_note": req_throw_mass_note,
        "injection_c3_km2_s2": handover_dict["injection_c3_km2_s2"] if handover_dict else None,
        "burn_profile": ho.burn_profile if ho else "",
        "staging_requirement": lv_staging_hint,
        "ascent_note": "Excludes standard ~9.3–9.5 km/s Earth-surface-to-LEO ascent & gravity/drag losses (always provided by LV).",
    }

    sat_transfer_dv = sum(
        item.dv_mps for item in m.maneuvers if item.phase in ("Transfer", "Capture / Insertion") and item.paid_by == "Spacecraft"
    )
    sat_recommendation = {
        "has_feasible_candidate": top_sat is not None,
        "surviving_families": s.conditional_family_count,
        "surviving_variants": s.conditional_variant_count,
        "onboard_dv_impulsive_mps": _round(m.onboard_dv_impulsive_mps, 2),
        "onboard_dv_spiral_mps": _round(m.onboard_dv_spiral_mps, 2),
        "design_dv_mps": _round(s.design_dv_mps, 2),
        "dv_breakdown_mps": {
            "transfer_onboard": _round(sat_transfer_dv, 2),
            "station_keeping": _round(m.sk_dv_total_mps, 2),
            "disposal": _round(m.disposal_dv_mps, 2),
        },
        "sort_by": s.sort_by,
        "recommended_thruster": top_sat,
        "runner_up": runner_up,
    }

    return {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "elapsed_wall_ms": round(elapsed_wall_ms, 1),
        "provenance_mode": report.provenance_mode,
        "workbook": {
            "filename": db.metadata.filename,
            "sha256": db.metadata.sha256,
            "sha256_short": db.metadata.sha256[:12],
            "modified_utc": db.metadata.modified_utc,
        },
        "inputs": {
            "class_code": cls.code,
            "class_description": cls.description,
            "class_basis": cls.basis,
            "payload_kg": s.payload_kg,
            "drag_area_m2": m.spec.drag_area_m2,
            "non_prop_bus_fraction": round(cls.non_prop_bus_fraction, 4),
            "bus_breakdown": {
                "structure": cls.frac_structure,
                "adcs": cls.frac_adcs,
                "thermal": cls.frac_thermal,
                "power_non_prop": cls.frac_power_non_prop,
            },
            "mass_range_kg": [s.effective_lower_mass_kg, s.effective_upper_mass_kg],
            "power_limit_w": s.effective_power_limit_w,
            "volume_limit_l": s.effective_volume_limit_l,
            "mission_mode": m.spec.mode,
            "preset_key": m.spec.preset_key,
            "mission_label": m.spec.label,
            "orbit1_shape": o1_shape,
            "orbit2_shape": o2_shape,
            "circular_tolerance": {
                "alt_km": CIRCULAR_ALT_TOL_KM,
                "ecc": CIRCULAR_ECC_TOL,
                "label": f"e = 0 exact input · tol. e < {CIRCULAR_ECC_TOL} (±{CIRCULAR_ALT_TOL_KM:g} km)",
            },
            "hp1_km": m.spec.hp1_km,
            "ha1_km": m.spec.ha1_km,
            "inc1_deg": m.spec.inc1_deg,
            "raan1_deg": m.spec.raan1_deg,
            "argp1_deg": m.spec.argp1_deg,
            "nu1_deg": m.spec.nu1_deg,
            "hp2_km": m.spec.hp2_km,
            "ha2_km": m.spec.ha2_km,
            "inc2_deg": m.spec.inc2_deg,
            "raan2_deg": m.spec.raan2_deg,
            "argp2_deg": m.spec.argp2_deg,
            "nu2_deg": m.spec.nu2_deg,
            "lv_delivery": m.effective_lv_delivery,
            "lv_dv_pct": _round(m.lv_share_pct, 1),
            "deep_space_type": m.spec.deep_space_type,
            "sk_mode": m.spec.sk_mode,
            "mission_years": m.spec.mission_years,
            "disposal": m.spec.disposal,
            "disposal_resolved": m.disposal_resolved,
            "mission_window_days": s.mission_window_days,
            "apply_spiral_dv_penalty": m.spec.apply_spiral_dv_penalty,
            "sort_by": s.sort_by,
            "assumptions": {
                "dv_multiplier": s.assumptions.dv_multiplier,
                "duty_fraction": s.assumptions.duty_fraction,
                "array_w_per_kg": s.assumptions.array_w_per_kg,
                "array_w_per_m2": s.assumptions.array_w_per_m2,
                "battery_wh_per_kg": s.assumptions.battery_wh_per_kg,
                "battery_hours": s.assumptions.battery_hours,
                "prop_batt_dod": s.assumptions.prop_batt_dod,
                "payload_battery_mode": s.assumptions.payload_battery_mode,
                "payload_eclipse_power_w": s.assumptions.payload_eclipse_power_w,
                "payload_eclipse_hours": s.assumptions.payload_eclipse_hours,
                "payload_batt_dod": s.assumptions.payload_batt_dod,
                "g0": s.assumptions.g0,
            },
        },
        "mission": {
            "is_orbit_transfer": m.is_orbit_transfer,
            "effective_lv_delivery": m.effective_lv_delivery,
            "lv_share_pct": _round(m.lv_share_pct, 1),
            "handover_orbit": handover_dict,
            "initial_kepler": m.initial_kepler.to_dict() if m.initial_kepler is not None else None,
            "final_kepler": m.final_kepler.to_dict() if m.final_kepler is not None else None,
            "maneuver_plan_result": (
                m.maneuver_plan_result.to_dict() if m.maneuver_plan_result is not None else None
            ),
            "plane_change_deg": _round(m.plane_change_deg, 2),
            "radius_ratio": _round(m.radius_ratio, 3),
            "transfer_dv_impulsive_mps": _round(m.transfer_dv_impulsive_mps, 2),
            "transfer_dv_spiral_mps": _round(m.transfer_dv_spiral_mps, 2),
            "plane_change_penalty_mps": _round(m.plane_change_penalty_mps, 2),
            "opt_di1_deg": _round(m.opt_di1_deg, 2),
            "opt_di2_deg": _round(m.opt_di2_deg, 2),
            "sk_dv_per_year_mps": _round(m.sk_dv_per_year_mps, 3),
            "sk_dv_total_mps": _round(m.sk_dv_total_mps, 2),
            "disposal_dv_mps": _round(m.disposal_dv_mps, 2),
            "disposal_resolved": m.disposal_resolved,
            "total_mission_dv_mps": _round(m.total_mission_dv_mps, 2),
            "lv_contribution_dv_mps": _round(m.lv_contribution_dv_mps, 2),
            "onboard_dv_impulsive_mps": _round(m.onboard_dv_impulsive_mps, 2),
            "onboard_dv_spiral_mps": _round(m.onboard_dv_spiral_mps, 2),
            "design_dv_mps": _round(s.design_dv_mps, 2),
            "impulsive_tof_days": _round(m.impulsive_tof_days, 3),
            "recommended_impulsive_strategy": m.recommended_impulsive_strategy,
            "maneuvers": [
                {
                    "code": item.code,
                    "phase": item.phase,
                    "description": item.description,
                    "dv_mps": _round(item.dv_mps, 2),
                    "burns_impulsive": item.burns_impulsive,
                    "paid_by": item.paid_by,
                    "source": item.source,
                    "time_ref": item.time_ref,
                    "dv_rtn_mps": list(item.dv_rtn_mps) if item.dv_rtn_mps is not None else None,
                    "burn_pos_eci_km": list(item.burn_pos_eci_km) if item.burn_pos_eci_km is not None else None,
                    "dv_eci_mps": list(item.dv_eci_mps) if item.dv_eci_mps is not None else None,
                    "post_orbit_summary": item.post_orbit_summary,
                    "savings_vs_separate_mps": _round(item.savings_vs_separate_mps, 2),
                }
                for item in m.maneuvers
            ],
            "strategies": [
                {
                    "name": st.name,
                    "dv_mps": _round(st.dv_mps, 2),
                    "burns": st.burns,
                    "transfer_tof_days": _round(st.transfer_tof_days, 3),
                    "delta_vs_optimal_pct": _round(st.delta_vs_optimal_pct, 1),
                    "is_optimal_impulsive": st.is_optimal_impulsive,
                    "notes": st.notes,
                }
                for st in m.strategies
            ],
            "notes": list(m.notes),
        },
        "lv_requirements": lv_requirements,
        "sat_recommendation": sat_recommendation,
        "screening": {
            "sort_by": s.sort_by,
            "conditional_family_count": s.conditional_family_count,
            "conditional_variant_count": s.conditional_variant_count,
            "fail_count": s.fail_count,
            "unknown_count": s.unknown_count,
            "shortlist_top5": shortlist_serialized,
            "all_family_winners": [_ev_dict(e) for e in s.all_family_winners],
            "all_variants": [_ev_dict(e) for e in s.all_evaluations if not e.variant.is_propellantless],
            "propellantless": [_ev_dict(e) for e in s.propellantless_evaluations],
        },
        "trade_commentary": list(report.trade_commentary),
    }


@app.route("/")
def index() -> str:
    return render_template("index.html")


@app.route("/api/config", methods=["GET"])
def api_config():
    db = get_database()
    bsk = detect_basilisk()
    return jsonify(
        {
            "workbook": {
                "filename": db.metadata.filename,
                "path": db.metadata.path,
                "sha256_short": db.metadata.sha256[:12],
                "modified_utc": db.metadata.modified_utc,
            },
            "basilisk": bsk,
            "default_output_dir": str(DEFAULT_OUTPUT_DIR),
            "default_assumptions": {
                **db.default_assumptions,
                "array_w_per_m2": 280.0,
                "prop_batt_dod": 1.0,
                "payload_battery_mode": "bundled",
                "payload_eclipse_power_w": 0.0,
                "payload_eclipse_hours": 0.60,
                "payload_batt_dod": 0.80,
            },
            "maneuver_catalog": MANEUVER_CATALOG,
            "time_refs": list(TIME_REFS),
            "preset_categories": list(PRESET_CATEGORIES),
            "saved_presets": list_presets(output_root=DEFAULT_OUTPUT_DIR),
            "classes": [
                {
                    "code": c.code,
                    "description": c.description,
                    "lower_mass_kg": c.lower_mass_kg,
                    "upper_mass_kg": c.upper_mass_kg,
                    "power_limit_w": c.power_limit_w,
                    "volume_limit_l": c.volume_limit_l,
                    "non_prop_bus_fraction": round(c.non_prop_bus_fraction, 4),
                    "basis": c.basis,
                }
                for c in db.classes.values()
            ],
            "presets": [
                {
                    "key": p.key,
                    "group": p.group,
                    "label": p.label,
                    "short_description": p.short_description,
                    "basilisk_scenario_id": p.basilisk_scenario_id,
                    "hp1_km": p.hp1_km,
                    "ha1_km": p.ha1_km,
                    "inc1_deg": p.inc1_deg,
                    "hp2_km": p.hp2_km,
                    "ha2_km": p.ha2_km,
                    "inc2_deg": p.inc2_deg,
                    "lv_delivery": p.lv_delivery,
                    "default_lv_dv_pct": p.default_lv_dv_pct,
                    "orbit1_shape": "elliptical" if abs(p.ha1_km - p.hp1_km) > CIRCULAR_ALT_TOL_KM else "circular",
                    "orbit2_shape": "elliptical" if abs(p.ha2_km - p.hp2_km) > CIRCULAR_ALT_TOL_KM else "circular",
                    "sk_mode": p.sk_mode,
                    "mission_years": p.mission_years,
                    "disposal": p.disposal,
                    "default_window_days": p.default_window_days,
                    "axis1_mission_key": p.axis1_mission_key,
                    "deep_space_type": p.deep_space_type,
                }
                for p in PRESETS.values()
            ],
        }
    )


@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    t0 = time.perf_counter()
    data = request.get_json(silent=True) or {}
    db = get_database()
    try:
        class_code, payload_kg, spec, assumptions, sort_by = _parse_mission_payload(data, db)
        report = analyze_mission(
            db=db,
            class_code=class_code,
            payload_kg=payload_kg,
            spec=spec,
            assumptions=assumptions,
            sort_by=sort_by,
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Analysis failed: {exc}"}), 500

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return jsonify(serialize_report(report, db, elapsed_ms))


# =============================================================================
# Workbench V2: Live Per-Tab Preview Endpoints (Triggered on "Save & Confirm")
# =============================================================================

@app.route("/api/preview/satellite", methods=["POST"])
def api_preview_satellite():
    """Live Zone-B calculated output for Tab 1 (Satellite Properties)."""
    data = request.get_json(silent=True) or {}
    db = get_database()
    try:
        class_code = str(data.get("class_code", "C1")).strip()
        payload_kg = _safe_float(data.get("payload_kg"))
        if payload_kg is None or payload_kg <= 0.0:
            raise ValueError("Payload / residual mass must be > 0 kg.")
        drag_area_m2 = _safe_float(data.get("drag_area_m2"), 0.05) or 0.05
        if drag_area_m2 <= 0.0:
            raise ValueError("Drag / solar reference area must be > 0 m².")
        assumptions = _parse_assumptions(data, db)
        preview = compute_satellite_preview(db, class_code, payload_kg, drag_area_m2, assumptions)
        return jsonify(preview)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Satellite preview failed: {exc}"}), 500


@app.route("/api/preview/mission", methods=["POST"])
def api_preview_mission():
    """
    Live Zone-B calculated output for Tab 2 (Mission Details & Planning):
      - Exact MissionAnalysis (Δv breakdown, 6-element Keplerian initial/final states,
        MechJeb maneuver chain table with RTN vectors & combined-burn savings, strategies,
        Option A LV handover orbit)
      - Live Dark-Mode 3-Axis Orthogonal Orbit Projection PNG (AN–DN, N–S, AN–DN × N–S)
    """
    data = request.get_json(silent=True) or {}
    db = get_database()
    try:
        # Provide safe default satellite fields if user previews Tab 2 directly
        patched = {
            "class_code": data.get("class_code", "C1"),
            "payload_kg": data.get("payload_kg", 0.5),
            "drag_area_m2": data.get("drag_area_m2", 0.05),
            "assumptions": data.get("assumptions") or {},
            "mission": data.get("mission") if isinstance(data.get("mission"), dict) else data,
        }
        _, _, spec, assumptions, _ = _parse_mission_payload(patched, db)
        m = compute_mission_analysis(spec, db=db)

        design_dv_imp = m.onboard_dv_impulsive_mps * assumptions.dv_multiplier
        design_dv_spiral = m.onboard_dv_spiral_mps * assumptions.dv_multiplier
        ho = m.handover_orbit
        handover_dict = (
            {
                "hp_km": _round(ho.hp_km, 2),
                "ha_km": _round(ho.ha_km, 2),
                "inc_deg": _round(ho.inc_deg, 2),
                "ecc": _round(ho.ecc, 5),
                "is_circular": ho.is_circular,
                "lv_share_pct": _round(ho.lv_share_pct, 1),
                "sat_share_pct": _round(ho.sat_share_pct, 1),
                "lv_transfer_dv_mps": _round(ho.lv_transfer_dv_mps, 2),
                "sat_transfer_dv_mps": _round(ho.sat_transfer_dv_mps, 2),
                "regime_label": ho.regime_label,
                "burn_profile": ho.burn_profile,
                "injection_c3_km2_s2": _round(ho.injection_c3_km2_s2, 3),
            }
            if ho is not None
            else None
        )

        # Build lightweight dict for Dark-Mode 3-Axis Orthogonal Orbit Projection chart
        chart_stub = {
            "inputs": {
                "hp1_km": m.spec.hp1_km,
                "ha1_km": m.spec.ha1_km,
                "inc1_deg": m.spec.inc1_deg,
                "raan1_deg": m.spec.raan1_deg,
                "argp1_deg": m.spec.argp1_deg,
                "nu1_deg": m.spec.nu1_deg,
                "hp2_km": m.final_kepler.hp_km if m.final_kepler else m.spec.hp2_km,
                "ha2_km": m.final_kepler.ha_km if m.final_kepler else m.spec.ha2_km,
                "inc2_deg": m.final_kepler.inc_deg if m.final_kepler else m.spec.inc2_deg,
                "raan2_deg": m.final_kepler.raan_deg if m.final_kepler else m.spec.raan2_deg,
                "argp2_deg": m.final_kepler.argp_deg if m.final_kepler else m.spec.argp2_deg,
                "nu2_deg": m.final_kepler.nu_deg if m.final_kepler else m.spec.nu2_deg,
                "deep_space_type": m.spec.deep_space_type,
            },
            "mission": {
                "is_orbit_transfer": m.is_orbit_transfer,
                "effective_lv_delivery": m.effective_lv_delivery,
                "handover_orbit": handover_dict,
                "initial_kepler": m.initial_kepler.to_dict() if m.initial_kepler else None,
                "final_kepler": m.final_kepler.to_dict() if m.final_kepler else None,
                "maneuver_plan_result": m.maneuver_plan_result.to_dict() if m.maneuver_plan_result else None,
                "opt_di1_deg": m.opt_di1_deg,
                "transfer_dv_impulsive_mps": m.transfer_dv_impulsive_mps,
                "disposal_resolved": m.disposal_resolved,
            },
        }
        theme = "light" if str(data.get("theme", "dark")).lower() == "light" else "dark"
        proj_png = render_orbit_projections_3axis_png(chart_stub, theme=theme)
        proj_uri = _png_to_data_uri(proj_png)

        return jsonify(
            {
                "label": m.spec.label,
                "mode": m.spec.mode,
                "is_orbit_transfer": m.is_orbit_transfer,
                "plane_change_deg": _round(m.plane_change_deg, 2),
                "radius_ratio": _round(m.radius_ratio, 3),
                "total_mission_dv_mps": _round(m.total_mission_dv_mps, 2),
                "lv_contribution_dv_mps": _round(m.lv_contribution_dv_mps, 2),
                "onboard_dv_impulsive_mps": _round(m.onboard_dv_impulsive_mps, 2),
                "onboard_dv_spiral_mps": _round(m.onboard_dv_spiral_mps, 2),
                "design_dv_impulsive_mps": _round(design_dv_imp, 2),
                "design_dv_spiral_mps": _round(design_dv_spiral, 2),
                "transfer_dv_impulsive_mps": _round(m.transfer_dv_impulsive_mps, 2),
                "transfer_dv_spiral_mps": _round(m.transfer_dv_spiral_mps, 2),
                "sk_dv_per_year_mps": _round(m.sk_dv_per_year_mps, 3),
                "sk_dv_total_mps": _round(m.sk_dv_total_mps, 2),
                "disposal_dv_mps": _round(m.disposal_dv_mps, 2),
                "disposal_resolved": m.disposal_resolved,
                "impulsive_tof_days": _round(m.impulsive_tof_days, 3),
                "effective_lv_delivery": m.effective_lv_delivery,
                "lv_share_pct": _round(m.lv_share_pct, 1),
                "handover_orbit": handover_dict,
                "initial_kepler": m.initial_kepler.to_dict() if m.initial_kepler else None,
                "final_kepler": m.final_kepler.to_dict() if m.final_kepler else None,
                "maneuver_plan_result": m.maneuver_plan_result.to_dict() if m.maneuver_plan_result else None,
                "recommended_impulsive_strategy": m.recommended_impulsive_strategy,
                "maneuvers": [
                    {
                        "code": item.code,
                        "phase": item.phase,
                        "description": item.description,
                        "dv_mps": _round(item.dv_mps, 2),
                        "burns_impulsive": item.burns_impulsive,
                        "paid_by": item.paid_by,
                        "source": item.source,
                        "time_ref": item.time_ref,
                        "dv_rtn_mps": list(item.dv_rtn_mps) if item.dv_rtn_mps is not None else None,
                        "burn_pos_eci_km": list(item.burn_pos_eci_km) if item.burn_pos_eci_km is not None else None,
                        "dv_eci_mps": list(item.dv_eci_mps) if item.dv_eci_mps is not None else None,
                        "post_orbit_summary": item.post_orbit_summary,
                        "savings_vs_separate_mps": _round(item.savings_vs_separate_mps, 2),
                    }
                    for item in m.maneuvers
                ],
                "strategies": [
                    {
                        "name": st.name,
                        "dv_mps": _round(st.dv_mps, 2),
                        "burns": st.burns,
                        "transfer_tof_days": _round(st.transfer_tof_days, 3),
                        "delta_vs_optimal_pct": _round(st.delta_vs_optimal_pct, 1),
                        "is_optimal_impulsive": st.is_optimal_impulsive,
                        "notes": st.notes,
                    }
                    for st in m.strategies
                ],
                "notes": list(m.notes),
                "orbit_projections_3axis_uri": proj_uri,
            }
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Mission preview failed: {exc}"}), 500


@app.route("/api/preview/assumptions", methods=["POST"])
def api_preview_assumptions():
    """Live Zone-B calculated output for Tab 3 (Model Assumptions & Constraints)."""
    data = request.get_json(silent=True) or {}
    db = get_database()
    try:
        class_code = str(data.get("class_code", "C1")).strip()
        if class_code not in db.classes:
            raise ValueError(f"Unknown class_code: {class_code!r}")
        cls = db.classes[class_code]
        a = _parse_assumptions(data, db)
        pay_batt = compute_payload_battery_budget(a)

        # Sensitivity per 100 W of propulsion firing power (with 0 W idle reference)
        avg_100w = a.duty_fraction * 100.0
        arr_kg_per_100w = avg_100w / a.array_w_per_kg
        arr_m2_per_100w = avg_100w / a.array_w_per_m2
        batt_kg_per_100w = (100.0 * a.battery_hours) / (a.battery_wh_per_kg * a.prop_batt_dod)

        eff_lo = a.override_lower_mass_kg if a.override_lower_mass_kg is not None else cls.lower_mass_kg
        eff_hi = a.override_upper_mass_kg if a.override_upper_mass_kg is not None else cls.upper_mass_kg
        eff_pwr = a.override_power_limit_w if a.override_power_limit_w is not None else cls.power_limit_w
        eff_vol = a.override_volume_limit_l if a.override_volume_limit_l is not None else cls.volume_limit_l

        return jsonify(
            {
                "class_code": class_code,
                "assumptions": {
                    "dv_multiplier": a.dv_multiplier,
                    "dv_margin_pct": round((a.dv_multiplier - 1.0) * 100.0, 2),
                    "duty_fraction": a.duty_fraction,
                    "duty_pct": round(a.duty_fraction * 100.0, 1),
                    "array_w_per_kg": a.array_w_per_kg,
                    "array_w_per_m2": a.array_w_per_m2,
                    "battery_wh_per_kg": a.battery_wh_per_kg,
                    "battery_hours": a.battery_hours,
                    "prop_batt_dod": a.prop_batt_dod,
                    "g0": a.g0,
                },
                "effective_limits": {
                    "lower_mass_kg": eff_lo,
                    "upper_mass_kg": eff_hi,
                    "power_limit_w": eff_pwr,
                    "volume_limit_l": eff_vol,
                    "has_overrides": any(
                        x is not None
                        for x in (
                            a.override_lower_mass_kg,
                            a.override_upper_mass_kg,
                            a.override_power_limit_w,
                            a.override_volume_limit_l,
                        )
                    ),
                },
                "power_scaling_per_100w": {
                    "avg_power_w": round(avg_100w, 2),
                    "solar_array_kg": round(arr_kg_per_100w, 4),
                    "solar_array_m2": round(arr_m2_per_100w, 4),
                    "prop_battery_kg": round(batt_kg_per_100w, 4),
                    "total_prop_power_kg": round(arr_kg_per_100w + batt_kg_per_100w, 4),
                },
                "payload_battery": pay_batt,
            }
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Assumptions preview failed: {exc}"}), 500


# =============================================================================
# Workbench V2: Organized JSON Preset Endpoints (`output/presets/<category>/`)
# =============================================================================

@app.route("/api/presets", methods=["GET"])
def api_presets_all():
    out_root = request.args.get("output_dir") or str(DEFAULT_OUTPUT_DIR)
    return jsonify({"presets": list_presets(output_root=out_root)})


@app.route("/api/presets/<category>", methods=["GET", "POST"])
def api_presets_category(category: str):
    if category not in PRESET_CATEGORIES:
        return jsonify({"error": f"Unknown preset category: {category!r}"}), 400
    if request.method == "GET":
        out_root = request.args.get("output_dir") or str(DEFAULT_OUTPUT_DIR)
        return jsonify({"category": category, "presets": list_presets(category=category, output_root=out_root)[category]})  # type: ignore[arg-type]

    body = request.get_json(silent=True) or {}
    name = str(body.get("name") or "").strip()
    if not name:
        return jsonify({"error": "Preset name is required."}), 400
    data = body.get("data")
    if not isinstance(data, dict):
        return jsonify({"error": "Preset 'data' must be a JSON object."}), 400
    description = str(body.get("description") or "")
    out_root = body.get("output_dir") or str(DEFAULT_OUTPUT_DIR)
    try:
        meta = save_preset(category, name, data, description=description, output_root=out_root)  # type: ignore[arg-type]
        return jsonify({"saved": meta, "presets": list_presets(category=category, output_root=out_root)[category]})  # type: ignore[arg-type]
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/presets/<category>/<filename>", methods=["GET", "DELETE"])
def api_preset_item(category: str, filename: str):
    if category not in PRESET_CATEGORIES:
        return jsonify({"error": f"Unknown preset category: {category!r}"}), 400
    out_root = request.args.get("output_dir") or str(DEFAULT_OUTPUT_DIR)
    try:
        if request.method == "GET":
            return jsonify(load_preset(category, filename, output_root=out_root))  # type: ignore[arg-type]
        res = delete_preset(category, filename, output_root=out_root)  # type: ignore[arg-type]
        return jsonify({**res, "presets": list_presets(category=category, output_root=out_root)[category]})  # type: ignore[arg-type]
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 404
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


# =============================================================================
# Sprint 4: Live Basilisk 3-DOF Verification Jobs (SSE Progress + Cancel)
# =============================================================================

_SIM_JOBS: dict[str, dict[str, Any]] = {}
_SIM_JOBS_LOCK = threading.Lock()
_MAX_STORED_JOBS = 20


def _prune_old_jobs() -> None:
    """Keep memory bounded by pruning oldest completed jobs beyond _MAX_STORED_JOBS."""
    if len(_SIM_JOBS) <= _MAX_STORED_JOBS:
        return
    done_ids = [
        (job["created_at"], jid)
        for jid, job in _SIM_JOBS.items()
        if job["status"] in ("complete", "cancelled", "error")
    ]
    done_ids.sort()
    for _, jid in done_ids[: max(0, len(_SIM_JOBS) - _MAX_STORED_JOBS)]:
        _SIM_JOBS.pop(jid, None)


@app.route("/api/sim/start", methods=["POST"])
def api_sim_start():
    """
    Two-stage execution endpoint:
      1. Runs instant Stage 1 analytic analysis (< 100 ms) so the UI renders immediately.
      2. Spawns a background Stage 2 Basilisk 3-DOF verification thread that streams
         real-time progress events via GET /api/sim/stream/<job_id>.
    """
    t0 = time.perf_counter()
    data = request.get_json(silent=True) or {}
    db = get_database()
    try:
        class_code, payload_kg, spec, assumptions, sort_by = _parse_mission_payload(data, db)
        report = analyze_mission(
            db=db,
            class_code=class_code,
            payload_kg=payload_kg,
            spec=spec,
            assumptions=assumptions,
            sort_by=sort_by,
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Analysis failed: {exc}"}), 500

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    serialized = serialize_report(report, db, elapsed_ms)

    max_candidates = int(data.get("max_candidates", 5))
    max_candidates = max(1, min(5, max_candidates))
    max_sim_days = float(data.get("max_sim_days", 120.0))
    max_sim_days = max(5.0, min(180.0, max_sim_days))

    job_id = uuid.uuid4().hex[:12]
    ev_queue: queue.Queue[dict[str, Any] | None] = queue.Queue()
    cancel_event = threading.Event()

    job: dict[str, Any] = {
        "job_id": job_id,
        "status": "running",
        "created_at": time.time(),
        "queue": ev_queue,
        "cancel_event": cancel_event,
        "report": serialized,
        "verification": None,
        "logs": [],
        "percent": 0,
        "message": "Queued Basilisk 3-DOF verification…",
    }

    with _SIM_JOBS_LOCK:
        _prune_old_jobs()
        _SIM_JOBS[job_id] = job

    def _on_progress(evt: dict[str, Any]) -> None:
        job["percent"] = evt.get("percent", job["percent"])
        job["message"] = evt.get("message", job["message"])
        if evt.get("log"):
            job["logs"].append(evt["log"])
        ev_queue.put(evt)

    def _worker() -> None:
        try:
            ver = run_basilisk_verification(
                serialized,
                max_candidates=max_candidates,
                max_sim_days=max_sim_days,
                progress_cb=_on_progress,
                cancel_event=cancel_event,
            )
            merged = merge_verification_into_report(serialized, ver)
            job["report"] = merged
            job["verification"] = ver
            if ver.get("cancelled"):
                job["status"] = "cancelled"
                ev_queue.put({
                    "type": "cancelled",
                    "percent": job["percent"],
                    "message": (
                        f"Cancelled after {ver['verified_count']} verified candidate(s) "
                        f"({ver['wall_time_s']:.1f} s)."
                    ),
                    "report": merged,
                    "verification": ver,
                })
            else:
                job["status"] = "complete"
                job["percent"] = 100
                ev_queue.put({
                    "type": "complete",
                    "percent": 100,
                    "message": (
                        f"Basilisk 3-DOF verified {ver['verified_count']} shortlisted candidate(s) "
                        f"in {ver['wall_time_s']:.1f} s."
                        if ver["basilisk"]["available"]
                        else "Basilisk not installed — showing audited analytic results."
                    ),
                    "report": merged,
                    "verification": ver,
                })
        except Exception as exc:
            job["status"] = "error"
            ev_queue.put({
                "type": "error",
                "percent": job["percent"],
                "message": f"Basilisk runner error: {exc}",
            })
        finally:
            ev_queue.put(None)

    thread = threading.Thread(target=_worker, name=f"bsk-job-{job_id}", daemon=True)
    thread.start()

    shortlist_count = min(max_candidates, len(serialized["screening"]["shortlist_top5"]))
    return jsonify(
        {
            "job_id": job_id,
            "basilisk": basilisk_info(),
            "total_candidates": shortlist_count,
            "analytic_report": serialized,
        }
    )


@app.route("/api/sim/stream/<job_id>", methods=["GET"])
def api_sim_stream(job_id: str):
    """Stream real-time Server-Sent Events (SSE) for a running Basilisk 3-DOF job."""
    with _SIM_JOBS_LOCK:
        job = _SIM_JOBS.get(job_id)
    if job is None:
        return jsonify({"error": f"Unknown simulation job: {job_id}"}), 404

    def _event_stream():
        q: queue.Queue = job["queue"]
        while True:
            try:
                item = q.get(timeout=15.0)
            except queue.Empty:
                # Keep-alive comment for reverse proxies
                yield ": keepalive\n\n"
                if job["status"] in ("complete", "cancelled", "error"):
                    break
                continue
            if item is None:
                break
            evt_type = item.get("type", "progress")
            yield f"event: {evt_type}\ndata: {json.dumps(item)}\n\n"

    headers = {
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
    }
    return Response(stream_with_context(_event_stream()), mimetype="text/event-stream", headers=headers)


@app.route("/api/sim/cancel/<job_id>", methods=["POST"])
def api_sim_cancel(job_id: str):
    """Signal an active Basilisk 3-DOF verification job to stop cleanly at the next boundary."""
    with _SIM_JOBS_LOCK:
        job = _SIM_JOBS.get(job_id)
    if job is None:
        return jsonify({"error": f"Unknown simulation job: {job_id}"}), 404
    job["cancel_event"].set()
    return jsonify({"job_id": job_id, "cancelling": True, "status": job["status"]})


@app.route("/api/sim/status/<job_id>", methods=["GET"])
def api_sim_status(job_id: str):
    """Non-streaming status snapshot for a simulation job (useful for polling & tests)."""
    with _SIM_JOBS_LOCK:
        job = _SIM_JOBS.get(job_id)
    if job is None:
        return jsonify({"error": f"Unknown simulation job: {job_id}"}), 404
    return jsonify(
        {
            "job_id": job_id,
            "status": job["status"],
            "percent": job["percent"],
            "message": job["message"],
            "logs": job["logs"],
            "verification": job["verification"],
            "report": job["report"] if job["status"] in ("complete", "cancelled") else None,
        }
    )


# =============================================================================
# Sprint 5: Embedded Engineering Charts & Vizard 3D Playback Export
# =============================================================================

@app.route("/api/charts", methods=["POST"])
def api_charts():
    """Render publication-style PNG figures as base64 data URIs for the active report."""
    t0 = time.perf_counter()
    data = request.get_json(silent=True) or {}
    report_payload = data.get("report")
    basilisk_results = data.get("basilisk_results") or {}

    if not report_payload:
        # Allow calling /api/charts directly with mission input params too
        db = get_database()
        try:
            class_code, payload_kg, spec, assumptions, sort_by = _parse_mission_payload(data, db)
            rep_obj = analyze_mission(
                db=db,
                class_code=class_code,
                payload_kg=payload_kg,
                spec=spec,
                assumptions=assumptions,
                sort_by=sort_by,
            )
            report_payload = serialize_report(rep_obj, db, 0.0)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

    try:
        charts = generate_report_charts(report_payload, basilisk_results=basilisk_results)
    except Exception as exc:
        return jsonify({"error": f"Chart rendering failed: {exc}"}), 500

    return jsonify(
        {
            "charts": charts["data_uris"],
            "render_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
    )


@app.route("/api/vizard/export", methods=["POST"])
@app.route("/api/export-vizard", methods=["POST"])
def api_vizard_export():
    """Export a real Basilisk Vizard 3D playback (.bin) file for a shortlisted candidate."""
    data = request.get_json(silent=True) or {}
    variant_name = str(data.get("variant_name") or "").strip()
    if not variant_name:
        return jsonify({"error": "variant_name is required for Vizard export."}), 400

    report_payload = data.get("report")
    if not report_payload:
        db = get_database()
        try:
            class_code, payload_kg, spec, assumptions, sort_by = _parse_mission_payload(data, db)
            rep_obj = analyze_mission(
                db=db,
                class_code=class_code,
                payload_kg=payload_kg,
                spec=spec,
                assumptions=assumptions,
                sort_by=sort_by,
            )
            report_payload = serialize_report(rep_obj, db, 0.0)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

    out_root = Path(str(data.get("output_dir") or DEFAULT_OUTPUT_DIR).strip()).expanduser()
    if bool(data.get("organize_subfolders", False)):
        out_root = out_root / "vizard"
        out_root.mkdir(parents=True, exist_ok=True)
    sim_days = _safe_float(data.get("sim_days"))

    try:
        result = export_vizard_bin(
            report=report_payload,
            variant_name=variant_name,
            output_dir=str(out_root),
            sim_days=sim_days,
        )
    except (ValueError, RuntimeError) as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Vizard export failed: {exc}"}), 500

    return jsonify(result)


# =============================================================================
# Sprint 6: Local Directory Browser & Complete Engineering Export Bundle
# =============================================================================

@app.route("/api/browse-dirs", methods=["GET"])
def api_browse_dirs():
    """Browse local directories for the Output Destination Folder picker modal."""
    path_str = request.args.get("path", "")
    listing = list_local_directories(path_str, DEFAULT_OUTPUT_DIR)
    return jsonify(listing)


@app.route("/api/mkdir", methods=["POST"])
@app.route("/api/create-dir", methods=["POST"])
def api_mkdir():
    """Create a new subfolder inside the currently browsed local directory."""
    data = request.get_json(silent=True) or {}
    parent = str(data.get("parent_path") or DEFAULT_OUTPUT_DIR).strip()
    name = str(data.get("folder_name") or "").strip()
    try:
        created = create_local_subdirectory(parent, name)
    except (ValueError, OSError) as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(created)


@app.route("/api/export-csv", methods=["POST"])
@app.route("/api/export-bundle", methods=["POST"])
def api_export_csv():
    """
    Export the complete engineering analysis bundle to the chosen local output folder
    (or `<output_dir>/reports/` when `organize_subfolders=True`):
      - complete_analysis.csv  (Inputs, Mission & Strategies, Top-5 Shortlist + Basilisk, 40-Variant Audit)
      - report.html            (Standalone Light-Mode archive & print/PDF ready)
      - run_info.txt           (Full workbook SHA-256 & environment provenance record)
      - report_summary.json    (Machine-readable full JSON snapshot)
      - fig_*.png              (Publication-grade Light-Mode technical charts when include_charts=True)
    """
    data = request.get_json(silent=True) or {}
    basilisk_results: dict[str, dict[str, Any]] = data.get("basilisk_results") or {}
    job_id = str(data.get("job_id") or "").strip()
    if not basilisk_results and job_id:
        with _SIM_JOBS_LOCK:
            job = _SIM_JOBS.get(job_id)
        if job and isinstance(job.get("verification"), dict):
            basilisk_results = job["verification"].get("results") or {}

    include_charts = bool(data.get("include_charts", True))
    organize_subfolders = bool(data.get("organize_subfolders", False))

    report_payload = data.get("report")
    if not report_payload:
        db = get_database()
        try:
            class_code, payload_kg, spec, assumptions, sort_by = _parse_mission_payload(data, db)
            rep_obj = analyze_mission(
                db=db,
                class_code=class_code,
                payload_kg=payload_kg,
                spec=spec,
                assumptions=assumptions,
                sort_by=sort_by,
            )
            report_payload = serialize_report(rep_obj, db, 0.0)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

    out_root_str = str(data.get("output_dir") or DEFAULT_OUTPUT_DIR).strip()
    report_theme = str(data.get("theme") or "muted-sage").strip().lower()
    try:
        bundle = export_analysis_bundle(
            report=report_payload,
            output_dir=out_root_str,
            basilisk_results=basilisk_results,
            include_charts=include_charts,
            organize_subfolders=organize_subfolders,
            theme=report_theme,
        )
    except OSError as exc:
        return jsonify({"error": f"Cannot write export bundle to '{out_root_str}': {exc}"}), 400
    except Exception as exc:
        return jsonify({"error": f"Export failed: {exc}"}), 500

    return jsonify(bundle)


if __name__ == "__main__":
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "5000"))
    app.run(host=host, port=port, debug=False, threaded=True)
