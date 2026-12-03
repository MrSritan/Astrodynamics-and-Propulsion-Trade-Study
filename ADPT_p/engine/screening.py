"""
Audited Axis-4 Screening, Mass-Closure, Gate Evaluation & Ranking Engine.

Faithfully implements the verified v6 workbook (`Axis 4 evaluation- manodipan`) and
resolves all seven prototype defects documented in Report Table D.3:
  1. Uses explicitly labelled Axis-1 on-board delta-v (or dynamic mission delta-v).
  2. Implements the per-unit maximum propellant load gate (Col AJ).
  3. Evaluates ALL eight gates on every path and assigns an explicit status (never skips).
  4. Propagates UNKNOWN when rated impulse and max_load * Isp * g0 conflict by >25% (Col AI).
  5. Preserves envelope ranges as UNKNOWN rather than treating upper endpoints as hard fails.
  6. Strictly validates primary inputs and editable model assumptions (rejects NaN/Inf/out-of-range).
  7. Exposes full workbook provenance and supports deterministic regression testing.

Ranking rules:
  - Mass is strictly a feasibility gate, not a weighted score.
  - Only candidates with status == 'CONDITIONAL' (zero FAIL gates, rocket-powered, valid closure)
    are eligible for family winner selection and top-5 ranking.
  - Default sort ('isp') matches Axis 4 exactly:
        Isp DESC -> impulse_per_wet DESC -> thrust_per_wet DESC -> variant_name ASC
  - User-selectable sort toggles for Section 3 trade analysis:
        'wet_mass': satellite_wet_kg ASC -> Isp DESC -> impulse_per_wet DESC -> variant_name ASC
        'time':     elapsed_days ASC -> Isp DESC -> satellite_wet_kg ASC -> variant_name ASC
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Literal

from .database import ClassSpec, PropulsionDatabase, PropulsionVariant

GateState = Literal["PASS", "FAIL", "UNKNOWN"]
OverallStatus = Literal["CONDITIONAL", "FAIL", "UNKNOWN"]
SortMode = Literal["isp", "wet_mass", "time"]

VALID_SORT_MODES: tuple[SortMode, ...] = ("isp", "wet_mass", "time")


@dataclass(frozen=True)
class ScreeningAssumptions:
    """Editable model parameters (matching Axis 4 rows 12-17, plus V2 power/battery & overrides)."""

    dv_multiplier: float = 1.10
    duty_fraction: float = 0.50
    array_w_per_kg: float = 65.0
    array_w_per_m2: float = 280.0  # Solar array areal power density (W/m^2) -> propulsion array area
    battery_wh_per_kg: float = 200.0
    battery_hours: float = 0.583
    prop_batt_dod: float = 1.0  # 1.0 preserves exact v6 Axis-4 parity; user can lower e.g. 0.80
    g0: float = 9.80665
    # Separate Payload / Bus Battery definition (kept strictly separate from Propulsion Battery!)
    payload_battery_mode: Literal["bundled", "explicit"] = "bundled"
    payload_eclipse_power_w: float = 0.0
    payload_eclipse_hours: float = 0.60
    payload_batt_dod: float = 0.80
    payload_battery_direct_wh: float | None = None
    payload_battery_direct_kg: float | None = None
    # Optional overrides for class limits (None = use workbook defaults)
    override_lower_mass_kg: float | None = None
    override_upper_mass_kg: float | None = None
    override_power_limit_w: float | None = None
    override_volume_limit_l: float | None = None


def compute_payload_battery_budget(assumptions: ScreeningAssumptions) -> dict[str, float | str]:
    """
    Compute Payload / Bus Battery energy (Wh) and mass (kg) strictly SEPARATE
    from the dynamic Propulsion Battery mass.
      - mode == 'bundled': 0.0 kg add-on (payload battery remains inside Axis-3 bus power fraction b)
      - mode == 'explicit': uses direct kg override, else direct Wh / (e_batt * DoD),
        else (payload_eclipse_power_w * payload_eclipse_hours) / (e_batt * DoD).
    """
    if assumptions.payload_battery_mode != "explicit":
        return {
            "mode": "bundled",
            "energy_wh": 0.0,
            "mass_kg": 0.0,
            "basis_note": "Payload battery bundled inside Axis-3 non-propulsion bus fraction b (v6 parity).",
        }
    e_batt = assumptions.battery_wh_per_kg
    dod = max(0.05, min(1.0, assumptions.payload_batt_dod))
    if assumptions.payload_battery_direct_kg is not None and assumptions.payload_battery_direct_kg >= 0.0:
        m_kg = float(assumptions.payload_battery_direct_kg)
        e_wh = m_kg * e_batt * dod
        return {
            "mode": "explicit",
            "energy_wh": e_wh,
            "mass_kg": m_kg,
            "basis_note": f"Direct payload battery mass = {m_kg:.3f} kg (~{e_wh:.1f} Wh usable at {e_batt:.0f} Wh/kg, DoD {dod*100:.0f}%).",
        }
    if assumptions.payload_battery_direct_wh is not None and assumptions.payload_battery_direct_wh >= 0.0:
        e_wh = float(assumptions.payload_battery_direct_wh)
        m_kg = e_wh / (e_batt * dod)
        return {
            "mode": "explicit",
            "energy_wh": e_wh,
            "mass_kg": m_kg,
            "basis_note": f"Direct payload energy {e_wh:.1f} Wh / ({e_batt:.0f} Wh/kg × DoD {dod*100:.0f}%) = {m_kg:.3f} kg.",
        }
    e_wh = max(0.0, assumptions.payload_eclipse_power_w) * max(0.0, assumptions.payload_eclipse_hours)
    m_kg = e_wh / (e_batt * dod) if e_wh > 0.0 else 0.0
    return {
        "mode": "explicit",
        "energy_wh": e_wh,
        "mass_kg": m_kg,
        "basis_note": (
            f"{assumptions.payload_eclipse_power_w:.1f} W × {assumptions.payload_eclipse_hours:.2f} h = "
            f"{e_wh:.1f} Wh usable → {m_kg:.3f} kg at {e_batt:.0f} Wh/kg (DoD {dod*100:.0f}%)."
        ),
    }


def compute_satellite_preview(
    db: PropulsionDatabase,
    class_code: str,
    payload_kg: float,
    drag_area_m2: float,
    assumptions: ScreeningAssumptions,
) -> dict[str, object]:
    """
    Live Zone-B calculated output for Tab 1 (Satellite Properties) before mission screening.
    Computes class envelope, bus subsystem baseline masses, separate payload battery,
    and available propulsion mass/power/volume margins.
    """
    if class_code not in db.classes:
        raise ValueError(f"Unknown spacecraft class {class_code!r}.")
    cls = db.classes[class_code]
    eff_lo = assumptions.override_lower_mass_kg if assumptions.override_lower_mass_kg is not None else cls.lower_mass_kg
    eff_hi = assumptions.override_upper_mass_kg if assumptions.override_upper_mass_kg is not None else cls.upper_mass_kg
    eff_pwr = assumptions.override_power_limit_w if assumptions.override_power_limit_w is not None else cls.power_limit_w
    eff_vol = assumptions.override_volume_limit_l if assumptions.override_volume_limit_l is not None else cls.volume_limit_l

    pay_batt = compute_payload_battery_budget(assumptions)
    pay_batt_kg = float(pay_batt["mass_kg"])
    b = cls.non_prop_bus_fraction
    ref_mass_hi = eff_hi if eff_hi is not None else max(eff_lo * 2.0, (payload_kg + pay_batt_kg) / max(0.1, 1.0 - b))

    fixed_non_prop = payload_kg + pay_batt_kg
    # Available mass for entire wet propulsion system at class min & class max wet mass
    avail_prop_at_min = max(0.0, eff_lo * (1.0 - b) - fixed_non_prop)
    avail_prop_at_max = (eff_hi * (1.0 - b) - fixed_non_prop) if eff_hi is not None else None
    min_closed_no_prop = fixed_non_prop / max(1e-6, 1.0 - b)

    feasible_before_prop = True if eff_hi is None else (min_closed_no_prop <= eff_hi)

    return {
        "class_code": cls.code,
        "class_description": cls.description,
        "class_basis": cls.basis,
        "payload_kg": round(payload_kg, 4),
        "drag_area_m2": round(drag_area_m2, 4),
        "mass_bounds_kg": [round(eff_lo, 3), round(eff_hi, 3) if eff_hi is not None else None],
        "power_limit_w": round(eff_pwr, 2) if eff_pwr is not None else None,
        "volume_limit_l": round(eff_vol, 3) if eff_vol is not None else None,
        "non_prop_bus_fraction": round(b, 4),
        "bus_breakdown": {
            "structure_pct": round(cls.frac_structure * 100.0, 2),
            "adcs_pct": round(cls.frac_adcs * 100.0, 2),
            "thermal_pct": round(cls.frac_thermal * 100.0, 2),
            "power_non_prop_pct": round(cls.frac_power_non_prop * 100.0, 2),
            "total_bus_pct": round(b * 100.0, 2),
            "at_max_mass_kg": {
                "reference_wet_kg": round(ref_mass_hi, 2),
                "structure_kg": round(ref_mass_hi * cls.frac_structure, 3),
                "adcs_kg": round(ref_mass_hi * cls.frac_adcs, 3),
                "thermal_kg": round(ref_mass_hi * cls.frac_thermal, 3),
                "power_non_prop_kg": round(ref_mass_hi * cls.frac_power_non_prop, 3),
                "total_bus_kg": round(ref_mass_hi * b, 3),
            },
        },
        "payload_battery": {
            "mode": pay_batt["mode"],
            "energy_wh": round(float(pay_batt["energy_wh"]), 2),
            "mass_kg": round(pay_batt_kg, 4),
            "basis_note": pay_batt["basis_note"],
        },
        "baseline_non_prop_fixed_kg": round(fixed_non_prop, 4),
        "min_wet_mass_before_prop_kg": round(min_closed_no_prop, 3),
        "available_prop_wet_at_min_kg": round(avail_prop_at_min, 3),
        "available_prop_wet_at_max_kg": round(avail_prop_at_max, 3) if avail_prop_at_max is not None else None,
        "feasible_before_prop": feasible_before_prop,
    }


@dataclass(frozen=True)
class GateAudit:
    """Explicit state and reason for all 8 independent Axis-4 screening gates."""

    mass: GateState
    time: GateState
    power: GateState
    impulse: GateState
    load: GateState
    lifetime: GateState
    volume: GateState
    operations: GateState

    # Human-readable reasons for each gate
    reasons: dict[str, str] = field(default_factory=dict)

    def as_dict(self) -> dict[str, GateState]:
        return {
            "mass": self.mass,
            "time": self.time,
            "power": self.power,
            "impulse": self.impulse,
            "load": self.load,
            "lifetime": self.lifetime,
            "volume": self.volume,
            "operations": self.operations,
        }

    def fail_gates(self) -> list[str]:
        return [k for k, v in self.as_dict().items() if v == "FAIL"]

    def unknown_gates(self) -> list[str]:
        return [k for k, v in self.as_dict().items() if v == "UNKNOWN"]


@dataclass(frozen=True)
class VariantEvaluation:
    """Complete sizing, gate audit, and ranking record for one propulsion variant."""

    variant: PropulsionVariant
    # Effective delta-v applied to this variant
    onboard_dv_mps: float
    design_dv_mps: float
    # Mass-closure outputs (None if propellantless or closure invalid)
    bus_fraction_b: float
    mass_ratio: float | None  # Col Q: exp(dv / (Isp * g0))
    propellant_fraction: float | None  # Col R: 1 - 1/mass_ratio
    mass_denominator: float | None  # Col S: 1 - b - f*(1 + beta)
    satellite_wet_kg: float | None  # Col T
    propellant_kg: float | None  # Col U
    power_addon_kg: float | None  # Col V
    propulsion_dry_kg: float | None  # Col W
    propulsion_wet_kg: float | None  # Col X
    delivered_impulse_ns: float | None  # Col Y
    impulse_per_wet_ns_kg: float | None  # Col Z
    thrust_per_wet_n_kg: float | None  # Col AA
    thrust_per_dry_n_kg: float | None  # Col AB
    elapsed_burn_days: float | None  # Col AC (1-head conservative)
    active_burn_days: float | None  # elapsed_burn_days * duty
    total_power_w: float | None  # Col AD: firing + idle
    unallocated_residual_kg: float | None  # Extra residual when class lower bound binds

    # Gates & status
    gates: GateAudit
    status: OverallStatus  # Col AN
    impulse_inconsistent: bool  # True if >25% rated impulse vs max_load*Isp*g0 mismatch
    note: str  # Col AQ summary note

    # Ranking outputs (populated after all 40 rows are evaluated)
    is_family_winner: bool = False  # Col AO
    rank: int | None = None  # Col AP (1..N across surviving families for active sort_by)
    axis4_isp_rank: int | None = None  # Always records exact Axis-4 Isp-first rank

    # V2 Explicit Subsystem Mass, Solar Array Area & T/W Breakdown
    fixed_prop_dry_kg: float | None = None        # alpha (thruster + PPU + feed dry)
    tank_mass_kg: float | None = None             # beta * m_p (dynamic propellant tank mass)
    prop_array_mass_kg: float | None = None       # (duty*P_fire + P_idle) / s_array
    prop_array_area_m2: float | None = None       # (duty*P_fire + P_idle) / array_w_per_m2
    prop_battery_mass_kg: float | None = None     # P_fire * t_batt / (e_batt * DoD_prop)
    payload_battery_mass_kg: float = 0.0          # Separate payload/bus battery mass (kg)
    satellite_dry_kg: float | None = None         # satellite_wet_kg - propellant_kg
    sc_tw_wet: float | None = None                # Thrust / (satellite_wet_kg * g0)
    prop_tw_wet: float | None = None              # Thrust / (propulsion_wet_kg * g0)
    prop_tw_dry: float | None = None              # Thrust / (propulsion_dry_kg * g0)


@dataclass(frozen=True)
class ScreeningResult:
    """Complete output of an Axis-4 screening pass across all 40 variants."""

    class_spec: ClassSpec
    mission_label: str
    payload_kg: float
    onboard_dv_mps: float
    design_dv_mps: float
    mission_window_days: float
    assumptions: ScreeningAssumptions
    sort_by: SortMode
    effective_lower_mass_kg: float
    effective_upper_mass_kg: float | None
    effective_power_limit_w: float | None
    effective_volume_limit_l: float | None
    all_evaluations: tuple[VariantEvaluation, ...]
    shortlist_top5: tuple[VariantEvaluation, ...]
    all_family_winners: tuple[VariantEvaluation, ...]
    propellantless_evaluations: tuple[VariantEvaluation, ...]
    conditional_family_count: int
    conditional_variant_count: int
    fail_count: int
    unknown_count: int


def _is_finite_pos(val: float | None) -> bool:
    return val is not None and isinstance(val, (int, float)) and math.isfinite(val) and val > 0.0


def validate_inputs(
    db: PropulsionDatabase,
    class_code: str,
    payload_kg: float,
    onboard_dv_mps: float,
    mission_window_days: float,
    assumptions: ScreeningAssumptions,
    sort_by: SortMode = "isp",
) -> list[str]:
    """Validate all inputs and model assumptions; return list of error messages (empty = valid)."""
    errors: list[str] = []

    if class_code not in db.classes:
        errors.append(
            f"Unknown satellite size class {class_code!r}. Expected one of {sorted(db.classes)}."
        )
    if not _is_finite_pos(payload_kg):
        errors.append("Payload mass must be a finite positive number (kg).")
    if not _is_finite_pos(onboard_dv_mps):
        errors.append("On-board mission delta-v must be a finite positive number (m/s).")
    if not _is_finite_pos(mission_window_days):
        errors.append("Mission time window must be a finite positive number (days).")
    if sort_by not in VALID_SORT_MODES:
        errors.append(f"Invalid sort mode {sort_by!r}. Expected one of {VALID_SORT_MODES}.")

    if not _is_finite_pos(assumptions.dv_multiplier):
        errors.append("Delta-v multiplier must be > 0.")
    if not (
        isinstance(assumptions.duty_fraction, (int, float))
        and math.isfinite(assumptions.duty_fraction)
        and 0.0 < assumptions.duty_fraction <= 1.0
    ):
        errors.append("Firing duty fraction must be in (0, 1].")
    if not _is_finite_pos(assumptions.array_w_per_kg):
        errors.append("Solar array specific power (W/kg) must be > 0.")
    if not _is_finite_pos(assumptions.array_w_per_m2):
        errors.append("Solar array areal power density (W/m^2) must be > 0.")
    if not _is_finite_pos(assumptions.battery_wh_per_kg):
        errors.append("Battery specific energy (Wh/kg) must be > 0.")
    if not (
        isinstance(assumptions.prop_batt_dod, (int, float))
        and math.isfinite(assumptions.prop_batt_dod)
        and 0.05 <= assumptions.prop_batt_dod <= 1.0
    ):
        errors.append("Propulsion battery depth of discharge (DoD) must be in [0.05, 1.0].")
    if not (
        isinstance(assumptions.payload_batt_dod, (int, float))
        and math.isfinite(assumptions.payload_batt_dod)
        and 0.05 <= assumptions.payload_batt_dod <= 1.0
    ):
        errors.append("Payload battery depth of discharge (DoD) must be in [0.05, 1.0].")
    if not (
        isinstance(assumptions.battery_hours, (int, float))
        and math.isfinite(assumptions.battery_hours)
        and assumptions.battery_hours >= 0.0
    ):
        errors.append("Battery duration at firing power (h) must be >= 0.")
    if not _is_finite_pos(assumptions.g0):
        errors.append("Standard gravity g0 (m/s^2) must be > 0.")

    if assumptions.override_lower_mass_kg is not None and not _is_finite_pos(
        assumptions.override_lower_mass_kg
    ):
        errors.append("Class lower mass override must be > 0.")
    if assumptions.override_upper_mass_kg is not None and not _is_finite_pos(
        assumptions.override_upper_mass_kg
    ):
        errors.append("Class upper mass override must be > 0.")
    if (
        assumptions.override_lower_mass_kg is not None
        and assumptions.override_upper_mass_kg is not None
        and assumptions.override_lower_mass_kg > assumptions.override_upper_mass_kg
    ):
        errors.append("Class lower mass override cannot exceed upper mass override.")
    if assumptions.override_power_limit_w is not None and not _is_finite_pos(
        assumptions.override_power_limit_w
    ):
        errors.append("Class power limit override must be > 0.")
    if assumptions.override_volume_limit_l is not None and not _is_finite_pos(
        assumptions.override_volume_limit_l
    ):
        errors.append("Class volume limit override must be > 0.")

    return errors


def _evaluate_single_variant(
    v: PropulsionVariant,
    class_spec: ClassSpec,
    payload_kg: float,
    onboard_dv_mps: float,
    mission_window_days: float,
    assumptions: ScreeningAssumptions,
    eff_lower_mass: float,
    eff_upper_mass: float | None,
    eff_power_limit: float | None,
    eff_volume_limit: float | None,
) -> VariantEvaluation:
    g0 = assumptions.g0
    duty = assumptions.duty_fraction
    design_dv = onboard_dv_mps * assumptions.dv_multiplier
    b = class_spec.non_prop_bus_fraction

    # Practical class minimum mass (C5 uses lower + 0.001 kg for parity with Axis 4)
    practical_min_m = eff_lower_mass + (0.001 if class_spec.code == "C5" else 0.0)

    # Col AD: total power = firing + idle
    total_power_w: float | None = None
    if v.firing_power_w is not None and v.idle_power_w is not None:
        total_power_w = v.firing_power_w + v.idle_power_w

    # Col V: propulsion-attributed additional power-system mass (kg), separated into
    # dynamic Solar Array mass + area AND dynamic Propulsion Battery mass
    prop_array_mass_kg: float | None = None
    prop_array_area_m2: float | None = None
    prop_battery_mass_kg: float | None = None
    power_addon_kg: float | None = None
    if v.firing_power_w is not None and v.idle_power_w is not None:
        avg_prop_power_w = duty * v.firing_power_w + v.idle_power_w
        prop_array_mass_kg = avg_prop_power_w / assumptions.array_w_per_kg
        prop_array_area_m2 = avg_prop_power_w / assumptions.array_w_per_m2
        prop_battery_mass_kg = (v.firing_power_w * assumptions.battery_hours) / (
            assumptions.battery_wh_per_kg * assumptions.prop_batt_dod
        )
        power_addon_kg = prop_array_mass_kg + prop_battery_mass_kg

    # Separate Payload / Bus Battery mass (0.0 kg when bundled inside Axis-3 bus fraction b)
    pay_batt_kg = float(compute_payload_battery_budget(assumptions)["mass_kg"])

    # Col Q, R, S, T, U, W, X, Y, Z, AA, AB, AC
    mass_ratio: float | None = None
    prop_frac: float | None = None
    mass_denom: float | None = None
    sat_wet_kg: float | None = None
    sat_dry_kg: float | None = None
    prop_kg: float | None = None
    fixed_prop_dry_kg: float | None = v.alpha_kg
    tank_mass_kg: float | None = None
    prop_dry_kg: float | None = None
    prop_wet_kg: float | None = None
    delivered_imp_ns: float | None = None
    imp_per_wet: float | None = None
    t_per_wet: float | None = None
    t_per_dry: float | None = None
    sc_tw_wet: float | None = None
    prop_tw_wet: float | None = None
    prop_tw_dry: float | None = None
    elapsed_days: float | None = None
    active_days: float | None = None
    unalloc_res_kg: float | None = None

    if not v.is_propellantless and _is_finite_pos(v.isp_s):
        exponent = design_dv / (v.isp_s * g0)  # type: ignore[operator]
        if exponent < 700.0:  # Prevent overflow while catching impossible mass ratios
            mass_ratio = math.exp(exponent)
            prop_frac = 1.0 - (1.0 / mass_ratio)
        else:
            mass_ratio = float("inf")
            prop_frac = 1.0

        if v.beta_kg_per_kg is not None and prop_frac is not None:
            mass_denom = 1.0 - b - prop_frac * (1.0 + v.beta_kg_per_kg)

        if (
            mass_denom is not None
            and mass_denom > 0.0
            and v.alpha_kg is not None
            and power_addon_kg is not None
        ):
            closed_m = (payload_kg + pay_batt_kg + v.alpha_kg + power_addon_kg) / mass_denom
            sat_wet_kg = max(closed_m, practical_min_m)
            prop_kg = sat_wet_kg * prop_frac  # type: ignore[operator]
            sat_dry_kg = sat_wet_kg - prop_kg
            tank_mass_kg = v.beta_kg_per_kg * prop_kg  # type: ignore[operator]
            prop_dry_kg = v.alpha_kg + tank_mass_kg + power_addon_kg  # alpha + beta*m_p + array + prop_batt
            prop_wet_kg = prop_dry_kg + prop_kg
            delivered_imp_ns = prop_kg * v.isp_s * g0  # type: ignore[operator]
            if prop_wet_kg > 0.0:
                imp_per_wet = delivered_imp_ns / prop_wet_kg
            if _is_finite_pos(v.thrust_per_head_n):
                if sat_wet_kg > 0.0:
                    sc_tw_wet = v.thrust_per_head_n / (sat_wet_kg * g0)  # type: ignore[operator]
                if prop_wet_kg > 0.0:
                    t_per_wet = v.thrust_per_head_n / prop_wet_kg  # type: ignore[operator]
                    prop_tw_wet = t_per_wet / g0
                if prop_dry_kg > 0.0:
                    t_per_dry = v.thrust_per_head_n / prop_dry_kg  # type: ignore[operator]
                    prop_tw_dry = t_per_dry / g0
                elapsed_days = delivered_imp_ns / (v.thrust_per_head_n * 86400.0 * duty)  # type: ignore[operator]
                active_days = elapsed_days * duty
            # Actual residual mass = M*(1 - b) - prop_wet_kg
            actual_residual = sat_wet_kg * (1.0 - b) - prop_wet_kg
            unalloc_res_kg = max(0.0, actual_residual - payload_kg - pay_batt_kg)

    # ── 8 Independent Screening Gates (exact Axis-4 Cols AF..AM) ──────────
    reasons: dict[str, str] = {}

    # 1. Mass Gate (Col AF)
    if v.is_propellantless:
        g_mass: GateState = "UNKNOWN"
        reasons["mass"] = "Propellantless concept (rocket-equation mass closure does not apply)"
    elif (
        v.isp_s is None
        or v.alpha_kg is None
        or v.beta_kg_per_kg is None
        or mass_denom is None
    ):
        g_mass = "UNKNOWN"
        reasons["mass"] = "Missing required mass-closure inputs (Isp, alpha, or beta)"
    elif mass_denom <= 0.0:
        g_mass = "FAIL"
        reasons["mass"] = f"Non-positive mass closure denominator ({mass_denom:.4f} <= 0)"
    elif sat_wet_kg is None:
        g_mass = "UNKNOWN"
        reasons["mass"] = "Unable to compute closed spacecraft mass (missing power inputs)"
    elif eff_upper_mass is not None and sat_wet_kg > eff_upper_mass:
        g_mass = "FAIL"
        reasons["mass"] = (
            f"Closed wet mass {sat_wet_kg:.2f} kg exceeds {class_spec.code} cap ({eff_upper_mass:.0f} kg)"
        )
    else:
        g_mass = "PASS"
        cap_txt = f"<= {eff_upper_mass:.0f} kg" if eff_upper_mass is not None else "no upper cap"
        reasons["mass"] = f"Closed wet mass {sat_wet_kg:.2f} kg ({cap_txt})"

    # 2. Time Gate (Col AG)
    if elapsed_days is None or not _is_finite_pos(v.thrust_per_head_n):
        g_time: GateState = "UNKNOWN"
        reasons["time"] = "Elapsed burn time unavailable (no valid closure or thrust)"
    elif elapsed_days <= mission_window_days:
        g_time = "PASS"
        reasons["time"] = f"{elapsed_days:.2f} d <= {mission_window_days:.0f} d window (1 head)"
    elif v.is_explicit_single_head:
        g_time = "FAIL"
        reasons["time"] = (
            f"{elapsed_days:.2f} d > {mission_window_days:.0f} d window (explicit single-head unit)"
        )
    else:
        g_time = "UNKNOWN"
        reasons["time"] = (
            f"1-head burn {elapsed_days:.2f} d > {mission_window_days:.0f} d window, "
            "but source indicates multiple heads (not auto-scaled)"
        )

    # 3. Power Gate (Col AH)
    if total_power_w is None or eff_power_limit is None:
        g_power: GateState = "UNKNOWN"
        reasons["power"] = "Missing power demand or class power ceiling"
    elif total_power_w <= eff_power_limit:
        g_power = "PASS"
        reasons["power"] = f"{total_power_w:.2f} W <= {eff_power_limit:.0f} W {class_spec.code} ceiling"
    else:
        g_power = "FAIL"
        reasons["power"] = f"{total_power_w:.2f} W > {eff_power_limit:.0f} W {class_spec.code} ceiling"

    # 4. Impulse Capacity Gate (Col AI) — with >25% internal consistency rule (Defect #4)
    impulse_inconsistent = False
    if (
        delivered_imp_ns is None
        or not _is_finite_pos(v.rated_impulse_ns)
        or not _is_finite_pos(v.max_prop_load_kg)
        or not _is_finite_pos(v.isp_s)
    ):
        g_impulse: GateState = "UNKNOWN"
        reasons["impulse"] = "Missing mission impulse, rated impulse, or max load"
    else:
        implied_imp = v.max_prop_load_kg * v.isp_s * g0  # type: ignore[operator]
        rel_diff = abs(v.rated_impulse_ns - implied_imp) / max(v.rated_impulse_ns, implied_imp)  # type: ignore[arg-type,operator]
        if rel_diff > 0.25:
            impulse_inconsistent = True
            g_impulse = "UNKNOWN"
            reasons["impulse"] = (
                f"Source conflict ({rel_diff*100:.0f}% > 25%): rated {v.rated_impulse_ns:.0f} N-s "
                f"vs max_load*Isp*g0 = {implied_imp:.0f} N-s"
            )
        elif delivered_imp_ns <= v.rated_impulse_ns:  # type: ignore[operator]
            g_impulse = "PASS"
            reasons["impulse"] = f"{delivered_imp_ns:.0f} N-s <= {v.rated_impulse_ns:.0f} N-s rated"
        else:
            g_impulse = "FAIL"
            reasons["impulse"] = f"{delivered_imp_ns:.0f} N-s > {v.rated_impulse_ns:.0f} N-s rated"

    # 5. Max Propellant Load Gate (Col AJ) — resolving Defect #2
    if prop_kg is None or v.max_prop_load_kg is None:
        g_load: GateState = "UNKNOWN"
        reasons["load"] = "Missing propellant demand or per-unit max load"
    elif prop_kg <= v.max_prop_load_kg:
        g_load = "PASS"
        reasons["load"] = f"{prop_kg:.4f} kg <= {v.max_prop_load_kg:.3f} kg max load"
    else:
        g_load = "FAIL"
        reasons["load"] = f"{prop_kg:.4f} kg > {v.max_prop_load_kg:.3f} kg max load"

    # 6. Lifetime Throughput Gate (Col AK)
    if prop_kg is None or v.lifetime_throughput_kg is None:
        g_life: GateState = "UNKNOWN"
        reasons["lifetime"] = "Missing propellant demand or lifetime throughput rating"
    elif prop_kg <= v.lifetime_throughput_kg:
        g_life = "PASS"
        reasons["lifetime"] = f"{prop_kg:.4f} kg <= {v.lifetime_throughput_kg:.3f} kg lifetime"
    else:
        g_life = "FAIL"
        reasons["lifetime"] = f"{prop_kg:.4f} kg > {v.lifetime_throughput_kg:.3f} kg lifetime"

    # 7. Volume Gate (Col AL) — resolving Defect #5
    if (
        v.system_volume_l is not None
        and eff_volume_limit is not None
        and v.system_volume_l > eff_volume_limit
    ):
        g_vol: GateState = "FAIL"
        reasons["volume"] = (
            f"System envelope {v.system_volume_l:.2f} L exceeds whole-S/C cap {eff_volume_limit:.2f} L"
        )
    else:
        g_vol = "UNKNOWN"
        if v.system_volume_l is not None and eff_volume_limit is not None:
            reasons["volume"] = (
                f"{v.system_volume_l:.2f} L <= {eff_volume_limit:.2f} L whole-S/C cap, "
                "but allocated propulsion bay fit not verified"
            )
        else:
            reasons["volume"] = "Allocated propulsion bay volume and packaging not verified"

    # 8. Operations Gate (Col AM) — always UNKNOWN pending manual engineering review
    g_ops: GateState = "UNKNOWN"
    if v.is_propellantless:
        reasons["operations"] = "Propellantless concept requires dedicated orbital/attitude physics"
    elif v.is_single_burn_solid:
        reasons["operations"] = "Single-burn solid motor; restart/sequencing compatibility not verified"
    else:
        reasons["operations"] = "Single-burn duration, cycle count, and manoeuvre sequence not verified"

    gates = GateAudit(
        mass=g_mass,
        time=g_time,
        power=g_power,
        impulse=g_impulse,
        load=g_load,
        lifetime=g_life,
        volume=g_vol,
        operations=g_ops,
        reasons=reasons,
    )

    # Combined Status (Col AN) — resolving Defect #3 (always explicitly assigned)
    if gates.fail_gates():
        status: OverallStatus = "FAIL"
    elif (
        v.is_propellantless
        or sat_wet_kg is None
        or v.isp_s is None
        or imp_per_wet is None
        or t_per_wet is None
    ):
        status = "UNKNOWN"
    else:
        status = "CONDITIONAL"

    # Summary note (Col AQ)
    if v.is_propellantless:
        note = "Propellantless: different physical model"
    elif v.is_single_burn_solid:
        note = "Single burn; manoeuvre sequence needs review"
    elif g_impulse == "UNKNOWN":
        note = "Impulse capacity or source consistency needs review"
    else:
        note = "Fit / operations and single-burn duration not verified"

    return VariantEvaluation(
        variant=v,
        onboard_dv_mps=onboard_dv_mps,
        design_dv_mps=design_dv,
        bus_fraction_b=b,
        mass_ratio=mass_ratio,
        propellant_fraction=prop_frac,
        mass_denominator=mass_denom,
        satellite_wet_kg=sat_wet_kg,
        propellant_kg=prop_kg,
        power_addon_kg=power_addon_kg,
        propulsion_dry_kg=prop_dry_kg,
        propulsion_wet_kg=prop_wet_kg,
        delivered_impulse_ns=delivered_imp_ns,
        impulse_per_wet_ns_kg=imp_per_wet,
        thrust_per_wet_n_kg=t_per_wet,
        thrust_per_dry_n_kg=t_per_dry,
        elapsed_burn_days=elapsed_days,
        active_burn_days=active_days,
        total_power_w=total_power_w,
        unallocated_residual_kg=unalloc_res_kg,
        gates=gates,
        status=status,
        impulse_inconsistent=impulse_inconsistent,
        note=note,
        fixed_prop_dry_kg=fixed_prop_dry_kg,
        tank_mass_kg=tank_mass_kg,
        prop_array_mass_kg=prop_array_mass_kg,
        prop_array_area_m2=prop_array_area_m2,
        prop_battery_mass_kg=prop_battery_mass_kg,
        payload_battery_mass_kg=pay_batt_kg,
        satellite_dry_kg=sat_dry_kg,
        sc_tw_wet=sc_tw_wet,
        prop_tw_wet=prop_tw_wet,
        prop_tw_dry=prop_tw_dry,
    )


def _sort_key(ev: VariantEvaluation, sort_by: SortMode) -> tuple:
    """
    Deterministic lexicographic key for family winner selection and global ranking.
    Lower tuple sorts FIRST (rank 1).
    """
    isp = ev.variant.isp_s if ev.variant.isp_s is not None else -1.0
    imp_w = ev.impulse_per_wet_ns_kg if ev.impulse_per_wet_ns_kg is not None else -1.0
    t_w = ev.thrust_per_wet_n_kg if ev.thrust_per_wet_n_kg is not None else -1.0
    m_wet = ev.satellite_wet_kg if ev.satellite_wet_kg is not None else float("inf")
    t_days = ev.elapsed_burn_days if ev.elapsed_burn_days is not None else float("inf")
    name = ev.variant.variant_name

    if sort_by == "isp":
        # Exact Axis-4 Col AO / AP ordering: Isp DESC, impulse/wet DESC, T/wet DESC, name ASC
        return (-isp, -imp_w, -t_w, name)
    if sort_by == "wet_mass":
        return (m_wet, -isp, -imp_w, name)
    if sort_by == "time":
        return (t_days, -isp, m_wet, name)
    raise ValueError(f"Unsupported sort_by mode: {sort_by!r}")


def _rank_conditional(
    evals: list[VariantEvaluation], sort_by: SortMode
) -> tuple[set[str], dict[str, int]]:
    """Return (family_winner_names, rank_by_variant_name) for a given sort_by mode."""
    by_family: dict[int, list[VariantEvaluation]] = {}
    for ev in evals:
        if ev.status == "CONDITIONAL":
            by_family.setdefault(ev.variant.family_num, []).append(ev)

    winners: list[VariantEvaluation] = []
    for fam_list in by_family.values():
        fam_list_sorted = sorted(fam_list, key=lambda e: _sort_key(e, sort_by))
        winners.append(fam_list_sorted[0])

    winners_sorted = sorted(winners, key=lambda e: _sort_key(e, sort_by))
    winner_names = {e.variant.variant_name for e in winners_sorted}
    ranks = {e.variant.variant_name: idx + 1 for idx, e in enumerate(winners_sorted)}
    return winner_names, ranks


def evaluate_all_variants(
    db: PropulsionDatabase,
    class_code: str,
    payload_kg: float,
    onboard_dv_mps: float,
    mission_window_days: float,
    mission_label: str = "Custom",
    assumptions: ScreeningAssumptions | None = None,
    sort_by: SortMode = "isp",
    per_variant_dv_overrides: dict[str, float] | None = None,
) -> ScreeningResult:
    """
    Screen all 40 variants in the database and return ranked family winners + full audit table.

    Parameters
    ----------
    per_variant_dv_overrides : optional dict mapping `variant_name` -> effective onboard delta-v
        (used when low-thrust spiral gravity loss or Basilisk simulated delta-v differs by engine).
    """
    eff_assumptions = assumptions or ScreeningAssumptions()
    errors = validate_inputs(
        db=db,
        class_code=class_code,
        payload_kg=payload_kg,
        onboard_dv_mps=onboard_dv_mps,
        mission_window_days=mission_window_days,
        assumptions=eff_assumptions,
        sort_by=sort_by,
    )
    if errors:
        raise ValueError("Invalid screening inputs: " + " | ".join(errors))

    class_spec = db.classes[class_code]
    eff_lower = (
        eff_assumptions.override_lower_mass_kg
        if eff_assumptions.override_lower_mass_kg is not None
        else class_spec.lower_mass_kg
    )
    eff_upper = (
        eff_assumptions.override_upper_mass_kg
        if eff_assumptions.override_upper_mass_kg is not None
        else class_spec.upper_mass_kg
    )
    eff_power = (
        eff_assumptions.override_power_limit_w
        if eff_assumptions.override_power_limit_w is not None
        else class_spec.power_limit_w
    )
    eff_vol = (
        eff_assumptions.override_volume_limit_l
        if eff_assumptions.override_volume_limit_l is not None
        else class_spec.volume_limit_l
    )

    raw_evals: list[VariantEvaluation] = []
    overrides = per_variant_dv_overrides or {}
    for v in db.variants:
        v_dv = overrides.get(v.variant_name, onboard_dv_mps)
        raw_evals.append(
            _evaluate_single_variant(
                v=v,
                class_spec=class_spec,
                payload_kg=payload_kg,
                onboard_dv_mps=v_dv,
                mission_window_days=mission_window_days,
                assumptions=eff_assumptions,
                eff_lower_mass=eff_lower,
                eff_upper_mass=eff_upper,
                eff_power_limit=eff_power,
                eff_volume_limit=eff_vol,
            )
        )

    # Always compute Axis-4 Isp-first rank for reference alongside the active sort_by
    _, isp_ranks = _rank_conditional(raw_evals, "isp")
    winner_names, active_ranks = _rank_conditional(raw_evals, sort_by)

    final_evals: list[VariantEvaluation] = []
    for ev in raw_evals:
        name = ev.variant.variant_name
        final_evals.append(
            replace(
                ev,
                is_family_winner=(name in winner_names),
                rank=active_ranks.get(name),
                axis4_isp_rank=isp_ranks.get(name),
            )
        )

    winners_ordered = sorted(
        [e for e in final_evals if e.rank is not None],
        key=lambda e: e.rank,  # type: ignore[arg-type]
    )
    propellantless = [e for e in final_evals if e.variant.is_propellantless]

    cond_variants = sum(1 for e in final_evals if e.status == "CONDITIONAL")
    fail_count = sum(1 for e in final_evals if e.status == "FAIL")
    unknown_count = sum(1 for e in final_evals if e.status == "UNKNOWN")

    return ScreeningResult(
        class_spec=class_spec,
        mission_label=mission_label,
        payload_kg=payload_kg,
        onboard_dv_mps=onboard_dv_mps,
        design_dv_mps=onboard_dv_mps * eff_assumptions.dv_multiplier,
        mission_window_days=mission_window_days,
        assumptions=eff_assumptions,
        sort_by=sort_by,
        effective_lower_mass_kg=eff_lower,
        effective_upper_mass_kg=eff_upper,
        effective_power_limit_w=eff_power,
        effective_volume_limit_l=eff_vol,
        all_evaluations=tuple(final_evals),
        shortlist_top5=tuple(winners_ordered[:5]),
        all_family_winners=tuple(winners_ordered),
        propellantless_evaluations=tuple(propellantless),
        conditional_family_count=len(winners_ordered),
        conditional_variant_count=cond_variants,
        fail_count=fail_count,
        unknown_count=unknown_count,
    )
