"""
Sprint 2: Dynamic Orbital Mechanics, Mission Budgets & Per-Candidate Transfer Technique Engine.

Unifies the closed-form astrodynamics from `scenarios/missionBudget.py` and `scenarios/missionDv.py`
with the audited Axis-4 propulsion screening engine (`engine/screening.py`).

Capabilities:
  1. Scenario presets matching all 5 Basilisk scenarios (S1-S5) and all 9 Axis-1 benchmark missions.
  2. Arbitrary custom orbit-to-orbit transfers (perigee/apogee altitudes, inclinations, LV delivery
     split, LEO/MEO/GEO station keeping, and auto/deorbit/graveyard/none disposal).
  3. Exact closed-form strategy comparison:
       - Separate raise + plane change
       - All plane change at apogee
       - Optimal perigee/apogee split Hohmann (golden-section search, matching missionDv.py)
       - 3-burn Bi-Elliptic transfer (auto-detected when r2/r1 > 11.94)
       - Continuous low-thrust Edelbaum spiral (exact inclination + orbit-raise integral)
  4. Per-candidate trajectory & maneuver classification for all 40 Axis-2 variants:
       - Transfer technique label (e.g., '2-Burn Hohmann', 'Node-Gated Combined Hohmann',
         'Multi-Burn Perigee Kicks', 'Continuous Low-Thrust Spiral (Edelbaum)', 'PWM LEO Drag SK',
         'Node-Gated NSSK + Apsidal EWSK', 'Single-Burn Solid Kick')
       - Exact discrete burn count OR exact closed-form spiral revolution count (N_rev)
       - Active firing time vs. calendar elapsed time (including coast arcs / transfer TOF)
       - Optional low-thrust spiral gravity-loss delta-v accounting
  5. Automated engineering trade-study commentary contrasting the Isp leader against the fastest
     and lightest surviving candidates.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

from .database import PropulsionDatabase, PropulsionVariant
from .kepler import (
    KeplerianOrbit,
    ManeuverPlanResult,
    execute_maneuver_plan,
    plane_dihedral_deg,
)
from .screening import (
    ScreeningAssumptions,
    ScreeningResult,
    SortMode,
    VariantEvaluation,
    evaluate_all_variants,
)

# ── Physical Constants (bit-identical to scenarios/missionBudget.py) ─────────
MU_EARTH = 3.986004418e14  # m^3/s^2
R_EARTH = 6378137.0  # m
G0 = 9.80665  # m/s^2
R_MOON = 3.844e8  # m
MU_MOON = 4.9048695e12  # m^3/s^2
R_MOON_BODY = 1737.4e3  # m
MU_MARS = 4.282837e13  # m^3/s^2
R_MARS_BODY = 3.3962e6  # m
ALT_GEO_KM = 35786.0
R_GEO = R_EARTH + ALT_GEO_KM * 1e3
R_DEORBIT = R_EARTH + 80e3
GRAVEYARD_OFFSET = 300e3

# Measured Basilisk LEO drag SK rates (50 kg, 0.05 m^2, Cd 2.2) from scenarioFEEPStationKeeping.py
LEO_SK_MEASURED = (
    (400.0, 6.13),
    (500.0, 1.21),
    (600.0, 0.30),
    (700.0, 0.08),
    (800.0, 0.03),
)
GEO_NSSK_RATE = 45.72  # m/s/yr (measured S5)
GEO_EWSK_RATE = 4.47  # m/s/yr (measured S5)
GEO_SK_RATE = GEO_NSSK_RATE + GEO_EWSK_RATE  # 50.19 m/s/yr
MEO_SK_RATE = 31.93  # m/s/yr (measured S5 at 20,200 km)

CIRCULAR_ALT_TOL_KM = 1.0   # |ha - hp| <= 1 km treated as circular in analytic solver
CIRCULAR_ECC_TOL = 0.001    # Circularity tolerance (e < 0.001) reported for engine & Basilisk

MissionMode = Literal["preset", "custom", "planner"]
LVDeliveryMode = Literal["onboard_full", "partial_lv", "lv_to_target", "lv_to_gto"]
OrbitShape = Literal["circular", "elliptical"]
StationKeepingMode = Literal["none", "auto", "leo_drag", "geo_nssk_ewsk", "meo_lunisolar"]
DisposalMode = Literal["auto", "deorbit", "graveyard", "none"]
ProvenanceTag = Literal["ANALYTIC", "BASILISK_BENCHMARK", "SIMULATED", "LIT"]


@dataclass(frozen=True)
class PresetDefinition:
    """Metadata and default parameters for a selectable mission preset."""

    key: str
    group: Literal["basilisk_scenario", "axis1_benchmark"]
    label: str
    short_description: str
    basilisk_scenario_id: str | None  # "S1", "S2", "S3", "S4", "S5", or None
    hp1_km: float
    ha1_km: float
    inc1_deg: float
    hp2_km: float
    ha2_km: float
    inc2_deg: float
    lv_delivery: LVDeliveryMode
    sk_mode: StationKeepingMode
    mission_years: float
    disposal: DisposalMode
    default_window_days: float
    default_lv_dv_pct: float = 0.0  # LV share of transfer delta-v (%) when lv_delivery == "partial_lv"
    axis1_mission_key: str | None = None  # Links to v6 workbook Axis 1 for strict parity
    deep_space_type: Literal["none", "lunar", "lagrange", "trail_lead", "mars", "escape"] = "none"


# Complete catalogue of pre-coded Basilisk scenarios + all 9 Axis-1 benchmark missions
PRESETS: dict[str, PresetDefinition] = {
    # ── 5 Basilisk Scenarios (S1-S5) ──────────────────────────────────────
    "S1_LEO_SK": PresetDefinition(
        key="S1_LEO_SK",
        group="basilisk_scenario",
        label="S1 — LEO Drag Station Keeping & De-orbit (400 km)",
        short_description="Hold circular LEO against atmospheric drag (Basilisk S1) + de-orbit to 80 km.",
        basilisk_scenario_id="S1",
        hp1_km=400.0,
        ha1_km=400.0,
        inc1_deg=51.6,
        hp2_km=400.0,
        ha2_km=400.0,
        inc2_deg=51.6,
        lv_delivery="lv_to_target",
        sk_mode="leo_drag",
        mission_years=5.0,
        disposal="deorbit",
        default_window_days=1825.0,
        default_lv_dv_pct=100.0,
    ),
    "S2_GTO_TO_GEO": PresetDefinition(
        key="S2_GTO_TO_GEO",
        group="basilisk_scenario",
        label="S2 — GTO to GEO Circularisation (250 × 35,786 km, 6°)",
        short_description="Apogee circularisation & plane removal from GTO to GEO (Basilisk S2).",
        basilisk_scenario_id="S2",
        hp1_km=250.0,
        ha1_km=35786.0,
        inc1_deg=6.0,
        hp2_km=35786.0,
        ha2_km=35786.0,
        inc2_deg=0.0,
        lv_delivery="onboard_full",
        sk_mode="none",
        mission_years=0.0,
        disposal="none",
        default_window_days=365.0,
    ),
    "S3_LUNAR": PresetDefinition(
        key="S3_LUNAR",
        group="basilisk_scenario",
        label="S3 — Earth to Moon Transfer (200 km LEO → 100 km LLO)",
        short_description="Trans-Lunar Injection (3,131 m/s) + Lunar Orbit Insertion (811 m/s) (Basilisk S3).",
        basilisk_scenario_id="S3",
        hp1_km=200.0,
        ha1_km=200.0,
        inc1_deg=28.5,
        hp2_km=384400.0 - R_EARTH / 1e3,
        ha2_km=384400.0 - R_EARTH / 1e3,
        inc2_deg=28.5,
        lv_delivery="lv_to_gto",  # LV performs TLI; spacecraft pays LOI (matches Axis-1 Lunar)
        sk_mode="none",
        mission_years=0.0,
        disposal="none",
        default_window_days=1.0,
        deep_space_type="lunar",
    ),
    "S4_ORBIT_RAISE": PresetDefinition(
        key="S4_ORBIT_RAISE",
        group="basilisk_scenario",
        label="S4 — Orbit Raise + Plane Change + Disposal (400 → 1,100 km)",
        short_description="General circular raise with optional inclination turn and end-of-life disposal (Basilisk S4).",
        basilisk_scenario_id="S4",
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
        default_window_days=400.0,
    ),
    "S5_GEO_SK": PresetDefinition(
        key="S5_GEO_SK",
        group="basilisk_scenario",
        label="S5 — GEO Station Keeping (NSSK + EWSK, 15 yr + Graveyard)",
        short_description="Lunisolar inclination drift (45.7 m/s/yr) + SRP eccentricity (4.5 m/s/yr) + graveyard (Basilisk S5).",
        basilisk_scenario_id="S5",
        hp1_km=35786.0,
        ha1_km=35786.0,
        inc1_deg=0.0,
        hp2_km=35786.0,
        ha2_km=35786.0,
        inc2_deg=0.0,
        lv_delivery="lv_to_target",
        sk_mode="geo_nssk_ewsk",
        mission_years=15.0,
        disposal="graveyard",
        default_window_days=5475.0,
        default_lv_dv_pct=100.0,
    ),
    # ── 9 Axis-1 Benchmark Missions (exact v6 workbook parity) ────────────
    "AXIS1_LEO": PresetDefinition(
        key="AXIS1_LEO",
        group="axis1_benchmark",
        label="Axis-1 Benchmark: LEO SK & De-orbit (800 km, 5 yr)",
        short_description="Workbook v6 benchmark — 199.5 m/s on-board, 1,825-day window.",
        basilisk_scenario_id="S1",
        hp1_km=800.0,
        ha1_km=800.0,
        inc1_deg=51.6,
        hp2_km=800.0,
        ha2_km=800.0,
        inc2_deg=51.6,
        lv_delivery="lv_to_target",
        sk_mode="leo_drag",
        mission_years=5.0,
        disposal="deorbit",
        default_window_days=1825.0,
        default_lv_dv_pct=100.0,
        axis1_mission_key="LEO",
    ),
    "AXIS1_MEO": PresetDefinition(
        key="AXIS1_MEO",
        group="axis1_benchmark",
        label="Axis-1 Benchmark: MEO / GNSS (20,200 km, 12 yr SK + Graveyard)",
        short_description="Workbook v6 benchmark — 404.8 m/s on-board (3,820.7 m/s total), 4,380-day window.",
        basilisk_scenario_id="S4",
        hp1_km=400.0,
        ha1_km=400.0,
        inc1_deg=55.0,
        hp2_km=20200.0,
        ha2_km=20200.0,
        inc2_deg=55.0,
        lv_delivery="lv_to_target",
        sk_mode="meo_lunisolar",
        mission_years=12.0,
        disposal="graveyard",
        default_window_days=4380.0,
        default_lv_dv_pct=100.0,
        axis1_mission_key="MEO",
    ),
    "AXIS1_GEO": PresetDefinition(
        key="AXIS1_GEO",
        group="axis1_benchmark",
        label="Axis-1 Benchmark: GEO Raise from GTO + 15 yr SK",
        short_description="Workbook v6 benchmark — 2,600.0 m/s on-board (4,960.0 m/s total), 365-day window.",
        basilisk_scenario_id="S2",
        hp1_km=400.0,
        ha1_km=400.0,
        inc1_deg=28.5,
        hp2_km=35786.0,
        ha2_km=35786.0,
        inc2_deg=0.0,
        lv_delivery="partial_lv",
        sk_mode="geo_nssk_ewsk",
        mission_years=15.0,
        disposal="graveyard",
        default_window_days=365.0,
        default_lv_dv_pct=58.0,
        axis1_mission_key="GEO",
    ),
    "AXIS1_HEO": PresetDefinition(
        key="AXIS1_HEO",
        group="axis1_benchmark",
        label="Axis-1 Benchmark: HEO Molniya (400 × 40,000 km, 63.4°)",
        short_description="Workbook v6 benchmark — 120.0 m/s on-board (2,581.4 m/s total), 1,825-day window.",
        basilisk_scenario_id=None,
        hp1_km=400.0,
        ha1_km=400.0,
        inc1_deg=63.4,
        hp2_km=400.0,
        ha2_km=40000.0,
        inc2_deg=63.4,
        lv_delivery="lv_to_target",
        sk_mode="none",
        mission_years=10.0,
        disposal="none",
        default_window_days=1825.0,
        default_lv_dv_pct=100.0,
        axis1_mission_key="HEO",
    ),
    "AXIS1_LUNAR": PresetDefinition(
        key="AXIS1_LUNAR",
        group="axis1_benchmark",
        label="Axis-1 Benchmark: Lunar Capture (LOI into 100 km LLO)",
        short_description="Workbook v6 benchmark — 811.4 m/s on-board (3,942.7 m/s total), 1-day window.",
        basilisk_scenario_id="S3",
        hp1_km=200.0,
        ha1_km=200.0,
        inc1_deg=28.5,
        hp2_km=384400.0 - R_EARTH / 1e3,
        ha2_km=384400.0 - R_EARTH / 1e3,
        inc2_deg=28.5,
        lv_delivery="partial_lv",
        sk_mode="none",
        mission_years=0.0,
        disposal="none",
        default_window_days=1.0,
        default_lv_dv_pct=79.4,
        axis1_mission_key="Lunar",
        deep_space_type="lunar",
    ),
    "AXIS1_LAGRANGE": PresetDefinition(
        key="AXIS1_LAGRANGE",
        group="axis1_benchmark",
        label="Axis-1 Benchmark: Sun-Earth Lagrange L1/L2 Halo",
        short_description="Workbook v6 benchmark — 180.0 m/s on-board (3,374.3 m/s total), 1,825-day window.",
        basilisk_scenario_id=None,
        hp1_km=200.0,
        ha1_km=200.0,
        inc1_deg=28.5,
        hp2_km=1500000.0,
        ha2_km=1500000.0,
        inc2_deg=28.5,
        lv_delivery="partial_lv",
        sk_mode="none",
        mission_years=10.0,
        disposal="none",
        default_window_days=1825.0,
        default_lv_dv_pct=95.5,
        axis1_mission_key="Lagrange",
        deep_space_type="lagrange",
    ),
    "AXIS1_TRAIL_LEAD": PresetDefinition(
        key="AXIS1_TRAIL_LEAD",
        group="axis1_benchmark",
        label="Axis-1 Benchmark: Earth-Trailing / Leading Heliocentric",
        short_description="Workbook v6 benchmark — 120.0 m/s on-board (3,314.3 m/s total), 1,825-day window.",
        basilisk_scenario_id=None,
        hp1_km=200.0,
        ha1_km=200.0,
        inc1_deg=28.5,
        hp2_km=1500000.0,
        ha2_km=1500000.0,
        inc2_deg=28.5,
        lv_delivery="partial_lv",
        sk_mode="none",
        mission_years=10.0,
        disposal="none",
        default_window_days=1825.0,
        default_lv_dv_pct=97.3,
        axis1_mission_key="Trail/lead",
        deep_space_type="trail_lead",
    ),
    "AXIS1_PLANETARY": PresetDefinition(
        key="AXIS1_PLANETARY",
        group="axis1_benchmark",
        label="Axis-1 Benchmark: Planetary Transfer (Mars Capture)",
        short_description="Workbook v6 benchmark — 2,230.1 m/s on-board (5,799.3 m/s total), 1-day window.",
        basilisk_scenario_id=None,
        hp1_km=400.0,
        ha1_km=400.0,
        inc1_deg=28.5,
        hp2_km=400.0,
        ha2_km=400.0,
        inc2_deg=0.0,
        lv_delivery="partial_lv",
        sk_mode="none",
        mission_years=0.0,
        disposal="none",
        default_window_days=1.0,
        default_lv_dv_pct=61.5,
        axis1_mission_key="Planetary",
        deep_space_type="mars",
    ),
    "AXIS1_ESCAPE": PresetDefinition(
        key="AXIS1_ESCAPE",
        group="axis1_benchmark",
        label="Axis-1 Benchmark: Escape / Interplanetary (C3 = 0)",
        short_description="Workbook v6 benchmark — 120.0 m/s on-board (3,224.3 m/s total), 7-day window.",
        basilisk_scenario_id=None,
        hp1_km=200.0,
        ha1_km=200.0,
        inc1_deg=28.5,
        hp2_km=200.0,
        ha2_km=200.0,
        inc2_deg=28.5,
        lv_delivery="partial_lv",
        sk_mode="none",
        mission_years=0.0,
        disposal="none",
        default_window_days=7.0,
        default_lv_dv_pct=96.3,
        axis1_mission_key="Escape",
        deep_space_type="escape",
    ),
}


@dataclass(frozen=True)
class MissionSpec:
    """User-configured mission input specification."""

    mode: MissionMode = "preset"
    preset_key: str | None = "AXIS1_LEO"
    label: str = "LEO SK & De-orbit (800 km, 5 yr)"
    hp1_km: float = 800.0
    ha1_km: float = 800.0
    inc1_deg: float = 51.6
    hp2_km: float = 800.0
    ha2_km: float = 800.0
    inc2_deg: float = 51.6
    lv_delivery: LVDeliveryMode = "lv_to_target"
    lv_dv_pct: float = 50.0  # Used when lv_delivery == "partial_lv" (% of Transfer Δv supplied by LV)
    orbit1_shape: OrbitShape | None = None
    orbit2_shape: OrbitShape | None = None
    sk_mode: StationKeepingMode = "leo_drag"
    mission_years: float = 5.0
    disposal: DisposalMode = "deorbit"
    mission_window_days: float = 1825.0
    # Optional spacecraft area/mass scaling for LEO drag SK (default 0.05 m^2, Cd 2.2)
    drag_area_m2: float = 0.05
    cd: float = 2.2
    cr: float = 1.5
    # If True, charge low-thrust spiral engines their true spiral delta-v (gravity loss)
    apply_spiral_dv_penalty: bool = False
    # Deep-space selector for presets
    deep_space_type: Literal["none", "lunar", "lagrange", "trail_lead", "mars", "escape"] = "none"
    axis1_mission_key: str | None = None
    basilisk_scenario_id: str | None = None
    # V2 Full 6-Element Keplerian orientation angles (default 0.0 for exact V1 parity)
    raan1_deg: float = 0.0
    argp1_deg: float = 0.0
    nu1_deg: float = 0.0
    raan2_deg: float = 0.0
    argp2_deg: float = 0.0
    nu2_deg: float = 0.0
    # V2 MechJeb-style maneuver sequence (used when mode == "planner")
    maneuver_plan: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class ManeuverItem:
    """Single maneuver budget line item for Report Section 2."""

    code: str
    phase: str
    description: str
    dv_mps: float
    burns_impulsive: int
    paid_by: Literal["Spacecraft", "Launch Vehicle"]
    source: ProvenanceTag
    # Optional V2 detailed burn metadata (Table 2.1 + Basilisk 3D burn triggering)
    time_ref: str = ""
    dv_rtn_mps: tuple[float, float, float] | None = None
    post_orbit_summary: str = ""
    savings_vs_separate_mps: float = 0.0
    burn_pos_eci_km: tuple[float, float, float] | None = None
    dv_eci_mps: tuple[float, float, float] | None = None


@dataclass(frozen=True)
class StrategyOption:
    """One row of the Section 2 Transfer Strategy Comparison table."""

    name: str
    dv_mps: float
    burns: str
    transfer_tof_days: float | None
    delta_vs_optimal_pct: float
    is_optimal_impulsive: bool
    notes: str


@dataclass(frozen=True)
class LVHandoverOrbit:
    """
    Physical Option A energy-matched separation orbit delivered by the Launch Vehicle
    before spacecraft separation.
    """

    hp_km: float
    ha_km: float
    inc_deg: float
    ecc: float
    is_circular: bool
    lv_share_pct: float
    sat_share_pct: float
    lv_transfer_dv_mps: float
    sat_transfer_dv_mps: float
    regime_label: str
    burn_profile: str
    injection_c3_km2_s2: float | None = None


@dataclass(frozen=True)
class MissionAnalysis:
    """Complete astrodynamics analysis feeding Report Section 2."""

    spec: MissionSpec
    is_orbit_transfer: bool
    is_elliptic_start: bool
    is_elliptic_target: bool
    plane_change_deg: float
    radius_ratio: float
    # Core delta-v budget components
    transfer_dv_impulsive_mps: float
    transfer_dv_spiral_mps: float
    plane_change_penalty_mps: float
    opt_di1_deg: float
    opt_di2_deg: float
    sk_dv_per_year_mps: float
    sk_dv_total_mps: float
    disposal_dv_mps: float
    disposal_resolved: Literal["deorbit", "graveyard", "none"]
    total_mission_dv_mps: float
    lv_contribution_dv_mps: float
    onboard_dv_impulsive_mps: float
    onboard_dv_spiral_mps: float
    impulsive_tof_days: float
    # Structured tables
    maneuvers: tuple[ManeuverItem, ...]
    strategies: tuple[StrategyOption, ...]
    recommended_impulsive_strategy: str
    effective_lv_delivery: Literal["onboard_full", "partial_lv", "lv_to_target"] = "onboard_full"
    lv_share_pct: float = 0.0
    handover_orbit: LVHandoverOrbit | None = None
    notes: tuple[str, ...] = field(default_factory=tuple)
    # V2 Full 6-Element Keplerian states & MechJeb Maneuver Planner output
    initial_kepler: KeplerianOrbit | None = None
    final_kepler: KeplerianOrbit | None = None
    maneuver_plan_result: ManeuverPlanResult | None = None


@dataclass(frozen=True)
class CandidateTrajectoryPlan:
    """Per-variant transfer technique, burn/revolution count & timing metadata for Section 3."""

    variant_name: str
    regime: Literal["impulsive", "low_thrust", "station_keeping", "propellantless"]
    transfer_technique: str
    burns_or_revs_count: int | None
    burns_or_revs_unit: Literal["burns", "spiral revs", "SK cycles", "N/A"]
    burns_or_revs_display: str
    effective_onboard_dv_mps: float
    spiral_penalty_pct: float
    active_burn_days: float | None
    elapsed_mission_days: float | None  # Includes impulsive transfer TOF where applicable
    provenance: ProvenanceTag
    rationale: str


@dataclass(frozen=True)
class TradeStudyReport:
    """Unified output of MissionAnalysis + Audited Axis-4 Screening + Trajectory Plans."""

    mission: MissionAnalysis
    screening: ScreeningResult
    trajectory_plans: dict[str, CandidateTrajectoryPlan]  # keyed by variant_name
    trade_commentary: tuple[str, ...]
    provenance_mode: Literal["ANALYTIC", "HYBRID_BASILISK"] = "ANALYTIC"


# ── Closed-Form Two-Body Astrodynamics Helpers ───────────────────────────────


def circular_velocity(r_m: float) -> float:
    return math.sqrt(MU_EARTH / r_m)


def orbital_period_s(a_m: float) -> float:
    return 2.0 * math.pi * math.sqrt((a_m ** 3) / MU_EARTH)


def hohmann_dv(r1: float, r2: float) -> tuple[float, float]:
    """Two-burn coplanar Hohmann transfer between circular radii r1 and r2."""
    if abs(r1 - r2) < 1.0:
        return 0.0, 0.0
    a = 0.5 * (r1 + r2)
    dv1 = abs(math.sqrt(MU_EARTH * (2.0 / r1 - 1.0 / a)) - math.sqrt(MU_EARTH / r1))
    dv2 = abs(math.sqrt(MU_EARTH / r2) - math.sqrt(MU_EARTH * (2.0 / r2 - 1.0 / a)))
    return dv1, dv2


def plane_change_dv(v_mps: float, di_rad: float) -> float:
    return 2.0 * v_mps * math.sin(abs(di_rad) / 2.0)


def combined_hohmann_plane_change(r1: float, r2: float, di_rad: float) -> dict[str, float]:
    """
    Optimal node-gated two-burn Hohmann + inclination change (golden-section search).
    Identical algorithm to scenarios/missionBudget.py::combined_dv.
    """
    di = abs(di_rad)
    vc1, vc2 = circular_velocity(r1), circular_velocity(r2)
    if abs(r1 - r2) < 1.0:
        turn = plane_change_dv(vc1, di)
        return {
            "dv": turn,
            "dv1": turn,
            "dv2": 0.0,
            "di1": di,
            "di2": 0.0,
            "all_at_apogee": turn,
            "all_at_perigee": turn,
            "plane_at_target": turn,
            "raise_only": 0.0,
        }

    # Ensure r_lo <= r_hi for perigee/apogee convention; symmetric in cost
    r_lo, r_hi = (r1, r2) if r1 <= r2 else (r2, r1)
    vc_lo, vc_hi = circular_velocity(r_lo), circular_velocity(r_hi)
    a_t = 0.5 * (r_lo + r_hi)
    vp = math.sqrt(MU_EARTH * (2.0 / r_lo - 1.0 / a_t))
    va = math.sqrt(MU_EARTH * (2.0 / r_hi - 1.0 / a_t))

    def burn_pair(d_lo: float) -> tuple[float, float]:
        d_hi = di - d_lo
        b1 = math.sqrt(max(0.0, vc_lo ** 2 + vp ** 2 - 2.0 * vc_lo * vp * math.cos(d_lo)))
        b2 = math.sqrt(max(0.0, vc_hi ** 2 + va ** 2 - 2.0 * vc_hi * va * math.cos(d_hi)))
        return b1, b2

    if di == 0.0:
        b1, b2 = burn_pair(0.0)
        return {
            "dv": b1 + b2,
            "dv1": b1,
            "dv2": b2,
            "di1": 0.0,
            "di2": 0.0,
            "all_at_apogee": b1 + b2,
            "all_at_perigee": b1 + b2,
            "plane_at_target": 0.0,
            "raise_only": b1 + b2,
        }

    lo, hi = 0.0, di
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    for _ in range(200):
        m1 = hi - gr * (hi - lo)
        m2 = lo + gr * (hi - lo)
        if sum(burn_pair(m1)) < sum(burn_pair(m2)):
            hi = m2
        else:
            lo = m1
    d_lo = 0.5 * (lo + hi)
    b1, b2 = burn_pair(d_lo)
    raise_only = sum(hohmann_dv(r_lo, r_hi))
    return {
        "dv": b1 + b2,
        "dv1": b1 if r1 <= r2 else b2,
        "dv2": b2 if r1 <= r2 else b1,
        "di1": d_lo if r1 <= r2 else di - d_lo,
        "di2": (di - d_lo) if r1 <= r2 else d_lo,
        "all_at_apogee": sum(burn_pair(0.0)),
        "all_at_perigee": sum(burn_pair(di)),
        "plane_at_target": plane_change_dv(vc2, di),
        "raise_only": raise_only,
    }


def bielliptic_best(r1: float, r2: float, top_factor: float = 200.0) -> dict[str, float]:
    """Cheapest 3-burn coplanar bi-elliptic transfer r1 -> rb -> r2 (capped within Earth SOI)."""
    r_lo, r_hi = (r1, r2) if r1 <= r2 else (r2, r1)
    # Cap intermediate apoapsis at Earth's practical Hill sphere (~900,000 km) unless r_hi already exceeds it
    r_soi_cap = max(900_000_000.0, r_hi * 4.0)
    max_rb = min(top_factor * r_hi, r_soi_cap)
    best_dv = float("inf")
    best_rb = r_hi
    k = 1.0
    while True:
        rb = k * r_hi
        if rb > max_rb:
            rb = max_rb
        a1 = 0.5 * (r_lo + rb)
        a2 = 0.5 * (r_hi + rb)
        dv1 = abs(math.sqrt(MU_EARTH * (2.0 / r_lo - 1.0 / a1)) - math.sqrt(MU_EARTH / r_lo))
        dv2 = abs(
            math.sqrt(MU_EARTH * (2.0 / rb - 1.0 / a2))
            - math.sqrt(MU_EARTH * (2.0 / rb - 1.0 / a1))
        )
        dv3 = abs(math.sqrt(MU_EARTH / r_hi) - math.sqrt(MU_EARTH * (2.0 / r_hi - 1.0 / a2)))
        tot = dv1 + dv2 + dv3
        if tot < best_dv:
            best_dv = tot
            best_rb = rb
        if rb >= max_rb:
            break
        k *= 1.02
    tof_s = math.pi * (
        math.sqrt(((0.5 * (r_lo + best_rb)) ** 3) / MU_EARTH)
        + math.sqrt(((0.5 * (r_hi + best_rb)) ** 3) / MU_EARTH)
    )
    return {"dv": best_dv, "rb": best_rb, "tof_days": tof_s / 86400.0}


def edelbaum_spiral_dv(r1: float, r2: float, di_rad: float) -> float:
    """
    Exact Edelbaum low-thrust continuous spiral delta-v between circular orbits (r1, r2)
    with inclination change |di_rad|:
        dv = sqrt(v1^2 + v2^2 - 2 * v1 * v2 * cos((pi/2) * |di|))
    Reduces to |v1 - v2| when di = 0, matching scenarioOrbitRaise.py.
    """
    v1 = circular_velocity(r1)
    v2 = circular_velocity(r2)
    beta = min(math.pi, 0.5 * math.pi * abs(di_rad))
    return math.sqrt(max(0.0, v1 ** 2 + v2 ** 2 - 2.0 * v1 * v2 * math.cos(beta)))


def spiral_revolutions(r1: float, r2: float, thrust_time_s: float) -> int:
    """
    Closed-form number of orbital revolutions during a continuous low-thrust spiral
    between radii r1 and r2 over active thrusting duration `thrust_time_s`.

    Integrates dN/dt = 1 / T(v(t)) = v(t)^3 / (2*pi*mu) assuming linear speed drop
    between v1 and v2:
        N_rev = thrust_time_s * (v1^2 + v2^2) * (v1 + v2) / (8 * pi * mu)
    """
    if thrust_time_s <= 0.0:
        return 0
    v1 = circular_velocity(r1)
    v2 = circular_velocity(r2)
    n = thrust_time_s * (v1 ** 2 + v2 ** 2) * (v1 + v2) / (8.0 * math.pi * MU_EARTH)
    return max(1, int(round(n)))


def deorbit_dv(r_now: float, r_target: float = R_DEORBIT) -> float:
    if r_now <= r_target:
        return 0.0
    a = 0.5 * (r_now + r_target)
    return abs(math.sqrt(MU_EARTH / r_now) - math.sqrt(MU_EARTH * (2.0 / r_now - 1.0 / a)))


def graveyard_dv(r_now: float, offset: float = GRAVEYARD_OFFSET) -> float:
    dv1, dv2 = hohmann_dv(r_now, r_now + offset)
    return dv1 + dv2


def leo_sk_dv_per_year(
    alt_km: float,
    area_m2: float = 0.05,
    mass_ref_kg: float = 50.0,
    cd: float = 2.2,
) -> float:
    """
    Log-linear interpolation of measured Basilisk LEO drag SK rates (m/s/yr).
    Baseline is 50 kg, 0.05 m^2, Cd 2.2; scales linearly with (Cd*A/m)/(2.2*0.05/50).
    """
    xs = [a for a, _ in LEO_SK_MEASURED]
    ys = [math.log(v) for _, v in LEO_SK_MEASURED]
    if alt_km <= xs[0]:
        i = 0
    elif alt_km >= xs[-1]:
        i = len(xs) - 2
    else:
        i = max(j for j in range(len(xs) - 1) if xs[j] <= alt_km)
    t = (alt_km - xs[i]) / (xs[i + 1] - xs[i])
    base_rate = math.exp(ys[i] + t * (ys[i + 1] - ys[i]))
    # Clamp extreme altitudes cleanly
    if alt_km > 1500.0:
        return 0.0
    scale = (cd * area_m2 / mass_ref_kg) / (2.2 * 0.05 / 50.0)
    return base_rate * scale


def escape_dv(alt_km: float = 200.0) -> float:
    r = R_EARTH + alt_km * 1e3
    return math.sqrt(2.0 * MU_EARTH / r) - math.sqrt(MU_EARTH / r)


def tli_dv(alt_km: float = 200.0) -> float:
    r1 = R_EARTH + alt_km * 1e3
    a_t = 0.5 * (r1 + R_MOON)
    return abs(math.sqrt(MU_EARTH * (2.0 / r1 - 1.0 / a_t)) - math.sqrt(MU_EARTH / r1))


def lunar_capture_dv(v_inf: float = 800.0, alt_llo_km: float = 100.0) -> float:
    rp = R_MOON_BODY + alt_llo_km * 1e3
    v_hyp = math.sqrt(v_inf ** 2 + 2.0 * MU_MOON / rp)
    v_circ = math.sqrt(MU_MOON / rp)
    return abs(v_hyp - v_circ)


def mars_transfer_dv(alt_leo_km: float = 400.0, alt_mars_km: float = 400.0) -> tuple[float, float]:
    r1 = R_EARTH + alt_leo_km * 1e3
    v_esc = math.sqrt(2.0 * MU_EARTH / r1)
    v_inf = 2945.0
    v_dep = math.sqrt(v_inf ** 2 + v_esc ** 2) - math.sqrt(MU_EARTH / r1)
    rp_m = R_MARS_BODY + alt_mars_km * 1e3
    v_cap = math.sqrt(v_inf ** 2 + 2.0 * MU_MARS / rp_m) - math.sqrt(MU_MARS / rp_m)
    return v_dep, v_cap


# ── Option A Physical Launch-Vehicle Handover / Separation Orbit Solver ──────


def compute_lv_handover_orbit(
    hp1_km: float,
    ha1_km: float,
    inc1_deg: float,
    hp2_km: float,
    ha2_km: float,
    inc2_deg: float,
    lv_share_pct: float,
    transfer_imp_mps: float,
    *,
    deep_space_type: str = "none",
    is_transfer: bool = True,
) -> LVHandoverOrbit:
    """
    Compute the physical Option A energy-matched separation orbit delivered by the
    Launch Vehicle when the LV supplies `lv_share_pct`% of the impulsive Transfer Δv.

    For Earth-orbit transfers:
      - 0%   -> Separation at Initial Orbit (hp1 x ha1, inc1)
      - 100% -> Direct injection into Target Orbit (hp2 x ha2, inc2)
      - 0 < p < 100:
          * Burn 1 phase (dv_lv <= dv1): LV burns at perigee (for raises) or apogee
            (for lowering), creating an intermediate sub-GTO / elliptical transfer orbit.
          * Burn 2 phase (dv_lv > dv1): LV completes Burn 1 and applies the remaining
            (dv_lv - dv1) at apogee (super-GTO / partial circularization).
          * Pure apogee circularization (GTO -> GEO): LV raises perigee partway at apogee.
          * Pure plane change: LV removes p% of inclination delta.
    """
    frac = max(0.0, min(1.0, lv_share_pct / 100.0))
    lv_pct = frac * 100.0
    sat_pct = 100.0 - lv_pct
    dv_lv = transfer_imp_mps * frac
    dv_sc = max(0.0, transfer_imp_mps - dv_lv)

    def _make(
        hp_k: float,
        ha_k: float,
        inc_d: float,
        regime: str,
        burn_prof: str,
        c3: float | None = None,
    ) -> LVHandoverOrbit:
        hp_c = max(120.0, min(hp_k, ha_k))
        ha_c = max(hp_c, ha_k)
        rp_m = R_EARTH + hp_c * 1e3
        ra_m = R_EARTH + ha_c * 1e3
        ecc = (ra_m - rp_m) / (ra_m + rp_m) if (ra_m + rp_m) > 0 else 0.0
        is_circ = (abs(ha_c - hp_c) <= CIRCULAR_ALT_TOL_KM) or (ecc < CIRCULAR_ECC_TOL)
        # Specific orbital energy C3 = -mu / a in km^2/s^2 for bound Earth orbits if not overridden
        if c3 is None:
            a_m = 0.5 * (rp_m + ra_m)
            c3 = -(MU_EARTH / a_m) / 1e6
        return LVHandoverOrbit(
            hp_km=hp_c,
            ha_km=ha_c,
            inc_deg=inc_d,
            ecc=ecc,
            is_circular=is_circ,
            lv_share_pct=lv_pct,
            sat_share_pct=sat_pct,
            lv_transfer_dv_mps=dv_lv,
            sat_transfer_dv_mps=dv_sc,
            regime_label=regime,
            burn_profile=burn_prof,
            injection_c3_km2_s2=c3,
        )

    if not is_transfer or transfer_imp_mps <= 1e-3:
        return _make(
            hp1_km,
            ha1_km,
            inc1_deg,
            "Direct Injection to Operational Orbit",
            "LV delivers spacecraft directly into operational orbit (no orbit transfer required).",
        )

    if frac <= 1e-6:
        return _make(
            hp1_km,
            ha1_km,
            inc1_deg,
            "Parking / Initial Orbit Insertion (0% Transfer by LV)",
            f"LV inserts spacecraft into initial orbit ({hp1_km:,.0f}×{ha1_km:,.0f} km, {inc1_deg:.1f}°); spacecraft performs 100% of transfer.",
        )

    if deep_space_type != "none":
        if frac >= 1.0 - 1e-6:
            return _make(
                hp2_km,
                ha2_km,
                inc2_deg,
                f"Direct Deep-Space Delivery ({deep_space_type.title()})",
                f"LV provides 100% of mission transfer Δv ({dv_lv:,.0f} m/s).",
                c3=0.0 if deep_space_type in ("escape", "lagrange", "trail_lead") else (8.67 if deep_space_type == "mars" else -2.0),
            )
        c3_val = (
            -2.0
            if deep_space_type == "lunar"
            else (8.67 if deep_space_type == "mars" else 0.0)
        )
        return _make(
            hp1_km,
            ha1_km,
            inc1_deg,
            f"Partial Deep-Space Injection ({lv_pct:.1f}% LV Transfer Share)",
            f"LV supplies {dv_lv:,.0f} m/s ({lv_pct:.1f}%) toward departure/injection; spacecraft performs remaining {dv_sc:,.0f} m/s ({sat_pct:.1f}%).",
            c3=c3_val * frac,
        )

    if frac >= 1.0 - 1e-6:
        return _make(
            hp2_km,
            ha2_km,
            inc2_deg,
            "Direct Injection to Target Orbit (100% Transfer by LV)",
            f"LV performs full orbit transfer ({dv_lv:,.0f} m/s) directly to target orbit ({hp2_km:,.0f}×{ha2_km:,.0f} km, {inc2_deg:.1f}°).",
        )

    # Earth-orbit partial transfer: Option A vis-viva energy-matched handover orbit
    rp1, ra1 = R_EARTH + hp1_km * 1e3, R_EARTH + ha1_km * 1e3
    rp2, ra2 = R_EARTH + hp2_km * 1e3, R_EARTH + ha2_km * 1e3
    a1, a2 = 0.5 * (rp1 + ra1), 0.5 * (rp2 + ra2)
    is_ell1 = abs(ra1 - rp1) > CIRCULAR_ALT_TOL_KM * 1e3
    is_ell2 = abs(ra2 - rp2) > CIRCULAR_ALT_TOL_KM * 1e3
    di_deg = abs(inc2_deg - inc1_deg)
    di_rad = math.radians(di_deg)
    s_inc = 1.0 if inc2_deg >= inc1_deg else -1.0

    # Case B: GTO -> GEO style apogee circularization
    if is_ell1 and not is_ell2 and abs(ra1 - ra2) < 5e5:
        va1 = math.sqrt(MU_EARTH * (2.0 / ra1 - 1.0 / a1))
        vc2 = circular_velocity(ra2)
        va_sep = va1 + frac * (vc2 - va1)
        inv_a = max(1e-12, 2.0 / ra1 - (va_sep ** 2) / MU_EARTH)
        a_sep = 1.0 / inv_a
        rp_sep = min(rp2, max(rp1, 2.0 * a_sep - ra1))
        hp_sep = (rp_sep - R_EARTH) / 1e3
        inc_sep = inc1_deg + s_inc * frac * di_deg
        return _make(
            hp_sep,
            ha1_km,
            inc_sep,
            f"Super-GTO / Partial Apogee Circularisation ({lv_pct:.0f}% LV)",
            f"LV applies {dv_lv:,.0f} m/s at apogee ({ha1_km:,.0f} km), raising perigee {hp1_km:,.0f}→{hp_sep:,.0f} km; spacecraft finishes circularisation ({dv_sc:,.0f} m/s).",
        )

    # Case C: Single-burn perigee apogee-raise (Circular -> Elliptic, e.g. LEO -> Molniya)
    if not is_ell1 and is_ell2 and abs(rp1 - rp2) < 5e5:
        vc1 = circular_velocity(rp1)
        vp2 = math.sqrt(MU_EARTH * (2.0 / rp2 - 1.0 / a2))
        vp_sep = vc1 + frac * (vp2 - vc1)
        inv_a = max(1e-12, 2.0 / rp1 - (vp_sep ** 2) / MU_EARTH)
        a_sep = 1.0 / inv_a
        ra_sep = min(ra2, max(rp1, 2.0 * a_sep - rp1))
        ha_sep = (ra_sep - R_EARTH) / 1e3
        inc_sep = inc1_deg + s_inc * frac * di_deg
        return _make(
            hp1_km,
            ha_sep,
            inc_sep,
            f"Intermediate Elliptical Handover ({lv_pct:.0f}% LV)",
            f"LV applies {dv_lv:,.0f} m/s at perigee ({hp1_km:,.0f} km), raising apogee to {ha_sep:,.0f} km; spacecraft completes apogee raise ({dv_sc:,.0f} m/s).",
        )

    # Case E: Pure plane change (same semi-major axis)
    if abs(a2 - a1) <= 1e3:
        inc_sep = inc1_deg + s_inc * frac * di_deg
        return _make(
            hp1_km,
            ha1_km,
            inc_sep,
            f"Partial Plane-Change Handover ({lv_pct:.0f}% LV)",
            f"LV removes {frac * di_deg:.2f}° of inclination ({dv_lv:,.0f} m/s); spacecraft removes remaining {(1.0 - frac) * di_deg:.2f}° ({dv_sc:,.0f} m/s).",
        )

    # Case A (Orbit Raise) or Case D (Orbit Lowering): 2-burn Hohmann + optimal plane split
    comb = combined_hohmann_plane_change(a1, a2, di_rad)
    dv1, dv2 = comb["dv1"], comb["dv2"]
    di1_deg = math.degrees(comb["di1"])
    di2_deg = math.degrees(comb["di2"])

    if a2 > a1:
        # Orbit raise: Burn 1 at perigee rp1 (raises apogee -> ra2), Burn 2 at apogee ra2 (raises perigee -> rp2)
        v_p1 = math.sqrt(MU_EARTH * (2.0 / rp1 - 1.0 / a1))
        a_xfer = 0.5 * (rp1 + ra2)
        v_pt = math.sqrt(MU_EARTH * (2.0 / rp1 - 1.0 / a_xfer))
        v_at = math.sqrt(MU_EARTH * (2.0 / ra2 - 1.0 / a_xfer))
        v_a2 = math.sqrt(MU_EARTH * (2.0 / ra2 - 1.0 / a2))

        if dv_lv <= dv1 + 1e-6:
            f1 = min(1.0, dv_lv / max(1e-6, dv1))
            v_p_sep = v_p1 + f1 * (v_pt - v_p1)
            inv_a = max(1e-12, 2.0 / rp1 - (v_p_sep ** 2) / MU_EARTH)
            a_sep = 1.0 / inv_a
            ra_sep = min(ra2, max(rp1, 2.0 * a_sep - rp1))
            ha_sep = (ra_sep - R_EARTH) / 1e3
            inc_sep = inc1_deg + s_inc * f1 * di1_deg
            lbl = (
                f"Transfer-Orbit (GTO-Equivalent) Handover ({lv_pct:.0f}% LV)"
                if f1 > 0.97
                else f"Sub-Transfer Elliptical Handover ({lv_pct:.0f}% LV)"
            )
            return _make(
                hp1_km,
                ha_sep,
                inc_sep,
                lbl,
                f"LV performs perigee boost ({dv_lv:,.0f} m/s) into {hp1_km:,.0f}×{ha_sep:,.0f} km ({inc_sep:.1f}°); spacecraft finishes transfer ({dv_sc:,.0f} m/s).",
            )
        else:
            f2 = min(1.0, (dv_lv - dv1) / max(1e-6, dv2))
            v_a_sep = v_at + f2 * (v_a2 - v_at)
            inv_a = max(1e-12, 2.0 / ra2 - (v_a_sep ** 2) / MU_EARTH)
            a_sep = 1.0 / inv_a
            rp_sep = min(rp2, max(rp1, 2.0 * a_sep - ra2))
            hp_sep = (rp_sep - R_EARTH) / 1e3
            inc_sep = inc1_deg + s_inc * (di1_deg + f2 * di2_deg)
            return _make(
                hp_sep,
                ha2_km,
                inc_sep,
                f"Super-Transfer / Partial Circularisation Handover ({lv_pct:.0f}% LV)",
                f"LV completes perigee raise + partial apogee burn ({dv_lv:,.0f} m/s) into {hp_sep:,.0f}×{ha2_km:,.0f} km ({inc_sep:.1f}°); spacecraft finishes circularisation ({dv_sc:,.0f} m/s).",
            )
    else:
        # Orbit lowering: Burn 1 retrograde at apogee ra1 (lowers perigee -> rp2), Burn 2 at perigee rp2
        v_a1 = math.sqrt(MU_EARTH * (2.0 / ra1 - 1.0 / a1))
        a_xfer = 0.5 * (rp2 + ra1)
        v_at = math.sqrt(MU_EARTH * (2.0 / ra1 - 1.0 / a_xfer))
        v_pt = math.sqrt(MU_EARTH * (2.0 / rp2 - 1.0 / a_xfer))
        v_p2 = math.sqrt(MU_EARTH * (2.0 / rp2 - 1.0 / a2))

        if dv_lv <= dv1 + 1e-6:
            f1 = min(1.0, dv_lv / max(1e-6, dv1))
            v_a_sep = v_a1 + f1 * (v_at - v_a1)
            inv_a = max(1e-12, 2.0 / ra1 - (v_a_sep ** 2) / MU_EARTH)
            a_sep = 1.0 / inv_a
            rp_sep = max(rp2, min(ra1, 2.0 * a_sep - ra1))
            hp_sep = (rp_sep - R_EARTH) / 1e3
            inc_sep = inc1_deg + s_inc * f1 * di1_deg
            return _make(
                hp_sep,
                ha1_km,
                inc_sep,
                f"Partial Lowering Handover ({lv_pct:.0f}% LV)",
                f"LV performs retrograde apogee burn ({dv_lv:,.0f} m/s) into {hp_sep:,.0f}×{ha1_km:,.0f} km; spacecraft finishes lowering ({dv_sc:,.0f} m/s).",
            )
        else:
            f2 = min(1.0, (dv_lv - dv1) / max(1e-6, dv2))
            v_p_sep = v_pt + f2 * (v_p2 - v_pt)
            inv_a = max(1e-12, 2.0 / rp2 - (v_p_sep ** 2) / MU_EARTH)
            a_sep = 1.0 / inv_a
            ra_sep = max(ra2, min(ra1, 2.0 * a_sep - rp2))
            ha_sep = (ra_sep - R_EARTH) / 1e3
            inc_sep = inc1_deg + s_inc * (di1_deg + f2 * di2_deg)
            return _make(
                hp2_km,
                ha_sep,
                inc_sep,
                f"Partial Lowering Circularisation Handover ({lv_pct:.0f}% LV)",
                f"LV lowers perigee and partially lowers apogee ({dv_lv:,.0f} m/s) to {hp2_km:,.0f}×{ha_sep:,.0f} km; spacecraft finishes lowering ({dv_sc:,.0f} m/s).",
            )


# ── Mission Spec Builder & Core Astrodynamics Solver ─────────────────────────


def mission_spec_from_preset(
    preset_key: str,
    *,
    apply_spiral_dv_penalty: bool | None = None,
    drag_area_m2: float = 0.05,
    mission_years: float | None = None,
    disposal: DisposalMode | None = None,
    lv_delivery: LVDeliveryMode | None = None,
    lv_dv_pct: float | None = None,
) -> MissionSpec:
    """Create a MissionSpec from one of the built-in presets."""
    if preset_key not in PRESETS:
        raise ValueError(f"Unknown mission preset {preset_key!r}. Valid keys: {list(PRESETS)}")
    p = PRESETS[preset_key]
    # Axis-1 benchmarks default to strict Axis-4 parity (apply_spiral_dv_penalty=False)
    # Basilisk scenario presets default to physics spiral accounting when requested
    default_spiral_flag = p.axis1_mission_key is None
    eff_lv = lv_delivery or p.lv_delivery
    eff_pct = p.default_lv_dv_pct if lv_dv_pct is None else lv_dv_pct
    if eff_lv == "onboard_full":
        eff_pct = 0.0
    elif eff_lv == "lv_to_target":
        eff_pct = 100.0
    o1_shape: OrbitShape = "elliptical" if abs(p.ha1_km - p.hp1_km) > CIRCULAR_ALT_TOL_KM else "circular"
    o2_shape: OrbitShape = "elliptical" if abs(p.ha2_km - p.hp2_km) > CIRCULAR_ALT_TOL_KM else "circular"
    return MissionSpec(
        mode="preset",
        preset_key=p.key,
        label=p.label,
        hp1_km=p.hp1_km,
        ha1_km=p.ha1_km,
        inc1_deg=p.inc1_deg,
        hp2_km=p.hp2_km,
        ha2_km=p.ha2_km,
        inc2_deg=p.inc2_deg,
        lv_delivery=eff_lv,
        lv_dv_pct=eff_pct,
        orbit1_shape=o1_shape,
        orbit2_shape=o2_shape,
        sk_mode=p.sk_mode,
        mission_years=p.mission_years if mission_years is None else mission_years,
        disposal=disposal or p.disposal,
        mission_window_days=p.default_window_days,
        drag_area_m2=drag_area_m2,
        apply_spiral_dv_penalty=(
            default_spiral_flag if apply_spiral_dv_penalty is None else apply_spiral_dv_penalty
        ),
        deep_space_type=p.deep_space_type,
        axis1_mission_key=p.axis1_mission_key,
        basilisk_scenario_id=p.basilisk_scenario_id,
    )


def compute_mission_analysis(
    spec: MissionSpec,
    db: PropulsionDatabase | None = None,
) -> MissionAnalysis:
    """
    Compute complete mission delta-v requirements, strategy comparison, and maneuver breakdown.
    """
    notes: list[str] = []
    maneuvers: list[ManeuverItem] = []
    strategies: list[StrategyOption] = []

    # Validate altitudes
    if spec.hp1_km < 120.0 or spec.ha1_km < spec.hp1_km:
        raise ValueError("Initial orbit requires 120 km <= perigee <= apogee.")
    if spec.mode != "planner" and spec.deep_space_type == "none" and (spec.hp2_km < 120.0 or spec.ha2_km < spec.hp2_km):
        raise ValueError("Target orbit requires 120 km <= perigee <= apogee.")
    if spec.mission_years < 0.0:
        raise ValueError("Mission duration (years) cannot be negative.")

    initial_kepler = KeplerianOrbit.from_altitudes(
        spec.hp1_km, spec.ha1_km, spec.inc1_deg, spec.raan1_deg, spec.argp1_deg, spec.nu1_deg
    )
    final_kepler: KeplerianOrbit | None = (
        KeplerianOrbit.from_altitudes(
            spec.hp2_km, spec.ha2_km, spec.inc2_deg, spec.raan2_deg, spec.argp2_deg, spec.nu2_deg
        )
        if (spec.mode != "planner" and spec.deep_space_type == "none")
        else None
    )
    maneuver_plan_result: ManeuverPlanResult | None = None

    eff_hp2_km = spec.hp2_km
    eff_ha2_km = spec.ha2_km
    eff_inc2_deg = spec.inc2_deg

    rp1, ra1 = R_EARTH + spec.hp1_km * 1e3, R_EARTH + spec.ha1_km * 1e3
    rp2, ra2 = R_EARTH + eff_hp2_km * 1e3, R_EARTH + eff_ha2_km * 1e3
    a1, a2 = 0.5 * (rp1 + ra1), 0.5 * (rp2 + ra2)
    is_ell1 = abs(ra1 - rp1) > 1e3
    is_ell2 = abs(ra2 - rp2) > 1e3
    di_deg = plane_dihedral_deg(spec.inc1_deg, spec.raan1_deg, spec.inc2_deg, spec.raan2_deg)
    di_rad = math.radians(di_deg)
    if spec.mode != "planner" and spec.deep_space_type == "none" and abs((spec.raan2_deg - spec.raan1_deg) % 360.0) > 1e-6:
        notes.append(
            f"3D Orbital Plane Dihedral Angle: Δi = {abs(spec.inc2_deg - spec.inc1_deg):.2f}°, "
            f"ΔΩ = {abs(spec.raan2_deg - spec.raan1_deg):.2f}° → exact spherical plane turn θ = {di_deg:.2f}°."
        )

    # ── 1. Transfer & Plane Change Delta-V ────────────────────────────────
    transfer_imp = 0.0
    transfer_spiral = 0.0
    plane_penalty = 0.0
    opt_di1_deg = 0.0
    opt_di2_deg = 0.0
    imp_tof_days = 0.0
    rec_strategy = "In-Orbit Maintenance (No Orbit Transfer)"
    radius_ratio = max(a1, a2) / min(a1, a2) if spec.deep_space_type == "none" else R_MOON / rp1
    is_transfer = False

    if spec.mode == "planner":
        maneuver_plan_result = execute_maneuver_plan(initial_kepler, list(spec.maneuver_plan))
        final_kepler = maneuver_plan_result.final_orbit
        eff_hp2_km = final_kepler.hp_km
        eff_ha2_km = final_kepler.ha_km
        eff_inc2_deg = final_kepler.inc_deg
        rp2, ra2 = final_kepler.rp_m, final_kepler.ra_m
        a2 = final_kepler.a_m
        is_ell2 = abs(ra2 - rp2) > 1e3
        di_deg = plane_dihedral_deg(
            initial_kepler.inc_deg,
            initial_kepler.raan_deg,
            final_kepler.inc_deg,
            final_kepler.raan_deg,
        )
        di_rad = math.radians(di_deg)
        radius_ratio = max(a1, a2) / min(a1, a2)
        transfer_imp = maneuver_plan_result.total_dv_mps
        imp_tof_days = maneuver_plan_result.total_coast_days
        is_transfer = transfer_imp > 1e-6 or len(maneuver_plan_result.burns) > 0

        lv_all = spec.lv_delivery == "lv_to_target"
        for idx, b in enumerate(maneuver_plan_result.burns, start=1):
            po = b.orbit_after
            po_summary = (
                f"{po.hp_km:,.0f}×{po.ha_km:,.0f} km, i={po.inc_deg:.2f}°, "
                f"Ω={po.raan_deg:.1f}°, ω={po.argp_deg:.1f}°"
            )
            maneuvers.append(
                ManeuverItem(
                    code=f"M{idx}",
                    phase="Transfer",
                    description=f"{b.label}: {b.notes}" if b.notes else b.label,
                    dv_mps=b.dv_mps,
                    burns_impulsive=1,
                    paid_by="Launch Vehicle" if lv_all else "Spacecraft",
                    source="ANALYTIC",
                    time_ref=b.timing_label,
                    dv_rtn_mps=tuple(round(x, 3) for x in b.dv_rtn_mps),  # type: ignore[arg-type]
                    post_orbit_summary=po_summary,
                    savings_vs_separate_mps=b.savings_vs_separate_mps,
                    burn_pos_eci_km=tuple(round(x, 4) for x in b.burn_pos_eci_km),  # type: ignore[arg-type]
                    dv_eci_mps=tuple(round(x, 4) for x in b.dv_eci_mps),  # type: ignore[arg-type]
                )
            )
        if is_transfer:
            transfer_spiral = edelbaum_spiral_dv(a1, a2, di_rad)
            coplanar_dv = sum(hohmann_dv(a1, a2)) if abs(a2 - a1) > 1e3 else 0.0
            plane_penalty = max(0.0, transfer_imp - coplanar_dv)
            rec_strategy = (
                f"Custom Maneuver Sequence ({len(maneuver_plan_result.burns)} burns, "
                f"saved {maneuver_plan_result.total_savings_vs_separate_mps:,.1f} m/s via combined burns)"
                if maneuver_plan_result.total_savings_vs_separate_mps > 0.5
                else f"Custom Maneuver Sequence ({len(maneuver_plan_result.burns)} burns)"
            )
            sep_equiv = transfer_imp + maneuver_plan_result.total_savings_vs_separate_mps
            strategies.append(
                StrategyOption(
                    "Planned Maneuver Sequence (Active)",
                    transfer_imp,
                    f"{len(maneuver_plan_result.burns)} burns",
                    imp_tof_days,
                    0.0,
                    True,
                    "Exact 3D impulsive sequence from MechJeb-style Maneuver Planner (combined burns active where selected).",
                )
            )
            if maneuver_plan_result.total_savings_vs_separate_mps > 0.5:
                strategies.append(
                    StrategyOption(
                        "Equivalent Uncombined (Separate) Burns",
                        sep_equiv,
                        f"{len(maneuver_plan_result.burns) + 1}+ burns",
                        imp_tof_days,
                        (sep_equiv / transfer_imp - 1.0) * 100.0 if transfer_imp > 0 else 0.0,
                        False,
                        f"Vector-sum savings = {maneuver_plan_result.total_savings_vs_separate_mps:,.1f} m/s by combining plane + in-plane burns.",
                    )
                )
            strategies.append(
                StrategyOption(
                    "Continuous Low-Thrust Spiral (Edelbaum Ref.)",
                    transfer_spiral,
                    "Continuous spiral",
                    None,
                    (transfer_spiral / transfer_imp - 1.0) * 100.0 if transfer_imp > 0 else 0.0,
                    False,
                    "Low-thrust Edelbaum reference between initial and final semi-major axes and 3D plane dihedral angle.",
                )
            )
        notes.extend(maneuver_plan_result.notes)

    elif spec.deep_space_type == "lunar":
        is_transfer = True
        tli = tli_dv(spec.hp1_km)
        loi = lunar_capture_dv()
        transfer_imp = tli + loi
        # Measured S3 spiral cost from scenarioLunarTransfer.py: 2.22x impulsive TLI + LOI
        spiral_tli = 6920.0
        transfer_spiral = spiral_tli + loi
        imp_tof_days = 4.98
        rec_strategy = "Impulsive TLI + Retrograde LOI Capture"
        lv_pays_tli = spec.lv_delivery in ("lv_to_gto", "lv_to_target")
        maneuvers.append(
            ManeuverItem(
                "F1",
                "Transfer",
                f"Trans-Lunar Injection ({spec.hp1_km:.0f} km LEO → Lunar distance)",
                tli,
                1,
                "Launch Vehicle" if lv_pays_tli else "Spacecraft",
                "BASILISK_BENCHMARK",
            )
        )
        maneuvers.append(
            ManeuverItem(
                "F2",
                "Capture / Insertion",
                "Lunar Orbit Insertion (100 km circular LLO)",
                loi,
                1,
                "Spacecraft" if spec.lv_delivery != "lv_to_target" else "Launch Vehicle",
                "ANALYTIC",
            )
        )
        strategies.extend(
            [
                StrategyOption(
                    "Impulsive TLI + LOI (Optimal)",
                    transfer_imp,
                    "2 burns",
                    4.98,
                    0.0,
                    True,
                    "Standard lunar transfer; launch vehicle typically supplies TLI.",
                ),
                StrategyOption(
                    "Continuous Low-Thrust Spiral + LOI",
                    transfer_spiral,
                    "Multi-rev spiral",
                    None,
                    (transfer_spiral / transfer_imp - 1.0) * 100.0,
                    False,
                    "S3 Basilisk benchmark: 6,920 m/s spiral TLI (2.22× impulsive) due to gravity loss.",
                ),
            ]
        )
    elif spec.deep_space_type == "mars":
        is_transfer = True
        dep, cap = mars_transfer_dv(spec.hp1_km, 400.0)
        transfer_imp = dep + cap
        transfer_spiral = dep * 1.65 + cap
        imp_tof_days = 259.0
        rec_strategy = "Hohmann Interplanetary Departure + Mars Capture"
        maneuvers.append(
            ManeuverItem(
                "G1",
                "Transfer",
                "Trans-Mars Injection (400 km LEO departure, v∞ = 2.945 km/s)",
                dep,
                1,
                "Launch Vehicle" if spec.lv_delivery != "onboard_full" else "Spacecraft",
                "LIT",
            )
        )
        maneuvers.append(
            ManeuverItem(
                "G6",
                "Capture / Insertion",
                "Mars Orbit Insertion (400 km circular Mars orbit)",
                cap,
                1,
                "Spacecraft" if spec.lv_delivery != "lv_to_target" else "Launch Vehicle",
                "ANALYTIC",
            )
        )
        strategies.append(
            StrategyOption(
                "Impulsive Departure + Circular Mars Capture",
                transfer_imp,
                "2 burns",
                259.0,
                0.0,
                True,
                "Aerocapture or elliptical capture can cut MOI by ~40–50%.",
            )
        )
    elif spec.deep_space_type in ("lagrange", "trail_lead", "escape"):
        is_transfer = True
        dep = escape_dv(spec.hp1_km)
        ins = 120.0 if spec.deep_space_type == "lagrange" else (60.0 if spec.deep_space_type == "trail_lead" else 0.0)
        sk_lit = 30.0 if spec.deep_space_type in ("lagrange", "trail_lead") else 0.0
        transfer_imp = dep + ins + sk_lit
        transfer_spiral = dep * 2.1 + ins + sk_lit
        imp_tof_days = 110.0 if spec.deep_space_type == "lagrange" else 30.0
        rec_strategy = "Escape-Class Departure + Insertion / Trim"
        maneuvers.append(
            ManeuverItem(
                "G1",
                "Transfer",
                f"Escape-class departure from {spec.hp1_km:.0f} km LEO (C3 = 0)",
                dep,
                1,
                "Launch Vehicle" if spec.lv_delivery != "onboard_full" else "Spacecraft",
                "ANALYTIC",
            )
        )
        if ins > 0.0:
            maneuvers.append(
                ManeuverItem(
                    "F7",
                    "Capture / Insertion",
                    "Halo / heliocentric insertion & phasing trim",
                    ins,
                    1,
                    "Spacecraft",
                    "LIT",
                )
            )
        if sk_lit > 0.0:
            maneuvers.append(
                ManeuverItem(
                    "D24",
                    "Station Keeping",
                    "10-year halo / drift-rate maintenance (3 m/s/yr LIT)",
                    sk_lit,
                    20,
                    "Spacecraft",
                    "LIT",
                )
            )
        strategies.append(
            StrategyOption(
                "Patched Two-Body Escape + Insertion",
                transfer_imp,
                "1–2 burns",
                imp_tof_days,
                0.0,
                True,
                "Launch vehicle normally supplies the ~3.22 km/s escape departure.",
            )
        )
    else:
        # Earth-orbit transfers (circular-to-circular, elliptic-to-circular GTO->GEO, circular-to-elliptic HEO)
        if is_ell1 and not is_ell2 and abs(ra1 - ra2) < 5e5:
            # Elliptic transfer orbit (e.g. GTO) -> circular target at apogee (e.g. GEO)
            is_transfer = True
            va_init = math.sqrt(MU_EARTH * (2.0 / ra1 - 1.0 / a1))
            vc_tgt = circular_velocity(ra2)
            dv_circ_coplanar = abs(vc_tgt - va_init)
            dv_circ_combined = math.sqrt(
                max(0.0, va_init ** 2 + vc_tgt ** 2 - 2.0 * va_init * vc_tgt * math.cos(di_rad))
            )
            transfer_imp = dv_circ_combined
            plane_penalty = dv_circ_combined - dv_circ_coplanar
            opt_di2_deg = di_deg
            # S2 Basilisk measured GTO->GEO spiral penalty: 1,648 vs 1,472 m/s (+12%) + plane term
            transfer_spiral = dv_circ_coplanar * 1.12 + plane_change_dv(vc_tgt, di_rad) * 1.15
            imp_tof_days = 0.5 * orbital_period_s(a1) / 86400.0
            rec_strategy = (
                f"Single-Burn Apogee Circularisation + {di_deg:.1f}° Plane Removal"
                if di_deg > 0.05
                else "Single-Burn Apogee Circularisation (GTO → GEO)"
            )
            maneuvers.append(
                ManeuverItem(
                    "B2+C7" if di_deg > 0.05 else "B2",
                    "Transfer",
                    f"Apogee circularisation ({spec.hp1_km:.0f}×{spec.ha1_km:.0f} km → {spec.ha2_km:.0f} km"
                    + (f", Δi = {di_deg:.1f}°)" if di_deg > 0.05 else ")"),
                    dv_circ_combined,
                    1,
                    "Spacecraft" if spec.lv_delivery != "lv_to_target" else "Launch Vehicle",
                    "ANALYTIC",
                )
            )
            strategies.extend(
                [
                    StrategyOption(
                        "Combined Apogee Circularisation (Optimal)",
                        dv_circ_combined,
                        "1 burn",
                        imp_tof_days,
                        0.0,
                        True,
                        "Folds plane change into the apogee burn (node-aligned).",
                    ),
                    StrategyOption(
                        "Separate Circularise + Plane Change",
                        dv_circ_coplanar + plane_change_dv(vc_tgt, di_rad),
                        "2 burns",
                        imp_tof_days,
                        (
                            ((dv_circ_coplanar + plane_change_dv(vc_tgt, di_rad)) / dv_circ_combined - 1.0)
                            * 100.0
                            if dv_circ_combined > 0
                            else 0.0
                        ),
                        False,
                        "Suboptimal: paying plane change separately wastes propellant.",
                    ),
                    StrategyOption(
                        "Continuous Low-Thrust Apogee Spiral",
                        transfer_spiral,
                        "Multi-rev spiral",
                        None,
                        (transfer_spiral / dv_circ_combined - 1.0) * 100.0 if dv_circ_combined > 0 else 0.0,
                        False,
                        "Electric propulsion trades months of spiral time for 4–8× propellant savings.",
                    ),
                ]
            )
        elif not is_ell1 and is_ell2 and abs(rp1 - rp2) < 5e5:
            # Circular parking orbit -> elliptic target (e.g. LEO 400 -> Molniya / HEO 400 x 35,786)
            is_transfer = True
            vc1 = circular_velocity(rp1)
            vp2 = math.sqrt(MU_EARTH * (2.0 / rp2 - 1.0 / a2))
            va2 = math.sqrt(MU_EARTH * (2.0 / ra2 - 1.0 / a2))
            dv_coplanar = abs(vp2 - vc1)
            dv_single = math.sqrt(max(0.0, vc1 ** 2 + vp2 ** 2 - 2.0 * vc1 * vp2 * math.cos(di_rad)))

            # Compare 1-burn perigee injection vs 2-burn optimal-split (perigee raise + apogee plane turn)
            use_two_burn = False
            dv_split_b1 = dv_single
            dv_split_b2 = 0.0
            dv_split_tot = dv_single
            best_d1 = di_rad
            if di_deg > 0.05:
                def _circ_to_ell_pair(d1: float) -> tuple[float, float]:
                    d2 = di_rad - d1
                    b1 = math.sqrt(max(0.0, vc1 ** 2 + vp2 ** 2 - 2.0 * vc1 * vp2 * math.cos(d1)))
                    b2 = 2.0 * va2 * math.sin(0.5 * abs(d2))
                    return b1, b2

                lo_s, hi_s = 0.0, di_rad
                phi_s = (math.sqrt(5.0) - 1.0) / 2.0
                for _ in range(70):
                    m1 = hi_s - phi_s * (hi_s - lo_s)
                    m2 = lo_s + phi_s * (hi_s - lo_s)
                    if sum(_circ_to_ell_pair(m1)) < sum(_circ_to_ell_pair(m2)):
                        hi_s = m2
                    else:
                        lo_s = m1
                best_d1 = 0.5 * (lo_s + hi_s)
                dv_split_b1, dv_split_b2 = _circ_to_ell_pair(best_d1)
                dv_split_tot = dv_split_b1 + dv_split_b2
                if dv_split_tot < dv_single - 0.5 and (di_rad - best_d1) > math.radians(0.05):
                    use_two_burn = True

            imp_tof_days = 0.5 * orbital_period_s(a2) / 86400.0
            if use_two_burn:
                transfer_imp = dv_split_tot
                transfer_spiral = dv_split_tot * 1.18
                plane_penalty = dv_split_tot - dv_coplanar
                opt_di1_deg = math.degrees(best_d1)
                opt_di2_deg = di_deg - opt_di1_deg
                rec_strategy = (
                    f"2-Burn Optimal Split: Perigee Raise ({opt_di1_deg:.2f}°) + Apogee Plane Turn ({opt_di2_deg:.2f}°)"
                )
                paid_sc = "Launch Vehicle" if spec.lv_delivery == "lv_to_target" else "Spacecraft"
                maneuvers.append(
                    ManeuverItem(
                        "B1",
                        "Transfer",
                        f"Perigee apogee-raise burn ({spec.hp1_km:.0f} → {spec.hp2_km:.0f}×{spec.ha2_km:.0f} km, Δi₁ = {opt_di1_deg:.2f}°)",
                        dv_split_b1,
                        1,
                        "Launch Vehicle" if spec.lv_delivery in ("lv_to_target", "lv_to_gto") else "Spacecraft",
                        "ANALYTIC",
                    )
                )
                maneuvers.append(
                    ManeuverItem(
                        "C7",
                        "Transfer",
                        f"Apogee plane-change burn at {spec.ha2_km:.0f} km (Δi₂ = {opt_di2_deg:.2f}°)",
                        dv_split_b2,
                        1,
                        paid_sc,
                        "ANALYTIC",
                    )
                )
                strategies.extend(
                    [
                        StrategyOption(
                            f"2-Burn Split Perigee Raise + Apogee Turn ({opt_di1_deg:.1f}° + {opt_di2_deg:.1f}°)",
                            dv_split_tot,
                            "2 burns",
                            imp_tof_days,
                            0.0,
                            True,
                            "Raises apogee first so the bulk of the plane turn occurs cheaply at slow apogee.",
                        ),
                        StrategyOption(
                            "Single-Burn Perigee Injection + Full Plane Turn",
                            dv_single,
                            "1 burn",
                            imp_tof_days,
                            (dv_single / dv_split_tot - 1.0) * 100.0 if dv_split_tot > 0 else 0.0,
                            False,
                            "Suboptimal: performing the full plane change at high perigee speed costs much more Δv.",
                        ),
                    ]
                )
            else:
                transfer_imp = dv_single
                transfer_spiral = dv_single * 1.18
                plane_penalty = dv_single - dv_coplanar
                opt_di1_deg = di_deg
                rec_strategy = "Single-Burn Perigee Apogee-Raise (Circular → Elliptic)"
                maneuvers.append(
                    ManeuverItem(
                        "B1",
                        "Transfer",
                        f"Perigee burn ({spec.hp1_km:.0f} km → {spec.hp2_km:.0f}×{spec.ha2_km:.0f} km)",
                        dv_single,
                        1,
                        "Launch Vehicle" if spec.lv_delivery == "lv_to_target" else "Spacecraft",
                        "ANALYTIC",
                    )
                )
                strategies.append(
                    StrategyOption(
                        "Perigee Apogee-Raise Burn (Optimal)",
                        dv_single,
                        "1 burn",
                        imp_tof_days,
                        0.0,
                        True,
                        "Direct single-burn injection into target ellipse.",
                    )
                )
        elif abs(a2 - a1) > 1e3 or di_deg > 0.05:
            # General orbit-to-orbit transfer (modeled on circular radii a1 -> a2 + inclination)
            is_transfer = True
            comb = combined_hohmann_plane_change(a1, a2, di_rad)
            bi = bielliptic_best(a1, a2)
            spiral = edelbaum_spiral_dv(a1, a2, di_rad)
            a_t = 0.5 * (a1 + a2)
            imp_tof_days = 0.5 * orbital_period_s(a_t) / 86400.0
            opt_di1_deg = math.degrees(comb["di1"])
            opt_di2_deg = math.degrees(comb["di2"])

            use_bielliptic = (di_deg < 0.05) and (radius_ratio > 11.94) and (bi["dv"] < comb["dv"] - 0.5)
            transfer_imp = bi["dv"] if use_bielliptic else comb["dv"]
            transfer_spiral = spiral
            plane_penalty = comb["dv"] - comb["raise_only"]

            if use_bielliptic:
                rec_strategy = f"3-Burn Bi-Elliptic Transfer (r2/r1 = {radius_ratio:.1f} > 11.94)"
                imp_tof_days = bi["tof_days"]
            elif di_deg > 0.05 and abs(a2 - a1) > 1e3:
                rec_strategy = (
                    f"Optimal Split Hohmann ({opt_di1_deg:.2f}° perigee + {opt_di2_deg:.2f}° apogee)"
                )
            elif di_deg > 0.05:
                rec_strategy = f"Node-Gated Pure Plane Change ({di_deg:.1f}°)"
            else:
                rec_strategy = "2-Burn Coplanar Hohmann Transfer"

            # LV delivery split for circular-to-circular raises
            if spec.lv_delivery == "lv_to_gto" and abs(a2 - a1) > 1e3:
                # LV pays burn 1 (perigee raise into GTO); spacecraft pays burn 2 (apogee circularisation + turn)
                maneuvers.append(
                    ManeuverItem(
                        "B1",
                        "Transfer",
                        f"Perigee transfer injection ({spec.hp1_km:.0f} → {spec.hp1_km:.0f}×{spec.ha2_km:.0f} km)",
                        comb["dv1"],
                        1,
                        "Launch Vehicle",
                        "ANALYTIC",
                    )
                )
                maneuvers.append(
                    ManeuverItem(
                        "B2+C7" if di_deg > 0.05 else "B2",
                        "Transfer",
                        f"Apogee circularisation at {spec.ha2_km:.0f} km"
                        + (f" + {opt_di2_deg:.2f}° plane turn" if di_deg > 0.05 else ""),
                        comb["dv2"],
                        1,
                        "Spacecraft",
                        "ANALYTIC",
                    )
                )
            else:
                payer: Literal["Spacecraft", "Launch Vehicle"] = (
                    "Launch Vehicle" if spec.lv_delivery == "lv_to_target" else "Spacecraft"
                )
                burns_n = 3 if use_bielliptic else (1 if abs(a2 - a1) <= 1e3 else 2)
                maneuvers.append(
                    ManeuverItem(
                        "B1+C7" if di_deg > 0.05 else "B1",
                        "Transfer",
                        f"{rec_strategy} ({spec.hp1_km:.0f} → {spec.hp2_km:.0f} km)",
                        transfer_imp,
                        burns_n,
                        payer,
                        "ANALYTIC",
                    )
                )

            # Strategy Comparison Table (like missionDv.py)
            if abs(a2 - a1) > 1e3:
                if di_deg > 0.05:
                    sep_dv = comb["raise_only"] + comb["plane_at_target"]
                    strategies.extend(
                        [
                            StrategyOption(
                                f"Optimal Split Hohmann ({opt_di1_deg:.2f}° + {opt_di2_deg:.2f}°)",
                                comb["dv"],
                                "2 burns",
                                imp_tof_days,
                                0.0,
                                True,
                                "Minimum impulsive Δv: small bite at perigee rides on existing burn.",
                            ),
                            StrategyOption(
                                "All Plane Change at Apogee",
                                comb["all_at_apogee"],
                                "2 burns",
                                imp_tof_days,
                                (comb["all_at_apogee"] / comb["dv"] - 1.0) * 100.0,
                                False,
                                "Common rule of thumb; slightly above true optimum.",
                            ),
                            StrategyOption(
                                "Separate Raise, Then Plane Change",
                                sep_dv,
                                "3 burns",
                                imp_tof_days,
                                (sep_dv / comb["dv"] - 1.0) * 100.0,
                                False,
                                "Expensive: treating raise and inclination turn as two separate burns.",
                            ),
                            StrategyOption(
                                "All Plane Change at Perigee",
                                comb["all_at_perigee"],
                                "2 burns",
                                imp_tof_days,
                                (comb["all_at_perigee"] / comb["dv"] - 1.0) * 100.0,
                                False,
                                "Worst option: turning at high LEO speed.",
                            ),
                        ]
                    )
                else:
                    strategies.append(
                        StrategyOption(
                            "2-Burn Coplanar Hohmann",
                            comb["dv"],
                            "2 burns",
                            imp_tof_days,
                            (comb["dv"] / transfer_imp - 1.0) * 100.0,
                            not use_bielliptic,
                            "Optimal two-burn transfer for r2/r1 <= 11.94.",
                        )
                    )
                    if radius_ratio >= 5.0:
                        strategies.append(
                            StrategyOption(
                                f"3-Burn Bi-Elliptic (rb = {(bi['rb']-R_EARTH)/1e3:,.0f} km)",
                                bi["dv"],
                                "3 burns",
                                bi["tof_days"],
                                (bi["dv"] / transfer_imp - 1.0) * 100.0,
                                use_bielliptic,
                                (
                                    "Beats Hohmann because r2/r1 > 11.94 (much longer transfer time)."
                                    if use_bielliptic
                                    else f"Loses to Hohmann at r2/r1 = {radius_ratio:.2f} (< 11.94 threshold)."
                                ),
                            )
                        )
                strategies.append(
                    StrategyOption(
                        "Continuous Low-Thrust Spiral (Edelbaum)",
                        spiral,
                        "Multi-rev spiral",
                        None,
                        (spiral / transfer_imp - 1.0) * 100.0 if transfer_imp > 0 else 0.0,
                        False,
                        "No coast arcs; pays gravity/steering loss in Δv but unlocks 5–10× higher Isp.",
                    )
                )
            else:
                # Pure plane change
                strategies.extend(
                    [
                        StrategyOption(
                            f"Node-Gated Impulsive Plane Change ({di_deg:.1f}°)",
                            comb["dv"],
                            "1 burn",
                            0.0,
                            0.0,
                            True,
                            "Burn strictly at ascending/descending node.",
                        ),
                        StrategyOption(
                            "Continuous Low-Thrust Inclination Spiral",
                            spiral,
                            "Multi-rev spiral",
                            None,
                            (spiral / comb["dv"] - 1.0) * 100.0 if comb["dv"] > 0 else 0.0,
                            False,
                            "Edelbaum factor pi/2 (~1.57×) for out-of-plane low-thrust thrusting.",
                        ),
                    ]
                )

    # ── 2. Station Keeping Delta-V ────────────────────────────────────────
    sk_rate = 0.0
    sk_total = 0.0
    eff_sk_mode = spec.sk_mode
    target_alt_km = 0.5 * (eff_hp2_km + eff_ha2_km)

    if eff_sk_mode == "auto" and spec.mission_years > 0.0 and spec.deep_space_type == "none":
        if target_alt_km <= 1500.0:
            eff_sk_mode = "leo_drag"
        elif 15000.0 <= target_alt_km <= 25000.0:
            eff_sk_mode = "meo_lunisolar"
        elif abs(target_alt_km - ALT_GEO_KM) <= 2000.0:
            eff_sk_mode = "geo_nssk_ewsk"
        else:
            eff_sk_mode = "none"

    if spec.mission_years > 0.0 and eff_sk_mode != "none":
        if eff_sk_mode == "leo_drag":
            sk_rate = leo_sk_dv_per_year(target_alt_km, area_m2=spec.drag_area_m2, cd=spec.cd)
            sk_total = sk_rate * spec.mission_years
            maneuvers.append(
                ManeuverItem(
                    "D1",
                    "Station Keeping",
                    f"LEO atmospheric drag compensation ({target_alt_km:.0f} km, {spec.mission_years:.1f} yr @ {sk_rate:.2f} m/s/yr)",
                    sk_total,
                    max(1, int(round(365 * spec.mission_years))),
                    "Spacecraft",
                    "BASILISK_BENCHMARK",
                )
            )
        elif eff_sk_mode == "geo_nssk_ewsk":
            sk_rate = GEO_SK_RATE
            sk_total = sk_rate * spec.mission_years
            maneuvers.append(
                ManeuverItem(
                    "D16",
                    "Station Keeping",
                    f"GEO North-South SK ({spec.mission_years:.1f} yr @ {GEO_NSSK_RATE:.2f} m/s/yr)",
                    GEO_NSSK_RATE * spec.mission_years,
                    max(1, int(round(74 * spec.mission_years))),
                    "Spacecraft",
                    "BASILISK_BENCHMARK",
                )
            )
            maneuvers.append(
                ManeuverItem(
                    "D15",
                    "Station Keeping",
                    f"GEO East-West SK ({spec.mission_years:.1f} yr @ {GEO_EWSK_RATE:.2f} m/s/yr)",
                    GEO_EWSK_RATE * spec.mission_years,
                    max(1, int(round(14 * spec.mission_years))),
                    "Spacecraft",
                    "BASILISK_BENCHMARK",
                )
            )
        elif eff_sk_mode == "meo_lunisolar":
            sk_rate = MEO_SK_RATE
            sk_total = sk_rate * spec.mission_years
            maneuvers.append(
                ManeuverItem(
                    "D10-D11",
                    "Station Keeping",
                    f"MEO eccentricity & lunisolar SK ({spec.mission_years:.1f} yr @ {MEO_SK_RATE:.2f} m/s/yr)",
                    sk_total,
                    max(1, int(round(24 * spec.mission_years))),
                    "Spacecraft",
                    "BASILISK_BENCHMARK",
                )
            )

    # ── 3. End-of-Life Disposal Delta-V ───────────────────────────────────
    disp_resolved: Literal["deorbit", "graveyard", "none"]
    if spec.disposal == "auto":
        if spec.deep_space_type != "none" or is_ell2:
            disp_resolved = "none"
        elif target_alt_km < 2000.0:
            disp_resolved = "deorbit"
        else:
            disp_resolved = "graveyard"
    else:
        disp_resolved = spec.disposal

    disp_dv = 0.0
    if disp_resolved == "deorbit":
        disp_dv = deorbit_dv(a2)
        maneuvers.append(
            ManeuverItem(
                "I1",
                "Disposal",
                f"End-of-life de-orbit burn (lower perigee from {target_alt_km:.0f} km to 80 km)",
                disp_dv,
                1,
                "Spacecraft",
                "ANALYTIC",
            )
        )
    elif disp_resolved == "graveyard":
        disp_dv = graveyard_dv(a2)
        maneuvers.append(
            ManeuverItem(
                "I3",
                "Disposal",
                f"End-of-life graveyard raise (+300 km above {target_alt_km:.0f} km)",
                disp_dv,
                2,
                "Spacecraft",
                "ANALYTIC",
            )
        )

    # ── 4. Resolve Launch-Vehicle Share & Option A Handover Orbit ─────────
    if spec.lv_delivery == "partial_lv":
        if not (0.0 < spec.lv_dv_pct < 100.0):
            raise ValueError("Part LV / Part Sat requires LV Share of Transfer Δv strictly between 0% and 100%.")
        eff_lv_delivery: Literal["onboard_full", "partial_lv", "lv_to_target"] = "partial_lv"
        lv_share_pct = float(spec.lv_dv_pct)
    elif spec.lv_delivery == "lv_to_target":
        eff_lv_delivery = "lv_to_target"
        lv_share_pct = 100.0
    elif spec.lv_delivery == "lv_to_gto":
        # Legacy alias: preserve exact burn-1/TLI/TMI split already placed in maneuvers
        eff_lv_delivery = "partial_lv"
        xfer_items = [m for m in maneuvers if m.phase in ("Transfer", "Capture / Insertion")]
        xfer_tot_m = sum(m.dv_mps for m in xfer_items)
        xfer_lv_m = sum(m.dv_mps for m in xfer_items if m.paid_by == "Launch Vehicle")
        lv_share_pct = (xfer_lv_m / xfer_tot_m * 100.0) if xfer_tot_m > 1e-6 else 0.0
    else:
        eff_lv_delivery = "onboard_full"
        lv_share_pct = 0.0

    # Transfer-only impulsive delta-v (excluding any Station Keeping / Disposal lines)
    transfer_only_items = [m for m in maneuvers if m.phase in ("Transfer", "Capture / Insertion")]
    transfer_only_dv = sum(m.dv_mps for m in transfer_only_items)

    handover_orbit = compute_lv_handover_orbit(
        spec.hp1_km,
        spec.ha1_km,
        spec.inc1_deg,
        eff_hp2_km,
        eff_ha2_km,
        eff_inc2_deg,
        lv_share_pct,
        transfer_only_dv if transfer_only_dv > 1e-6 else transfer_imp,
        deep_space_type=spec.deep_space_type,
        is_transfer=is_transfer,
    )

    # For explicit `partial_lv`, replace transfer lines with the exact LV / SAT percentage split
    if spec.lv_delivery == "partial_lv" and is_transfer and transfer_only_dv > 1e-6:
        non_transfer_items = [m for m in maneuvers if m.phase not in ("Transfer", "Capture / Insertion")]
        if spec.deep_space_type == "none":
            sep_label = (
                f"{handover_orbit.hp_km:,.0f} km circ ({handover_orbit.inc_deg:.1f}°)"
                if handover_orbit.is_circular
                else f"{handover_orbit.hp_km:,.0f}×{handover_orbit.ha_km:,.0f} km ({handover_orbit.inc_deg:.1f}°)"
            )
            tgt_label = (
                f"{eff_hp2_km:,.0f} km circ ({eff_inc2_deg:.1f}°)"
                if not is_ell2
                else f"{eff_hp2_km:,.0f}×{eff_ha2_km:,.0f} km ({eff_inc2_deg:.1f}°)"
            )
        else:
            sep_label = f"partial {spec.deep_space_type} departure trajectory"
            tgt_label = f"target {spec.deep_space_type} capture/orbit"

        split_transfer_items = [
            ManeuverItem(
                "LV-XFER",
                "Transfer",
                f"LV Partial Transfer Injection ({lv_share_pct:.1f}% of transfer Δv → {sep_label})",
                handover_orbit.lv_transfer_dv_mps,
                1,
                "Launch Vehicle",
                "ANALYTIC",
            ),
            ManeuverItem(
                "SAT-XFER",
                "Transfer",
                f"Spacecraft Remaining Transfer ({100.0 - lv_share_pct:.1f}% of transfer Δv → {tgt_label})",
                handover_orbit.sat_transfer_dv_mps,
                1 if handover_orbit.lv_share_pct >= 50.0 else 2,
                "Spacecraft",
                "ANALYTIC",
            ),
        ]
        maneuvers = split_transfer_items + non_transfer_items
        notes.append(
            f"Launch Vehicle Share = Part LV / Part Sat ({lv_share_pct:.1f}% LV / {100.0 - lv_share_pct:.1f}% SAT of Transfer Δv). "
            f"Option A separation orbit: {sep_label} (e = {handover_orbit.ecc:.4f})."
        )

    # ── 5. Aggregate Total vs. On-Board Delta-V ───────────────────────────
    total_dv = sum(m.dv_mps for m in maneuvers)
    lv_dv = sum(m.dv_mps for m in maneuvers if m.paid_by == "Launch Vehicle")
    onboard_imp = sum(m.dv_mps for m in maneuvers if m.paid_by == "Spacecraft")

    # If linked to a strict Axis-1 workbook benchmark, honor exact v6 workbook onboard dv
    if spec.axis1_mission_key and db is not None and spec.axis1_mission_key in db.missions:
        bm = db.missions[spec.axis1_mission_key]
        if abs(onboard_imp - bm.onboard_dv_mps) > 0.5:
            notes.append(
                f"Axis-1 workbook parity active: using exact v6 on-board Δv = {bm.onboard_dv_mps:.1f} m/s "
                f"(analytic sum of spacecraft maneuvers = {onboard_imp:.1f} m/s; see Report Table D.2)."
            )
        onboard_imp = bm.onboard_dv_mps
        if bm.total_dv_mps is not None:
            total_dv = bm.total_dv_mps
            lv_dv = max(0.0, total_dv - onboard_imp)

    # Low-thrust spiral onboard delta-v: add spiral transfer penalty only to the portion paid on board
    if is_transfer and transfer_spiral > transfer_imp and eff_lv_delivery != "lv_to_target":
        sc_transfer_share = sum(
            m.dv_mps for m in maneuvers if m.phase in ("Transfer", "Capture / Insertion") and m.paid_by == "Spacecraft"
        )
        if transfer_imp > 0.0 and sc_transfer_share > 0.0:
            spiral_extra = (transfer_spiral - transfer_imp) * min(1.0, sc_transfer_share / transfer_imp)
            onboard_spiral = onboard_imp + spiral_extra
        else:
            onboard_spiral = onboard_imp
    else:
        onboard_spiral = onboard_imp

    if not strategies:
        strategies.append(
            StrategyOption(
                rec_strategy,
                onboard_imp,
                f"{sum(m.burns_impulsive for m in maneuvers if m.paid_by == 'Spacecraft')} burns/cycles",
                0.0,
                0.0,
                True,
                "In-orbit station keeping and/or end-of-life disposal only (no orbit transfer).",
            )
        )

    return MissionAnalysis(
        spec=spec,
        is_orbit_transfer=is_transfer,
        is_elliptic_start=is_ell1,
        is_elliptic_target=is_ell2,
        plane_change_deg=di_deg,
        radius_ratio=radius_ratio,
        transfer_dv_impulsive_mps=transfer_imp,
        transfer_dv_spiral_mps=transfer_spiral,
        plane_change_penalty_mps=plane_penalty,
        opt_di1_deg=opt_di1_deg,
        opt_di2_deg=opt_di2_deg,
        sk_dv_per_year_mps=sk_rate,
        sk_dv_total_mps=sk_total,
        disposal_dv_mps=disp_dv,
        disposal_resolved=disp_resolved,
        total_mission_dv_mps=total_dv,
        lv_contribution_dv_mps=lv_dv,
        onboard_dv_impulsive_mps=onboard_imp,
        onboard_dv_spiral_mps=onboard_spiral,
        impulsive_tof_days=imp_tof_days,
        maneuvers=tuple(maneuvers),
        strategies=tuple(strategies),
        recommended_impulsive_strategy=rec_strategy,
        effective_lv_delivery=eff_lv_delivery,
        lv_share_pct=lv_share_pct,
        handover_orbit=handover_orbit,
        notes=tuple(notes),
        initial_kepler=initial_kepler,
        final_kepler=final_kepler,
        maneuver_plan_result=maneuver_plan_result,
    )


# ── Per-Variant Transfer Technique & Burn/Revolution Classifier ──────────────


# Families that fundamentally operate as continuous/pulsed low-thrust electric spirals on transfers
_ELECTRIC_FAMILIES = {6, 9, 10, 11, 12, 13, 14}


def _is_low_thrust_variant(v: PropulsionVariant) -> bool:
    return v.family_num in _ELECTRIC_FAMILIES or (
        v.thrust_per_head_n is not None and v.thrust_per_head_n < 0.05
    )


def classify_variant_trajectory(
    ev: VariantEvaluation,
    mission: MissionAnalysis,
) -> CandidateTrajectoryPlan:
    """
    Determine the physical maneuver / transfer technique, number of burns or spiral
    revolutions, and calendar elapsed time for one screened propulsion variant.
    """
    v = ev.variant
    spec = mission.spec
    if (
        mission.effective_lv_delivery == "partial_lv"
        and mission.handover_orbit is not None
        and spec.deep_space_type == "none"
    ):
        a1 = R_EARTH + 0.5 * (mission.handover_orbit.hp_km + mission.handover_orbit.ha_km) * 1e3
    else:
        a1 = R_EARTH + 0.5 * (spec.hp1_km + spec.ha1_km) * 1e3
    a2 = (
        R_MOON
        if spec.deep_space_type == "lunar"
        else R_EARTH + 0.5 * (spec.hp2_km + spec.ha2_km) * 1e3
    )
    t_orb1_s = orbital_period_s(a1)

    if v.is_propellantless:
        return CandidateTrajectoryPlan(
            variant_name=v.variant_name,
            regime="propellantless",
            transfer_technique=f"Continuous Ambient Force ({v.propellant})",
            burns_or_revs_count=None,
            burns_or_revs_unit="N/A",
            burns_or_revs_display="Continuous (propellantless)",
            effective_onboard_dv_mps=mission.onboard_dv_impulsive_mps,
            spiral_penalty_pct=0.0,
            active_burn_days=None,
            elapsed_mission_days=None,
            provenance="ANALYTIC",
            rationale="Non-rocket physics (photon pressure / Lorentz / Coulomb drag); not ranked by rocket equation.",
        )

    active_s = (ev.active_burn_days * 86400.0) if ev.active_burn_days is not None else None
    elapsed_d = ev.elapsed_burn_days
    spiral_pen_pct = (
        (ev.onboard_dv_mps / mission.onboard_dv_impulsive_mps - 1.0) * 100.0
        if mission.onboard_dv_impulsive_mps > 0
        else 0.0
    )

    sc_transfer_onboard = any(
        m.phase in ("Transfer", "Capture / Insertion") and m.paid_by == "Spacecraft"
        for m in mission.maneuvers
    )

    # Case 1: Station-keeping / disposal only (no on-board orbit transfer)
    if not sc_transfer_onboard:
        disp_burns = 1 if mission.disposal_resolved == "deorbit" else (2 if mission.disposal_resolved == "graveyard" else 0)
        if spec.sk_mode == "geo_nssk_ewsk" or (
            spec.sk_mode == "auto" and abs(0.5 * (spec.hp2_km + spec.ha2_km) - ALT_GEO_KM) <= 2000.0
        ):
            sk_burns = max(1, int(round(88 * max(spec.mission_years, 1.0))))
            tot_burns = sk_burns + disp_burns
            tech = "Node-Gated NSSK + Apsidal EWSK" + (" + Graveyard" if disp_burns else "")
            return CandidateTrajectoryPlan(
                variant_name=v.variant_name,
                regime="station_keeping",
                transfer_technique=tech,
                burns_or_revs_count=tot_burns,
                burns_or_revs_unit="burns",
                burns_or_revs_display=f"{tot_burns:,} burns ({sk_burns} SK" + (f" + {disp_burns} disp)" if disp_burns else ")"),
                effective_onboard_dv_mps=ev.onboard_dv_mps,
                spiral_penalty_pct=spiral_pen_pct,
                active_burn_days=ev.active_burn_days,
                elapsed_mission_days=elapsed_d,
                provenance="ANALYTIC",
                rationale="~74 node-gated NSSK + ~14 apsidal EWSK burns/year (calibrated to Basilisk S5).",
            )
        else:
            # LEO drag SK + de-orbit
            if _is_low_thrust_variant(v):
                # Low-thrust LEO SK uses PWM pulses + spiral de-orbit
                deorbit_revs = (
                    spiral_revolutions(a2, R_DEORBIT, active_s * 0.85)
                    if (active_s is not None and disp_burns > 0)
                    else 0
                )
                sk_cycles = max(1, int(round(365 * max(spec.mission_years, 1.0))))
                tech = "PWM Drag-Comp SK" + (" + Low-Thrust De-orbit Spiral" if disp_burns else "")
                disp_txt = (
                    f"{deorbit_revs:,} spiral revs + {sk_cycles:,} SK cycles"
                    if deorbit_revs > 0
                    else f"{sk_cycles:,} PWM SK cycles"
                )
                return CandidateTrajectoryPlan(
                    variant_name=v.variant_name,
                    regime="station_keeping",
                    transfer_technique=tech,
                    burns_or_revs_count=deorbit_revs if deorbit_revs > 0 else sk_cycles,
                    burns_or_revs_unit="spiral revs" if deorbit_revs > 0 else "SK cycles",
                    burns_or_revs_display=disp_txt,
                    effective_onboard_dv_mps=ev.onboard_dv_mps,
                    spiral_penalty_pct=spiral_pen_pct,
                    active_burn_days=ev.active_burn_days,
                    elapsed_mission_days=elapsed_d,
                    provenance="ANALYTIC",
                    rationale="Pulsed drag compensation in LEO; low-thrust de-orbit lowers perigee over multiple orbits.",
                )
            else:
                sk_burns = max(1, int(round(12 * max(spec.mission_years, 1.0)))) if mission.sk_dv_total_mps > 0 else 0
                tot_burns = sk_burns + disp_burns
                if v.is_single_burn_solid:
                    tech = "Single-Burn Solid De-orbit Kick (non-restartable)"
                    tot_burns = 1
                else:
                    tech = (
                        "Periodic Drag-Makeup Burns + Retrograde De-orbit"
                        if sk_burns > 0 and disp_burns > 0
                        else ("Retrograde De-orbit Burn" if disp_burns > 0 else "Periodic Drag-Makeup Burns")
                    )
                return CandidateTrajectoryPlan(
                    variant_name=v.variant_name,
                    regime="station_keeping",
                    transfer_technique=tech,
                    burns_or_revs_count=max(1, tot_burns),
                    burns_or_revs_unit="burns",
                    burns_or_revs_display=f"{max(1, tot_burns)} burns",
                    effective_onboard_dv_mps=ev.onboard_dv_mps,
                    spiral_penalty_pct=spiral_pen_pct,
                    active_burn_days=ev.active_burn_days,
                    elapsed_mission_days=elapsed_d,
                    provenance="ANALYTIC",
                    rationale="Impulsive chemical burns concentrated near apsides.",
                )

    # Case 2: On-board orbit transfer (impulsive vs. multi-burn kicks vs. continuous spiral)
    is_low_thrust = _is_low_thrust_variant(v) or (
        active_s is not None and active_s > 0.25 * t_orb1_s and not v.is_single_burn_solid
    )

    if v.is_single_burn_solid:
        return CandidateTrajectoryPlan(
            variant_name=v.variant_name,
            regime="impulsive",
            transfer_technique="Single-Burn Solid Kick Motor (1 burn — no restarts)",
            burns_or_revs_count=1,
            burns_or_revs_unit="burns",
            burns_or_revs_display="1 burn (non-restartable)",
            effective_onboard_dv_mps=ev.onboard_dv_mps,
            spiral_penalty_pct=0.0,
            active_burn_days=ev.active_burn_days,
            elapsed_mission_days=(
                (elapsed_d or 0.0) + mission.impulsive_tof_days if elapsed_d is not None else None
            ),
            provenance="ANALYTIC",
            rationale="Solid kick motor fires once; cannot perform multi-burn Hohmann circularisation alone.",
        )

    if is_low_thrust:
        n_revs = spiral_revolutions(a1, a2, active_s) if active_s is not None else None
        if mission.is_elliptic_start and not mission.is_elliptic_target:
            tech = "Continuous Low-Thrust Apogee-Arc Spiral"
        elif mission.plane_change_deg > 0.05:
            tech = f"Continuous Low-Thrust Spiral + Out-of-Plane Yaw ({mission.plane_change_deg:.1f}°)"
        elif spec.deep_space_type == "lunar":
            tech = "Continuous Low-Thrust Earth-Escape Spiral"
        else:
            tech = "Continuous Low-Thrust Spiral (Edelbaum)"
        disp = f"{n_revs:,} spiral revs" if n_revs is not None else "Multi-rev spiral"
        return CandidateTrajectoryPlan(
            variant_name=v.variant_name,
            regime="low_thrust",
            transfer_technique=tech,
            burns_or_revs_count=n_revs,
            burns_or_revs_unit="spiral revs",
            burns_or_revs_display=disp,
            effective_onboard_dv_mps=ev.onboard_dv_mps,
            spiral_penalty_pct=spiral_pen_pct,
            active_burn_days=ev.active_burn_days,
            elapsed_mission_days=elapsed_d,
            provenance="ANALYTIC",
            rationale=(
                f"Low thrust-to-mass requires continuous thrusting across ~{n_revs:,} orbits"
                if n_revs
                else "Low-thrust continuous spiral transfer."
            ),
        )

    # High-thrust impulsive transfer — check if finite burn duration forces multi-burn apsis kicks
    base_burns = max(
        1,
        sum(
            m.burns_impulsive
            for m in mission.maneuvers
            if m.phase in ("Transfer", "Capture / Insertion", "Disposal") and m.paid_by == "Spacecraft"
        ),
    )
    kicks_needed = base_burns
    split_note = ""
    if active_s is not None and active_s > 0.0:
        max_arc_s = 0.15 * t_orb1_s  # Keep finite-burn gravity loss < ~1%
        cap_s = min(v.max_single_burn_s, max_arc_s) if v.max_single_burn_s else max_arc_s
        if cap_s > 0.0 and (active_s / base_burns) > cap_s:
            kicks_needed = max(base_burns, int(math.ceil(active_s / cap_s)))
            split_note = (
                f"Split into {kicks_needed} apsis kicks (burn duration capped by "
                f"{'single-burn limit ' + str(int(v.max_single_burn_s)) + ' s' if v.max_single_burn_s and v.max_single_burn_s <= max_arc_s else '15% orbit arc'})."
            )

    if kicks_needed > base_burns:
        tech = f"Multi-Burn Apsis Kicks ({mission.recommended_impulsive_strategy})"
        # Elapsed time includes multi-orbit phasing plus transfer coast TOF
        cal_days = (
            max(elapsed_d or 0.0, (kicks_needed * t_orb1_s) / 86400.0 + mission.impulsive_tof_days)
            if elapsed_d is not None
            else None
        )
        disp = f"{kicks_needed} burns ({kicks_needed} orbits)"
    else:
        tech = mission.recommended_impulsive_strategy
        cal_days = (
            (elapsed_d or 0.0) + mission.impulsive_tof_days if elapsed_d is not None else None
        )
        disp = f"{base_burns} burn" if base_burns == 1 else f"{base_burns} burns"
        split_note = "Short finite burns concentrated at orbital apsides/nodes."

    return CandidateTrajectoryPlan(
        variant_name=v.variant_name,
        regime="impulsive",
        transfer_technique=tech,
        burns_or_revs_count=kicks_needed,
        burns_or_revs_unit="burns",
        burns_or_revs_display=disp,
        effective_onboard_dv_mps=ev.onboard_dv_mps,
        spiral_penalty_pct=0.0,
        active_burn_days=ev.active_burn_days,
        elapsed_mission_days=cal_days,
        provenance="ANALYTIC",
        rationale=split_note,
    )


# ── Automated Engineering Trade Commentary & Full Orchestrator ───────────────


def _build_trade_commentary(
    mission: MissionAnalysis,
    screening: ScreeningResult,
    plans: dict[str, CandidateTrajectoryPlan],
) -> tuple[str, ...]:
    lines: list[str] = []
    winners = screening.all_family_winners

    if not winners:
        lines.append(
            f"No propulsion family survived all screening gates for {screening.class_spec.code} "
            f"({screening.payload_kg:g} kg payload) on {mission.spec.label} "
            f"(on-board Δv = {screening.onboard_dv_mps:.1f} m/s, window = {screening.mission_window_days:g} d). "
            "Inspect Section 3B to identify the binding gate (typically class mass ceiling, per-unit load/impulse, power cap, or mission time window)."
        )
        return tuple(lines)

    isp_leader = min(winners, key=lambda e: e.axis4_isp_rank or 999)
    fastest = min(
        winners,
        key=lambda e: e.elapsed_burn_days if e.elapsed_burn_days is not None else float("inf"),
    )
    lightest = min(
        winners,
        key=lambda e: e.satellite_wet_kg if e.satellite_wet_kg is not None else float("inf"),
    )

    p_isp = plans[isp_leader.variant.variant_name]
    lines.append(
        f"Highest-Isp survivor (Axis-4 Rank #1): {isp_leader.variant.propulsion_type} "
        f"({isp_leader.variant.propellant}, Isp = {isp_leader.variant.isp_s:g} s) closes at "
        f"{isp_leader.satellite_wet_kg:.2f} kg spacecraft wet mass ({isp_leader.propellant_kg:.3f} kg propellant) "
        f"using {p_isp.transfer_technique} ({p_isp.burns_or_revs_display}, {isp_leader.elapsed_burn_days:.2f} d elapsed)."
    )

    if fastest.variant.variant_name != isp_leader.variant.variant_name:
        p_fast = plans[fastest.variant.variant_name]
        prop_ratio = (
            fastest.propellant_kg / isp_leader.propellant_kg
            if (fastest.propellant_kg and isp_leader.propellant_kg and isp_leader.propellant_kg > 0)
            else 1.0
        )
        lines.append(
            f"Time-vs-propellant trade: {fastest.variant.propulsion_type} ({fastest.variant.propellant}, "
            f"Isp = {fastest.variant.isp_s:g} s) completes the on-board budget in "
            f"{fastest.elapsed_burn_days:.3f} d ({p_fast.burns_or_revs_display}) vs. "
            f"{isp_leader.elapsed_burn_days:.2f} d for {isp_leader.variant.propulsion_type}, "
            f"at {prop_ratio:.1f}× the propellant mass ({fastest.propellant_kg:.3f} kg vs. {isp_leader.propellant_kg:.3f} kg)."
        )

    if lightest.variant.variant_name != isp_leader.variant.variant_name:
        lines.append(
            f"Lightest closed spacecraft: {lightest.variant.propulsion_type} ({lightest.variant.propellant}) "
            f"closes at {lightest.satellite_wet_kg:.2f} kg wet mass vs. {isp_leader.satellite_wet_kg:.2f} kg "
            f"for {isp_leader.variant.propulsion_type} because lower fixed dry + power hardware mass offsets extra propellant at this Δv."
        )

    if mission.plane_change_deg > 0.05 and mission.plane_change_penalty_mps > 0:
        lines.append(
            f"Inclination optimization: folding the {mission.plane_change_deg:.1f}° turn into the transfer "
            f"({mission.opt_di1_deg:.2f}° perigee + {mission.opt_di2_deg:.2f}° apogee) adds only "
            f"{mission.plane_change_penalty_mps:.1f} m/s above a coplanar raise."
        )

    return tuple(lines)


def analyze_mission(
    db: PropulsionDatabase,
    class_code: str,
    payload_kg: float,
    spec: MissionSpec,
    assumptions: ScreeningAssumptions | None = None,
    sort_by: SortMode = "isp",
) -> TradeStudyReport:
    """
    End-to-end Sprint 2 orchestrator:
      MissionSpec -> MissionAnalysis -> Audited Axis-4 Screening -> Per-Variant Trajectory Plans -> Commentary.
    """
    mission = compute_mission_analysis(spec, db=db)

    # Optional per-variant low-thrust spiral delta-v accounting
    dv_overrides: dict[str, float] | None = None
    if spec.apply_spiral_dv_penalty and mission.onboard_dv_spiral_mps > mission.onboard_dv_impulsive_mps:
        dv_overrides = {
            v.variant_name: mission.onboard_dv_spiral_mps
            for v in db.variants
            if not v.is_propellantless and _is_low_thrust_variant(v)
        }

    screening = evaluate_all_variants(
        db=db,
        class_code=class_code,
        payload_kg=payload_kg,
        onboard_dv_mps=mission.onboard_dv_impulsive_mps,
        mission_window_days=spec.mission_window_days,
        mission_label=spec.label,
        assumptions=assumptions,
        sort_by=sort_by,
        per_variant_dv_overrides=dv_overrides,
    )

    plans = {
        ev.variant.variant_name: classify_variant_trajectory(ev, mission)
        for ev in screening.all_evaluations
    }
    commentary = _build_trade_commentary(mission, screening, plans)

    return TradeStudyReport(
        mission=mission,
        screening=screening,
        trajectory_plans=plans,
        trade_commentary=commentary,
        provenance_mode="ANALYTIC",
    )
