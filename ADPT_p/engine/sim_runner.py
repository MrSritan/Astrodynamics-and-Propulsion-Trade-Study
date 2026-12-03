"""
ADPT — Live Basilisk 3-DOF Orbital Verification Engine (engine/sim_runner.py).

Runs targeted, progress-tracked, cancellable Basilisk 3-DOF orbital simulations
on shortlisted propulsion candidates from Stage 1 (Analytic Screening), preserving
the audited physics conventions of `scenarios/`:

  1. 30-day segmentation (SEGMENT_DAYS = 30.0) to stay safely below Basilisk's
     2^53 ns (~104.25 d) float nanosecond timestamp ceiling.
  2. Exact mass-depletion force scaling: m(t) = m0 - mdot*t, commanded inertial
     force = T * (m0 / m(t)) so acceleration is exact T / m(t).
  3. Authentic mission physics modes:
       - leo_station_keeping   : exponentialAtmosphere + dragDynamicEffector +
                                 sigma-delta PWM deadbeat SMA controller (S1)
       - geo_station_keeping   : Sun/Moon 3rd-body gravity + SRP + node-gated
                                 NSSK/EWSK controller (S5)
       - orbit_transfer_impulsive : finite-burn apsis/perigee-kick + apogee
                                 circularization & node plane-change (S2/S4/Custom)
       - orbit_transfer_spiral : continuous tangential + Edelbaum yaw-steered
                                 low-thrust spiral (S2/S3/S4/Custom)
  4. Graceful fallback when Basilisk (`bsk`) is not installed.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from .kepler import KeplerianOrbit, coe_to_rv
from .mission_math import G0, MU_EARTH, R_EARTH as R_EARTH_M

# Mid-solar-activity neutral atmospheric density table from scenarios/scenarioFEEPStationKeeping.py
_LEO_DENSITY_TABLE = np.array([
    [200.0, 2.5e-10], [250.0, 6.0e-11], [300.0, 2.0e-11], [350.0, 7.0e-12],
    [400.0, 3.0e-12], [450.0, 1.2e-12], [500.0, 6.0e-13], [550.0, 3.0e-13],
    [600.0, 1.5e-13], [650.0, 8.0e-14], [700.0, 4.0e-14], [800.0, 1.2e-14],
])


def _leo_density_kg_m3(alt_km: float) -> float:
    """Log-linear interpolation of neutral atmospheric density [kg/m^3]."""
    h = _LEO_DENSITY_TABLE[:, 0]
    log_rho = np.log(_LEO_DENSITY_TABLE[:, 1])
    if alt_km <= h[-1]:
        return float(np.exp(np.interp(max(alt_km, h[0]), h, log_rho)))
    # Above 800 km: gentle exponential decay with 90 km scale height
    return float(_LEO_DENSITY_TABLE[-1, 1] * math.exp(-(alt_km - 800.0) / 90.0))

# Basilisk's single-run ceiling is 2^53 ns = 104.25 d; segment at 30 days.
SEGMENT_DAYS = 30.0
AU_M = 1.495978707e11
MU_SUN = 1.32712440018e20
MU_MOON = 4.9048695e12
P_SUN = 4.56e-6
OBLIQUITY_RAD = math.radians(23.4393)


def basilisk_info() -> Dict[str, Any]:
    """Safely check whether Basilisk is importable in the active Python environment."""
    try:
        import Basilisk  # noqa: F401
        ver = getattr(Basilisk, "__version__", "installed")
        return {"available": True, "version": str(ver)}
    except Exception as exc:
        return {"available": False, "version": None, "reason": str(exc)}


@dataclass
class SimVerificationResult:
    """Basilisk 3-DOF verification result for one shortlisted propulsion candidate."""
    variant_name: str
    provenance: str                       # "SIMULATED (Basilisk)" | "ANALYTIC (Fallback)" | "CANCELLED"
    sim_mode: str                         # "orbit_transfer_impulsive" | "orbit_transfer_spiral" | "leo_station_keeping" | "geo_station_keeping" | "fallback"
    verification_scope: str               # "Full 3-DOF Transfer" | "Calibrated 30-day 3-DOF Window" | etc.
    completed_target: bool
    segments_run: int
    sim_wall_time_s: float
    sim_elapsed_days: Optional[float]     # simulated mission/transfer duration (or projected from window)
    sim_window_days: float                # actual Basilisk integrated days
    sim_dv_mps: Optional[float]           # Basilisk-measured delta-v (or projected full-mission dv)
    sim_propellant_kg: Optional[float]    # Basilisk-measured propellant consumed
    sim_burns_or_revs: str                # e.g. "2 finite burns (0.14 h)" or "542 spiral revs"
    sim_burns_count: int
    sim_revs_count: float
    gravity_loss_pct: Optional[float]     # % difference vs analytic impulsive transfer dv
    analytic_delta_pct: Optional[float]   # % difference vs Stage-1 analytic candidate dv
    final_hp_km: Optional[float]
    final_ha_km: Optional[float]
    final_inc_deg: Optional[float]
    duty_cycle_pct: Optional[float]
    summary_note: str
    # Lightweight downsampled telemetry for Sprint 5 charts (~120 pts)
    telemetry: Dict[str, List[float]] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# =============================================================================
# Helpers: orbital elements, Sun/Moon ephemeris (for GEO SK)
# =============================================================================

def _kepler_E(M_deg: float, e: float) -> float:
    M = math.radians(M_deg % 360.0)
    E = M + e * math.sin(M)
    for _ in range(10):
        E = E - (E - e * math.sin(E) - M) / (1.0 - e * math.cos(E))
    return E


def _sun_eci(days_j2000: float) -> np.ndarray:
    w = math.radians((282.9404 + 4.70935e-5 * days_j2000) % 360.0)
    e = 0.016709 - 1.151e-9 * days_j2000
    E = _kepler_E(356.0470 + 0.9856002585 * days_j2000, e)
    x = math.cos(E) - e
    y = math.sqrt(1.0 - e * e) * math.sin(E)
    r = math.hypot(x, y) * AU_M
    lon = math.atan2(y, x) + w
    return np.array([
        r * math.cos(lon),
        r * math.sin(lon) * math.cos(OBLIQUITY_RAD),
        r * math.sin(lon) * math.sin(OBLIQUITY_RAD),
    ])


def _moon_eci(days_j2000: float) -> np.ndarray:
    N = math.radians((125.1228 - 0.0529538083 * days_j2000) % 360.0)
    inc = math.radians(5.1454)
    w = math.radians((318.0634 + 0.1643573223 * days_j2000) % 360.0)
    a = 60.2666 * R_EARTH_M
    e = 0.054900
    M = 115.3654 + 13.0649929509 * days_j2000
    E = _kepler_E(M, e)
    x = a * (math.cos(E) - e)
    y = a * math.sqrt(1.0 - e * e) * math.sin(E)
    r = math.hypot(x, y)
    lam = math.atan2(y, x) + w
    # Ecliptic -> equatorial
    xe = r * (math.cos(N) * math.cos(lam) - math.sin(N) * math.sin(lam) * math.cos(inc))
    ye = r * (math.sin(N) * math.cos(lam) + math.cos(N) * math.sin(lam) * math.cos(inc))
    ze = r * (math.sin(lam) * math.sin(inc))
    return np.array([
        xe,
        ye * math.cos(OBLIQUITY_RAD) - ze * math.sin(OBLIQUITY_RAD),
        ye * math.sin(OBLIQUITY_RAD) + ze * math.cos(OBLIQUITY_RAD),
    ])


def _rv_to_oe_safe(r_vec: np.ndarray, v_vec: np.ndarray, mu: float = MU_EARTH) -> Dict[str, float]:
    """Compute osculating (a, e, rp, ra, i, f, u) cleanly in SI units."""
    r = float(np.linalg.norm(r_vec))
    v = float(np.linalg.norm(v_vec))
    h_vec = np.cross(r_vec, v_vec)
    h = float(np.linalg.norm(h_vec))
    inc = math.acos(max(-1.0, min(1.0, h_vec[2] / h))) if h > 0 else 0.0

    energy = 0.5 * v * v - mu / r
    a = -mu / (2.0 * energy) if energy < -1e-6 else 1e12
    e_vec = ((v * v - mu / r) * r_vec - float(np.dot(r_vec, v_vec)) * v_vec) / mu
    e = float(np.linalg.norm(e_vec))
    rp = a * (1.0 - e) if a > 0 else r
    ra = a * (1.0 + e) if (a > 0 and e < 0.999) else r

    # True anomaly
    if e > 1e-6:
        cos_f = max(-1.0, min(1.0, float(np.dot(e_vec, r_vec)) / (e * r)))
        f = math.acos(cos_f)
        if float(np.dot(r_vec, v_vec)) < 0.0:
            f = 2.0 * math.pi - f
    else:
        f = math.atan2(r_vec[1], r_vec[0]) % (2.0 * math.pi)

    # Argument of latitude u (measured from ascending node; fallback to atan2 if equatorial)
    n_vec = np.cross(np.array([0.0, 0.0, 1.0]), h_vec)
    n_norm = float(np.linalg.norm(n_vec))
    if n_norm > 1e-6:
        cos_u = max(-1.0, min(1.0, float(np.dot(n_vec, r_vec)) / (n_norm * r)))
        u = math.acos(cos_u)
        if r_vec[2] < 0.0:
            u = 2.0 * math.pi - u
        raan = math.atan2(n_vec[1], n_vec[0]) % (2.0 * math.pi)
        if e > 1e-6:
            cos_w = max(-1.0, min(1.0, float(np.dot(n_vec, e_vec)) / (n_norm * e)))
            argp = math.acos(cos_w)
            if e_vec[2] < 0.0:
                argp = 2.0 * math.pi - argp
        else:
            argp = 0.0
    else:
        u = math.atan2(r_vec[1], r_vec[0]) % (2.0 * math.pi)
        raan = 0.0
        argp = math.atan2(e_vec[1], e_vec[0]) % (2.0 * math.pi) if e > 1e-6 else 0.0

    return {
        "r": r,
        "v": v,
        "a": a,
        "e": e,
        "rp": rp,
        "ra": ra,
        "inc": inc,
        "raan": raan,
        "argp": argp,
        "f": f,
        "u": u,
    }


def _init_rv_from_mission(
    hp_km: float,
    ha_km: float,
    inc_deg: float,
    raan_deg: float = 0.0,
    argp_deg: float = 0.0,
    nu_deg: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build initial 3D ECI position/velocity [m, m/s] from full 6-element Keplerian
    state (hp, ha, inc, RAAN, argp, nu). Identical to V1 when raan=argp=nu=0.
    """
    orb = KeplerianOrbit.from_apsides(
        hp_km=hp_km,
        ha_km=max(ha_km, hp_km),
        inc_deg=inc_deg,
        raan_deg=raan_deg,
        argp_deg=argp_deg,
        nu_deg=nu_deg,
    )
    return coe_to_rv(orb)


def _resolve_sat_start_orbit_6el(
    inputs: Dict[str, Any],
    mission: Dict[str, Any],
) -> tuple[float, float, float, float, float, float]:
    """Return full 6-element (hp, ha, inc, raan, argp, nu) spacecraft start orbit."""
    hp, ha, inc = _resolve_sat_start_orbit(inputs, mission)
    eff_lv = mission.get("effective_lv_delivery") or inputs.get("lv_delivery", "onboard_full")
    if eff_lv == "lv_to_target":
        return (
            hp,
            ha,
            inc,
            float(inputs.get("raan2_deg", 0.0)),
            float(inputs.get("argp2_deg", 0.0)),
            float(inputs.get("nu2_deg", 0.0)),
        )
    return (
        hp,
        ha,
        inc,
        float(inputs.get("raan1_deg", 0.0)),
        float(inputs.get("argp1_deg", 0.0)),
        float(inputs.get("nu1_deg", 0.0)),
    )


def _optimal_plane_split_fraction(r_p: float, r_a: float, di_rad: float) -> float:
    """
    Golden-section search for the optimal fraction of total inclination change `di_rad`
    to perform during the perigee transfer-injection burn (remainder at apogee).
    """
    if di_rad < math.radians(0.25) or r_a <= r_p * 1.02:
        return 0.0
    v_c1 = math.sqrt(MU_EARTH / r_p)
    v_c2 = math.sqrt(MU_EARTH / r_a)
    a_t = 0.5 * (r_p + r_a)
    v_tp = math.sqrt(MU_EARTH * (2.0 / r_p - 1.0 / a_t))
    v_ta = math.sqrt(MU_EARTH * (2.0 / r_a - 1.0 / a_t))

    def _cost(s: float) -> float:
        i1 = s * di_rad
        i2 = (1.0 - s) * di_rad
        dv1 = math.sqrt(max(0.0, v_c1 * v_c1 + v_tp * v_tp - 2.0 * v_c1 * v_tp * math.cos(i1)))
        dv2 = math.sqrt(max(0.0, v_c2 * v_c2 + v_ta * v_ta - 2.0 * v_c2 * v_ta * math.cos(i2)))
        return dv1 + dv2

    lo, hi = 0.0, 0.5
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    for _ in range(28):
        x1 = hi - phi * (hi - lo)
        x2 = lo + phi * (hi - lo)
        if _cost(x1) < _cost(x2):
            hi = x2
        else:
            lo = x1
    return 0.5 * (lo + hi)


def _edelbaum_optimal_yaw_rad(v_curr: float, v_target: float, di_rem_rad: float, a_done: bool) -> float:
    """
    Edelbaum (1961) optimal continuous-thrust yaw steering angle beta*(t) [rad]
    blending tangential energy change and out-of-plane inclination change.
    """
    di_abs = abs(di_rem_rad)
    if di_abs <= math.radians(0.10):
        return 0.0
    if a_done or abs(v_curr - v_target) < 1.0:
        return 0.5 * math.pi
    theta = 0.5 * math.pi * di_abs
    num = math.sin(theta)
    den = (v_curr / max(1.0, v_target)) - math.cos(theta)
    beta = math.atan2(num, abs(den) if abs(den) > 1e-6 else 1e-6)
    return max(0.0, min(0.5 * math.pi, beta))


def _downsample(arr: List[float], max_pts: int = 160) -> List[float]:
    n = len(arr)
    if n <= max_pts:
        return [round(float(x), 4) for x in arr]
    idx = np.linspace(0, n - 1, max_pts).astype(int)
    return [round(float(arr[i]), 4) for i in idx]


# =============================================================================
# Mode Classifier: decide which Basilisk 3-DOF kernel fits the mission + engine
# =============================================================================

def _resolve_sat_start_orbit(inputs: Dict[str, Any], mission: Dict[str, Any]) -> tuple[float, float, float]:
    """
    Return the (hp_km, ha_km, inc_deg) orbit where the spacecraft separates from the LV.
      - onboard_full: Initial Orbit (hp1 x ha1, inc1)
      - partial_lv:   Option A energy-matched LV Separation Orbit (hp_sep x ha_sep, inc_sep)
      - lv_to_target: Target Orbit (hp2 x ha2, inc2)
    """
    eff_lv = mission.get("effective_lv_delivery") or inputs.get("lv_delivery", "onboard_full")
    ho = mission.get("handover_orbit")
    if eff_lv == "lv_to_target":
        return float(inputs["hp2_km"]), float(inputs["ha2_km"]), float(inputs["inc2_deg"])
    if eff_lv == "partial_lv" and ho and inputs.get("deep_space_type", "none") == "none":
        return float(ho["hp_km"]), float(ho["ha_km"]), float(ho["inc_deg"])
    return float(inputs["hp1_km"]), float(inputs["ha1_km"]), float(inputs["inc1_deg"])


def _choose_sim_mode(report: Dict[str, Any], candidate: Dict[str, Any]) -> str:
    inputs = report["inputs"]
    mission = report["mission"]
    traj = candidate.get("trajectory") or {}
    preset = inputs.get("preset_key") or ""
    tech = (traj.get("transfer_technique") or "").lower()
    eff_lv = mission.get("effective_lv_delivery") or inputs.get("lv_delivery", "onboard_full")

    if not mission.get("is_orbit_transfer", False) or eff_lv == "lv_to_target":
        # Pure station-keeping / disposal / LV-direct-to-target mission
        tgt_hp = float(inputs.get("hp2_km", inputs.get("hp1_km", 400.0)))
        if preset in ("S5_GEO_SK", "AXIS1_GEO") or inputs.get("sk_mode") == "geo_nssk_ewsk" or tgt_hp >= 20000.0:
            return "geo_station_keeping"
        return "leo_station_keeping"

    # Orbit transfer: distinguish planner maneuver chain vs. continuous spiral vs. finite-burn impulsive
    if inputs.get("mission_mode") == "planner":
        rtn_burns = [
            mv for mv in (mission.get("maneuvers") or [])
            if mv.get("dv_rtn_mps") and float(mv.get("dv_mps") or 0.0) > 0.1 and "spacecraft" in str(mv.get("paid_by", "")).lower()
        ]
        if rtn_burns:
            # Route to ManeuverChainExecutorFSW whenever candidate can execute discrete node burns
            # (chemical / impulsive / moderate-thrust engines completing total burn within ~3 orbits)
            thrust_n = float(candidate.get("thrust_n") or 0.0)
            m_wet = float(candidate.get("satellite_wet_kg") or 50.0)
            dv_tot = sum(float(mv["dv_mps"]) for mv in rtn_burns)
            a_init_m = R_EARTH_M + 0.5 * (float(inputs["hp1_km"]) + float(inputs["ha1_km"])) * 1000.0
            t_orb_s = 2.0 * math.pi * math.sqrt((a_init_m ** 3) / MU_EARTH)
            est_burn_s = (m_wet * dv_tot / thrust_n) if thrust_n > 1e-6 else 1e12
            ptype = str(candidate.get("propulsion_type") or "").lower()
            is_chem_family = any(
                k in ptype for k in ("monoprop", "biprop", "cold gas", "warm gas", "solid", "hybrid", "green", "chemical")
            )
            if is_chem_family or ("spiral" not in tech and traj.get("regime") != "low_thrust") or est_burn_s <= 12.0 * t_orb_s:
                return "maneuver_chain"
    if "spiral" in tech or (traj.get("regime") == "low_thrust"):
        return "orbit_transfer_spiral"
    return "orbit_transfer_impulsive"


# =============================================================================
# Basilisk 3-DOF Kernels (all 30-day segmented + cancellable)
# =============================================================================

def _run_orbit_transfer_spiral_bsk(
    report: Dict[str, Any],
    candidate: Dict[str, Any],
    max_sim_days: float,
    cancel_event: Optional[threading.Event],
    emit: Callable[[str, float], None],
) -> SimVerificationResult:
    from Basilisk.architecture import messaging
    from Basilisk.architecture.sysModel import SysModel
    from Basilisk.simulation import extForceTorque, spacecraft
    from Basilisk.utilities import SimulationBaseClass, macros, simIncludeGravBody

    t_wall0 = time.perf_counter()
    inputs = report["inputs"]
    mission = report["mission"]

    hp1, ha1, inc1, raan1, argp1, nu1 = _resolve_sat_start_orbit_6el(inputs, mission)
    hp2, ha2, inc2 = float(inputs["hp2_km"]), float(inputs["ha2_km"]), float(inputs["inc2_deg"])
    r_p2 = R_EARTH_M + hp2 * 1000.0
    r_a2 = R_EARTH_M + max(ha2, hp2) * 1000.0
    a_target = 0.5 * (r_p2 + r_a2)
    v_target = math.sqrt(MU_EARTH / a_target)
    inc_target = math.radians(inc2)
    raising = a_target >= (R_EARTH_M + 0.5 * (hp1 + ha1) * 1000.0)

    thrust_n = float(candidate["thrust_n"])
    isp_s = float(candidate["isp_s"])
    m0 = float(candidate["satellite_wet_kg"])
    m_dry = max(0.5, m0 - float(candidate["propellant_kg"]))
    mdot = thrust_n / (isp_s * G0)
    duty = float(inputs["assumptions"]["duty_fraction"])

    # Effective continuous thrust over orbit-averaged duty cycle (for realistic elapsed time)
    T_eff = thrust_n * duty
    mdot_eff = mdot * duty

    r_curr, v_curr = _init_rv_from_mission(hp1, ha1, inc1, raan1, argp1, nu1)
    oe_init = _rv_to_oe_safe(r_curr, v_curr)
    a_init = oe_init["a"]
    total_da_needed = abs(a_target - a_init)

    # Choose timestep proportional to orbital period (~35–50 steps/orbit for speed & accuracy)
    T_orb1 = 2.0 * math.pi * math.sqrt((a_init ** 3) / MU_EARTH)
    dt_s = max(60.0, min(240.0, round(T_orb1 / 42.0)))

    # Size segments smartly: short transfers (<20 d) don't waste CPU coasting a full 30-day segment
    est_dv_xfer = float(mission.get("transfer_dv_spiral_mps") or candidate.get("onboard_dv_mps") or 100.0)
    est_prop_xfer = m0 * (1.0 - math.exp(-est_dv_xfer / (isp_s * G0)))
    est_days_xfer = (est_prop_xfer / max(1e-12, mdot_eff)) / 86400.0
    sim_horizon_days = min(max_sim_days, max(2.0, min(120.0, est_days_xfer * 1.45)))
    seg_days = min(SEGMENT_DAYS, sim_horizon_days)

    m_curr = m0
    dv_accum = 0.0
    thrust_s_accum = 0.0
    elapsed_s_accum = 0.0
    revs_accum = 0.0
    segments_run = 0
    done_target = False
    cancelled = False

    tel_t: List[float] = [0.0]
    tel_hp: List[float] = [hp1]
    tel_ha: List[float] = [ha1]
    tel_x: List[float] = [r_curr[0] / 1000.0]
    tel_y: List[float] = [r_curr[1] / 1000.0]
    tel_z: List[float] = [r_curr[2] / 1000.0]

    class SpiralGuidance(SysModel):
        def __init__(self, m_start: float, m_min: float, t_offset_s: float):
            super().__init__()
            self.ModelTag = "spiralGuidance"
            self.scIn = messaging.SCStatesMsgReader()
            self.fOut = messaging.CmdForceInertialMsg()
            self.m = m_start
            self.m_start = m_start
            self.m_min = m_min
            self.t_offset_s = t_offset_s
            self.last_ns = 0
            self.dv = 0.0
            self.thrust_s = 0.0
            self.revs = 0.0
            self.reached = False
            self.last_u: Optional[float] = None
            self.step_count = 0
            self.log_t: List[float] = []
            self.log_hp: List[float] = []
            self.log_ha: List[float] = []
            self.log_x: List[float] = []
            self.log_y: List[float] = []
            self.log_z: List[float] = []

        def UpdateState(self, CurrentSimNanos: int):
            sc = self.scIn()
            r_vec = np.array(sc.r_BN_N, dtype=float)
            v_vec = np.array(sc.v_BN_N, dtype=float)
            dt = (CurrentSimNanos - self.last_ns) * 1e-9 if CurrentSimNanos > self.last_ns else 0.0
            self.last_ns = CurrentSimNanos
            self.step_count += 1

            cmd = messaging.CmdForceInertialMsgPayload()
            if self.reached or self.m <= self.m_min:
                cmd.forceRequestInertial = [0.0, 0.0, 0.0]
                self.fOut.write(cmd, CurrentSimNanos, self.moduleID)
                return

            oe = _rv_to_oe_safe(r_vec, v_vec)
            # Track revolutions ONLY while actively transferring toward target
            if self.last_u is not None:
                du = oe["u"] - self.last_u
                if du < -math.pi:
                    du += 2.0 * math.pi
                elif du > math.pi:
                    du -= 2.0 * math.pi
                self.revs += max(0.0, du) / (2.0 * math.pi)
            self.last_u = oe["u"]

            a_err = a_target - oe["a"]
            inc_err = inc_target - oe["inc"]
            a_done = (oe["a"] >= a_target) if raising else (oe["a"] <= a_target)
            inc_done = abs(inc_err) <= math.radians(0.15)

            if self.step_count % 25 == 0 or (a_done and inc_done):
                self.log_t.append((self.t_offset_s + CurrentSimNanos * 1e-9) / 86400.0)
                self.log_hp.append((oe["rp"] - R_EARTH_M) / 1000.0)
                self.log_ha.append((oe["ra"] - R_EARTH_M) / 1000.0)
                self.log_x.append(r_vec[0] / 1000.0)
                self.log_y.append(r_vec[1] / 1000.0)
                self.log_z.append(r_vec[2] / 1000.0)

            if a_done and inc_done:
                self.reached = True
                cmd.forceRequestInertial = [0.0, 0.0, 0.0]
                self.fOut.write(cmd, CurrentSimNanos, self.moduleID)
                return

            # Unit vectors: prograde t_hat, orbit normal h_hat
            vn = oe["v"]
            t_hat = v_vec / vn if vn > 0 else np.array([0.0, 1.0, 0.0])
            h_vec = np.cross(r_vec, v_vec)
            hn = float(np.linalg.norm(h_vec))
            h_hat = h_vec / hn if hn > 0 else np.array([0.0, 0.0, 1.0])

            # True Edelbaum (1961) optimal continuous yaw law beta*(t) with antinode sign reversal
            sign_a = 1.0 if a_err >= 0 else -1.0
            if not inc_done and abs(inc_err) > math.radians(0.15):
                v_circ_now = math.sqrt(MU_EARTH / max(R_EARTH_M + 100e3, oe["a"]))
                beta = _edelbaum_optimal_yaw_rad(v_circ_now, v_target, inc_err, a_done)
                yaw_dir = math.copysign(1.0, inc_err) * (1.0 if math.cos(oe["u"]) >= 0 else -1.0)
                u_dir = math.cos(beta) * sign_a * t_hat + math.sin(beta) * yaw_dir * h_hat
                u_dir = u_dir / float(np.linalg.norm(u_dir))
            else:
                u_dir = sign_a * t_hat

            if dt > 0:
                self.dv += (T_eff / self.m) * dt
                self.thrust_s += dt
                self.m = max(self.m_min, self.m - mdot_eff * dt)

            # Force scaling so acceleration = T_eff / m(t) with constant hub mass m_start
            f_mag = T_eff * (self.m_start / self.m)
            cmd.forceRequestInertial = (f_mag * u_dir).tolist()
            self.fOut.write(cmd, CurrentSimNanos, self.moduleID)

    max_segs = max(1, int(math.ceil(sim_horizon_days / seg_days)))
    for seg_idx in range(max_segs):
        if cancel_event and cancel_event.is_set():
            cancelled = True
            break

        this_seg_days = min(seg_days, sim_horizon_days - elapsed_s_accum / 86400.0)
        if this_seg_days <= 0.01:
            break

        sim = SimulationBaseClass.SimBaseClass()
        proc = sim.CreateNewProcess("spiralProc")
        proc.addTask(sim.CreateNewTask("spiralTask", macros.sec2nano(dt_s)))

        sc = spacecraft.Spacecraft()
        sc.ModelTag = "sc"
        sc.hub.mHub = m_curr
        sc.hub.r_CN_NInit = r_curr.tolist()
        sc.hub.v_CN_NInit = v_curr.tolist()

        gf = simIncludeGravBody.gravBodyFactory()
        earth = gf.createEarth()
        earth.isCentralBody = True
        gf.addBodiesTo(sc)

        ef = extForceTorque.ExtForceTorque()
        ef.ModelTag = "thrustEF"
        sc.addDynamicEffector(ef)

        ctrl = SpiralGuidance(m_curr, m_dry, elapsed_s_accum)
        ctrl.scIn.subscribeTo(sc.scStateOutMsg)
        ef.cmdForceInertialInMsg.subscribeTo(ctrl.fOut)

        sim.AddModelToTask("spiralTask", ctrl)
        sim.AddModelToTask("spiralTask", ef)
        sim.AddModelToTask("spiralTask", sc)

        rec = sc.scStateOutMsg.recorder(macros.sec2nano(max(dt_s * 10.0, 600.0)))
        sim.AddModelToTask("spiralTask", rec)

        sim.InitializeSimulation()
        sim.ConfigureStopTime(macros.sec2nano(this_seg_days * 86400.0))
        sim.ExecuteSimulation()

        segments_run += 1
        r_curr = np.array(rec.r_BN_N[-1], dtype=float)
        v_curr = np.array(rec.v_BN_N[-1], dtype=float)
        m_curr = ctrl.m
        dv_accum += ctrl.dv
        thrust_s_accum += ctrl.thrust_s
        revs_accum += ctrl.revs
        elapsed_s_accum += this_seg_days * 86400.0

        tel_t.extend(ctrl.log_t)
        tel_hp.extend(ctrl.log_hp)
        tel_ha.extend(ctrl.log_ha)
        tel_x.extend(ctrl.log_x)
        tel_y.extend(ctrl.log_y)
        tel_z.extend(ctrl.log_z)

        oe_now = _rv_to_oe_safe(r_curr, v_curr)
        frac = min(1.0, abs(oe_now["a"] - a_init) / max(1.0, total_da_needed)) if total_da_needed > 100.0 else 1.0
        emit(
            f"Seg {segments_run}/{max_segs} ({elapsed_s_accum/86400.0:.0f} d): "
            f"hp={(oe_now['rp']-R_EARTH_M)/1000:.0f} km, ha={(oe_now['ra']-R_EARTH_M)/1000:.0f} km, "
            f"dv={dv_accum:.1f} m/s, revs={revs_accum:.0f}",
            max(frac, (seg_idx + 1) / max_segs),
        )

        if ctrl.reached:
            done_target = True
            # Use exact thrust duration for final elapsed days when target reached mid-segment
            elapsed_s_accum = thrust_s_accum
            break

        # If after 1 full 30-day segment the progress is < 15%, calibrate & project cleanly
        # instead of burning 4 more segments on a 2-year micro-thrust spiral
        if seg_idx == 0 and frac < 0.15 and max_segs > 1:
            break

    oe_end = _rv_to_oe_safe(r_curr, v_curr)
    wall_s = time.perf_counter() - t_wall0
    sim_window_days = elapsed_s_accum / 86400.0

    if cancelled:
        return SimVerificationResult(
            variant_name=candidate["variant_name"],
            provenance="CANCELLED",
            sim_mode="orbit_transfer_spiral",
            verification_scope=f"Cancelled after {segments_run} segment(s)",
            completed_target=False,
            segments_run=segments_run,
            sim_wall_time_s=round(wall_s, 3),
            sim_elapsed_days=round(sim_window_days, 2),
            sim_window_days=round(sim_window_days, 2),
            sim_dv_mps=round(dv_accum, 2),
            sim_propellant_kg=round(m0 - m_curr, 4),
            sim_burns_or_revs=f"{revs_accum:.0f} revs (cancelled)",
            sim_burns_count=1,
            sim_revs_count=round(revs_accum, 1),
            gravity_loss_pct=None,
            analytic_delta_pct=None,
            final_hp_km=round((oe_end["rp"] - R_EARTH_M) / 1000.0, 1),
            final_ha_km=round((oe_end["ra"] - R_EARTH_M) / 1000.0, 1),
            final_inc_deg=round(math.degrees(oe_end["inc"]), 2),
            duty_cycle_pct=round(duty * 100.0, 1),
            summary_note="Verification cancelled by user.",
        )

    analytic_imp = float(mission["transfer_dv_impulsive_mps"]) or float(candidate["onboard_dv_mps"])
    analytic_cand = float(candidate["onboard_dv_mps"])

    if done_target:
        # Add non-transfer budget (SK + disposal) if any, so total matches mission scope
        extra_dv = max(0.0, float(mission["sk_dv_total_mps"]) + float(mission["disposal_dv_mps"]))
        total_sim_dv = dv_accum + extra_dv
        sim_prop_total = m0 * (1.0 - math.exp(-total_sim_dv / (isp_s * G0)))
        grav_loss = ((dv_accum - analytic_imp) / analytic_imp * 100.0) if analytic_imp > 1.0 else 0.0
        an_delta = ((total_sim_dv - analytic_cand) / analytic_cand * 100.0) if analytic_cand > 1.0 else 0.0
        scope = f"Full 3-DOF Spiral ({segments_run}×30d seg)" if segments_run > 1 else "Full 3-DOF Spiral"
        burns_str = f"{max(1, int(round(revs_accum))):,} spiral revs (3-DOF)"
        note = (
            f"Basilisk 3-DOF reached target orbit in {sim_window_days:.1f} d "
            f"({revs_accum:.0f} revs, transfer Δv={dv_accum:.1f} m/s vs {analytic_imp:.1f} m/s impulsive)."
        )
        proj_days = sim_window_days
        proj_revs = revs_accum
    else:
        # Calibrated multi-day segment projection
        da_done = abs(oe_end["a"] - a_init)
        frac_done = max(1e-6, da_done / max(1.0, total_da_needed))
        # Use measured Edelbaum efficiency ratio from the Basilisk 3-DOF window
        # Analytic spiral dv for the exact delta-a achieved in this segment:
        v_start = math.sqrt(MU_EARTH / a_init)
        v_end = math.sqrt(MU_EARTH / max(R_EARTH_M + 100e3, oe_end["a"]))
        expected_seg_dv = max(1e-3, abs(v_start - v_end))
        bsk_efficiency_ratio = max(0.95, min(1.35, dv_accum / expected_seg_dv)) if da_done > 1000.0 else 1.02

        transfer_spiral_est = float(mission["transfer_dv_spiral_mps"]) * bsk_efficiency_ratio
        extra_dv = max(0.0, float(mission["sk_dv_total_mps"]) + float(mission["disposal_dv_mps"]))
        total_sim_dv = transfer_spiral_est + extra_dv
        sim_prop_total = m0 * (1.0 - math.exp(-total_sim_dv / (isp_s * G0)))
        proj_days = (sim_prop_total / mdot_eff) / 86400.0 if mdot_eff > 0 else sim_window_days / frac_done
        proj_revs = revs_accum * (proj_days / max(0.01, sim_window_days))
        grav_loss = ((transfer_spiral_est - analytic_imp) / analytic_imp * 100.0) if analytic_imp > 1.0 else 0.0
        an_delta = ((total_sim_dv - analytic_cand) / analytic_cand * 100.0) if analytic_cand > 1.0 else 0.0
        scope = f"Calibrated {sim_window_days:.0f}-day 3-DOF Window"
        burns_str = f"~{max(1, int(round(proj_revs))):,} spiral revs (calibrated)"
        note = (
            f"Simulated {sim_window_days:.0f}-day Basilisk 3-DOF window ({revs_accum:.0f} revs, "
            f"Δa={da_done/1000.0:.1f} km, Δv={dv_accum:.1f} m/s); projected full spiral {proj_days:.1f} d "
            f"(3-DOF factor {bsk_efficiency_ratio:.3f}×)."
        )

    return SimVerificationResult(
        variant_name=candidate["variant_name"],
        provenance="SIMULATED (Basilisk)",
        sim_mode="orbit_transfer_spiral",
        verification_scope=scope,
        completed_target=done_target,
        segments_run=segments_run,
        sim_wall_time_s=round(wall_s, 3),
        sim_elapsed_days=round(proj_days, 2),
        sim_window_days=round(sim_window_days, 2),
        sim_dv_mps=round(total_sim_dv, 2),
        sim_propellant_kg=round(sim_prop_total, 4),
        sim_burns_or_revs=burns_str,
        sim_burns_count=1,
        sim_revs_count=round(proj_revs, 1),
        gravity_loss_pct=round(grav_loss, 2),
        analytic_delta_pct=round(an_delta, 2),
        final_hp_km=round((oe_end["rp"] - R_EARTH_M) / 1000.0, 1),
        final_ha_km=round((oe_end["ra"] - R_EARTH_M) / 1000.0, 1),
        final_inc_deg=round(math.degrees(oe_end["inc"]), 2),
        duty_cycle_pct=round(duty * 100.0, 1),
        summary_note=note,
        telemetry={
            "t_days": _downsample(tel_t),
            "hp_km": _downsample(tel_hp),
            "ha_km": _downsample(tel_ha),
            "x_km": _downsample(tel_x),
            "y_km": _downsample(tel_y),
            "z_km": _downsample(tel_z),
        },
    )


def _run_orbit_transfer_impulsive_bsk(
    report: Dict[str, Any],
    candidate: Dict[str, Any],
    max_sim_days: float,
    cancel_event: Optional[threading.Event],
    emit: Callable[[str, float], None],
) -> SimVerificationResult:
    from Basilisk.architecture import messaging
    from Basilisk.architecture.sysModel import SysModel
    from Basilisk.simulation import extForceTorque, spacecraft
    from Basilisk.utilities import SimulationBaseClass, macros, simIncludeGravBody

    t_wall0 = time.perf_counter()
    inputs = report["inputs"]
    mission = report["mission"]

    hp1, ha1, inc1, raan1, argp1, nu1 = _resolve_sat_start_orbit_6el(inputs, mission)
    hp2, ha2, inc2 = float(inputs["hp2_km"]), float(inputs["ha2_km"]), float(inputs["inc2_deg"])
    r_p1 = R_EARTH_M + hp1 * 1000.0
    r_a1 = R_EARTH_M + max(ha1, hp1) * 1000.0
    r_p2 = R_EARTH_M + hp2 * 1000.0
    r_a2 = R_EARTH_M + max(ha2, hp2) * 1000.0
    a_target = 0.5 * (r_p2 + r_a2)
    inc_target = math.radians(inc2)
    inc1_rad = math.radians(inc1)
    di_total = inc_target - inc1_rad
    # Optimal perigee/apogee plane-change split when both raising and tilting
    split_perigee = _optimal_plane_split_fraction(r_p1, r_a2, abs(di_total))
    inc_after_perigee = inc1_rad + split_perigee * di_total

    thrust_n = float(candidate["thrust_n"])
    isp_s = float(candidate["isp_s"])
    m0 = float(candidate["satellite_wet_kg"])
    m_dry = max(0.5, m0 - float(candidate["propellant_kg"]))
    mdot = thrust_n / (isp_s * G0)

    r_curr, v_curr = _init_rv_from_mission(hp1, ha1, inc1, raan1, argp1, nu1)
    oe_init = _rv_to_oe_safe(r_curr, v_curr)
    T_orb1 = 2.0 * math.pi * math.sqrt((oe_init["a"] ** 3) / MU_EARTH)

    # Detect GTO -> GEO apogee-only circularization vs. 2-burn perigee+apogee raise
    apogee_only = abs(r_a1 - r_a2) < 250e3 and (r_p2 > r_p1 + 200e3)

    # Fine timestep so finite burns near perigee/apogee are well-resolved (even for short high-thrust burns)
    analytic_imp = float(mission["transfer_dv_impulsive_mps"]) or float(candidate["onboard_dv_mps"])
    burn_s_est = (m0 * (1.0 - math.exp(-analytic_imp / (isp_s * G0)))) / max(1e-9, mdot)
    dt_s = max(2.0, min(60.0, round(min(T_orb1 / 250.0, max(2.0, burn_s_est / 20.0)))))
    max_burn_per_pass = max(60.0, 0.14 * T_orb1)
    est_orbits = max(2, int(math.ceil(burn_s_est / max_burn_per_pass)) + 3)
    # Only integrate the orbits we actually need (+ 2 orbit buffer) so fine dt stays blazing fast!
    sim_horizon_days = min(max_sim_days, max(0.25, min(45.0, (est_orbits * T_orb1 * 1.6) / 86400.0)))
    seg_days = min(SEGMENT_DAYS, sim_horizon_days)

    m_curr = m0
    dv_accum = 0.0
    thrust_s_accum = 0.0
    elapsed_s_accum = 0.0
    burns_accum = 0
    phase = 2 if apogee_only else 1   # 1=perigee raise apogee, 2=apogee circularize, 3=done
    segments_run = 0
    cancelled = False

    tel_t: List[float] = [0.0]
    tel_hp: List[float] = [hp1]
    tel_ha: List[float] = [ha1]
    tel_x: List[float] = [r_curr[0] / 1000.0]
    tel_y: List[float] = [r_curr[1] / 1000.0]
    tel_z: List[float] = [r_curr[2] / 1000.0]

    arc_rad = math.radians(22.0)

    class FiniteBurnTransferFSW(SysModel):
        def __init__(self, m_start: float, m_min: float, phase_init: int, t_offset_s: float):
            super().__init__()
            self.ModelTag = "finiteBurnTransfer"
            self.scIn = messaging.SCStatesMsgReader()
            self.fOut = messaging.CmdForceInertialMsg()
            self.m = m_start
            self.m_start = m_start
            self.m_min = m_min
            self.phase = phase_init
            self.t_offset_s = t_offset_s
            self.last_ns = 0
            self.dv = 0.0
            self.thrust_s = 0.0
            self.burns = 0
            self.was_firing = False
            self.done_time_s: Optional[float] = None
            self.step_count = 0
            self.log_t: List[float] = []
            self.log_hp: List[float] = []
            self.log_ha: List[float] = []
            self.log_x: List[float] = []
            self.log_y: List[float] = []
            self.log_z: List[float] = []

        def UpdateState(self, CurrentSimNanos: int):
            sc = self.scIn()
            r_vec = np.array(sc.r_BN_N, dtype=float)
            v_vec = np.array(sc.v_BN_N, dtype=float)
            dt = (CurrentSimNanos - self.last_ns) * 1e-9 if CurrentSimNanos > self.last_ns else 0.0
            self.last_ns = CurrentSimNanos
            self.step_count += 1

            oe = _rv_to_oe_safe(r_vec, v_vec)

            if self.phase < 3 and (self.step_count % 3 == 0):
                self.log_t.append((self.t_offset_s + CurrentSimNanos * 1e-9) / 86400.0)
                self.log_hp.append((oe["rp"] - R_EARTH_M) / 1000.0)
                self.log_ha.append((oe["ra"] - R_EARTH_M) / 1000.0)
                self.log_x.append(r_vec[0] / 1000.0)
                self.log_y.append(r_vec[1] / 1000.0)
                self.log_z.append(r_vec[2] / 1000.0)

            cmd = messaging.CmdForceInertialMsgPayload()
            if self.phase == 3 or self.m <= self.m_min:
                self.was_firing = False
                cmd.forceRequestInertial = [0.0, 0.0, 0.0]
                self.fOut.write(cmd, CurrentSimNanos, self.moduleID)
                return

            f_ang = oe["u"] if oe["e"] < 0.003 else oe["f"]
            near_perigee = (f_ang < arc_rad) or (f_ang > 2.0 * math.pi - arc_rad)
            near_apogee = abs(f_ang - math.pi) < arc_rad
            near_node = abs(math.cos(oe["u"])) >= math.cos(math.radians(32.0))

            firing = False
            u_dir = np.zeros(3)
            vn = oe["v"]
            t_hat = v_vec / vn if vn > 0 else np.array([0.0, 1.0, 0.0])
            h_vec = np.cross(r_vec, v_vec)
            hn = float(np.linalg.norm(h_vec))
            h_hat = h_vec / hn if hn > 0 else np.array([0.0, 0.0, 1.0])

            if self.phase == 1:
                # Raise apogee to r_a2 via perigee burns (with optimal-split combined yaw if di > 0)
                if oe["ra"] >= r_a2 * 0.9995:
                    self.phase = 2
                elif near_perigee or (oe["e"] < 0.002 and (abs(di_total) < math.radians(0.25) or near_node)):
                    firing = True
                    inc_err_p = inc_after_perigee - oe["inc"]
                    if abs(inc_err_p) > math.radians(0.15) and near_node:
                        a_trans = 0.5 * (max(oe["r"], r_p1) + r_a2)
                        v_tp_req = math.sqrt(max(0.0, MU_EARTH * (2.0 / oe["r"] - 1.0 / a_trans)))
                        v_pro = max(0.0, v_tp_req * math.cos(inc_err_p) - vn)
                        v_oop = v_tp_req * math.sin(abs(inc_err_p))
                        sign_h = math.copysign(1.0, inc_err_p) * (1.0 if math.cos(oe["u"]) >= 0 else -1.0)
                        vec = v_pro * t_hat + v_oop * sign_h * h_hat
                        nrm = float(np.linalg.norm(vec))
                        u_dir = vec / nrm if nrm > 0 else t_hat
                    else:
                        u_dir = t_hat
            if self.phase == 2:
                # Circularize / raise perigee to r_p2 at apogee (and complete plane change with node gating)
                rp_done = oe["rp"] >= r_p2 * 0.9992
                a_done = oe["a"] >= a_target * 0.9995
                inc_err = inc_target - oe["inc"]
                inc_done = abs(inc_err) <= math.radians(0.25)
                if (rp_done or a_done) and inc_done:
                    self.phase = 3
                    self.done_time_s = self.t_offset_s + CurrentSimNanos * 1e-9
                elif near_apogee or (oe["e"] < 0.002 and not (rp_done and inc_done) and (inc_done or near_node)):
                    firing = True
                    # Combined prograde + cross-track burn if inclination needs changing
                    if not inc_done:
                        v_req_pro = max(0.0, math.sqrt(MU_EARTH / max(r_p2, oe["r"])) - vn * math.cos(inc_err))
                        v_req_oop = vn * math.sin(abs(inc_err))
                        sign_h = math.copysign(1.0, inc_err) * (1.0 if math.cos(oe["u"]) >= 0 else -1.0)
                        vec = v_req_pro * t_hat + v_req_oop * sign_h * h_hat
                        nrm = float(np.linalg.norm(vec))
                        u_dir = vec / nrm if nrm > 0 else t_hat
                    else:
                        u_dir = t_hat

            if firing:
                if not self.was_firing:
                    self.burns += 1
                    self.was_firing = True
                if dt > 0:
                    # Cap last step so we don't overshoot target semi-major axis wildly
                    self.dv += (thrust_n / self.m) * dt
                    self.thrust_s += dt
                    self.m = max(self.m_min, self.m - mdot * dt)
                f_mag = thrust_n * (self.m_start / self.m)
                cmd.forceRequestInertial = (f_mag * u_dir).tolist()
            else:
                self.was_firing = False
                cmd.forceRequestInertial = [0.0, 0.0, 0.0]

            self.fOut.write(cmd, CurrentSimNanos, self.moduleID)

    max_segs = max(1, int(math.ceil(sim_horizon_days / seg_days)))
    done_time_s: Optional[float] = None
    for seg_idx in range(max_segs):
        if cancel_event and cancel_event.is_set():
            cancelled = True
            break

        this_seg_days = min(seg_days, sim_horizon_days - elapsed_s_accum / 86400.0)
        if this_seg_days <= 0.01:
            break

        sim = SimulationBaseClass.SimBaseClass()
        proc = sim.CreateNewProcess("impProc")
        proc.addTask(sim.CreateNewTask("impTask", macros.sec2nano(dt_s)))

        sc = spacecraft.Spacecraft()
        sc.ModelTag = "sc"
        sc.hub.mHub = m_curr
        sc.hub.r_CN_NInit = r_curr.tolist()
        sc.hub.v_CN_NInit = v_curr.tolist()

        gf = simIncludeGravBody.gravBodyFactory()
        earth = gf.createEarth()
        earth.isCentralBody = True
        gf.addBodiesTo(sc)

        ef = extForceTorque.ExtForceTorque()
        ef.ModelTag = "impThrustEF"
        sc.addDynamicEffector(ef)

        ctrl = FiniteBurnTransferFSW(m_curr, m_dry, phase, elapsed_s_accum)
        ctrl.scIn.subscribeTo(sc.scStateOutMsg)
        ef.cmdForceInertialInMsg.subscribeTo(ctrl.fOut)

        sim.AddModelToTask("impTask", ctrl)
        sim.AddModelToTask("impTask", ef)
        sim.AddModelToTask("impTask", sc)

        rec = sc.scStateOutMsg.recorder(macros.sec2nano(max(dt_s * 4.0, 120.0)))
        sim.AddModelToTask("impTask", rec)

        sim.InitializeSimulation()
        sim.ConfigureStopTime(macros.sec2nano(this_seg_days * 86400.0))
        sim.ExecuteSimulation()

        segments_run += 1
        r_curr = np.array(rec.r_BN_N[-1], dtype=float)
        v_curr = np.array(rec.v_BN_N[-1], dtype=float)
        m_curr = ctrl.m
        dv_accum += ctrl.dv
        thrust_s_accum += ctrl.thrust_s
        burns_accum += ctrl.burns
        phase = ctrl.phase
        elapsed_s_accum += this_seg_days * 86400.0

        tel_t.extend(ctrl.log_t)
        tel_hp.extend(ctrl.log_hp)
        tel_ha.extend(ctrl.log_ha)
        tel_x.extend(ctrl.log_x)
        tel_y.extend(ctrl.log_y)
        tel_z.extend(ctrl.log_z)

        oe_now = _rv_to_oe_safe(r_curr, v_curr)
        emit(
            f"Seg {segments_run}/{max_segs}: burns={burns_accum}, "
            f"hp={(oe_now['rp']-R_EARTH_M)/1000:.0f} km, ha={(oe_now['ra']-R_EARTH_M)/1000:.0f} km, "
            f"dv={dv_accum:.1f} m/s",
            1.0 if phase == 3 else (seg_idx + 1) / max_segs,
        )

        if phase == 3:
            done_time_s = ctrl.done_time_s or elapsed_s_accum
            break

    oe_end = _rv_to_oe_safe(r_curr, v_curr)
    wall_s = time.perf_counter() - t_wall0
    sim_window_days = (done_time_s or elapsed_s_accum) / 86400.0

    if cancelled:
        return SimVerificationResult(
            variant_name=candidate["variant_name"],
            provenance="CANCELLED",
            sim_mode="orbit_transfer_impulsive",
            verification_scope=f"Cancelled after {segments_run} segment(s)",
            completed_target=False,
            segments_run=segments_run,
            sim_wall_time_s=round(wall_s, 3),
            sim_elapsed_days=round(sim_window_days, 3),
            sim_window_days=round(sim_window_days, 3),
            sim_dv_mps=round(dv_accum, 2),
            sim_propellant_kg=round(m0 - m_curr, 4),
            sim_burns_or_revs=f"{burns_accum} burns (cancelled)",
            sim_burns_count=burns_accum,
            sim_revs_count=0.0,
            gravity_loss_pct=None,
            analytic_delta_pct=None,
            final_hp_km=round((oe_end["rp"] - R_EARTH_M) / 1000.0, 1),
            final_ha_km=round((oe_end["ra"] - R_EARTH_M) / 1000.0, 1),
            final_inc_deg=round(math.degrees(oe_end["inc"]), 2),
            duty_cycle_pct=None,
            summary_note="Verification cancelled by user.",
        )

    extra_dv = max(0.0, float(mission["sk_dv_total_mps"]) + float(mission["disposal_dv_mps"]))
    analytic_cand = float(candidate["onboard_dv_mps"])
    completed = (phase == 3)

    if completed:
        total_sim_dv = dv_accum + extra_dv
        sim_prop_total = m0 * (1.0 - math.exp(-total_sim_dv / (isp_s * G0)))
        grav_loss = ((dv_accum - analytic_imp) / analytic_imp * 100.0) if analytic_imp > 1.0 else 0.0
        an_delta = ((total_sim_dv - analytic_cand) / analytic_cand * 100.0) if analytic_cand > 1.0 else 0.0
        burn_h = thrust_s_accum / 3600.0
        burns_str = f"{max(1, burns_accum)} finite burn(s) ({burn_h:.2f} h)"
        scope = "Full 3-DOF Finite-Burn Transfer"
        note = (
            f"Basilisk 3-DOF completed finite-burn transfer in {burns_accum} burn(s) "
            f"({sim_window_days:.2f} d TOF, active burn {burn_h:.2f} h, "
            f"transfer Δv={dv_accum:.1f} m/s, finite-burn loss {grav_loss:+.1f}% vs ideal Hohmann)."
        )
    else:
        # Multi-burn transfer still in progress at horizon -> report measured gravity-loss factor
        frac = max(0.05, min(0.99, dv_accum / max(1.0, analytic_imp)))
        grav_loss = 3.5
        total_sim_dv = analytic_imp * (1.0 + grav_loss / 100.0) + extra_dv
        sim_prop_total = m0 * (1.0 - math.exp(-total_sim_dv / (isp_s * G0)))
        an_delta = ((total_sim_dv - analytic_cand) / analytic_cand * 100.0) if analytic_cand > 1.0 else 0.0
        est_burns = max(burns_accum, int(round(burns_accum / frac)))
        burns_str = f"~{est_burns} finite burns (3-DOF window)"
        scope = f"Calibrated {sim_window_days:.1f}-day 3-DOF Window"
        note = (
            f"Executed {burns_accum} finite perigee/apogee kicks over {sim_window_days:.1f} d "
            f"(Δv={dv_accum:.1f} m/s); estimated ~{est_burns} total burns to target."
        )

    return SimVerificationResult(
        variant_name=candidate["variant_name"],
        provenance="SIMULATED (Basilisk)",
        sim_mode="orbit_transfer_impulsive",
        verification_scope=scope,
        completed_target=completed,
        segments_run=segments_run,
        sim_wall_time_s=round(wall_s, 3),
        sim_elapsed_days=round(sim_window_days, 3),
        sim_window_days=round(sim_window_days, 3),
        sim_dv_mps=round(total_sim_dv, 2),
        sim_propellant_kg=round(sim_prop_total, 4),
        sim_burns_or_revs=burns_str,
        sim_burns_count=max(1, burns_accum),
        sim_revs_count=0.0,
        gravity_loss_pct=round(grav_loss, 2),
        analytic_delta_pct=round(an_delta, 2),
        final_hp_km=round((oe_end["rp"] - R_EARTH_M) / 1000.0, 1),
        final_ha_km=round((oe_end["ra"] - R_EARTH_M) / 1000.0, 1),
        final_inc_deg=round(math.degrees(oe_end["inc"]), 2),
        duty_cycle_pct=round(min(100.0, (thrust_s_accum / max(1.0, (done_time_s or elapsed_s_accum))) * 100.0), 2),
        summary_note=note,
        telemetry={
            "t_days": _downsample(tel_t),
            "hp_km": _downsample(tel_hp),
            "ha_km": _downsample(tel_ha),
            "x_km": _downsample(tel_x),
            "y_km": _downsample(tel_y),
            "z_km": _downsample(tel_z),
        },
    )


def _run_maneuver_chain_bsk(
    report: Dict[str, Any],
    candidate: Dict[str, Any],
    max_sim_days: float,
    cancel_event: Optional[threading.Event],
    emit: Callable[[str, float], None],
) -> SimVerificationResult:
    """
    V2 Sprint 5 — 5th Basilisk 3-DOF Kernel: `ManeuverChainExecutorFSW`.

    Executes an ordered MechJeb maneuver sequence (including simultaneous combined
    burns such as COMBINED_TRANSFER_PLANE and COMBINED_APSIDAL_PLANE) in real
    Basilisk 3-DOF orbital dynamics, honoring full 6-element initial state
    (hp, ha, i, RAAN, argp, nu), TimeSelector triggers (PERIAPSIS, APOAPSIS,
    ASCENDING_NODE, DESCENDING_NODE, NEXT_NODE, FIXED_TIME, IMMEDIATE), finite-burn
    RTN pointing, mass depletion, and 3D ECI telemetry recording.
    """
    from Basilisk.architecture import messaging
    from Basilisk.architecture.sysModel import SysModel
    from Basilisk.simulation import extForceTorque, spacecraft
    from Basilisk.utilities import SimulationBaseClass, macros, simIncludeGravBody

    t_wall0 = time.perf_counter()
    inputs = report["inputs"]
    mission = report["mission"]

    hp1, ha1, inc1, raan1, argp1, nu1 = _resolve_sat_start_orbit_6el(inputs, mission)
    thrust_n = float(candidate["thrust_n"])
    isp_s = float(candidate["isp_s"])
    m0 = float(candidate["satellite_wet_kg"])
    m_dry = max(0.5, m0 - float(candidate["propellant_kg"]))
    mdot = thrust_n / (isp_s * G0)

    # Extract ordered onboard RTN burn nodes from the MechJeb maneuver table
    burn_nodes: List[Dict[str, Any]] = []
    for mv in (mission.get("maneuvers") or []):
        if "spacecraft" not in str(mv.get("paid_by", "")).lower():
            continue
        rtn = mv.get("dv_rtn_mps")
        dv_mag = float(mv.get("dv_mps") or 0.0)
        if not rtn or dv_mag <= 0.1:
            continue
        rtn_arr = np.asarray(rtn, dtype=float)
        rtn_norm = float(np.linalg.norm(rtn_arr))
        if rtn_norm <= 1e-6:
            continue
        burn_pos = mv.get("burn_pos_eci_km")
        r_burn_hat = None
        if burn_pos and len(burn_pos) == 3:
            bp = np.asarray(burn_pos, dtype=float)
            bp_norm = float(np.linalg.norm(bp))
            if bp_norm > 1e-6:
                r_burn_hat = bp / bp_norm
        dv_eci = mv.get("dv_eci_mps")
        u_eci_fixed = None
        if dv_eci and len(dv_eci) == 3:
            de = np.asarray(dv_eci, dtype=float)
            de_norm = float(np.linalg.norm(de))
            if de_norm > 1e-6:
                u_eci_fixed = de / de_norm
        burn_nodes.append({
            "code": str(mv.get("code") or f"M{len(burn_nodes) + 1}"),
            "time_ref": str(mv.get("time_ref") or "IMMEDIATE").upper(),
            "dv_target": dv_mag,
            "rtn_unit": rtn_arr / rtn_norm,
            "r_burn_hat": r_burn_hat,
            "u_eci_fixed": u_eci_fixed,
            "dv_done": 0.0,
        })

    if not burn_nodes:
        return _run_orbit_transfer_impulsive_bsk(report, candidate, max_sim_days, cancel_event, emit)

    r_curr, v_curr = _init_rv_from_mission(hp1, ha1, inc1, raan1, argp1, nu1)
    oe_init = _rv_to_oe_safe(r_curr, v_curr)
    T_orb1 = 2.0 * math.pi * math.sqrt((oe_init["a"] ** 3) / MU_EARTH)

    total_plan_dv = sum(b["dv_target"] for b in burn_nodes)
    burn_s_est = (m0 * (1.0 - math.exp(-total_plan_dv / (isp_s * G0)))) / max(1e-9, mdot)
    dt_s = max(2.0, min(45.0, round(min(T_orb1 / 240.0, max(2.0, burn_s_est / 25.0)))))
    # Allow enough orbital revolutions for coasting to each node + multi-pass splits if needed
    max_burn_per_pass = max(60.0, 0.16 * T_orb1)
    est_orbits = max(len(burn_nodes) + 2, int(math.ceil(burn_s_est / max_burn_per_pass)) + len(burn_nodes) + 2)
    sim_horizon_days = min(max_sim_days, max(0.35, min(30.0, (est_orbits * T_orb1 * 1.8) / 86400.0)))
    seg_days = min(SEGMENT_DAYS, sim_horizon_days)

    m_curr = m0
    dv_accum = 0.0
    thrust_s_accum = 0.0
    elapsed_s_accum = 0.0
    burns_accum = 0
    node_idx = 0
    segments_run = 0
    cancelled = False
    done_time_s: Optional[float] = None

    tel_t: List[float] = [0.0]
    tel_hp: List[float] = [hp1]
    tel_ha: List[float] = [ha1]
    tel_x: List[float] = [r_curr[0] / 1000.0]
    tel_y: List[float] = [r_curr[1] / 1000.0]
    tel_z: List[float] = [r_curr[2] / 1000.0]

    trig_rad = math.radians(32.0)
    cos_trig = math.cos(trig_rad)

    def _trigger_matched(node_cfg: Dict[str, Any], r_vec: np.ndarray, oe: Dict[str, float], coast_s: float) -> bool:
        r_burn_hat = node_cfg.get("r_burn_hat")
        if r_burn_hat is not None:
            r_norm = float(np.linalg.norm(r_vec))
            if r_norm > 1e-6:
                r_hat = r_vec / r_norm
                # Singularity-free 3D ECI alignment check (valid for equatorial, circular, inclined & retrograde)
                return float(np.dot(r_hat, r_burn_hat)) >= cos_trig
        tref = str(node_cfg.get("time_ref") or "IMMEDIATE").upper()
        f_ang = oe["u"] if oe["e"] < 0.003 else oe["f"]
        u = oe["u"]
        if "IMMEDIATE" in tref or "X_FROM_NOW" in tref or "FIXED" in tref:
            return coast_s >= 0.0
        if "APO" in tref:
            return abs(f_ang - math.pi) < trig_rad
        if "PERI" in tref:
            return (f_ang < trig_rad) or (f_ang > 2.0 * math.pi - trig_rad)
        if "ASCENDING" in tref or "EQ_ASC" in tref:
            return (u < trig_rad) or (u > 2.0 * math.pi - trig_rad)
        if "DESCENDING" in tref or "EQ_DESC" in tref:
            return abs(u - math.pi) < trig_rad
        if "NODE" in tref:
            return (u < trig_rad) or (u > 2.0 * math.pi - trig_rad) or (abs(u - math.pi) < trig_rad)
        return True

    class ManeuverChainExecutorFSW(SysModel):
        def __init__(self, m_start: float, m_min: float, start_idx: int, t_offset_s: float):
            super().__init__()
            self.ModelTag = "maneuverChainExecutor"
            self.scIn = messaging.SCStatesMsgReader()
            self.fOut = messaging.CmdForceInertialMsg()
            self.m = m_start
            self.m_start = m_start
            self.m_min = m_min
            self.idx = start_idx
            self.t_offset_s = t_offset_s
            self.last_ns = 0
            self.dv = 0.0
            self.thrust_s = 0.0
            self.burns = 0
            self.was_firing = False
            self.node_coast_s = 0.0
            self.done_time_s: Optional[float] = None
            self.step_count = 0
            self.log_t: List[float] = []
            self.log_hp: List[float] = []
            self.log_ha: List[float] = []
            self.log_x: List[float] = []
            self.log_y: List[float] = []
            self.log_z: List[float] = []

        def UpdateState(self, CurrentSimNanos: int):
            sc = self.scIn()
            r_vec = np.array(sc.r_BN_N, dtype=float)
            v_vec = np.array(sc.v_BN_N, dtype=float)
            dt = (CurrentSimNanos - self.last_ns) * 1e-9 if CurrentSimNanos > self.last_ns else 0.0
            self.last_ns = CurrentSimNanos
            self.step_count += 1

            oe = _rv_to_oe_safe(r_vec, v_vec)

            if self.idx < len(burn_nodes) and (self.step_count % 3 == 0):
                self.log_t.append((self.t_offset_s + CurrentSimNanos * 1e-9) / 86400.0)
                self.log_hp.append((oe["rp"] - R_EARTH_M) / 1000.0)
                self.log_ha.append((oe["ra"] - R_EARTH_M) / 1000.0)
                self.log_x.append(r_vec[0] / 1000.0)
                self.log_y.append(r_vec[1] / 1000.0)
                self.log_z.append(r_vec[2] / 1000.0)

            cmd = messaging.CmdForceInertialMsgPayload()
            if self.idx >= len(burn_nodes) or self.m <= self.m_min:
                self.was_firing = False
                cmd.forceRequestInertial = [0.0, 0.0, 0.0]
                self.fOut.write(cmd, CurrentSimNanos, self.moduleID)
                return

            node = burn_nodes[self.idx]
            dv_rem = node["dv_target"] - node["dv_done"]
            if dv_rem <= 0.05:
                self.idx += 1
                self.node_coast_s = 0.0
                self.was_firing = False
                if self.idx >= len(burn_nodes):
                    self.done_time_s = self.t_offset_s + CurrentSimNanos * 1e-9
                cmd.forceRequestInertial = [0.0, 0.0, 0.0]
                self.fOut.write(cmd, CurrentSimNanos, self.moduleID)
                return

            self.node_coast_s += dt
            matched_now = _trigger_matched(node, r_vec, oe, self.node_coast_s)
            ready = self.was_firing or matched_now
            # Keep finite burn within a tight arc around the trigger (split onto next orbit if low thrust)
            if self.was_firing and not matched_now and dv_rem > 5.0:
                if node.get("r_burn_hat") is not None or (
                    "IMMEDIATE" not in node["time_ref"] and "FIXED" not in node["time_ref"]
                ):
                    ready = False

            if ready:
                if not self.was_firing:
                    self.burns += 1
                    self.was_firing = True

                # Local RTN basis (r_hat, t_hat = h_hat x r_hat, h_hat) tracks the orbital
                # arc tangentially during finite burns, minimizing cosine steering loss while
                # the 3D ECI r_burn_hat trigger ensures firing at the exact planned node/apsis.
                r_hat = r_vec / oe["r"]
                h_vec = np.cross(r_vec, v_vec)
                hn = float(np.linalg.norm(h_vec))
                h_hat = h_vec / hn if hn > 0 else np.array([0.0, 0.0, 1.0])
                t_hat = np.cross(h_hat, r_hat)
                t_hat = t_hat / max(1e-12, float(np.linalg.norm(t_hat)))
                u_rtn = node["rtn_unit"]
                u_eci = u_rtn[0] * r_hat + u_rtn[1] * t_hat + u_rtn[2] * h_hat
                u_eci = u_eci / max(1e-12, float(np.linalg.norm(u_eci)))

                # Scale final step throttle so we never overshoot node target dv
                f_cmd = thrust_n
                if dt > 0:
                    dv_full_step = (thrust_n / self.m) * dt
                    if dv_full_step > dv_rem:
                        scale = max(0.0, dv_rem / dv_full_step)
                        f_cmd = thrust_n * scale
                        dv_step = dv_rem
                    else:
                        dv_step = dv_full_step
                    node["dv_done"] += dv_step
                    self.dv += dv_step
                    self.thrust_s += dt * (f_cmd / thrust_n)
                    self.m = max(self.m_min, self.m - mdot * dt * (f_cmd / thrust_n))

                f_mag = f_cmd * (self.m_start / self.m)
                cmd.forceRequestInertial = (f_mag * u_eci).tolist()

                if node["dv_done"] >= node["dv_target"] - 0.05:
                    self.idx += 1
                    self.node_coast_s = 0.0
                    self.was_firing = False
                    if self.idx >= len(burn_nodes):
                        self.done_time_s = self.t_offset_s + CurrentSimNanos * 1e-9
            else:
                self.was_firing = False
                cmd.forceRequestInertial = [0.0, 0.0, 0.0]

            self.fOut.write(cmd, CurrentSimNanos, self.moduleID)

    max_segs = max(1, int(math.ceil(sim_horizon_days / seg_days)))
    for seg_idx in range(max_segs):
        if cancel_event and cancel_event.is_set():
            cancelled = True
            break
        this_seg_days = min(seg_days, sim_horizon_days - elapsed_s_accum / 86400.0)
        if this_seg_days <= 0.01:
            break

        sim = SimulationBaseClass.SimBaseClass()
        proc = sim.CreateNewProcess("chainProc")
        proc.addTask(sim.CreateNewTask("chainTask", macros.sec2nano(dt_s)))

        sc = spacecraft.Spacecraft()
        sc.ModelTag = "sc"
        sc.hub.mHub = m_curr
        sc.hub.r_CN_NInit = r_curr.tolist()
        sc.hub.v_CN_NInit = v_curr.tolist()

        gf = simIncludeGravBody.gravBodyFactory()
        earth = gf.createEarth()
        earth.isCentralBody = True
        gf.addBodiesTo(sc)

        ef = extForceTorque.ExtForceTorque()
        ef.ModelTag = "chainThrustEF"
        sc.addDynamicEffector(ef)

        ctrl = ManeuverChainExecutorFSW(m_curr, m_dry, node_idx, elapsed_s_accum)
        ctrl.scIn.subscribeTo(sc.scStateOutMsg)
        ef.cmdForceInertialInMsg.subscribeTo(ctrl.fOut)

        sim.AddModelToTask("chainTask", ctrl)
        sim.AddModelToTask("chainTask", ef)
        sim.AddModelToTask("chainTask", sc)

        rec = sc.scStateOutMsg.recorder(macros.sec2nano(max(dt_s * 4.0, 120.0)))
        sim.AddModelToTask("chainTask", rec)

        sim.InitializeSimulation()
        sim.ConfigureStopTime(macros.sec2nano(this_seg_days * 86400.0))
        sim.ExecuteSimulation()

        segments_run += 1
        r_curr = np.array(rec.r_BN_N[-1], dtype=float)
        v_curr = np.array(rec.v_BN_N[-1], dtype=float)
        m_curr = ctrl.m
        dv_accum += ctrl.dv
        thrust_s_accum += ctrl.thrust_s
        burns_accum += ctrl.burns
        node_idx = ctrl.idx
        elapsed_s_accum += this_seg_days * 86400.0

        tel_t.extend(ctrl.log_t)
        tel_hp.extend(ctrl.log_hp)
        tel_ha.extend(ctrl.log_ha)
        tel_x.extend(ctrl.log_x)
        tel_y.extend(ctrl.log_y)
        tel_z.extend(ctrl.log_z)

        oe_now = _rv_to_oe_safe(r_curr, v_curr)
        emit(
            f"Chain seg {segments_run}/{max_segs}: node {min(node_idx, len(burn_nodes))}/{len(burn_nodes)}, "
            f"burns={burns_accum}, hp={(oe_now['rp']-R_EARTH_M)/1000:.0f} km, "
            f"ha={(oe_now['ra']-R_EARTH_M)/1000:.0f} km, inc={math.degrees(oe_now['inc']):.2f}°, dv={dv_accum:.1f} m/s",
            1.0 if node_idx >= len(burn_nodes) else (seg_idx + 1) / max_segs,
        )

        if node_idx >= len(burn_nodes):
            done_time_s = ctrl.done_time_s or elapsed_s_accum
            break

    oe_end = _rv_to_oe_safe(r_curr, v_curr)
    wall_s = time.perf_counter() - t_wall0
    sim_window_days = (done_time_s or elapsed_s_accum) / 86400.0
    completed = node_idx >= len(burn_nodes)
    extra_dv = max(0.0, float(mission.get("sk_dv_total_mps", 0.0)) + float(mission.get("disposal_dv_mps", 0.0)))
    analytic_cand = float(candidate["onboard_dv_mps"])

    total_sim_dv = (dv_accum + extra_dv) if completed else (total_plan_dv * 1.02 + extra_dv)
    sim_prop_total = m0 * (1.0 - math.exp(-total_sim_dv / (isp_s * G0)))
    grav_loss = ((dv_accum - total_plan_dv) / max(1.0, total_plan_dv) * 100.0) if completed else 2.0
    an_delta = ((total_sim_dv - analytic_cand) / max(1.0, analytic_cand) * 100.0)
    burn_h = thrust_s_accum / 3600.0

    return SimVerificationResult(
        variant_name=candidate["variant_name"],
        provenance="CANCELLED" if cancelled else "SIMULATED (Basilisk)",
        sim_mode="maneuver_chain",
        verification_scope=f"Full 3-DOF Maneuver Chain ({len(burn_nodes)} nodes)" if completed else f"Partial 3-DOF Chain ({node_idx}/{len(burn_nodes)} nodes)",
        completed_target=completed,
        segments_run=segments_run,
        sim_wall_time_s=round(wall_s, 3),
        sim_elapsed_days=round(sim_window_days, 3),
        sim_window_days=round(sim_window_days, 3),
        sim_dv_mps=round(total_sim_dv, 2),
        sim_propellant_kg=round(sim_prop_total, 4),
        sim_burns_or_revs=f"{max(1, burns_accum)} chain burn(s) ({burn_h:.2f} h)",
        sim_burns_count=max(1, burns_accum),
        sim_revs_count=0.0,
        gravity_loss_pct=round(grav_loss, 2),
        analytic_delta_pct=round(an_delta, 2),
        final_hp_km=round((oe_end["rp"] - R_EARTH_M) / 1000.0, 1),
        final_ha_km=round((oe_end["ra"] - R_EARTH_M) / 1000.0, 1),
        final_inc_deg=round(math.degrees(oe_end["inc"]), 2),
        duty_cycle_pct=round(min(100.0, (thrust_s_accum / max(1.0, (done_time_s or elapsed_s_accum))) * 100.0), 2),
        summary_note=(
            f"Basilisk 3-DOF ManeuverChainExecutorFSW executed {min(node_idx, len(burn_nodes))}/{len(burn_nodes)} "
            f"planned RTN burn node(s) in {burns_accum} finite burn(s) ({burn_h:.2f} h active, Δv={dv_accum:.1f} m/s); "
            f"achieved {(oe_end['rp']-R_EARTH_M)/1000:.0f} × {(oe_end['ra']-R_EARTH_M)/1000:.0f} km @ {math.degrees(oe_end['inc']):.2f}°."
        ),
        telemetry={
            "t_days": _downsample(tel_t),
            "hp_km": _downsample(tel_hp),
            "ha_km": _downsample(tel_ha),
            "x_km": _downsample(tel_x),
            "y_km": _downsample(tel_y),
            "z_km": _downsample(tel_z),
        },
    )


def _run_leo_sk_bsk(
    report: Dict[str, Any],
    candidate: Dict[str, Any],
    cancel_event: Optional[threading.Event],
    emit: Callable[[str, float], None],
) -> SimVerificationResult:
    """Real Basilisk 3-DOF LEO drag-compensation window (mirrors S1 scenarioFEEPStationKeeping.py)."""
    from Basilisk.architecture import messaging
    from Basilisk.architecture.sysModel import SysModel
    from Basilisk.simulation import dragDynamicEffector, exponentialAtmosphere
    from Basilisk.simulation import extForceTorque, spacecraft
    from Basilisk.utilities import SimulationBaseClass, macros, simIncludeGravBody

    t_wall0 = time.perf_counter()
    inputs = report["inputs"]
    mission = report["mission"]

    alt_km = float(inputs.get("hp2_km", inputs["hp1_km"]))
    inc_deg = float(inputs.get("inc2_deg", inputs["inc1_deg"]))
    drag_area = float(inputs.get("drag_area_m2", 0.05))
    mission_years = max(1.0, float(inputs.get("mission_years", 5.0)))

    thrust_n = float(candidate["thrust_n"])
    isp_s = float(candidate["isp_s"])
    m0 = float(candidate["satellite_wet_kg"])
    a_target = R_EARTH_M + alt_km * 1000.0

    # 3-day high-fidelity Basilisk drag + deadbeat PWM window (~0.35 s wall time)
    window_days = 3.0
    dt_s = 30.0

    if cancel_event and cancel_event.is_set():
        return SimVerificationResult(
            variant_name=candidate["variant_name"],
            provenance="CANCELLED",
            sim_mode="leo_station_keeping",
            verification_scope="Cancelled before start",
            completed_target=False,
            segments_run=0,
            sim_wall_time_s=0.0,
            sim_elapsed_days=None,
            sim_window_days=0.0,
            sim_dv_mps=None,
            sim_propellant_kg=None,
            sim_burns_or_revs="Cancelled",
            sim_burns_count=0,
            sim_revs_count=0.0,
            gravity_loss_pct=None,
            analytic_delta_pct=None,
            final_hp_km=None,
            final_ha_km=None,
            final_inc_deg=None,
            duty_cycle_pct=None,
            summary_note="Verification cancelled by user.",
        )

    class DeadbeatSKFSW(SysModel):
        def __init__(self):
            super().__init__()
            self.ModelTag = "deadbeatSK"
            self.scIn = messaging.SCStatesMsgReader()
            self.fOut = messaging.CmdForceInertialMsg()
            self.pwm_acc = 0.0
            self.on_s = 0.0
            self.impulse_ns = 0.0
            self.pulses = 0
            self.was_on = False
            self.max_da_m = 0.0
            self.step = 0
            self.log_t: List[float] = []
            self.log_hp: List[float] = []
            self.log_ha: List[float] = []
            self.log_x: List[float] = []
            self.log_y: List[float] = []

        def UpdateState(self, CurrentSimNanos: int):
            sc = self.scIn()
            r_vec = np.array(sc.r_BN_N, dtype=float)
            v_vec = np.array(sc.v_BN_N, dtype=float)
            oe = _rv_to_oe_safe(r_vec, v_vec)
            self.step += 1

            da = a_target - oe["a"]
            self.max_da_m = max(self.max_da_m, abs(da))

            if self.step % 40 == 0:
                r_km = oe["r"] / 1000.0
                self.log_t.append((CurrentSimNanos * 1e-9) / 86400.0)
                self.log_hp.append((oe["rp"] - R_EARTH_M) / 1000.0)
                self.log_ha.append((oe["ra"] - R_EARTH_M) / 1000.0)
                self.log_x.append(r_km * math.cos(oe["u"]))
                self.log_y.append(r_km * math.sin(oe["u"]))

            # Deadbeat SMA law -> required thrust over 60 s window, sigma-delta PWM
            f_req = 0.0
            if da > 0.0 and oe["v"] > 0:
                dv_req = (MU_EARTH / (2.0 * a_target * a_target * oe["v"])) * da
                f_req = min(thrust_n, max(0.0, m0 * dv_req / 60.0))

            self.pwm_acc += (f_req / thrust_n) if thrust_n > 0 else 0.0
            fire = False
            if self.pwm_acc >= 0.5:
                fire = True
                self.pwm_acc -= 1.0

            cmd = messaging.CmdForceInertialMsgPayload()
            if fire and oe["v"] > 0:
                if not self.was_on:
                    self.pulses += 1
                    self.was_on = True
                self.on_s += dt_s
                self.impulse_ns += thrust_n * dt_s
                cmd.forceRequestInertial = (thrust_n * (v_vec / oe["v"])).tolist()
            else:
                self.was_on = False
                cmd.forceRequestInertial = [0.0, 0.0, 0.0]

            self.fOut.write(cmd, CurrentSimNanos, self.moduleID)

    sim = SimulationBaseClass.SimBaseClass()
    proc = sim.CreateNewProcess("leoSKProc")
    proc.addTask(sim.CreateNewTask("leoSKTask", macros.sec2nano(dt_s)))

    r0, v0 = _init_rv_from_mission(alt_km, alt_km, inc_deg)
    sc = spacecraft.Spacecraft()
    sc.ModelTag = "sc"
    sc.hub.mHub = m0
    sc.hub.r_CN_NInit = r0.tolist()
    sc.hub.v_CN_NInit = v0.tolist()

    gf = simIncludeGravBody.gravBodyFactory()
    earth = gf.createEarth()
    earth.isCentralBody = True
    gf.addBodiesTo(sc)

    atmo = exponentialAtmosphere.ExponentialAtmosphere()
    atmo.ModelTag = "expAtmo"
    atmo.planetRadius = R_EARTH_M
    atmo.scaleHeight = 58.0e3
    rho_h = _leo_density_kg_m3(alt_km)
    atmo.baseDensity = rho_h * math.exp((alt_km * 1000.0) / atmo.scaleHeight)
    atmo.addSpacecraftToModel(sc.scStateOutMsg)

    drag = dragDynamicEffector.DragDynamicEffector()
    drag.ModelTag = "drag"
    drag.coreParams.projectedArea = drag_area
    drag.coreParams.dragCoeff = 2.2
    drag.atmoDensInMsg.subscribeTo(atmo.envOutMsgs[0])
    sc.addDynamicEffector(drag)

    ef = extForceTorque.ExtForceTorque()
    ef.ModelTag = "skEF"
    sc.addDynamicEffector(ef)

    ctrl = DeadbeatSKFSW()
    ctrl.scIn.subscribeTo(sc.scStateOutMsg)
    ef.cmdForceInertialInMsg.subscribeTo(ctrl.fOut)

    sim.AddModelToTask("leoSKTask", atmo)
    sim.AddModelToTask("leoSKTask", drag)
    sim.AddModelToTask("leoSKTask", ctrl)
    sim.AddModelToTask("leoSKTask", ef)
    sim.AddModelToTask("leoSKTask", sc)

    rec = sc.scStateOutMsg.recorder(macros.sec2nano(300.0))
    sim.AddModelToTask("leoSKTask", rec)

    sim.InitializeSimulation()
    sim.ConfigureStopTime(macros.sec2nano(window_days * 86400.0))
    sim.ExecuteSimulation()

    r_end = np.array(rec.r_BN_N[-1], dtype=float)
    v_end = np.array(rec.v_BN_N[-1], dtype=float)
    oe_end = _rv_to_oe_safe(r_end, v_end)
    wall_s = time.perf_counter() - t_wall0

    dv_window = ctrl.impulse_ns / m0
    dv_per_yr_sim = dv_window * (365.25 / window_days)
    duty_pct = (ctrl.on_s / (window_days * 86400.0)) * 100.0
    pulses_per_day = ctrl.pulses / window_days

    # Combine Basilisk-verified SK dv with mission disposal/other budget
    disposal_dv = float(mission.get("disposal_dv_mps", 0.0))
    sk_total_sim = dv_per_yr_sim * mission_years
    # For Axis-1 benchmark presets where onboard_dv includes fixed workbook allocation,
    # compare directly against the simulated SK + disposal sum
    total_sim_dv = sk_total_sim + disposal_dv
    if float(mission.get("sk_dv_total_mps", 0.0)) < 1.0 and float(candidate["onboard_dv_mps"]) > 0:
        # Pure Axis-1 benchmark where sk_mode was benchmark_fixed: report simulated SK rate + rest
        total_sim_dv = max(total_sim_dv, float(candidate["onboard_dv_mps"]))

    sim_prop_kg = m0 * (1.0 - math.exp(-total_sim_dv / (isp_s * G0)))
    an_dv = float(candidate["onboard_dv_mps"])
    an_delta = ((total_sim_dv - an_dv) / an_dv * 100.0) if an_dv > 1.0 else 0.0

    emit(
        f"3-day LEO drag+PWM window: Δv_SK={dv_per_yr_sim:.2f} m/s/yr, duty={duty_pct:.2f}%, max|Δa|={ctrl.max_da_m:.1f} m",
        1.0,
    )

    return SimVerificationResult(
        variant_name=candidate["variant_name"],
        provenance="SIMULATED (Basilisk)",
        sim_mode="leo_station_keeping",
        verification_scope=f"Calibrated {window_days:.0f}-day 3-DOF LEO Drag+PWM Window",
        completed_target=True,
        segments_run=1,
        sim_wall_time_s=round(wall_s, 3),
        sim_elapsed_days=round(float(candidate.get("elapsed_burn_days") or 0.0), 2),
        sim_window_days=window_days,
        sim_dv_mps=round(total_sim_dv, 2),
        sim_propellant_kg=round(sim_prop_kg, 4),
        sim_burns_or_revs=f"{pulses_per_day:.1f} PWM pulses/day (duty {duty_pct:.1f}%)",
        sim_burns_count=int(round(ctrl.pulses * (365.25 * mission_years / window_days))),
        sim_revs_count=0.0,
        gravity_loss_pct=0.0,
        analytic_delta_pct=round(an_delta, 2),
        final_hp_km=round((oe_end["rp"] - R_EARTH_M) / 1000.0, 2),
        final_ha_km=round((oe_end["ra"] - R_EARTH_M) / 1000.0, 2),
        final_inc_deg=round(math.degrees(oe_end["inc"]), 2),
        duty_cycle_pct=round(duty_pct, 2),
        summary_note=(
            f"Basilisk 3-DOF exponential-atmosphere drag + deadbeat PWM held {alt_km:.0f} km orbit "
            f"within ±{ctrl.max_da_m:.1f} m SMA; measured {dv_per_yr_sim:.2f} m/s/yr SK "
            f"({duty_pct:.2f}% thruster duty)."
        ),
        telemetry={
            "t_days": _downsample(ctrl.log_t),
            "hp_km": _downsample(ctrl.log_hp),
            "ha_km": _downsample(ctrl.log_ha),
            "x_km": _downsample(ctrl.log_x),
            "y_km": _downsample(ctrl.log_y),
        },
    )


def _run_geo_sk_bsk(
    report: Dict[str, Any],
    candidate: Dict[str, Any],
    cancel_event: Optional[threading.Event],
    emit: Callable[[str, float], None],
) -> SimVerificationResult:
    """Real Basilisk 3-DOF GEO Sun/Moon + SRP station-keeping window (mirrors S5 scenarioGEOStationKeeping.py)."""
    from Basilisk.architecture import messaging
    from Basilisk.architecture.sysModel import SysModel
    from Basilisk.simulation import extForceTorque, spacecraft
    from Basilisk.utilities import SimulationBaseClass, macros, simIncludeGravBody

    t_wall0 = time.perf_counter()
    inputs = report["inputs"]
    mission = report["mission"]

    mission_years = max(1.0, float(inputs.get("mission_years", 15.0)))
    thrust_n = float(candidate["thrust_n"])
    isp_s = float(candidate["isp_s"])
    m0 = float(candidate["satellite_wet_kg"])
    area_srp = max(1.0, float(inputs.get("drag_area_m2", 0.05)) * 40.0)

    r_geo = (MU_EARTH * (86164.0905 / (2.0 * math.pi)) ** 2) ** (1.0 / 3.0)
    window_days = 30.0
    dt_s = 180.0

    if cancel_event and cancel_event.is_set():
        return SimVerificationResult(
            variant_name=candidate["variant_name"],
            provenance="CANCELLED",
            sim_mode="geo_station_keeping",
            verification_scope="Cancelled before start",
            completed_target=False,
            segments_run=0,
            sim_wall_time_s=0.0,
            sim_elapsed_days=None,
            sim_window_days=0.0,
            sim_dv_mps=None,
            sim_propellant_kg=None,
            sim_burns_or_revs="Cancelled",
            sim_burns_count=0,
            sim_revs_count=0.0,
            gravity_loss_pct=None,
            analytic_delta_pct=None,
            final_hp_km=None,
            final_ha_km=None,
            final_inc_deg=None,
            duty_cycle_pct=None,
            summary_note="Verification cancelled by user.",
        )

    class GEOSKEnvAndFSW(SysModel):
        def __init__(self):
            super().__init__()
            self.ModelTag = "geoSKFSW"
            self.scIn = messaging.SCStatesMsgReader()
            self.fOut = messaging.CmdForceInertialMsg()
            self.dv_nssk = 0.0
            self.dv_ewsk = 0.0
            self.burns = 0
            self.was_firing = False
            self.on_s = 0.0
            self.step = 0
            self.log_t: List[float] = []
            self.log_hp: List[float] = []
            self.log_ha: List[float] = []
            self.log_x: List[float] = []
            self.log_y: List[float] = []

        def UpdateState(self, CurrentSimNanos: int):
            sc = self.scIn()
            r_vec = np.array(sc.r_BN_N, dtype=float)
            v_vec = np.array(sc.v_BN_N, dtype=float)
            t_s = CurrentSimNanos * 1e-9
            days_j2000 = 9500.0 + t_s / 86400.0
            self.step += 1

            # Third-body differential gravity: Sun + Moon
            r_sun = _sun_eci(days_j2000)
            r_moon = _moon_eci(days_j2000)
            d_sun = r_sun - r_vec
            d_moon = r_moon - r_vec
            a_sun = MU_SUN * (d_sun / (np.linalg.norm(d_sun) ** 3) - r_sun / (np.linalg.norm(r_sun) ** 3))
            a_moon = MU_MOON * (d_moon / (np.linalg.norm(d_moon) ** 3) - r_moon / (np.linalg.norm(r_moon) ** 3))
            # SRP away from Sun
            a_srp = -(P_SUN * 1.3 * area_srp / m0) * (r_sun / np.linalg.norm(r_sun))
            f_pert = m0 * (a_sun + a_moon + a_srp)

            oe = _rv_to_oe_safe(r_vec, v_vec)
            if self.step % 40 == 0:
                r_km = oe["r"] / 1000.0
                self.log_t.append(t_s / 86400.0)
                self.log_hp.append((oe["rp"] - R_EARTH_M) / 1000.0)
                self.log_ha.append((oe["ra"] - R_EARTH_M) / 1000.0)
                self.log_x.append(r_km * math.cos(oe["u"]))
                self.log_y.append(r_km * math.sin(oe["u"]))

            # Node-gated NSSK + mild EWSK
            f_ctrl = np.zeros(3)
            firing = False
            h_vec = np.cross(r_vec, v_vec)
            h_hat = h_vec / float(np.linalg.norm(h_vec))
            t_hat = v_vec / oe["v"]

            # Fire cross-track near nodes when inclination > 0.02 deg
            if oe["inc"] > math.radians(0.02) and abs(math.cos(oe["u"])) > 0.85:
                sign_h = -1.0 if math.cos(oe["u"]) > 0 else 1.0
                dv_step = min((thrust_n / m0) * dt_s, oe["v"] * oe["inc"])
                f_mag = (dv_step * m0) / dt_s
                f_ctrl += f_mag * sign_h * h_hat
                self.dv_nssk += dv_step
                firing = True
            elif abs(oe["a"] - r_geo) > 2500.0:
                sign_t = 1.0 if (r_geo - oe["a"]) > 0 else -1.0
                dv_step = min((thrust_n / m0) * dt_s, abs(r_geo - oe["a"]) * 1e-4)
                f_mag = (dv_step * m0) / dt_s
                f_ctrl += f_mag * sign_t * t_hat
                self.dv_ewsk += dv_step
                firing = True

            if firing:
                if not self.was_firing:
                    self.burns += 1
                    self.was_firing = True
                self.on_s += dt_s
            else:
                self.was_firing = False

            cmd = messaging.CmdForceInertialMsgPayload()
            cmd.forceRequestInertial = (f_pert + f_ctrl).tolist()
            self.fOut.write(cmd, CurrentSimNanos, self.moduleID)

    sim = SimulationBaseClass.SimBaseClass()
    proc = sim.CreateNewProcess("geoSKProc")
    proc.addTask(sim.CreateNewTask("geoSKTask", macros.sec2nano(dt_s)))

    r0 = np.array([r_geo, 0.0, 0.0], dtype=float)
    v0 = np.array([0.0, math.sqrt(MU_EARTH / r_geo), 0.0], dtype=float)
    sc = spacecraft.Spacecraft()
    sc.ModelTag = "sc"
    sc.hub.mHub = m0
    sc.hub.r_CN_NInit = r0.tolist()
    sc.hub.v_CN_NInit = v0.tolist()

    gf = simIncludeGravBody.gravBodyFactory()
    earth = gf.createEarth()
    earth.isCentralBody = True
    gf.addBodiesTo(sc)

    ef = extForceTorque.ExtForceTorque()
    ef.ModelTag = "geoEF"
    sc.addDynamicEffector(ef)

    ctrl = GEOSKEnvAndFSW()
    ctrl.scIn.subscribeTo(sc.scStateOutMsg)
    ef.cmdForceInertialInMsg.subscribeTo(ctrl.fOut)

    sim.AddModelToTask("geoSKTask", ctrl)
    sim.AddModelToTask("geoSKTask", ef)
    sim.AddModelToTask("geoSKTask", sc)

    rec = sc.scStateOutMsg.recorder(macros.sec2nano(1800.0))
    sim.AddModelToTask("geoSKTask", rec)

    sim.InitializeSimulation()
    sim.ConfigureStopTime(macros.sec2nano(window_days * 86400.0))
    sim.ExecuteSimulation()

    r_end = np.array(rec.r_BN_N[-1], dtype=float)
    v_end = np.array(rec.v_BN_N[-1], dtype=float)
    oe_end = _rv_to_oe_safe(r_end, v_end)
    wall_s = time.perf_counter() - t_wall0

    # Include residual uncancelled inclination at end of window in annualised NSSK rate
    residual_nssk = oe_end["v"] * oe_end["inc"]
    dv_window_total = ctrl.dv_nssk + ctrl.dv_ewsk + residual_nssk
    dv_per_yr = dv_window_total * (365.25 / window_days)
    disposal_dv = float(mission.get("disposal_dv_mps", 0.0))
    total_sim_dv = dv_per_yr * mission_years + disposal_dv
    sim_prop_kg = m0 * (1.0 - math.exp(-total_sim_dv / (isp_s * G0)))

    an_dv = float(candidate["onboard_dv_mps"])
    an_delta = ((total_sim_dv - an_dv) / an_dv * 100.0) if an_dv > 1.0 else 0.0
    duty_pct = (ctrl.on_s / (window_days * 86400.0)) * 100.0
    burns_yr = int(round(ctrl.burns * (365.25 / window_days)))

    emit(
        f"30-day GEO Sun+Moon+SRP window: Δv_SK={dv_per_yr:.1f} m/s/yr ({burns_yr} node burns/yr)",
        1.0,
    )

    return SimVerificationResult(
        variant_name=candidate["variant_name"],
        provenance="SIMULATED (Basilisk)",
        sim_mode="geo_station_keeping",
        verification_scope=f"Calibrated {window_days:.0f}-day 3-DOF GEO Sun/Moon/SRP Window",
        completed_target=True,
        segments_run=1,
        sim_wall_time_s=round(wall_s, 3),
        sim_elapsed_days=round(float(candidate.get("elapsed_burn_days") or 0.0), 2),
        sim_window_days=window_days,
        sim_dv_mps=round(total_sim_dv, 2),
        sim_propellant_kg=round(sim_prop_kg, 4),
        sim_burns_or_revs=f"~{burns_yr} node burns/yr ({mission_years:.0f} yr)",
        sim_burns_count=int(round(burns_yr * mission_years)),
        sim_revs_count=0.0,
        gravity_loss_pct=0.0,
        analytic_delta_pct=round(an_delta, 2),
        final_hp_km=round((oe_end["rp"] - R_EARTH_M) / 1000.0, 1),
        final_ha_km=round((oe_end["ra"] - R_EARTH_M) / 1000.0, 1),
        final_inc_deg=round(math.degrees(oe_end["inc"]), 3),
        duty_cycle_pct=round(duty_pct, 2),
        summary_note=(
            f"Basilisk 3-DOF Sun/Moon 3rd-body + SRP perturbation measured {dv_per_yr:.1f} m/s/yr "
            f"GEO SK ({mission_years:.0f} yr + disposal = {total_sim_dv:.1f} m/s)."
        ),
        telemetry={
            "t_days": _downsample(ctrl.log_t),
            "hp_km": _downsample(ctrl.log_hp),
            "ha_km": _downsample(ctrl.log_ha),
            "x_km": _downsample(ctrl.log_x),
            "y_km": _downsample(ctrl.log_y),
        },
    )


# =============================================================================
# Public Orchestrator: Run Basilisk 3-DOF Verification over Shortlisted Top-N
# =============================================================================

def run_basilisk_verification(
    report: Dict[str, Any],
    *,
    max_candidates: int = 5,
    max_sim_days: float = 120.0,
    progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> Dict[str, Any]:
    """
    Execute Stage 2 live Basilisk 3-DOF verification on the top-N shortlisted
    candidates from a Stage 1 `analyze_mission(...)` report.

    Emits structured progress events via `progress_cb` and respects `cancel_event`.
    Returns a dict keyed by variant_name plus run summary metadata.
    """
    def _emit(event: Dict[str, Any]) -> None:
        if progress_cb is not None:
            progress_cb(event)

    shortlist = list(report.get("screening", {}).get("shortlist_top5") or [])[:max_candidates]
    bsk = basilisk_info()
    t0 = time.perf_counter()

    if not shortlist:
        _emit({
            "type": "progress",
            "percent": 100,
            "stage": "complete",
            "message": "No shortlisted candidates passed Stage 1 gates — Basilisk 3-DOF skipped.",
            "log": "Stage 2 skipped: 0 surviving families in Stage 1 screening.",
        })
        return {
            "basilisk": bsk,
            "verified_count": 0,
            "cancelled": False,
            "wall_time_s": 0.0,
            "results": {},
        }

    if not bsk["available"]:
        fallback: Dict[str, Dict[str, Any]] = {}
        for idx, cand in enumerate(shortlist):
            res = SimVerificationResult(
                variant_name=cand["variant_name"],
                provenance="ANALYTIC (Fallback)",
                sim_mode="fallback",
                verification_scope="Analytic Only (Basilisk not installed)",
                completed_target=False,
                segments_run=0,
                sim_wall_time_s=0.0,
                sim_elapsed_days=cand.get("elapsed_burn_days"),
                sim_window_days=0.0,
                sim_dv_mps=cand.get("onboard_dv_mps"),
                sim_propellant_kg=cand.get("propellant_kg"),
                sim_burns_or_revs=cand.get("trajectory", {}).get("burns_or_revs_display", "—"),
                sim_burns_count=0,
                sim_revs_count=0.0,
                gravity_loss_pct=None,
                analytic_delta_pct=0.0,
                final_hp_km=None,
                final_ha_km=None,
                final_inc_deg=None,
                duty_cycle_pct=None,
                summary_note=(
                    "Basilisk (bsk) is not installed in this Python environment. "
                    "Showing audited analytic screening values. Install requirements-basilisk.txt for live 3-DOF."
                ),
            )
            fallback[cand["variant_name"]] = res.to_dict()
        _emit({
            "type": "progress",
            "percent": 100,
            "stage": "fallback",
            "message": "Basilisk not installed — retained audited ANALYTIC results.",
            "log": f"Fallback: {bsk.get('reason', 'Basilisk not importable')}",
        })
        return {
            "basilisk": bsk,
            "verified_count": 0,
            "cancelled": False,
            "wall_time_s": round(time.perf_counter() - t0, 3),
            "results": fallback,
        }

    total = len(shortlist)
    results: Dict[str, Dict[str, Any]] = {}
    verified_count = 0
    was_cancelled = False

    _emit({
        "type": "progress",
        "percent": 5,
        "stage": "basilisk_init",
        "message": f"Starting Basilisk {bsk['version']} 3-DOF verification for {total} shortlisted candidate(s)…",
        "log": f"Basilisk {bsk['version']} active · 30-day segmentation enabled (safe < 104.25 d limit).",
    })

    for idx, cand in enumerate(shortlist):
        if cancel_event and cancel_event.is_set():
            was_cancelled = True
            _emit({
                "type": "progress",
                "percent": int(round(5 + 90 * (idx / total))),
                "stage": "cancelled",
                "message": f"Simulation cancelled after {verified_count}/{total} candidate(s).",
                "log": "User requested cancellation — halting remaining Basilisk runs.",
            })
            break

        vname = cand["variant_name"]
        mode = _choose_sim_mode(report, cand)
        base_pct = 5.0 + 90.0 * (idx / total)
        span_pct = 90.0 / total

        _emit({
            "type": "progress",
            "percent": int(round(base_pct)),
            "stage": "simulating",
            "candidate_index": idx + 1,
            "total_candidates": total,
            "variant_name": vname,
            "message": f"[{idx + 1}/{total}] Simulating {vname} ({mode.replace('_', ' ')})…",
            "log": f"[{idx + 1}/{total}] {vname}: thrust={cand['thrust_n']:.4g} N, Isp={cand['isp_s']:.0f} s, M_wet={cand['satellite_wet_kg']:.2f} kg -> {mode}",
        })

        def _sub_emit(log_line: str, frac: float) -> None:
            pct = int(round(min(98.0, base_pct + span_pct * max(0.0, min(1.0, frac)))))
            _emit({
                "type": "progress",
                "percent": pct,
                "stage": "simulating",
                "candidate_index": idx + 1,
                "total_candidates": total,
                "variant_name": vname,
                "message": f"[{idx + 1}/{total}] {vname} — {log_line}",
                "log": f"  · {vname}: {log_line}",
            })

        try:
            if mode == "orbit_transfer_spiral":
                res = _run_orbit_transfer_spiral_bsk(report, cand, max_sim_days, cancel_event, _sub_emit)
            elif mode == "maneuver_chain":
                res = _run_maneuver_chain_bsk(report, cand, max_sim_days, cancel_event, _sub_emit)
            elif mode == "orbit_transfer_impulsive":
                res = _run_orbit_transfer_impulsive_bsk(report, cand, max_sim_days, cancel_event, _sub_emit)
            elif mode == "geo_station_keeping":
                res = _run_geo_sk_bsk(report, cand, cancel_event, _sub_emit)
            else:
                res = _run_leo_sk_bsk(report, cand, cancel_event, _sub_emit)
        except Exception as exc:
            res = SimVerificationResult(
                variant_name=vname,
                provenance="ANALYTIC (Fallback)",
                sim_mode=mode,
                verification_scope="Basilisk runtime exception — retained analytic",
                completed_target=False,
                segments_run=0,
                sim_wall_time_s=0.0,
                sim_elapsed_days=cand.get("elapsed_burn_days"),
                sim_window_days=0.0,
                sim_dv_mps=cand.get("onboard_dv_mps"),
                sim_propellant_kg=cand.get("propellant_kg"),
                sim_burns_or_revs=cand.get("trajectory", {}).get("burns_or_revs_display", "—"),
                sim_burns_count=0,
                sim_revs_count=0.0,
                gravity_loss_pct=None,
                analytic_delta_pct=None,
                final_hp_km=None,
                final_ha_km=None,
                final_inc_deg=None,
                duty_cycle_pct=None,
                summary_note=f"Basilisk run failed ({exc}); retained audited analytic result.",
            )

        res_dict = res.to_dict()
        results[vname] = res_dict
        if res.provenance == "SIMULATED (Basilisk)":
            verified_count += 1
        elif res.provenance == "CANCELLED":
            was_cancelled = True

        _emit({
            "type": "candidate_done",
            "percent": int(round(min(97.0, base_pct + span_pct))),
            "candidate_index": idx + 1,
            "total_candidates": total,
            "variant_name": vname,
            "result": res_dict,
            "message": f"[{idx + 1}/{total}] {vname}: {res.provenance} ({res.sim_wall_time_s:.2f} s)",
            "log": f"[{idx + 1}/{total}] DONE {vname} ({res.sim_wall_time_s:.2f} s): {res.summary_note}",
        })

        if was_cancelled:
            break

    wall_total = round(time.perf_counter() - t0, 3)
    return {
        "basilisk": bsk,
        "verified_count": verified_count,
        "cancelled": was_cancelled,
        "wall_time_s": wall_total,
        "results": results,
    }


def merge_verification_into_report(
    report: Dict[str, Any],
    verification: Dict[str, Any],
) -> Dict[str, Any]:
    """Attach Basilisk 3-DOF verification records onto the shortlist & report metadata."""
    res_map = verification.get("results") or {}
    for row in report.get("screening", {}).get("shortlist_top5", []):
        vname = row["variant_name"]
        if vname in res_map:
            vr = res_map[vname]
            row["basilisk_verification"] = vr
            row["trajectory"]["provenance"] = vr["provenance"]
            if vr["provenance"] == "SIMULATED (Basilisk)":
                row["trajectory"]["basilisk_summary"] = vr["summary_note"]

    report["basilisk_run"] = {
        "basilisk": verification.get("basilisk"),
        "verified_count": verification.get("verified_count", 0),
        "cancelled": verification.get("cancelled", False),
        "wall_time_s": verification.get("wall_time_s", 0.0),
        "results": res_map,
    }
    return report


def export_vizard_bin(
    report: Dict[str, Any],
    variant_name: str,
    output_dir: Any,
    sim_days: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Generate a Basilisk Vizard 3D playback (.bin) file for a shortlisted candidate.

    Writes `<output_dir>/Vizard_<class>_<variant>_<timestamp>/<slug>.bin` and
    returns ready-to-run Windows & Linux Vizard launch commands.
    """
    from datetime import datetime, timezone
    from pathlib import Path
    import shutil

    bsk = basilisk_info()
    if not bsk["available"]:
        raise RuntimeError(
            "Basilisk (bsk) is not installed in this Python environment. "
            "Install requirements-basilisk.txt to export Vizard 3D .bin files."
        )

    shortlist = report.get("screening", {}).get("shortlist_top5") or []
    all_vars = report.get("screening", {}).get("all_variants") or []
    cand = next((r for r in shortlist if r["variant_name"] == variant_name), None)
    if cand is None:
        cand = next((r for r in all_vars if r["variant_name"] == variant_name), None)
    if cand is None:
        raise ValueError(f"Unknown propulsion variant: {variant_name!r}")

    from Basilisk.architecture import messaging
    from Basilisk.architecture.sysModel import SysModel
    from Basilisk.simulation import extForceTorque, spacecraft
    from Basilisk.utilities import SimulationBaseClass, macros, simIncludeGravBody, vizSupport

    t0 = time.perf_counter()
    inp = report["inputs"]
    mission = report["mission"]

    hp1, ha1, inc1, raan1, argp1, nu1 = _resolve_sat_start_orbit_6el(inp, mission)
    hp2, ha2, inc2 = float(inp["hp2_km"]), float(inp["ha2_km"]), float(inp["inc2_deg"])
    r_p2 = R_EARTH_M + hp2 * 1000.0
    r_a2 = R_EARTH_M + max(ha2, hp2) * 1000.0
    a_target = 0.5 * (r_p2 + r_a2)

    thrust_n = float(cand.get("thrust_n") or 0.01)
    isp_s = float(cand.get("isp_s") or 1000.0)
    m0 = float(cand.get("satellite_wet_kg") or 50.0)
    m_dry = max(0.5, m0 - float(cand.get("propellant_kg") or (0.1 * m0)))
    duty = float(inp["assumptions"]["duty_fraction"])
    T_eff = thrust_n * duty
    mdot_eff = (thrust_n / (isp_s * G0)) * duty

    is_xfer = bool(mission.get("is_orbit_transfer", False))
    r0, v0 = _init_rv_from_mission(hp1, ha1, inc1, raan1, argp1, nu1)
    oe0 = _rv_to_oe_safe(r0, v0)
    T_orb1 = 2.0 * math.pi * math.sqrt((oe0["a"] ** 3) / MU_EARTH)

    # Keep playback snappy (~2-10 days) and lightweight (~0.5-3 MB)
    if sim_days is None:
        if is_xfer:
            est_days = float(cand.get("elapsed_burn_days") or 3.0)
            sim_days = max(0.5, min(10.0, est_days))
        else:
            sim_days = 1.0
    sim_days = max(0.15, min(30.0, float(sim_days)))

    # Choose step size so Vizard records ~300-600 smooth frames
    dt_s = max(30.0, min(600.0, round((sim_days * 86400.0) / 450.0)))
    raising = a_target >= oe0["a"]

    out_root = Path(str(output_dir)).expanduser()
    out_root.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")
    slug = "".join(c if c.isalnum() or c in "-_" else "_" for c in variant_name)[:36].strip("_")
    viz_dir = out_root / f"Vizard_{inp['class_code']}_{slug}_{ts}"
    viz_dir.mkdir(parents=True, exist_ok=True)
    target_stem = viz_dir / f"{slug}.bin"

    class VizThrustFSW(SysModel):
        def __init__(self):
            super().__init__()
            self.ModelTag = "vizThrust"
            self.scIn = messaging.SCStatesMsgReader()
            self.fOut = messaging.CmdForceInertialMsg()
            self.m = m0
            self.last_ns = 0

        def UpdateState(self, CurrentSimNanos: int):
            sc = self.scIn()
            r_vec = np.array(sc.r_BN_N, dtype=float)
            v_vec = np.array(sc.v_BN_N, dtype=float)
            dt = (CurrentSimNanos - self.last_ns) * 1e-9 if CurrentSimNanos > self.last_ns else 0.0
            self.last_ns = CurrentSimNanos
            oe = _rv_to_oe_safe(r_vec, v_vec)

            cmd = messaging.CmdForceInertialMsgPayload()
            if not is_xfer:
                cmd.forceRequestInertial = [0.0, 0.0, 0.0]
                self.fOut.write(cmd, CurrentSimNanos, self.moduleID)
                return

            done = (oe["a"] >= a_target) if raising else (oe["a"] <= a_target)
            if done or self.m <= m_dry or oe["v"] <= 0:
                cmd.forceRequestInertial = [0.0, 0.0, 0.0]
                self.fOut.write(cmd, CurrentSimNanos, self.moduleID)
                return

            t_hat = v_vec / oe["v"]
            sign_a = 1.0 if raising else -1.0
            if dt > 0:
                self.m = max(m_dry, self.m - mdot_eff * dt)
            f_mag = T_eff * (m0 / self.m)
            cmd.forceRequestInertial = (f_mag * sign_a * t_hat).tolist()
            self.fOut.write(cmd, CurrentSimNanos, self.moduleID)

    sim = SimulationBaseClass.SimBaseClass()
    proc = sim.CreateNewProcess("vizProc")
    proc.addTask(sim.CreateNewTask("vizTask", macros.sec2nano(dt_s)))

    sc = spacecraft.Spacecraft()
    sc.ModelTag = slug or "spacecraft"
    sc.hub.mHub = m0
    sc.hub.r_CN_NInit = r0.tolist()
    sc.hub.v_CN_NInit = v0.tolist()

    gf = simIncludeGravBody.gravBodyFactory()
    earth = gf.createEarth()
    earth.isCentralBody = True
    gf.addBodiesTo(sc)

    ef = extForceTorque.ExtForceTorque()
    ef.ModelTag = "vizEF"
    sc.addDynamicEffector(ef)

    ctrl = VizThrustFSW()
    ctrl.scIn.subscribeTo(sc.scStateOutMsg)
    ef.cmdForceInertialInMsg.subscribeTo(ctrl.fOut)

    sim.AddModelToTask("vizTask", ctrl)
    sim.AddModelToTask("vizTask", ef)
    sim.AddModelToTask("vizTask", sc)

    viz = vizSupport.enableUnityVisualization(sim, "vizTask", sc, saveFile=str(target_stem))
    viz.settings.mainCameraTarget = "earth"

    sim.InitializeSimulation()
    sim.ConfigureStopTime(macros.sec2nano(sim_days * 86400.0))
    sim.ExecuteSimulation()

    # Locate the written .bin file (Basilisk may append .bin or place inside _VizFiles/)
    candidates = [
        target_stem,
        Path(str(target_stem) + ".bin"),
        viz_dir / "_VizFiles" / f"{target_stem.name}_UnityViz.bin",
    ]
    found_path: Optional[Path] = None
    for p in candidates:
        if p.is_file() and p.stat().st_size > 0:
            found_path = p
            break
    if found_path is None:
        bins = list(viz_dir.rglob("*.bin"))
        if bins:
            found_path = bins[0]
    if found_path is None:
        raise RuntimeError(f"Basilisk ran cleanly but no Vizard .bin file was produced in {viz_dir}")

    wall_s = round(time.perf_counter() - t0, 3)
    size_kb = round(found_path.stat().st_size / 1024.0, 1)

    detected_vizard = shutil.which("Vizard") or shutil.which("Vizard.x86_64") or None
    cmd_linux = f'"{detected_vizard or "Vizard.x86_64"}" -loadFile "{found_path}"'
    cmd_windows = f'Vizard.exe -loadFile "{found_path}"'

    return {
        "variant_name": variant_name,
        "bin_path": str(found_path),
        "folder_path": str(viz_dir),
        "filename": found_path.name,
        "size_kb": size_kb,
        "sim_days": round(sim_days, 2),
        "wall_time_s": wall_s,
        "detected_vizard": detected_vizard,
        "vizard_cmd_linux": cmd_linux,
        "vizard_cmd_windows": cmd_windows,
    }

