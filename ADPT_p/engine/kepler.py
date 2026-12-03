"""
Full 6-Element Classical Keplerian Orbital Mechanics & MechJeb2-Style Maneuver Planner.

Provides:
  - 6-element KeplerianOrbit (a/e or hp/ha, inc, RAAN Omega, argp omega, true anomaly nu)
  - Exact 3D coe <-> rv conversions (robust for circular, equatorial, and retrograde orbits)
  - Exact 3D plane dihedral angle & equatorial/relative node finders
  - Node-aligned 3-axis projection frame:
      Axis 1 (n_hat): Line of Nodes (Ascending Node <-> Descending Node)
      Axis 2 (z_hat): North-South Polar Axis ([0, 0, 1])
      Axis 3 (k_hat): n_hat x z_hat (Equatorial cross-product axis)
  - Composable MechJeb2-style Maneuver Planner with TimeSelector & Simultaneous Combined Burns
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Literal

import numpy as np

MU_EARTH = 3.986004418e14  # m^3 / s^2
R_EARTH_M = 6_378_137.0    # m
R_EARTH_KM = R_EARTH_M / 1000.0
CIRCULAR_ALT_TOL_KM = 1.0
CIRCULAR_ECC_TOL = 0.001

ManeuverOp = Literal[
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
    "COMBINED_TRANSFER_PLANE",
    "COMBINED_APSIDAL_PLANE",
]

TimeRef = Literal[
    "OPTIMAL",
    "PERIAPSIS",
    "APOAPSIS",
    "EQ_AN",
    "EQ_DN",
    "REL_AN",
    "REL_DN",
    "NEAREST_NODE",
    "FIXED_NU",
    "AFTER_DT",
    "AT_ALTITUDE",
]

TIME_REFS: tuple[str, ...] = (
    "OPTIMAL",
    "PERIAPSIS",
    "APOAPSIS",
    "EQ_AN",
    "EQ_DN",
    "REL_AN",
    "REL_DN",
    "NEAREST_NODE",
    "FIXED_NU",
    "AFTER_DT",
    "AT_ALTITUDE",
)

MANEUVER_CATALOG: list[dict[str, Any]] = [
    {
        "op": "COMBINED_TRANSFER_PLANE",
        "group": "Combined Simultaneous (Min Δv)",
        "label": "Combined Transfer + Plane Change (Optimal Split)",
        "description": "Simultaneously transfers altitude and changes inclination/RAAN using golden-section optimal split across perigee & apogee.",
        "default_time_ref": "OPTIMAL",
        "allowed_time_refs": ["OPTIMAL", "APOAPSIS", "PERIAPSIS"],
    },
    {
        "op": "COMBINED_APSIDAL_PLANE",
        "group": "Combined Simultaneous (Min Δv)",
        "label": "Combined Apsidal Change + Plane Turn (Single Burn)",
        "description": "Simultaneously changes target apogee/perigee and inclination/RAAN in a single node-aligned vector burn.",
        "default_time_ref": "OPTIMAL",
        "allowed_time_refs": ["OPTIMAL", "EQ_AN", "EQ_DN", "REL_AN", "REL_DN", "APOAPSIS", "PERIAPSIS"],
    },
    {
        "op": "CHANGE_AP",
        "group": "Apsis & Shape",
        "label": "Change Apoapsis (Ap)",
        "description": "Raise or lower apoapsis altitude via tangential burn (optimal at periapsis).",
        "default_time_ref": "PERIAPSIS",
        "allowed_time_refs": ["PERIAPSIS", "APOAPSIS", "FIXED_NU", "AFTER_DT"],
    },
    {
        "op": "CHANGE_PE",
        "group": "Apsis & Shape",
        "label": "Change Periapsis (Pe)",
        "description": "Raise or lower periapsis altitude via tangential burn (optimal at apoapsis).",
        "default_time_ref": "APOAPSIS",
        "allowed_time_refs": ["APOAPSIS", "PERIAPSIS", "FIXED_NU", "AFTER_DT"],
    },
    {
        "op": "CIRCULARIZE",
        "group": "Apsis & Shape",
        "label": "Circularize Orbit",
        "description": "Circularize at apoapsis, periapsis, fixed true anomaly, or target altitude.",
        "default_time_ref": "APOAPSIS",
        "allowed_time_refs": ["APOAPSIS", "PERIAPSIS", "AT_ALTITUDE", "FIXED_NU"],
    },
    {
        "op": "ELLIPTICIZE",
        "group": "Apsis & Shape",
        "label": "Change Both Pe & Ap (Ellipticize)",
        "description": "Set new periapsis and apoapsis in a single impulsive burn at the chosen burn point.",
        "default_time_ref": "APOAPSIS",
        "allowed_time_refs": ["APOAPSIS", "PERIAPSIS", "FIXED_NU"],
    },
    {
        "op": "CHANGE_SMA",
        "group": "Apsis & Shape",
        "label": "Change Semi-Major Axis (a)",
        "description": "Target a specific semi-major axis (or orbital period).",
        "default_time_ref": "PERIAPSIS",
        "allowed_time_refs": ["PERIAPSIS", "APOAPSIS", "FIXED_NU"],
    },
    {
        "op": "CHANGE_INC",
        "group": "Plane & Orientation",
        "label": "Change Inclination (i)",
        "description": "Pure inclination turn at cheapest/highest equatorial node (AN or DN).",
        "default_time_ref": "OPTIMAL",
        "allowed_time_refs": ["OPTIMAL", "EQ_AN", "EQ_DN", "NEAREST_NODE", "FIXED_NU"],
    },
    {
        "op": "CHANGE_LAN",
        "group": "Plane & Orientation",
        "label": "Change RAAN / Longitude of Ascending Node (Ω)",
        "description": "Shift RAAN at the cheapest relative node between current and target orbital planes.",
        "default_time_ref": "OPTIMAL",
        "allowed_time_refs": ["OPTIMAL", "REL_AN", "REL_DN", "NEAREST_NODE"],
    },
    {
        "op": "MATCH_PLANES",
        "group": "Plane & Orientation",
        "label": "Match Orbital Planes (i & Ω)",
        "description": "Simultaneously match target inclination and RAAN at the cheapest relative node.",
        "default_time_ref": "OPTIMAL",
        "allowed_time_refs": ["OPTIMAL", "REL_AN", "REL_DN", "NEAREST_NODE"],
    },
    {
        "op": "CHANGE_ARG_PE",
        "group": "Plane & Orientation",
        "label": "Rotate Argument of Periapsis (ω)",
        "description": "In-plane apsidal rotation at the cheaper of the two exact orbit intersection points.",
        "default_time_ref": "OPTIMAL",
        "allowed_time_refs": ["OPTIMAL", "FIXED_NU"],
    },
    {
        "op": "HOHMANN",
        "group": "Multi-Burn Transfers",
        "label": "Hohmann Transfer (2-Burn)",
        "description": "Optimal 2-burn coplanar (or split-plane) transfer to a target circular altitude.",
        "default_time_ref": "OPTIMAL",
        "allowed_time_refs": ["OPTIMAL", "PERIAPSIS", "APOAPSIS"],
    },
    {
        "op": "BIELLIPTIC",
        "group": "Multi-Burn Transfers",
        "label": "Bi-Elliptic Transfer (3-Burn)",
        "description": "3-burn transfer via high intermediate apoapsis (beats Hohmann for r2/r1 > 11.94 or large Δi).",
        "default_time_ref": "OPTIMAL",
        "allowed_time_refs": ["OPTIMAL"],
    },
    {
        "op": "RESONANT",
        "group": "Multi-Burn Transfers",
        "label": "Resonant Phasing Orbit (p/q)",
        "description": "Adjust orbital period to p/q of the current orbit for constellation phasing.",
        "default_time_ref": "PERIAPSIS",
        "allowed_time_refs": ["PERIAPSIS", "APOAPSIS"],
    },
]


def _wrap360(deg: float) -> float:
    return float(deg) % 360.0


def _wrap180(deg: float) -> float:
    return ((float(deg) + 180.0) % 360.0) - 180.0


@dataclass(frozen=True)
class KeplerianOrbit:
    """Classical 6-element Earth-centered Keplerian orbit."""

    a_km: float
    e: float
    inc_deg: float
    raan_deg: float = 0.0
    argp_deg: float = 0.0
    nu_deg: float = 0.0

    def __post_init__(self) -> None:
        if self.a_km <= R_EARTH_KM + 80.0:
            raise ValueError(f"Semi-major axis {self.a_km:.1f} km is below minimum orbital altitude.")
        if not (0.0 <= self.e < 0.9995):
            raise ValueError(f"Eccentricity {self.e:.5f} must be in [0, 0.9995) for bound Earth orbit.")
        if not (0.0 <= self.inc_deg <= 180.0):
            raise ValueError(f"Inclination {self.inc_deg:.2f}° must be in [0°, 180°].")

    @classmethod
    def from_apsides(
        cls,
        hp_km: float,
        ha_km: float,
        inc_deg: float,
        raan_deg: float = 0.0,
        argp_deg: float = 0.0,
        nu_deg: float = 0.0,
    ) -> "KeplerianOrbit":
        if hp_km < 100.0:
            raise ValueError(f"Perigee altitude {hp_km:.1f} km must be >= 100 km.")
        if ha_km < hp_km - 1e-6:
            raise ValueError(f"Apogee ({ha_km:.1f} km) cannot be lower than perigee ({hp_km:.1f} km).")
        ha_c = max(hp_km, ha_km)
        rp_km = R_EARTH_KM + hp_km
        ra_km = R_EARTH_KM + ha_c
        a_km = 0.5 * (rp_km + ra_km)
        e = (ra_km - rp_km) / (ra_km + rp_km) if (ra_km + rp_km) > 0 else 0.0
        return cls(
            a_km=a_km,
            e=max(0.0, e),
            inc_deg=float(inc_deg),
            raan_deg=_wrap360(raan_deg),
            argp_deg=_wrap360(argp_deg),
            nu_deg=_wrap360(nu_deg),
        )

    from_altitudes = from_apsides

    @classmethod
    def from_sma_ecc(
        cls,
        a_km: float,
        e: float,
        inc_deg: float,
        raan_deg: float = 0.0,
        argp_deg: float = 0.0,
        nu_deg: float = 0.0,
    ) -> "KeplerianOrbit":
        rp_km = a_km * (1.0 - e)
        if rp_km < R_EARTH_KM + 100.0:
            raise ValueError(f"Resulting perigee altitude ({rp_km - R_EARTH_KM:.1f} km) is below 100 km.")
        return cls(
            a_km=float(a_km),
            e=float(e),
            inc_deg=float(inc_deg),
            raan_deg=_wrap360(raan_deg),
            argp_deg=_wrap360(argp_deg),
            nu_deg=_wrap360(nu_deg),
        )

    @property
    def a_m(self) -> float:
        return self.a_km * 1000.0

    @property
    def rp_km(self) -> float:
        return self.a_km * (1.0 - self.e)

    @property
    def ra_km(self) -> float:
        return self.a_km * (1.0 + self.e)

    @property
    def rp_m(self) -> float:
        return self.rp_km * 1000.0

    @property
    def ra_m(self) -> float:
        return self.ra_km * 1000.0

    @property
    def hp_km(self) -> float:
        return self.rp_km - R_EARTH_KM

    @property
    def ha_km(self) -> float:
        return self.ra_km - R_EARTH_KM

    @property
    def p_m(self) -> float:
        return self.a_m * (1.0 - self.e ** 2)

    @property
    def period_s(self) -> float:
        return 2.0 * math.pi * math.sqrt((self.a_m ** 3) / MU_EARTH)

    @property
    def is_circular(self) -> bool:
        return (abs(self.ha_km - self.hp_km) <= CIRCULAR_ALT_TOL_KM) or (self.e < CIRCULAR_ECC_TOL)

    def radius_at_nu_m(self, nu_deg: float) -> float:
        nu = math.radians(nu_deg)
        return self.p_m / (1.0 + self.e * math.cos(nu))

    def speed_at_nu_mps(self, nu_deg: float) -> float:
        r = self.radius_at_nu_m(nu_deg)
        return math.sqrt(max(0.0, MU_EARTH * (2.0 / r - 1.0 / self.a_m)))

    def with_nu(self, nu_deg: float) -> "KeplerianOrbit":
        return KeplerianOrbit(
            a_km=self.a_km,
            e=self.e,
            inc_deg=self.inc_deg,
            raan_deg=self.raan_deg,
            argp_deg=self.argp_deg,
            nu_deg=_wrap360(nu_deg),
        )

    def summary_str(self) -> str:
        shape = f"{self.hp_km:,.0f} km circ" if self.is_circular else f"{self.hp_km:,.0f}×{self.ha_km:,.0f} km"
        return f"{shape} · i={self.inc_deg:.1f}° · Ω={self.raan_deg:.1f}° · ω={self.argp_deg:.1f}°"

    def to_dict(self) -> dict[str, Any]:
        return {
            "a_km": round(self.a_km, 3),
            "e": round(self.e, 6),
            "hp_km": round(self.hp_km, 2),
            "ha_km": round(self.ha_km, 2),
            "inc_deg": round(self.inc_deg, 3),
            "raan_deg": round(self.raan_deg, 3),
            "argp_deg": round(self.argp_deg, 3),
            "nu_deg": round(self.nu_deg, 3),
            "period_min": round(self.period_s / 60.0, 2),
            "is_circular": self.is_circular,
            "summary": self.summary_str(),
        }


# =============================================================================
# 3D State Vector Conversions & Plane / Node Geometry
# =============================================================================

def coe_to_rv(orb: KeplerianOrbit, nu_deg: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Convert 6-element KeplerianOrbit to ECI (r_m [m], v_mps [m/s])."""
    nu = math.radians(orb.nu_deg if nu_deg is None else nu_deg)
    inc = math.radians(orb.inc_deg)
    raan = math.radians(orb.raan_deg)
    argp = math.radians(orb.argp_deg)

    p = orb.p_m
    r_mag = p / (1.0 + orb.e * math.cos(nu))
    r_pqw = np.array([r_mag * math.cos(nu), r_mag * math.sin(nu), 0.0], dtype=float)
    v_scale = math.sqrt(MU_EARTH / p)
    v_pqw = np.array([-v_scale * math.sin(nu), v_scale * (orb.e + math.cos(nu)), 0.0], dtype=float)

    cO, sO = math.cos(raan), math.sin(raan)
    ci, si = math.cos(inc), math.sin(inc)
    cw, sw = math.cos(argp), math.sin(argp)

    # Rotation matrix PQW -> ECI: R3(-Omega) * R1(-inc) * R3(-argp)
    R = np.array(
        [
            [cO * cw - sO * sw * ci, -cO * sw - sO * cw * ci, sO * si],
            [sO * cw + cO * sw * ci, -sO * sw + cO * cw * ci, -cO * si],
            [sw * si, cw * si, ci],
        ],
        dtype=float,
    )
    return R @ r_pqw, R @ v_pqw


def rv_to_coe(r_m: np.ndarray, v_mps: np.ndarray) -> KeplerianOrbit:
    """Convert ECI (r_m [m], v_mps [m/s]) to 6-element KeplerianOrbit."""
    r_vec = np.asarray(r_m, dtype=float)
    v_vec = np.asarray(v_mps, dtype=float)
    r = float(np.linalg.norm(r_vec))
    v = float(np.linalg.norm(v_vec))

    h_vec = np.cross(r_vec, v_vec)
    h = float(np.linalg.norm(h_vec))
    if h < 1e-6:
        raise ValueError("Degenerate rectilinear state vector (zero angular momentum).")

    k_hat = np.array([0.0, 0.0, 1.0])
    n_vec = np.cross(k_hat, h_vec)
    n = float(np.linalg.norm(n_vec))

    e_vec = (np.cross(v_vec, h_vec) / MU_EARTH) - (r_vec / r)
    e = float(np.linalg.norm(e_vec))

    energy = 0.5 * v * v - MU_EARTH / r
    if energy >= 0.0:
        raise ValueError("Hyperbolic / parabolic trajectory (e >= 1) is not a bound Earth orbit.")
    a_m = -MU_EARTH / (2.0 * energy)

    inc = math.acos(max(-1.0, min(1.0, h_vec[2] / h)))

    if n > 1e-8:
        raan = math.acos(max(-1.0, min(1.0, n_vec[0] / n)))
        if n_vec[1] < 0.0:
            raan = 2.0 * math.pi - raan
    else:
        raan = 0.0

    if n > 1e-8 and e > 1e-7:
        argp = math.acos(max(-1.0, min(1.0, float(np.dot(n_vec, e_vec)) / (n * e))))
        if e_vec[2] < 0.0:
            argp = 2.0 * math.pi - argp
    elif e > 1e-7:
        # Equatorial elliptical: longitude of periapsis -> argp
        argp = math.atan2(e_vec[1], e_vec[0]) % (2.0 * math.pi)
        if h_vec[2] < 0.0:
            argp = (-argp) % (2.0 * math.pi)
    else:
        argp = 0.0

    if e > 1e-7:
        nu = math.acos(max(-1.0, min(1.0, float(np.dot(e_vec, r_vec)) / (e * r))))
        if float(np.dot(r_vec, v_vec)) < 0.0:
            nu = 2.0 * math.pi - nu
    elif n > 1e-8:
        # Circular inclined: argument of latitude u -> nu (since argp = 0)
        nu = math.acos(max(-1.0, min(1.0, float(np.dot(n_vec, r_vec)) / (n * r))))
        if r_vec[2] < 0.0:
            nu = 2.0 * math.pi - nu
    else:
        nu = math.atan2(r_vec[1], r_vec[0]) % (2.0 * math.pi)

    return KeplerianOrbit(
        a_km=a_m / 1000.0,
        e=max(0.0, min(0.9994, e)),
        inc_deg=math.degrees(inc),
        raan_deg=_wrap360(math.degrees(raan)),
        argp_deg=_wrap360(math.degrees(argp)),
        nu_deg=_wrap360(math.degrees(nu)),
    )


def rtn_basis(r_m: np.ndarray, v_mps: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return orthonormal (R_hat radial, T_hat transverse/in-plane, N_hat orbit-normal)."""
    r_hat = r_m / float(np.linalg.norm(r_m))
    h_vec = np.cross(r_m, v_mps)
    n_hat = h_vec / float(np.linalg.norm(h_vec))
    t_hat = np.cross(n_hat, r_hat)
    t_hat = t_hat / float(np.linalg.norm(t_hat))
    return r_hat, t_hat, n_hat


def orbit_angular_momentum_unit(inc_deg: float, raan_deg: float) -> np.ndarray:
    """Unit specific angular momentum vector h_hat for given inclination & RAAN."""
    inc = math.radians(inc_deg)
    raan = math.radians(raan_deg)
    return np.array(
        [math.sin(inc) * math.sin(raan), -math.sin(inc) * math.cos(raan), math.cos(inc)],
        dtype=float,
    )


def plane_dihedral_deg(inc1_deg: float, raan1_deg: float, inc2_deg: float, raan2_deg: float) -> float:
    """Exact 3D dihedral angle (deg) between two orbital planes (inc1, raan1) and (inc2, raan2)."""
    h1 = orbit_angular_momentum_unit(inc1_deg, raan1_deg)
    h2 = orbit_angular_momentum_unit(inc2_deg, raan2_deg)
    return math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(h1, h2))))))


def equatorial_nodes_nu(argp_deg: float) -> tuple[float, float]:
    """Return (nu_AN_deg, nu_DN_deg) where the orbit crosses the equatorial plane."""
    nu_an = _wrap360(-argp_deg)
    nu_dn = _wrap360(180.0 - argp_deg)
    return nu_an, nu_dn


def relative_nodes_nu(orb: KeplerianOrbit, target_inc_deg: float, target_raan_deg: float) -> tuple[float, float]:
    """
    Return true anomalies (nu_rel_AN_deg, nu_rel_DN_deg) on `orb` along the
    intersection line of `orb`'s plane and target plane (target_inc_deg, target_raan_deg).
    """
    h1 = orbit_angular_momentum_unit(orb.inc_deg, orb.raan_deg)
    h2 = orbit_angular_momentum_unit(target_inc_deg, target_raan_deg)
    line = np.cross(h1, h2)
    lnorm = float(np.linalg.norm(line))
    if lnorm < 1e-9:
        # Coplanar (or antiparallel): fall back to equatorial nodes
        return equatorial_nodes_nu(orb.argp_deg)
    l_hat = line / lnorm  # Relative ascending node direction from plane 1 into plane 2

    # Unit vectors in PQW mapped to ECI (P_hat points to periapsis, Q_hat to nu=90 deg)
    r_p, v_p = coe_to_rv(orb, nu_deg=0.0)
    p_hat = r_p / float(np.linalg.norm(r_p))
    q_hat = np.cross(h1, p_hat)
    q_hat = q_hat / float(np.linalg.norm(q_hat))

    nu_an = math.degrees(math.atan2(float(np.dot(l_hat, q_hat)), float(np.dot(l_hat, p_hat)))) % 360.0
    nu_dn = (nu_an + 180.0) % 360.0
    return nu_an, nu_dn


def node_frame_basis(raan_deg: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Orthonormal 3-axis projection basis anchored to the equatorial Line of Nodes:
      - Axis 1 (n_hat): Ascending Node <-> Descending Node line [cos(Ω), sin(Ω), 0]
      - Axis 2 (z_hat): North-South Polar axis [0, 0, 1]
      - Axis 3 (k_hat): n_hat x z_hat = [sin(Ω), -cos(Ω), 0] (equatorial orthogonal axis)
    """
    raan = math.radians(raan_deg)
    n_hat = np.array([math.cos(raan), math.sin(raan), 0.0], dtype=float)
    z_hat = np.array([0.0, 0.0, 1.0], dtype=float)
    k_hat = np.cross(n_hat, z_hat)  # [sin(Ω), -cos(Ω), 0]
    return n_hat, z_hat, k_hat


def project_eci_to_node_frame(pts_eci_km: np.ndarray, raan_ref_deg: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project (N, 3) ECI km coordinates into (coord_node, coord_cross, coord_ns)."""
    n_hat, z_hat, k_hat = node_frame_basis(raan_ref_deg)
    pts = np.atleast_2d(np.asarray(pts_eci_km, dtype=float))
    return pts @ n_hat, pts @ k_hat, pts @ z_hat


def sample_orbit_3d_km(orb: KeplerianOrbit, n_pts: int = 240) -> np.ndarray:
    """Return (n_pts, 3) array of ECI coordinates (km) tracing one complete orbit."""
    nus = np.linspace(0.0, 360.0, n_pts)
    pts = np.empty((n_pts, 3), dtype=float)
    for idx, nu in enumerate(nus):
        r_m, _ = coe_to_rv(orb, nu_deg=float(nu))
        pts[idx] = r_m / 1000.0
    return pts


def _nu_to_mean_anomaly(nu_rad: float, e: float) -> float:
    e_anom = 2.0 * math.atan2(math.sqrt(1.0 - e) * math.sin(0.5 * nu_rad), math.sqrt(1.0 + e) * math.cos(0.5 * nu_rad))
    return (e_anom - e * math.sin(e_anom)) % (2.0 * math.pi)


def _mean_anomaly_to_nu(M_rad: float, e: float) -> float:
    M = M_rad % (2.0 * math.pi)
    E = M if e < 0.8 else math.pi
    for _ in range(30):
        f = E - e * math.sin(E) - M
        fp = 1.0 - e * math.cos(E)
        dE = -f / fp
        E += dE
        if abs(dE) < 1e-12:
            break
    nu = 2.0 * math.atan2(math.sqrt(1.0 + e) * math.sin(0.5 * E), math.sqrt(1.0 - e) * math.cos(0.5 * E))
    return nu % (2.0 * math.pi)


def coast_time_s(orb: KeplerianOrbit, target_nu_deg: float) -> float:
    """Forward coast time (seconds) from orb.nu_deg to target_nu_deg."""
    M1 = _nu_to_mean_anomaly(math.radians(orb.nu_deg), orb.e)
    M2 = _nu_to_mean_anomaly(math.radians(target_nu_deg), orb.e)
    dM = (M2 - M1) % (2.0 * math.pi)
    return (dM / (2.0 * math.pi)) * orb.period_s


def advance_nu_by_dt(orb: KeplerianOrbit, dt_s: float) -> float:
    """Return true anomaly (deg) after coasting forward by dt_s seconds."""
    M1 = _nu_to_mean_anomaly(math.radians(orb.nu_deg), orb.e)
    n_rad_s = 2.0 * math.pi / orb.period_s
    M2 = (M1 + n_rad_s * max(0.0, dt_s)) % (2.0 * math.pi)
    return math.degrees(_mean_anomaly_to_nu(M2, orb.e))


# =============================================================================
# MechJeb2-Style Maneuver Planner & TimeSelector Engine
# =============================================================================

@dataclass(frozen=True)
class PlannedBurn:
    """One impulsive maneuver node produced by the MechJeb-style planner."""

    step_index: int
    burn_id: str
    op: str
    label: str
    timing_label: str
    burn_nu_deg: float
    burn_radius_km: float
    coast_time_s: float
    dv_mps: float
    dv_rtn_mps: tuple[float, float, float]  # (dv_R, dv_T, dv_N)
    dv_eci_mps: tuple[float, float, float]
    burn_pos_eci_km: tuple[float, float, float]
    orbit_before: KeplerianOrbit
    orbit_after: KeplerianOrbit
    savings_vs_separate_mps: float = 0.0
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "burn_id": self.burn_id,
            "op": self.op,
            "label": self.label,
            "timing_label": self.timing_label,
            "burn_nu_deg": round(self.burn_nu_deg, 2),
            "burn_radius_km": round(self.burn_radius_km, 2),
            "burn_alt_km": round(self.burn_radius_km - R_EARTH_KM, 2),
            "coast_time_min": round(self.coast_time_s / 60.0, 2),
            "dv_mps": round(self.dv_mps, 2),
            "dv_rtn_mps": [round(x, 2) for x in self.dv_rtn_mps],
            "dv_eci_mps": [round(x, 2) for x in self.dv_eci_mps],
            "burn_pos_eci_km": [round(x, 2) for x in self.burn_pos_eci_km],
            "orbit_before": self.orbit_before.to_dict(),
            "orbit_after": self.orbit_after.to_dict(),
            "savings_vs_separate_mps": round(self.savings_vs_separate_mps, 2),
            "notes": self.notes,
        }


@dataclass(frozen=True)
class ManeuverPlanResult:
    """Complete result of chaining 1..N MechJeb maneuver operations from an initial orbit."""

    initial_orbit: KeplerianOrbit
    final_orbit: KeplerianOrbit
    burns: tuple[PlannedBurn, ...]
    total_dv_mps: float
    total_coast_days: float
    total_savings_vs_separate_mps: float
    notes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "initial_orbit": self.initial_orbit.to_dict(),
            "final_orbit": self.final_orbit.to_dict(),
            "burns": [b.to_dict() for b in self.burns],
            "burn_count": len(self.burns),
            "total_dv_mps": round(self.total_dv_mps, 2),
            "total_coast_days": round(self.total_coast_days, 3),
            "total_savings_vs_separate_mps": round(self.total_savings_vs_separate_mps, 2),
            "notes": list(self.notes),
        }


def _apply_impulsive_dv_at_nu(
    orb: KeplerianOrbit,
    burn_nu_deg: float,
    dv_eci: np.ndarray,
    *,
    step_index: int,
    burn_id: str,
    op: str,
    label: str,
    timing_label: str,
    savings_vs_separate_mps: float = 0.0,
    notes: str = "",
) -> PlannedBurn:
    r_m, v_m = coe_to_rv(orb, nu_deg=burn_nu_deg)
    r_hat, t_hat, n_hat = rtn_basis(r_m, v_m)
    v_new = v_m + dv_eci
    orb_after = rv_to_coe(r_m, v_new)
    dt_coast = coast_time_s(orb, burn_nu_deg)
    dv_mag = float(np.linalg.norm(dv_eci))
    dv_rtn = (
        float(np.dot(dv_eci, r_hat)),
        float(np.dot(dv_eci, t_hat)),
        float(np.dot(dv_eci, n_hat)),
    )
    return PlannedBurn(
        step_index=step_index,
        burn_id=burn_id,
        op=op,
        label=label,
        timing_label=timing_label,
        burn_nu_deg=_wrap360(burn_nu_deg),
        burn_radius_km=float(np.linalg.norm(r_m)) / 1000.0,
        coast_time_s=dt_coast,
        dv_mps=dv_mag,
        dv_rtn_mps=dv_rtn,
        dv_eci_mps=(float(dv_eci[0]), float(dv_eci[1]), float(dv_eci[2])),
        burn_pos_eci_km=(float(r_m[0]) / 1000.0, float(r_m[1]) / 1000.0, float(r_m[2]) / 1000.0),
        orbit_before=orb,
        orbit_after=orb_after,
        savings_vs_separate_mps=savings_vs_separate_mps,
        notes=notes,
    )


def _resolve_apsis_or_time_nu(orb: KeplerianOrbit, time_ref: str, params: dict[str, Any]) -> tuple[float, str]:
    ref = (time_ref or "PERIAPSIS").upper()
    if ref == "PERIAPSIS":
        return 0.0, "At Periapsis (ν = 0°)"
    if ref == "APOAPSIS":
        return 180.0, "At Apoapsis (ν = 180°)"
    if ref == "FIXED_NU":
        nu = _wrap360(float(params.get("burn_nu_deg", 0.0)))
        return nu, f"At Fixed True Anomaly (ν = {nu:.1f}°)"
    if ref == "AFTER_DT":
        dt_min = max(0.0, float(params.get("coast_min", 0.0)))
        nu = advance_nu_by_dt(orb, dt_min * 60.0)
        return nu, f"After Δt = {dt_min:.1f} min (ν = {nu:.1f}°)"
    if ref in ("AT_ALTITUDE", "AT_ALT"):
        alt_km = float(params.get("target_alt_km", orb.hp_km))
        r_req = (R_EARTH_KM + alt_km) * 1000.0
        if orb.e < 1e-6:
            return 0.0, f"At Altitude {alt_km:,.0f} km (circular)"
        cos_nu = (orb.p_m / r_req - 1.0) / orb.e
        if abs(cos_nu) > 1.0:
            raise ValueError(
                f"Target burn altitude {alt_km:,.0f} km lies outside orbit [{orb.hp_km:,.0f}, {orb.ha_km:,.0f}] km."
            )
        nu = math.degrees(math.acos(max(-1.0, min(1.0, cos_nu))))
        return nu, f"At Altitude {alt_km:,.0f} km (ν = {nu:.1f}°)"
    return 0.0, "At Periapsis (ν = 0°)"


def _pick_plane_node(
    orb: KeplerianOrbit,
    target_inc_deg: float,
    target_raan_deg: float,
    time_ref: str,
    use_equatorial: bool = False,
) -> tuple[float, str, str]:
    """Choose best/requested node true anomaly (deg) and return (nu_deg, label, savings_note)."""
    if use_equatorial:
        nu_an, nu_dn = equatorial_nodes_nu(orb.argp_deg)
        tag_an, tag_dn = "Equatorial AN", "Equatorial DN"
    else:
        nu_an, nu_dn = relative_nodes_nu(orb, target_inc_deg, target_raan_deg)
        tag_an, tag_dn = "Relative AN", "Relative DN"

    v_an = orb.speed_at_nu_mps(nu_an)
    v_dn = orb.speed_at_nu_mps(nu_dn)
    r_an_km = orb.radius_at_nu_m(nu_an) / 1000.0 - R_EARTH_KM
    r_dn_km = orb.radius_at_nu_m(nu_dn) / 1000.0 - R_EARTH_KM

    ref = (time_ref or "OPTIMAL").upper()
    if ref in ("EQ_AN", "REL_AN", "AN"):
        return nu_an, f"At {tag_an} (ν = {nu_an:.1f}°, h = {r_an_km:,.0f} km)", ""
    if ref in ("EQ_DN", "REL_DN", "DN"):
        return nu_dn, f"At {tag_dn} (ν = {nu_dn:.1f}°, h = {r_dn_km:,.0f} km)", ""
    if ref == "NEAREST_NODE":
        t_an = coast_time_s(orb, nu_an)
        t_dn = coast_time_s(orb, nu_dn)
        if t_an <= t_dn:
            return nu_an, f"At Nearest Node ({tag_an}, ν = {nu_an:.1f}°)", ""
        return nu_dn, f"At Nearest Node ({tag_dn}, ν = {nu_dn:.1f}°)", ""
    if ref == "FIXED_NU":
        nu = _wrap360(orb.nu_deg)
        return nu, f"At Fixed ν = {nu:.1f}°", ""

    # OPTIMAL: pick the higher, slower node!
    if v_an <= v_dn:
        pct_save = (1.0 - v_an / v_dn) * 100.0 if v_dn > 0 else 0.0
        note = f"Auto-selected slower {tag_an} ({r_an_km:,.0f} km) vs {tag_dn} ({r_dn_km:,.0f} km) — saves {pct_save:.1f}% Δv." if pct_save > 0.2 else f"Auto-selected {tag_an} (equal speed nodes)."
        return nu_an, f"At Optimal Node ({tag_an}, ν = {nu_an:.1f}°, h = {r_an_km:,.0f} km)", note
    else:
        pct_save = (1.0 - v_dn / v_an) * 100.0 if v_an > 0 else 0.0
        note = f"Auto-selected slower {tag_dn} ({r_dn_km:,.0f} km) vs {tag_an} ({r_an_km:,.0f} km) — saves {pct_save:.1f}% Δv." if pct_save > 0.2 else f"Auto-selected {tag_dn} (equal speed nodes)."
        return nu_dn, f"At Optimal Node ({tag_dn}, ν = {nu_dn:.1f}°, h = {r_dn_km:,.0f} km)", note


def _rotate_velocity_to_target_plane(
    r_m: np.ndarray,
    v_m: np.ndarray,
    target_inc_deg: float,
    target_raan_deg: float,
    new_speed_mps: float | None = None,
    new_gamma_rad: float | None = None,
) -> np.ndarray:
    """
    Construct the exact post-burn velocity vector at position `r_m` lying in the
    target orbital plane (target_inc_deg, target_raan_deg) with optional new speed
    and flight-path angle.
    """
    r_hat = r_m / float(np.linalg.norm(r_m))
    h_tgt = orbit_angular_momentum_unit(target_inc_deg, target_raan_deg)

    # Project r_hat slightly orthogonal to h_tgt if burn point isn't strictly on node
    t_tgt = np.cross(h_tgt, r_hat)
    tnorm = float(np.linalg.norm(t_tgt))
    if tnorm < 1e-8:
        # Degenerate: keep original transverse vector
        _, t_tgt, _ = rtn_basis(r_m, v_m)
    else:
        t_tgt = t_tgt / tnorm

    # Ensure prograde alignment with current velocity
    if float(np.dot(t_tgt, v_m)) < 0.0:
        t_tgt = -t_tgt

    v_mag = float(np.linalg.norm(v_m))
    v_r = float(np.dot(v_m, r_hat))
    v_t = math.sqrt(max(0.0, v_mag * v_mag - v_r * v_r))
    gamma = math.atan2(v_r, v_t) if new_gamma_rad is None else new_gamma_rad
    speed = v_mag if new_speed_mps is None else new_speed_mps

    return speed * (math.sin(gamma) * r_hat + math.cos(gamma) * t_tgt)


def _solve_optimal_plane_split(r1: float, r2: float, dtheta_rad: float) -> tuple[float, float, float, float]:
    """Golden-section optimal split of 3D plane dihedral angle dtheta across Burn 1 & Burn 2."""
    r_lo, r_hi = (r1, r2) if r1 <= r2 else (r2, r1)
    vc1 = math.sqrt(MU_EARTH / r_lo)
    vc2 = math.sqrt(MU_EARTH / r_hi)
    a_t = 0.5 * (r_lo + r_hi)
    vp_t = math.sqrt(MU_EARTH * (2.0 / r_lo - 1.0 / a_t))
    va_t = math.sqrt(MU_EARTH * (2.0 / r_hi - 1.0 / a_t))

    def pair(d1: float) -> tuple[float, float]:
        d2 = dtheta_rad - d1
        b1 = math.sqrt(max(0.0, vc1 ** 2 + vp_t ** 2 - 2.0 * vc1 * vp_t * math.cos(d1)))
        b2 = math.sqrt(max(0.0, va_t ** 2 + vc2 ** 2 - 2.0 * va_t * vc2 * math.cos(d2)))
        return b1, b2

    lo, hi = 0.0, dtheta_rad
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    for _ in range(70):
        m1 = hi - phi * (hi - lo)
        m2 = lo + phi * (hi - lo)
        if sum(pair(m1)) < sum(pair(m2)):
            hi = m2
        else:
            lo = m1
    d_lo = 0.5 * (lo + hi)
    b1, b2 = pair(d_lo)
    if r1 <= r2:
        return b1, b2, d_lo, dtheta_rad - d_lo
    return b2, b1, dtheta_rad - d_lo, d_lo


def execute_maneuver_plan(
    initial_orbit: KeplerianOrbit,
    steps: list[dict[str, Any]],
) -> ManeuverPlanResult:
    """
    Execute a sequential MechJeb2-style list of maneuver operations starting from
    `initial_orbit`, transforming the full 6-element Keplerian state at every burn.
    """
    curr = initial_orbit
    burns: list[PlannedBurn] = []
    notes: list[str] = []
    burn_counter = 0

    for step_idx, step in enumerate(steps, start=1):
        op = str(step.get("op") or "").strip().upper()
        time_ref = str(step.get("time_ref") or "OPTIMAL").strip().upper()

        if op == "CHANGE_AP":
            target_ha = float(step.get("target_ha_km", step.get("target_ap_km", curr.ha_km)))
            nu, t_lbl = _resolve_apsis_or_time_nu(curr, time_ref if time_ref != "OPTIMAL" else "PERIAPSIS", step)
            r_m, v_m = coe_to_rv(curr, nu_deg=nu)
            r_now = float(np.linalg.norm(r_m))
            r_ap_new = (R_EARTH_KM + target_ha) * 1000.0
            if r_ap_new < r_now - 100.0:
                raise ValueError(
                    f"Step {step_idx} (Change Ap): target apoapsis {target_ha:,.0f} km is below current burn radius {(r_now/1000 - R_EARTH_KM):,.0f} km."
                )
            a_new = 0.5 * (r_now + max(r_now, r_ap_new))
            v_req = math.sqrt(MU_EARTH * (2.0 / r_now - 1.0 / a_new))
            _, t_hat, _ = rtn_basis(r_m, v_m)
            v_new = v_req * t_hat
            burn_counter += 1
            b = _apply_impulsive_dv_at_nu(
                curr, nu, v_new - v_m,
                step_index=step_idx, burn_id=f"M{burn_counter}", op=op,
                label=f"Change Apoapsis → {target_ha:,.0f} km",
                timing_label=t_lbl,
            )
            burns.append(b)
            curr = b.orbit_after

        elif op == "CHANGE_PE":
            target_hp = float(step.get("target_hp_km", step.get("target_pe_km", curr.hp_km)))
            if target_hp < 100.0:
                raise ValueError(f"Step {step_idx} (Change Pe): target periapsis {target_hp:.1f} km must be >= 100 km.")
            nu, t_lbl = _resolve_apsis_or_time_nu(curr, time_ref if time_ref != "OPTIMAL" else "APOAPSIS", step)
            r_m, v_m = coe_to_rv(curr, nu_deg=nu)
            r_now = float(np.linalg.norm(r_m))
            r_pe_new = (R_EARTH_KM + target_hp) * 1000.0
            if r_pe_new > r_now + 100.0:
                raise ValueError(
                    f"Step {step_idx} (Change Pe): target periapsis {target_hp:,.0f} km exceeds current burn radius {(r_now/1000 - R_EARTH_KM):,.0f} km."
                )
            a_new = 0.5 * (min(r_now, r_pe_new) + r_now)
            v_req = math.sqrt(MU_EARTH * (2.0 / r_now - 1.0 / a_new))
            _, t_hat, _ = rtn_basis(r_m, v_m)
            v_new = v_req * t_hat
            burn_counter += 1
            b = _apply_impulsive_dv_at_nu(
                curr, nu, v_new - v_m,
                step_index=step_idx, burn_id=f"M{burn_counter}", op=op,
                label=f"Change Periapsis → {target_hp:,.0f} km",
                timing_label=t_lbl,
            )
            burns.append(b)
            curr = b.orbit_after

        elif op == "CIRCULARIZE":
            nu, t_lbl = _resolve_apsis_or_time_nu(curr, time_ref if time_ref != "OPTIMAL" else "APOAPSIS", step)
            r_m, v_m = coe_to_rv(curr, nu_deg=nu)
            r_now = float(np.linalg.norm(r_m))
            v_circ = math.sqrt(MU_EARTH / r_now)
            _, t_hat, _ = rtn_basis(r_m, v_m)
            v_new = v_circ * t_hat
            burn_counter += 1
            b = _apply_impulsive_dv_at_nu(
                curr, nu, v_new - v_m,
                step_index=step_idx, burn_id=f"M{burn_counter}", op=op,
                label=f"Circularize at {(r_now/1000 - R_EARTH_KM):,.0f} km",
                timing_label=t_lbl,
            )
            burns.append(b)
            curr = b.orbit_after

        elif op == "ELLIPTICIZE":
            t_hp = float(step.get("target_hp_km", curr.hp_km))
            t_ha = float(step.get("target_ha_km", curr.ha_km))
            if t_ha < t_hp:
                raise ValueError(f"Step {step_idx} (Ellipticize): apogee must be >= perigee.")
            nu, t_lbl = _resolve_apsis_or_time_nu(curr, time_ref if time_ref != "OPTIMAL" else "APOAPSIS", step)
            r_m, v_m = coe_to_rv(curr, nu_deg=nu)
            r_now = float(np.linalg.norm(r_m))
            rp_n = (R_EARTH_KM + t_hp) * 1000.0
            ra_n = (R_EARTH_KM + t_ha) * 1000.0
            if not (rp_n - 1000.0 <= r_now <= ra_n + 1000.0):
                raise ValueError(
                    f"Step {step_idx} (Ellipticize): burn altitude {(r_now/1000 - R_EARTH_KM):,.0f} km must lie between target Pe ({t_hp:,.0f}) and Ap ({t_ha:,.0f})."
                )
            a_new = 0.5 * (rp_n + ra_n)
            p_new = (2.0 * rp_n * ra_n) / (rp_n + ra_n)
            v_mag_new = math.sqrt(MU_EARTH * (2.0 / r_now - 1.0 / a_new))
            v_t_new = math.sqrt(MU_EARTH * p_new) / r_now
            v_r_new = math.sqrt(max(0.0, v_mag_new ** 2 - v_t_new ** 2))
            if float(np.dot(r_m, v_m)) < 0.0:
                v_r_new = -v_r_new
            r_hat, t_hat, _ = rtn_basis(r_m, v_m)
            v_new = v_r_new * r_hat + v_t_new * t_hat
            burn_counter += 1
            b = _apply_impulsive_dv_at_nu(
                curr, nu, v_new - v_m,
                step_index=step_idx, burn_id=f"M{burn_counter}", op=op,
                label=f"Ellipticize → {t_hp:,.0f}×{t_ha:,.0f} km",
                timing_label=t_lbl,
            )
            burns.append(b)
            curr = b.orbit_after

        elif op == "CHANGE_SMA":
            target_a_km = float(step.get("target_a_km", step.get("target_sma_km", curr.a_km)))
            nu, t_lbl = _resolve_apsis_or_time_nu(curr, time_ref if time_ref != "OPTIMAL" else "PERIAPSIS", step)
            r_m, v_m = coe_to_rv(curr, nu_deg=nu)
            r_now = float(np.linalg.norm(r_m))
            a_new = target_a_km * 1000.0
            if 2.0 / r_now - 1.0 / a_new <= 0.0:
                raise ValueError(f"Step {step_idx} (Change SMA): target SMA {target_a_km:,.0f} km unreachable at current radius.")
            v_req = math.sqrt(MU_EARTH * (2.0 / r_now - 1.0 / a_new))
            v_unit = v_m / float(np.linalg.norm(v_m))
            v_new = v_req * v_unit
            burn_counter += 1
            b = _apply_impulsive_dv_at_nu(
                curr, nu, v_new - v_m,
                step_index=step_idx, burn_id=f"M{burn_counter}", op=op,
                label=f"Change SMA → {target_a_km:,.1f} km",
                timing_label=t_lbl,
            )
            burns.append(b)
            curr = b.orbit_after

        elif op in ("CHANGE_INC", "CHANGE_LAN", "MATCH_PLANES"):
            t_inc = float(step.get("target_inc_deg", curr.inc_deg)) if op != "CHANGE_LAN" else curr.inc_deg
            t_raan = float(step.get("target_raan_deg", curr.raan_deg)) if op != "CHANGE_INC" else curr.raan_deg
            use_eq = op == "CHANGE_INC"
            nu, t_lbl, opt_note = _pick_plane_node(curr, t_inc, t_raan, time_ref, use_equatorial=use_eq)
            r_m, v_m = coe_to_rv(curr, nu_deg=nu)
            v_new = _rotate_velocity_to_target_plane(r_m, v_m, t_inc, t_raan)
            dihedral = plane_dihedral_deg(curr.inc_deg, curr.raan_deg, t_inc, t_raan)
            burn_counter += 1
            op_lbl = (
                f"Change Inclination → {t_inc:.1f}° (Δi = {abs(t_inc - curr.inc_deg):.1f}°)"
                if op == "CHANGE_INC"
                else (
                    f"Change RAAN → {t_raan:.1f}° (Δθ = {dihedral:.1f}°)"
                    if op == "CHANGE_LAN"
                    else f"Match Planes → i={t_inc:.1f}°, Ω={t_raan:.1f}° (Δθ = {dihedral:.1f}°)"
                )
            )
            b = _apply_impulsive_dv_at_nu(
                curr, nu, v_new - v_m,
                step_index=step_idx, burn_id=f"M{burn_counter}", op=op,
                label=op_lbl,
                timing_label=t_lbl,
                notes=opt_note,
            )
            burns.append(b)
            curr = b.orbit_after
            if opt_note:
                notes.append(f"Step {step_idx}: {opt_note}")

        elif op == "CHANGE_ARG_PE":
            if "delta_argp_deg" in step and "target_argp_deg" not in step:
                target_argp = _wrap360(curr.argp_deg + float(step["delta_argp_deg"]))
            else:
                target_argp = _wrap360(float(step.get("target_argp_deg", curr.argp_deg)))
            d_omega = _wrap180(target_argp - curr.argp_deg)
            if abs(d_omega) < 1e-3 or curr.e < 1e-5:
                continue
            # Two exact in-plane intersection true anomalies between equal-(a,e) ellipses rotated by d_omega:
            # nu1 = d_omega / 2 (near perigee, faster) and nu2 = d_omega / 2 + 180 (near apogee, slower!)
            nu_a = _wrap360(0.5 * d_omega)
            nu_b = _wrap360(0.5 * d_omega + 180.0)
            # Exact impulsive delta-v for apsidal rotation = 2 * (mu/h) * e * |sin(d_omega/2)|
            # Both intersections actually share the same exact scalar dv = 2*e*sqrt(mu/p)*|sin(d_omega/2)|,
            # but burning at the higher radius intersection (nu_b when |d_omega|<180) has lower speed & gentler finite-burn loss!
            r_a = curr.radius_at_nu_m(nu_a)
            r_b = curr.radius_at_nu_m(nu_b)
            if time_ref == "FIXED_NU":
                nu_pick = nu_a if abs(_wrap180(nu_a - float(step.get("burn_nu_deg", nu_b)))) < abs(_wrap180(nu_b - float(step.get("burn_nu_deg", nu_b)))) else nu_b
                t_lbl = f"At Apsidal Intersection (ν = {nu_pick:.1f}°)"
            else:
                nu_pick = nu_b if r_b >= r_a else nu_a
                t_lbl = f"At Optimal High-Altitude Intersection (ν = {nu_pick:.1f}°, h = {(max(r_a, r_b)/1000 - R_EARTH_KM):,.0f} km)"

            r_m, v_m = coe_to_rv(curr, nu_deg=nu_pick)
            # Target orbit has same (a, e, i, Omega), rotated argp, and true anomaly nu_after = nu_pick - d_omega
            orb_tgt = KeplerianOrbit(
                a_km=curr.a_km, e=curr.e, inc_deg=curr.inc_deg, raan_deg=curr.raan_deg,
                argp_deg=target_argp, nu_deg=_wrap360(nu_pick - d_omega),
            )
            _, v_new = coe_to_rv(orb_tgt, nu_deg=orb_tgt.nu_deg)
            burn_counter += 1
            b = _apply_impulsive_dv_at_nu(
                curr, nu_pick, v_new - v_m,
                step_index=step_idx, burn_id=f"M{burn_counter}", op=op,
                label=f"Rotate Arg. of Periapsis ω: {curr.argp_deg:.1f}° → {target_argp:.1f}° (Δω = {d_omega:+.1f}°)",
                timing_label=t_lbl,
                notes="Exact pure in-plane apsidal rotation preserving (a, e, i, Ω).",
            )
            burns.append(b)
            curr = b.orbit_after

        elif op in ("HOHMANN", "COMBINED_TRANSFER_PLANE"):
            target_alt_km = float(
                step.get("target_alt_km", step.get("target_ha_km", step.get("target_hp_km", curr.ha_km)))
            )
            r_tgt = (R_EARTH_KM + target_alt_km) * 1000.0
            t_inc = float(step.get("target_inc_deg", curr.inc_deg)) if "target_inc_deg" in step and step["target_inc_deg"] is not None else curr.inc_deg
            t_raan = float(step.get("target_raan_deg", curr.raan_deg)) if "target_raan_deg" in step and step["target_raan_deg"] is not None else curr.raan_deg
            dihedral_deg = plane_dihedral_deg(curr.inc_deg, curr.raan_deg, t_inc, t_raan)
            dihedral_rad = math.radians(dihedral_deg)

            # Pick optimal burn-1 node (aligned with relative node if plane changes, else perigee/apogee)
            if dihedral_deg > 0.05:
                nu_node1, _, _ = _pick_plane_node(curr, t_inc, t_raan, "OPTIMAL", use_equatorial=(abs(_wrap180(t_raan - curr.raan_deg)) < 0.05))
                nu1 = nu_node1
            else:
                nu1 = 0.0 if r_tgt >= curr.a_m else 180.0

            r1_m, v1_m = coe_to_rv(curr, nu_deg=nu1)
            r1 = float(np.linalg.norm(r1_m))
            a_xfer = 0.5 * (r1 + r_tgt)
            v_xfer_1 = math.sqrt(MU_EARTH * (2.0 / r1 - 1.0 / a_xfer))

            if dihedral_deg > 0.05 and op == "COMBINED_TRANSFER_PLANE":
                # Golden-section optimal split between Burn 1 and Burn 2!
                _, _, d1_rad, d2_rad = _solve_optimal_plane_split(r1, r_tgt, dihedral_rad)
                frac1 = d1_rad / dihedral_rad if dihedral_rad > 0 else 0.0
                # Interpolate intermediate plane along great circle from h1 to h2
                h1 = orbit_angular_momentum_unit(curr.inc_deg, curr.raan_deg)
                h2 = orbit_angular_momentum_unit(t_inc, t_raan)
                s_tot = math.sin(dihedral_rad)
                h_mid = (
                    (math.sin((1.0 - frac1) * dihedral_rad) / s_tot) * h1
                    + (math.sin(frac1 * dihedral_rad) / s_tot) * h2
                )
                h_mid = h_mid / float(np.linalg.norm(h_mid))
                mid_inc = math.degrees(math.acos(max(-1.0, min(1.0, h_mid[2]))))
                mid_raan = _wrap360(math.degrees(math.atan2(h_mid[0], -h_mid[1]))) if math.hypot(h_mid[0], h_mid[1]) > 1e-8 else t_raan
                v1_new = _rotate_velocity_to_target_plane(r1_m, v1_m, mid_inc, mid_raan, new_speed_mps=v_xfer_1, new_gamma_rad=0.0)
                split_note_1 = f"Simultaneous raise + {math.degrees(d1_rad):.2f}° optimal plane bite (of {dihedral_deg:.1f}° total)."
                split_note_2 = f"Simultaneous circularization + remaining {math.degrees(d2_rad):.2f}° plane turn."
            else:
                _, t_hat1, _ = rtn_basis(r1_m, v1_m)
                v1_new = v_xfer_1 * t_hat1
                split_note_1 = "Transfer injection burn."
                split_note_2 = "Circularization burn" + (f" + {dihedral_deg:.1f}° plane turn at apogee." if dihedral_deg > 0.05 else ".")

            # Compute separate-burn baseline to quantify simultaneous savings
            sep_transfer_dv = abs(v_xfer_1 - math.sqrt(MU_EARTH / r1)) + abs(
                math.sqrt(MU_EARTH / r_tgt) - math.sqrt(MU_EARTH * (2.0 / r_tgt - 1.0 / a_xfer))
            )
            sep_plane_dv = 2.0 * math.sqrt(MU_EARTH / max(r1, r_tgt)) * math.sin(0.5 * dihedral_rad)
            separate_total_dv = sep_transfer_dv + sep_plane_dv

            burn_counter += 1
            b1 = _apply_impulsive_dv_at_nu(
                curr, nu1, v1_new - v1_m,
                step_index=step_idx, burn_id=f"M{burn_counter}", op=op,
                label=f"{'Combined ' if op == 'COMBINED_TRANSFER_PLANE' else 'Hohmann '}Burn 1 → {target_alt_km:,.0f} km transfer",
                timing_label=f"At Transfer Injection (ν = {nu1:.1f}°)",
                notes=split_note_1,
            )
            burns.append(b1)
            curr = b1.orbit_after

            # Burn 2 at opposite apsis (180 deg away from Burn 1)
            nu2 = 180.0 if r_tgt >= r1 else 0.0
            r2_m, v2_m = coe_to_rv(curr, nu_deg=nu2)
            v_circ2 = math.sqrt(MU_EARTH / float(np.linalg.norm(r2_m)))
            if dihedral_deg > 0.05:
                v2_new = _rotate_velocity_to_target_plane(r2_m, v2_m, t_inc, t_raan, new_speed_mps=v_circ2, new_gamma_rad=0.0)
            else:
                _, t_hat2, _ = rtn_basis(r2_m, v2_m)
                v2_new = v_circ2 * t_hat2

            comb_total = b1.dv_mps + float(np.linalg.norm(v2_new - v2_m))
            savings = max(0.0, separate_total_dv - comb_total) if dihedral_deg > 0.05 else 0.0
            burn_counter += 1
            b2 = _apply_impulsive_dv_at_nu(
                curr, nu2, v2_new - v2_m,
                step_index=step_idx, burn_id=f"M{burn_counter}", op=op,
                label=f"{'Combined ' if op == 'COMBINED_TRANSFER_PLANE' else 'Hohmann '}Burn 2 — Circularize at {target_alt_km:,.0f} km",
                timing_label=f"At Opposite Apsis (ν = {nu2:.1f}°)",
                savings_vs_separate_mps=savings,
                notes=split_note_2 + (f" Saves {savings:,.1f} m/s vs separate raise + plane turn." if savings > 1.0 else ""),
            )
            burns.append(b2)
            curr = b2.orbit_after
            if savings > 1.0:
                notes.append(f"Step {step_idx}: Combined simultaneous transfer + plane change saved {savings:,.1f} m/s vs separate burns.")

        elif op == "COMBINED_APSIDAL_PLANE":
            target_alt_km = float(step.get("target_ha_km", step.get("target_alt_km", curr.ha_km)))
            t_inc = float(step.get("target_inc_deg", curr.inc_deg))
            t_raan = float(step.get("target_raan_deg", curr.raan_deg))
            dihedral_deg = plane_dihedral_deg(curr.inc_deg, curr.raan_deg, t_inc, t_raan)
            dihedral_rad = math.radians(dihedral_deg)
            if dihedral_deg <= 0.05:
                nu, t_lbl = _resolve_apsis_or_time_nu(
                    curr, time_ref if time_ref != "OPTIMAL" else "APOAPSIS", step
                )
                opt_note = ""
            else:
                nu, t_lbl, opt_note = _pick_plane_node(
                    curr, t_inc, t_raan, time_ref,
                    use_equatorial=(abs(_wrap180(t_raan - curr.raan_deg)) < 0.05),
                )
                if time_ref in ("APOAPSIS", "PERIAPSIS") and abs(_wrap180(nu - (180.0 if time_ref == "APOAPSIS" else 0.0))) > 1.0:
                    opt_note = (
                        f"Node-aligned at ν={nu:.1f}° (exact plane intersection required for Δθ={dihedral_deg:.1f}°). "
                        + opt_note
                    ).strip()
            r_m, v_m = coe_to_rv(curr, nu_deg=nu)
            r_now = float(np.linalg.norm(r_m))
            r_other = (R_EARTH_KM + target_alt_km) * 1000.0
            a_new = 0.5 * (r_now + r_other)
            v_req = math.sqrt(MU_EARTH * (2.0 / r_now - 1.0 / a_new))
            v_new = _rotate_velocity_to_target_plane(r_m, v_m, t_inc, t_raan, new_speed_mps=v_req, new_gamma_rad=0.0)

            # Separate baseline
            dv_sep_apsis = abs(v_req - float(np.linalg.norm(v_m)))
            dv_sep_plane = 2.0 * min(v_req, float(np.linalg.norm(v_m))) * math.sin(0.5 * dihedral_rad)
            dv_comb = float(np.linalg.norm(v_new - v_m))
            savings = max(0.0, (dv_sep_apsis + dv_sep_plane) - dv_comb)

            burn_counter += 1
            b = _apply_impulsive_dv_at_nu(
                curr, nu, v_new - v_m,
                step_index=step_idx, burn_id=f"M{burn_counter}", op=op,
                label=f"Simultaneous Apsis ({target_alt_km:,.0f} km) + Plane (i={t_inc:.1f}°, Ω={t_raan:.1f}°)",
                timing_label=t_lbl,
                savings_vs_separate_mps=savings,
                notes=(opt_note + " " if opt_note else "") + (f"Saves {savings:,.1f} m/s vs separate burns." if savings > 1.0 else ""),
            )
            burns.append(b)
            curr = b.orbit_after

        elif op == "BIELLIPTIC":
            target_alt_km = float(step.get("target_alt_km", curr.ha_km))
            inter_ap_km = float(
                step.get("intermediate_ap_km", step.get("boost_ap_km", max(target_alt_km * 2.5, curr.ha_km * 2.5)))
            )
            t_inc = float(step.get("target_inc_deg", curr.inc_deg)) if step.get("target_inc_deg") is not None else curr.inc_deg
            t_raan = float(step.get("target_raan_deg", curr.raan_deg)) if step.get("target_raan_deg") is not None else curr.raan_deg
            r_b = (R_EARTH_KM + inter_ap_km) * 1000.0
            r_2 = (R_EARTH_KM + target_alt_km) * 1000.0
            dihedral_deg = plane_dihedral_deg(curr.inc_deg, curr.raan_deg, t_inc, t_raan)

            # Align Burn 1 with a relative/equatorial node whenever plane changes so
            # Burn 2 (180 deg opposite at ultra-high apogee r_b) lies strictly on the
            # opposite node and reaches exact (target_inc_deg, target_raan_deg).
            if dihedral_deg > 0.05:
                nu1, _, _ = _pick_plane_node(
                    curr, t_inc, t_raan, "OPTIMAL",
                    use_equatorial=(abs(_wrap180(t_raan - curr.raan_deg)) < 0.05),
                )
                b1_timing = f"At Node-Aligned Injection (ν = {nu1:.1f}°)"
            else:
                nu1 = 0.0
                b1_timing = "At Periapsis (ν = 0°)"

            # Burn 1: Tangential raise from r1 to intermediate apoapsis r_b
            r1_m, v1_m = coe_to_rv(curr, nu_deg=nu1)
            r1 = float(np.linalg.norm(r1_m))
            a1 = 0.5 * (r1 + r_b)
            v1_req = math.sqrt(MU_EARTH * (2.0 / r1 - 1.0 / a1))
            _, t1, _ = rtn_basis(r1_m, v1_m)
            burn_counter += 1
            b1 = _apply_impulsive_dv_at_nu(
                curr, nu1, v1_req * t1 - v1_m,
                step_index=step_idx, burn_id=f"M{burn_counter}", op=op,
                label=f"Bi-Elliptic Burn 1 — Raise Ap → {inter_ap_km:,.0f} km",
                timing_label=b1_timing,
            )
            burns.append(b1)
            curr = b1.orbit_after

            # Burn 2: At high intermediate apogee r_b (180 deg opposite node) -> adjust perigee to r_2 + plane change
            r2_m, v2_m = coe_to_rv(curr, nu_deg=180.0)
            a2 = 0.5 * (r_2 + r_b)
            v2_req = math.sqrt(MU_EARTH * (2.0 / r_b - 1.0 / a2))
            v2_new = _rotate_velocity_to_target_plane(r2_m, v2_m, t_inc, t_raan, new_speed_mps=v2_req, new_gamma_rad=0.0)
            burn_counter += 1
            b2 = _apply_impulsive_dv_at_nu(
                curr, 180.0, v2_new - v2_m,
                step_index=step_idx, burn_id=f"M{burn_counter}", op=op,
                label=f"Bi-Elliptic Burn 2 — Set Pe → {target_alt_km:,.0f} km at High Ap",
                timing_label=f"At Intermediate Apoapsis ({inter_ap_km:,.0f} km)",
                notes=(
                    f"Node-aligned Δθ={dihedral_deg:.1f}° plane turn folded into ultra-slow intermediate apogee burn."
                    if dihedral_deg > 0.05
                    else "Intermediate apogee perigee-adjustment burn."
                ),
            )
            burns.append(b2)
            curr = b2.orbit_after

            # Burn 3: Circularize at r_2 (periapsis)
            r3_m, v3_m = coe_to_rv(curr, nu_deg=0.0)
            v3_req = math.sqrt(MU_EARTH / float(np.linalg.norm(r3_m)))
            _, t3, _ = rtn_basis(r3_m, v3_m)
            burn_counter += 1
            b3 = _apply_impulsive_dv_at_nu(
                curr, 0.0, v3_req * t3 - v3_m,
                step_index=step_idx, burn_id=f"M{burn_counter}", op=op,
                label=f"Bi-Elliptic Burn 3 — Circularize at {target_alt_km:,.0f} km",
                timing_label="At Final Periapsis (ν = 0°)",
            )
            burns.append(b3)
            curr = b3.orbit_after

        elif op == "RESONANT":
            p_num = max(1, int(step.get("ratio_num", step.get("numerator", 2))))
            q_den = max(1, int(step.get("ratio_den", step.get("denominator", 3))))
            ratio = p_num / q_den
            nu, t_lbl = _resolve_apsis_or_time_nu(curr, time_ref if time_ref != "OPTIMAL" else "PERIAPSIS", step)
            r_m, v_m = coe_to_rv(curr, nu_deg=nu)
            r_now = float(np.linalg.norm(r_m))
            a_new = curr.a_m * (ratio ** (2.0 / 3.0))
            if 2.0 / r_now - 1.0 / a_new <= 0.0:
                raise ValueError(f"Step {step_idx} (Resonant {p_num}/{q_den}): resulting orbit is unbound or invalid.")
            v_req = math.sqrt(MU_EARTH * (2.0 / r_now - 1.0 / a_new))
            _, t_hat, _ = rtn_basis(r_m, v_m)
            burn_counter += 1
            b = _apply_impulsive_dv_at_nu(
                curr, nu, v_req * t_hat - v_m,
                step_index=step_idx, burn_id=f"M{burn_counter}", op=op,
                label=f"Resonant Phasing Orbit ({p_num}/{q_den} period ratio)",
                timing_label=t_lbl,
                notes=f"New period = {curr.period_s * ratio / 60.0:.1f} min ({ratio:.3f}× initial).",
            )
            burns.append(b)
            curr = b.orbit_after
        else:
            raise ValueError(f"Unknown maneuver planner operation at step {step_idx}: {op!r}")

    tot_dv = sum(b.dv_mps for b in burns)
    tot_coast_d = sum(b.coast_time_s for b in burns) / 86400.0
    tot_save = sum(b.savings_vs_separate_mps for b in burns)
    return ManeuverPlanResult(
        initial_orbit=initial_orbit,
        final_orbit=curr,
        burns=tuple(burns),
        total_dv_mps=tot_dv,
        total_coast_days=tot_coast_d,
        total_savings_vs_separate_mps=tot_save,
        notes=tuple(notes),
    )
