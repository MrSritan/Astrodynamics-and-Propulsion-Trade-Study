#
#  scenarioGEOStationKeeping.py  --  what it costs to HOLD a GEO satellite
#                                  for a year (and then for a life)
#
#  A GEO satellite does not stay put. Two slow effects move it, and both have
#  to be paid for with propellant for as long as the mission lasts:
#
#    1. the Sun and the Moon tilt the orbit plane by about 0.85 deg per year.
#       GEO has to be equatorial, so this inclination has to be removed, and
#       removing it means a burn across the orbit normal - "north-south
#       station keeping" (NSSK).  This is the dominant cost of GEO life.
#
#    2. solar radiation pressure pushes the satellite out of the circular
#       orbit, growing the eccentricity; the longitude starts to oscillate.
#       Fixing that with along-track burns is "east-west station keeping"
#       (EWSK), and it is far cheaper.
#
#  The point of simulating this rather than quoting a number is that the
#  NSSK budget is not a constant: it depends on where the Moon's node is, and
#  it is the single largest delta-v in the whole GEO mission - bigger than the
#  plane change of the launch.
#
#  How the physics is put together
#  -------------------------------
#  Basilisk integrates the Earth point mass.  The Sun and the Moon are added
#  as third-body *differential* gravity, and solar radiation pressure as a
#  cannonball force, both computed in the controller and applied through
#  extForceTorque.  The Sun and Moon positions come from the classic
#  low-precision formulae (about 0.01 deg and 0.3 deg); that is far finer than
#  the 15 % the answer is being checked against, and it keeps the scenario free
#  of SPICE kernels and data files.
#
#  Run it:
#      bsk-py scenarios/scenarioGEOStationKeeping.py
#      bsk-py scenarios/scenarioGEOStationKeeping.py --engines biprop hall_spt140
#      bsk-py scenarios/scenarioGEOStationKeeping.py --years 1 --plot
#
import argparse
import csv
import math
import os
import sys

import numpy as np

from Basilisk.architecture import messaging
from Basilisk.architecture.sysModel import SysModel
from Basilisk.simulation import extForceTorque, spacecraft
from Basilisk.utilities import (SimulationBaseClass, macros, orbitalMotion,
                                simIncludeGravBody)

import run_utils
import scenarioOrbitRaise as sor

MU = sor.MU
RE = sor.RE
G0 = sor.G0
AU = 1.495978707e11

# Sun and Moon gravitational parameters
MU_SUN = 1.32712440018e20
MU_MOON = 4.9048695e12

# solar radiation pressure at 1 AU (N/m^2)
P_SUN = 4.56e-6

# GEO radius (the orbit whose period is one sidereal day)
R_GEO = (MU * (86164.0905 / (2.0 * math.pi)) ** 2) ** (1.0 / 3.0)

# one Basilisk run cannot exceed ~104 days: timestamps are held in nanoseconds
MAX_SEGMENT_DAYS = 30.0

# ==========================================================================
#  Sun and Moon, low-precision analytic positions (geocentric, equatorial)
# ==========================================================================
D2R = math.pi / 180.0
OBLIQUITY = 23.4393 * D2R


def _kepler(M_deg, e):
    """Eccentric anomaly from mean anomaly (both in radians internally)."""
    M = math.radians(M_deg % 360.0)
    E = M + e * math.sin(M)
    for _ in range(12):
        E = E - (E - e * math.sin(E) - M) / (1.0 - e * math.cos(E))
    return E


def sun_eci(d):
    """Geocentric Sun vector (m), equatorial frame, days since J2000."""
    w = math.radians((282.9404 + 4.70935e-5 * d) % 360.0)
    e = 0.016709 - 1.151e-9 * d
    E = _kepler(356.0470 + 0.9856002585 * d, e)
    x = math.cos(E) - e
    y = math.sqrt(1.0 - e * e) * math.sin(E)
    r = math.hypot(x, y) * AU
    lon = math.atan2(y, x) + w
    return np.array([r * math.cos(lon),
                     r * math.sin(lon) * math.cos(OBLIQUITY),
                     r * math.sin(lon) * math.sin(OBLIQUITY)])


def moon_eci(d):
    """Geocentric Moon vector (m), equatorial frame, days since J2000.

    The classic low-precision series, including the four largest periodic
    terms (evection, variation, yearly equation, parallactic term).
    """
    N = math.radians((125.1228 - 0.0529538083 * d) % 360.0)
    i = math.radians(5.1454)
    w = math.radians((318.0634 + 0.1643573223 * d) % 360.0)
    a = 60.2666 * RE
    e = 0.054900
    M = 115.3654 + 13.0649929509 * d
    E = _kepler(M, e)
    x = a * (math.cos(E) - e)
    y = a * math.sqrt(1.0 - e * e) * math.sin(E)
    r = math.hypot(x, y)
    l = math.atan2(y, x) + w

    xe = r * (math.cos(N) * math.cos(l) - math.sin(N) * math.sin(l) * math.cos(i))
    ye = r * (math.sin(N) * math.cos(l) + math.cos(N) * math.sin(l) * math.cos(i))
    ze = r * (math.sin(l) * math.sin(i))
    lon = math.atan2(ye, xe)
    lat = math.atan2(ze, math.hypot(xe, ye))

    ws = math.radians((282.9404 + 4.70935e-5 * d) % 360.0)
    Ms = math.radians((356.0470 + 0.9856002585 * d) % 360.0)
    Ls = Ms + ws
    Mm = math.radians(M % 360.0)
    Lm = N + w + Mm
    D = Lm - Ls
    F = Lm - N

    lon += math.radians(-1.274 * math.sin(Mm - 2 * D)
                        + 0.658 * math.sin(2 * D)
                        - 0.186 * math.sin(Ms)
                        - 0.059 * math.sin(2 * Mm - 2 * D)
                        - 0.057 * math.sin(Mm - 2 * D + Ms)
                        + 0.053 * math.sin(Mm + 2 * D)
                        + 0.046 * math.sin(2 * D - Ms)
                        + 0.041 * math.sin(Mm - Ms)
                        - 0.035 * math.sin(D)
                        - 0.031 * math.sin(Mm + Ms))
    lat += math.radians(-0.173 * math.sin(F - 2 * D)
                        - 0.055 * math.sin(Mm - F - 2 * D)
                        - 0.046 * math.sin(Mm + F - 2 * D)
                        + 0.033 * math.sin(F + 2 * D)
                        + 0.017 * math.sin(2 * Mm + F))
    r += 3699.0 * math.cos(Mm - 2 * D) + 2956.0 * math.cos(2 * D)

    x = r * math.cos(lon) * math.cos(lat)
    y = r * math.sin(lon) * math.cos(lat)
    z = r * math.sin(lat)
    return np.array([x,
                     y * math.cos(OBLIQUITY) - z * math.sin(OBLIQUITY),
                     y * math.sin(OBLIQUITY) + z * math.cos(OBLIQUITY)])


# ==========================================================================
#  Orbit helpers
# ==========================================================================
def inclination(r, v):
    h = np.cross(r, v)
    hn = float(np.linalg.norm(h))
    return math.acos(float(np.clip(h[2] / hn, -1.0, 1.0))) if hn > 0 else 0.0


def ecc_vector(r, v):
    rm = float(np.linalg.norm(r))
    h = np.cross(r, v)
    return (np.cross(v, h) / MU - r / rm), h


def node_dir(r, v):
    h = np.cross(r, v)
    hn = float(np.linalg.norm(h))
    if hn < 1e-12:
        return None
    node = np.cross(np.array([0.0, 0.0, 1.0]), h / hn)
    nn = float(np.linalg.norm(node))
    return None if nn < 1e-9 else node / nn


# ==========================================================================
#  The station-keeping controller
# ==========================================================================
class GEOStationKeeper(SysModel):
    """Hold inclination and eccentricity inside dead bands.

    Two independent controllers, because they are two independent costs:

      NSSK  inclination is compared with a dead band.  When it leaves the
            band the controller waits for a node crossing and burns across
            the orbit normal.  A plane change anywhere else in the orbit does
            not remove inclination - it drags the node round instead - so the
            burn is gated on the node.

      EWSK  the eccentricity vector is pulled back towards zero with
            along-track burns.  The direction comes from the linear map
            between an impulse and the change it makes to the eccentricity
            vector, so the burn is aimed rather than guessed.

    Everything fires through one engine; the two budgets are counted
    separately so the split is visible.
    """

    def __init__(self, mass, thrust, isp, area_m, cr=1.5,
                 inc_hi_deg=0.020, inc_lo_deg=0.010,
                 ecc_hi=2.0e-4, ecc_lo=6.0e-5,
                 node_arc_deg=10.0, epoch_days=0.0):
        super().__init__()
        self.ModelTag = "geoStationKeeper"
        self.scIn = messaging.SCStatesMsgReader()
        self.fOut = messaging.CmdForceInertialMsg()

        self.T = thrust
        self.m0 = mass
        self.mdot = thrust / (isp * G0)
        self.area_m = area_m
        self.cr = cr

        self.inc_hi = inc_hi_deg * D2R
        self.inc_lo = inc_lo_deg * D2R
        self.ecc_hi = ecc_hi
        self.ecc_lo = ecc_lo
        self.node_arc = node_arc_deg * D2R
        self.epoch = epoch_days

        self.on_time = 0.0
        self.dv_skin = 0.0          # NSSK
        self.dv_ewsk = 0.0          # EWSK
        self.n_skin = 0
        self.n_ewsk = 0
        self.armed = False          # waiting for a node to start a NSSK burn
        self.burning = None         # None | "ns" | "ew"
        self.last_inc = 0.0
        self.last_ecc = 0.0
        self.log = []               # (days, inc deg, ecc, dv_skin, dv_ewsk)

    # -- helpers -------------------------------------------------------
    def _prop_used(self):
        return self.mdot * self.on_time

    def _mass(self):
        return max(0.05 * self.m0, self.m0 - self._prop_used())

    def _dv_step(self):
        return self.T / self._mass() * self.dt_eff

    # -- main loop -----------------------------------------------------
    def UpdateState(self, nanos):
        s = self.scIn()
        r = np.array(s.r_BN_N)
        v = np.array(s.v_BN_N)
        rm = float(np.linalg.norm(r))
        vm = float(np.linalg.norm(v))
        t = nanos * 1e-9
        days = self.epoch + t / 86400.0

        inc = inclination(r, v)
        evec, h = ecc_vector(r, v)
        ecc = float(np.linalg.norm(evec))
        self.last_inc, self.last_ecc = inc, ecc

        # ---- chooser ------------------------------------------------
        fire = False
        direction = np.zeros(3)
        tag = None

        # NSSK first: it is the expensive one and its burn is short
        if self.burning == "ns":
            if inc <= self.inc_lo:
                self.burning = None
            elif self._at_node(r, v):
                # Only while at a node.  Out of plane thrust away from the
                # node does not remove inclination - it drags the node round
                # the orbit - so a burn that carries on past the node keeps
                # spending delta-v and leaves the inclination where it was.
                # The first version did exactly that: 171 m/s in a quarter of
                # a year, fourteen times the expected budget.
                fire, tag = True, "ns"
                direction = self._ns_direction(r, v)
        elif self.burning == "ew":
            if ecc <= self.ecc_lo:
                self.burning = None
            else:
                d, eff = self._ew_direction(r, v, evec)
                # Only fire where an along-track impulse actually moves the
                # eccentricity efficiently.  The same delta-v buys 6.5e-4 of
                # eccentricity at the apsides and almost nothing a quarter of
                # an orbit away, and firing at the wrong phase was costing
                # 10 m/s a year for a job that needs about 3.
                ref = 2.0 * vm * rm / MU
                if eff >= 0.55 * ref:
                    fire, tag = True, "ew"
                    direction = d
        else:
            # idle: decide what needs doing
            if inc > self.inc_hi and self._at_node(r, v):
                self.burning = "ns"
                self.armed = False
                fire, tag = True, "ns"
                direction = self._ns_direction(r, v)
                self.n_skin += 1
            elif ecc > self.ecc_hi:
                d, eff = self._ew_direction(r, v, evec)
                ref = 2.0 * vm * rm / MU
                if eff >= 0.55 * ref:
                    self.burning = "ew"
                    fire, tag = True, "ew"
                    direction = d
                    self.n_ewsk += 1

        # ---- bookkeeping --------------------------------------------
        if fire:
            dv = self._dv_step()
            self.on_time += self.dt_eff
            if tag == "ns":
                self.dv_skin += dv
            else:
                self.dv_ewsk += dv

        # ---- perturbations ------------------------------------------
        acc = np.zeros(3)
        rs = sun_eci(days)
        rmoon = moon_eci(days)
        for rp, mu_b in ((rs, MU_SUN), (rmoon, MU_MOON)):
            dvec = rp - r
            dn = float(np.linalg.norm(dvec))
            pn = float(np.linalg.norm(rp))
            acc += mu_b * (dvec / dn ** 3 - rp / pn ** 3)
        # solar radiation pressure, cannonball model
        sunhat = rs / float(np.linalg.norm(rs))
        acc += self.cr * P_SUN * self.area_m * sunhat

        f = acc * self.m0           # emulated mass loss, as in scenarioOrbitRaise
        if fire:
            f = f + self.T * (self.m0 / self._mass()) * direction

        payload = messaging.CmdForceInertialMsgPayload()
        payload.forceRequestInertial = [float(x) for x in f]
        self.fOut.write(payload, nanos)

        if int(t) % 1800 == 0:
            self.log.append((t / 86400.0, math.degrees(inc), ecc,
                             self.dv_skin, self.dv_ewsk))

    # -- where to point ------------------------------------------------
    def _at_node(self, r, v):
        nd = node_dir(r, v)
        if nd is None:
            return True
        cosang = abs(float(np.dot(r, nd))) / float(np.linalg.norm(r))
        return cosang >= math.cos(self.node_arc)

    def _ns_direction(self, r, v):
        """Across the orbit normal, choosing the sign that lowers inclination."""
        h = np.cross(r, v)
        hhat = h / np.linalg.norm(h)
        nd = node_dir(r, v)
        if nd is None:
            return -hhat
        side = 1.0 if float(np.dot(r, nd)) >= 0.0 else -1.0
        return -side * hhat

    def _ew_direction(self, r, v, evec):
        """The in-plane impulse that shrinks the eccentricity vector fastest.

        For an impulse dv the change in the eccentricity vector is linear,
            de = [2 (v.dv) r - (r.dv) v - (r.v) dv] / mu
        so the direction that removes e is the one opposite M^T e.  Aiming
        this way is what makes EWSK cheap; firing blindly along-track throws
        several times the delta-v away.

        Returns (unit direction, |de| per unit dv) - the second number is how
        efficiently this moment in the orbit can change the eccentricity, and
        the controller uses it to wait for a good phase instead of burning
        whenever the dead band is crossed.
        """
        rm = float(np.linalg.norm(r))
        rhat = r / rm
        vhat = v / float(np.linalg.norm(v))
        that = np.cross(np.cross(rhat, vhat), rhat)
        n = float(np.linalg.norm(that))
        if n < 1e-9:
            return -vhat, 0.0
        that /= n
        basis = [rhat, that]

        def de(d):
            return (2.0 * float(np.dot(v, d)) * r
                    - float(np.dot(r, d)) * v
                    - float(np.dot(r, v)) * d) / MU

        cols = [de(b) for b in basis]
        g = np.array([float(np.dot(cols[0], evec)),
                      float(np.dot(cols[1], evec))])
        gn = float(np.linalg.norm(g))
        if gn < 1e-18:
            return -vhat, 0.0
        d = -(g[0] * basis[0] + g[1] * basis[1])
        dn = float(np.linalg.norm(d))
        if dn <= 0.0:
            return -vhat, 0.0
        d = d / dn
        return d, float(np.linalg.norm(de(d)))


# ==========================================================================
#  One segment of the simulation
# ==========================================================================
def run_segment(r0, v0, mass, thrust, isp, area_m, cr, epoch_days,
                days, dt=120.0, inc_hi=0.020, inc_lo=0.010,
                ecc_hi=2e-4, ecc_lo=6e-5, verbose=False):
    """Fly `days` days and return (state, controller, log)."""
    sim = SimulationBaseClass.SimBaseClass()
    proc = sim.CreateNewProcess("simProcess")
    proc.addTask(sim.CreateNewTask("dynTask", macros.sec2nano(dt)))

    sc = spacecraft.Spacecraft()
    sc.ModelTag = "geo"
    sc.hub.mHub = mass
    sc.hub.IHubPntBc_B = [[1000, 0, 0], [0, 1000, 0], [0, 0, 1000]]
    sim.AddModelToTask("dynTask", sc)

    gf = simIncludeGravBody.gravBodyFactory()
    earth = gf.createEarth()
    earth.isCentralBody = True
    gf.addBodiesTo(sc)

    ext = extForceTorque.ExtForceTorque()
    ext.ModelTag = "environment"
    sc.addDynamicEffector(ext)
    sim.AddModelToTask("dynTask", ext)

    ctl = GEOStationKeeper(mass, thrust, isp, area_m, cr=cr,
                           inc_hi_deg=math.degrees(inc_hi),
                           inc_lo_deg=math.degrees(inc_lo),
                           ecc_hi=ecc_hi, ecc_lo=ecc_lo,
                           epoch_days=epoch_days)
    ctl.dt_eff = dt
    ctl.scIn.subscribeTo(sc.scStateOutMsg)
    ext.cmdForceInertialInMsg.subscribeTo(ctl.fOut)
    sim.AddModelToTask("dynTask", ctl)

    sc.hub.r_CN_NInit = [float(x) for x in r0]
    sc.hub.v_CN_NInit = [float(x) for x in v0]

    rec = sc.scStateOutMsg.recorder(macros.sec2nano(600.0))
    sim.AddModelToTask("dynTask", rec)

    sim.InitializeSimulation()
    sim.ConfigureStopTime(macros.sec2nano(days * 86400.0))
    sim.ExecuteSimulation()

    r = np.array(rec.r_BN_N)
    v = np.array(rec.v_BN_N)
    return (r[-1], v[-1]), ctl, (r, v,
                                 np.array(rec.times()) * 1e-9 / 86400.0)


def fly(mass, thrust, isp, years=1.0, area_m=None, cr=1.5, dt=120.0,
        alt_km=None,
        inc_hi=0.020, inc_lo=0.010, ecc_hi=2e-4, ecc_lo=6e-5,
        epoch_days=0.0, verbose=True):
    """Fly the whole campaign, in segments (Basilisk timestamps stop at ~104 d)."""
    if area_m is None:
        area_m = 40.0 / mass        # ~40 m^2 of arrays on a big GEO bus

    oe = orbitalMotion.ClassicElements()
    # The same environment works at other altitudes: --alt 20200 gives the
    # lunisolar part of a GNSS station-keeping budget.  At MEO the 12-hour
    # resonance with the gravity field adds more on top, which this models
    # does not include - the number is a lower bound there, not a total.
    oe.a = R_GEO if alt_km is None else RE + alt_km * 1e3
    oe.e = 1e-6
    oe.i = 0.0            # start equatorial: any initial offset would be
    #                        paid for as a spurious first-year correction
    oe.Omega = 0.0
    oe.omega = 0.0
    oe.f = 0.0
    r0, v0 = orbitalMotion.elem2rv(MU, oe)

    total_days = years * 365.25
    n_seg = max(1, int(math.ceil(total_days / MAX_SEGMENT_DAYS)))
    seg_days = total_days / n_seg

    tot = dict(on_time=0.0, dv_skin=0.0, dv_ewsk=0.0, n_skin=0, n_ewsk=0)
    logs = []
    sawtooth = []
    for k in range(n_seg):
        (r, v), ctl, seg = run_segment(
            r0, v0, mass, thrust, isp, area_m, cr,
            epoch_days + k * seg_days, seg_days, dt=dt,
            inc_hi=inc_hi, inc_lo=inc_lo, ecc_hi=ecc_hi, ecc_lo=ecc_lo)
        for key in tot:
            tot[key] += getattr(ctl, key)
        logs.append(seg)
        sawtooth.append(list(ctl.log))
        r0, v0 = r, v
        if verbose:
            print(f"    segment {k+1}/{n_seg}: inc "
                  f"{math.degrees(inclination(r, v)):.4f} deg, "
                  f"NSSK {tot['dv_skin']:.1f} m/s", flush=True)

    inc_end = math.degrees(inclination(r0, v0))
    evec, _ = ecc_vector(r0, v0)
    prop = ctl.mdot * tot["on_time"]
    return dict(mass=mass, thrust=thrust, isp=isp, years=years,
                area_m=area_m, cr=cr, dt=dt,
                inc_end_deg=inc_end, ecc_end=float(np.linalg.norm(evec)),
                dv_skin=tot["dv_skin"], dv_ewsk=tot["dv_ewsk"],
                dv_total=tot["dv_skin"] + tot["dv_ewsk"],
                n_skin=tot["n_skin"], n_ewsk=tot["n_ewsk"],
                on_time=tot["on_time"], prop=prop,
                logs=logs, sawtooth=sawtooth, seg_days=seg_days,
                ecc_hi=ecc_hi)


# ==========================================================================
#  Report
# ==========================================================================
def print_report(res, area_m, cr):
    yrs = res["years"]
    print()
    print("=" * 92)
    print(f"GEO station keeping, {yrs:g} year{'s' if yrs != 1 else ''}   |   "
          f"{res['mass']:,.0f} kg, A/m {area_m:.4f} m2/kg, Cr {cr:g}")
    print("=" * 92)
    print(f"  Sun + Moon tilt the orbit        {res['inc_end_deg']:.4f} deg "
          f"after {yrs:g} year(s)")
    print(f"  north-south (NSSK)  {res['n_skin']:4d} burns  "
          f"{res['dv_skin']:8.2f} m/s")
    print(f"  east-west  (EWSK)   {res['n_ewsk']:4d} burns  "
          f"{res['dv_ewsk']:8.2f} m/s")
    print(f"  total                          {res['dv_total']:8.2f} m/s "
          f"= {res['dv_total']/yrs:7.2f} m/s per year")
    print(f"  thrusting time                 {res['on_time']/86400:8.2f} days")
    print(f"  propellant                     {res['prop']:8.3f} kg "
          f"(Isp {res['isp']:.0f} s, {res['thrust']*1e3:.0f} mN)")
    print()
    print(f"  the analytic figure this is checked against: 50 m/s per year "
          f"(NSSK ~47-50, EWSK ~2)")
    d = 100.0 * (res["dv_total"] / yrs - 50.0) / 50.0
    print(f"  simulated {res['dv_total']/yrs:.1f} m/s/yr is {d:+.1f}% against "
          f"that -> {'OK (within 15%)' if abs(d) <= 15 else 'OUT OF TOLERANCE'}")


def print_life(res, engines, life_years):
    """Propellant over a real mission life, for a set of engines."""
    print()
    print("=" * 92)
    print(f"propellant for {life_years:g} years of station keeping, "
          f"{res['mass']:,.0f} kg bus")
    print("=" * 92)
    print(f"{'engine':14} {'Isp s':>7} {'dv/yr m/s':>10} "
          f"{'kg/yr':>9} {'kg for life':>12} {'% of bus':>9}")
    print("-" * 92)
    dv_yr = res["dv_total"] / res["years"]
    for key in engines:
        thr = sor.THRUSTERS[key]
        isp = thr["isp"]
        m_dot_year = res["dv_total"] / res["years"] / (isp * G0)
        # rocket equation, applied to the steady annual budget
        kg_yr = res["mass"] * (1.0 - math.exp(-dv_yr / (isp * G0)))
        kg_life = res["mass"] * (1.0 - math.exp(-dv_yr * life_years /
                                                 (isp * G0)))
        print(f"{key:14} {isp:7.0f} {dv_yr:10.2f} {kg_yr:9.3f} "
              f"{kg_life:12.2f} {100.0*kg_life/res['mass']:8.1f}%")
        del m_dot_year
    print("-" * 92)
    print("kg/yr is the first year; kg for life uses the rocket equation over")
    print(f"the whole {life_years:g} years, so it is a little less than "
          f"{life_years:g} x kg/yr.")


def write_csv(path, res, engines, life_years):
    dv_yr = res["dv_total"] / res["years"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["engine", "isp_s", "thrust_mN", "dv_per_year_mps",
                    "nssk_mps", "ewsk_mps", f"prop_year_kg",
                    f"prop_{life_years:.0f}yr_kg", "pct_of_bus"])
        for key in engines:
            thr = sor.THRUSTERS[key]
            kg_yr = res["mass"] * (1.0 - math.exp(-dv_yr / (thr["isp"] * G0)))
            kg_life = res["mass"] * (1.0 - math.exp(
                -dv_yr * life_years / (thr["isp"] * G0)))
            w.writerow([key, thr["isp"], thr["thrust"] * 1e3, round(dv_yr, 2),
                        round(res["dv_skin"] / res["years"], 2),
                        round(res["dv_ewsk"] / res["years"], 2),
                        round(kg_yr, 3), round(kg_life, 3),
                        round(100.0 * kg_life / res["mass"], 1)])


def plot(res, path, inc_hi_deg=0.020, inc_lo_deg=0.010):
    """Three panels: what the environment does, and what it costs."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # stitch the per-segment controller logs onto one timeline
    t, inc, ecc, dvs, dve = [], [], [], [], []
    offset = 0.0
    for log in res["sawtooth"]:
        if not log:
            continue
        offset += res["seg_days"]
        for entry in log:
            t.append(offset - res["seg_days"] + entry[0] / 1.0 + 0.0)
            t[-1] = entry[0] + (offset - res["seg_days"])
            inc.append(entry[1])
            ecc.append(entry[2])
            dvs.append(entry[3])
            dve.append(entry[4])

    fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.2))

    ax[0].plot(t, inc, color="#1f77b4", lw=1.0)
    ax[0].axhline(inc_hi_deg, color="#d62728", ls="--", lw=0.9,
                  label="dead band")
    ax[0].axhline(inc_lo_deg, color="#d62728", ls="--", lw=0.9)
    ax[0].set_xlabel("time [days]")
    ax[0].set_ylabel("inclination [deg]")
    ax[0].set_title("the Sun and Moon tilt the plane", fontsize=10)
    ax[0].legend(fontsize=7.5)
    ax[0].grid(alpha=0.3)

    ax[1].plot(t, np.array(ecc) * 1e4, color="#2ca02c", lw=1.0)
    ax[1].axhline(res.get("ecc_hi", 2e-4) * 1e4, color="#d62728", ls="--",
                  lw=0.9, label="dead band")
    ax[1].set_xlabel("time [days]")
    ax[1].set_ylabel("eccentricity [1e-4]")
    ax[1].set_title("solar radiation pressure, held down by EWSK", fontsize=10)
    ax[1].legend(fontsize=7.5)
    ax[1].grid(alpha=0.3)

    ax[2].plot(t, dvs, color="#d62728", lw=1.3, label="north-south (NSSK)")
    ax[2].plot(t, dve, color="#2ca02c", lw=1.3, label="east-west (EWSK)")
    ax[2].set_xlabel("time [days]")
    ax[2].set_ylabel("cumulative delta-v [m/s]")
    ax[2].set_title(f"{res['years']:g} year"
                    f"{'' if res['years'] == 1 else 's'}: "
                    f"{res['dv_total']/res['years']:.1f} m/s per year",
                    fontsize=10)
    ax[2].legend(fontsize=7.5)
    ax[2].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"figure saved -> {path}")


# ==========================================================================
def main():
    ap = argparse.ArgumentParser(
        description="Station-keeping cost for a GEO satellite.")
    ap.add_argument("--mass", type=float, default=2000.0,
                    help="spacecraft mass, kg (default 2000)")
    ap.add_argument("--area", type=float, default=None,
                    help="solar-array area, m^2 (default 40 m^2, so A/m "
                         "falls with mass)")
    ap.add_argument("--years", type=float, default=1.0,
                    help="simulated duration in years (default 1)")
    ap.add_argument("--life", type=float, default=15.0,
                    help="mission life used for the propellant table "
                         "(default 15 years)")
    ap.add_argument("--engine", default="hall_spt140",
                    help="engine that flies the station keeping (default "
                         "hall_spt140)")
    ap.add_argument("--engines", nargs="*", default=None,
                    help="engines to cost the annual budget for "
                         "(default: a representative set)")
    ap.add_argument("--alt", type=float, default=None,
                    help="altitude in km (default: GEO). Use 20200 for the "
                         "lunisolar part of a GNSS budget")
    ap.add_argument("--dt", type=float, default=120.0,
                    help="integration step, s (default 120)")
    ap.add_argument("--inc-hi", type=float, default=0.020,
                    help="NSSK dead band, high edge, deg (default 0.020)")
    ap.add_argument("--inc-lo", type=float, default=0.010,
                    help="NSSK dead band, low edge, deg (default 0.010)")
    ap.add_argument("--ecc-hi", type=float, default=2.0e-4,
                    help="EWSK eccentricity dead band, high edge "
                         "(default 2e-4, a typical GEO box)")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--outdir", default=None)
    a = ap.parse_args()

    if a.engine not in sor.THRUSTERS:
        sys.exit(f"unknown engine '{a.engine}'. choose from: "
                 + ", ".join(sorted(sor.THRUSTERS)))
    engines = a.engines or ["biprop", "monoprop", "green_mono",
                            "resistojet", "arcjet", "hall_spt140",
                            "ion_xips25"]
    thr = sor.THRUSTERS[a.engine]
    area = a.area if a.area else 40.0

    run_dir = run_utils.resolve_outdir(
        a.outdir, "GEO station keeping",
        f"{a.mass:.0f} kg - {a.years:g} yr - {a.engine}")
    run_utils.write_run_info(run_dir, __file__, sys.argv)
    print(f"output folder: {run_dir}")
    print(f"radius {(a.alt*1e3 + RE)/1e3 if a.alt else R_GEO/1e3:,.0f} km; "
          f"flying {a.years:g} year(s) with "
          f"{a.engine} ({thr['thrust']*1e3:.0f} mN, {thr['isp']:.0f} s)")

    res = fly(a.mass, thr["thrust"], thr["isp"], years=a.years,
              area_m=area / a.mass, dt=a.dt, alt_km=a.alt,
              inc_hi=a.inc_hi * D2R, inc_lo=a.inc_lo * D2R,
              ecc_hi=a.ecc_hi, ecc_lo=a.ecc_hi * 0.3)

    print_report(res, area / a.mass, 1.5)
    print_life(res, engines, a.life)
    write_csv(os.path.join(run_dir, "metrics.csv"), res, engines, a.life)
    print(f"\nmetrics  -> {os.path.join(run_dir, 'metrics.csv')}")
    if a.plot:
        plot(res, os.path.join(run_dir, "geo_station_keeping.png"))


if __name__ == "__main__":
    main()
