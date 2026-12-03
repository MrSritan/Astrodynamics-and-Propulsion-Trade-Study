#
#  ISC License
#
#  scenarioGTOtoGEO.py  --  S2 of the term-paper simulation plan
#
#  Mission: GTO -> GEO (the "GEO raise + NSSK/EWSK" row of Table 3-1).
#
#  Compares, inside the same simulator:
#     * an impulsive bipropellant apogee burn   (the chemical baseline)
#     * a continuous low-thrust electric spiral (Hall / gridded ion)
#
#  Reports, per propulsion option: delta-v used, propellant burned, transfer
#  duration, duty cycle, average power, mass fraction.
#
#  ---------------------------------------------------------------------------
#  TWO PLATFORM FACTS YOU NEED TO KNOW (both were found the hard way):
#
#  1. Basilisk cannot integrate past ~104 days in one run.  Its internal
#     nano_to_sec() helper rejects integer nanosecond times above 2^53 ns
#     (= 9.0072e15 ns = 104.25 d) and returns NaN, which poisons the state.
#     All-electric GTO->GEO takes 6-16 months, so this WOULD block us.
#     Fix: run the transfer in SEGMENTS, carrying (r, v) into a fresh
#     simulation each time.  The physics has no explicit time dependence
#     (no Sun, no time-varying gravity), so this is numerically exact:
#     verified a(90 d) agrees with a(45 d + 45 d) to 1.2e-5 relative and
#     e to 1e-6.
#
#  2. The spacecraft's mass does not deplete by itself in this 3-DOF setup.
#     Mass loss is tracked analytically inside the guidance module
#     (m = m0 - mdot*t) and the commanded force is scaled by m0/m(t) so the
#     ACCELERATION is exactly T/m(t) while the hub mass stays constant.
#
#  ---------------------------------------------------------------------------
#  What is deliberately NOT modelled (state it in the paper):
#     * the 6 deg inclination change to equatorial GEO -> costed separately
#       in the report as ~2*v_GEO*sin(di/2) = 322 m/s, to be added by hand
#     * Earth's shadow / eclipse power, Sun, Moon, J2, SRP
#     * attitude (thrust assumed perfectly along the commanded direction)
#
#  Usage:
#     python3 scenarioGTOtoGEO.py                 # full comparison table + plots
#     python3 scenarioGTOtoGEO.py --mass 3000
#     python3 scenarioGTOtoGEO.py --only hall_spt140 --plot
#
import argparse
import math
import os
import sys

import numpy as np

from Basilisk.architecture import messaging
from Basilisk.architecture.sysModel import SysModel
from Basilisk.simulation import extForceTorque, spacecraft
from Basilisk.utilities import SimulationBaseClass, macros, orbitalMotion
from Basilisk.utilities import simIncludeGravBody, vizSupport

# ---------------------------------------------------------------- constants
MU = 3.986004418e14
RE = 6378137.0
GEO_R = 42164e3                      # geostationary radius [m]
G0 = 9.80665

# GTO start: 250 km perigee, apogee at GEO radius, 6 deg inclination
GTO_RP = RE + 250e3
GTO_RA = GEO_R
GTO_INC = 6.0 * math.pi / 180.0

# Basilisk's single-run ceiling is 2^53 ns; stay well under it
SEGMENT_DAYS = 90.0
LOG_PERIOD_S = 300.0     # recorder cadence; also the resolution of "time to reach GEO"

import run_utils                      # local helper: named run folders + provenance

OUT_DIR = run_utils.default_output_dir()

# ------------------------------------------------------- propulsion data cards
PROPULSION = {
    "biprop": dict(
        thrust=400.0, isp=310.0, power=0.0, kind="impulsive",
        label="bipropellant MMH/NTO (apogee engine)"),
    "hall_spt140": dict(
        thrust=0.290, isp=1800.0, power=4500.0, kind="lowthrust",
        label="Hall, SPT-140 class (290 mN)"),
    "ion_xips25": dict(
        thrust=0.165, isp=3500.0, power=4500.0, kind="lowthrust",
        label="gridded ion, XIPS-25 class (165 mN)"),
    "hall_20mN": dict(
        thrust=0.020, isp=1800.0, power=1000.0, kind="lowthrust",
        label="small Hall (20 mN) - for contrast"),
}


def v_circ(r):
    return math.sqrt(MU / r)


# ======================================================================
#  Guidance modules
# ======================================================================
class ImpulsiveApogeeBurn(SysModel):
    """Fire the apogee engine prograde near apogee until the orbit is circular.

    This is the classic chemical GTO->GEO: one finite burn at apogee.  Because
    the burn is finite, gravity losses make it slightly worse than the ideal
    1 472 m/s - which is exactly the kind of number a simulation provides and a
    spreadsheet does not.
    """

    def __init__(self, thrust, m0, mdot, arc_deg=8.0, dv_cap=3000.0):
        super().__init__()
        self.ModelTag = "apogeeBurn"
        self.scIn = messaging.SCStatesMsgReader()
        self.fOut = messaging.CmdForceInertialMsg()
        self.T = thrust
        self.m0 = m0
        self.mdot = mdot
        self.arc = math.radians(arc_deg)
        self.dv_cap = dv_cap
        self.dv = 0.0
        self.on_time = 0.0
        self.done = False
        self._rp_prev = None
        self._drp_step = 0.0

    def UpdateState(self, nanos):
        s = self.scIn()
        r = np.array(s.r_BN_N)
        v = np.array(s.v_BN_N)
        rm = np.linalg.norm(r)
        vm = np.linalg.norm(v)
        h = np.cross(r, v)
        ev = np.cross(v, h) / MU - r / rm
        e = np.linalg.norm(ev)

        # true anomaly measured from perigee (eccentricity vector points there)
        f = math.acos(np.clip(np.dot(ev, r) / (e * rm), -1.0, 1.0)) if e > 1e-9 else 0.0
        near_apogee = abs(f - math.pi) <= self.arc

        # Stop when the orbit is (nearly) circular: a finite apogee burn
        # raising perigee until rp ~ ra.  Do NOT stop on "local speed exceeds
        # local circular speed" - that fires after a few hundred m/s and leaves
        # a badly elliptical orbit (a bug worth remembering).
        a = -MU / (2.0 * (0.5 * vm * vm - MU / rm))
        rp = a * (1.0 - e)

        # A 400 N engine changes perigee by ~500 km per 60 s step, so stopping
        # exactly ON the target always overshoots.  Predict one step ahead and
        # stop early instead: this is a rate-limited landing, not a switch.
        if self._rp_prev is not None and self.on_prev:
            self._drp_step = rp - self._rp_prev
        self._rp_prev = rp
        rp_ahead = rp + max(0.0, self._drp_step)
        need_more = rp_ahead < GEO_R * 0.998

        self.on = near_apogee and need_more and not self.done and self.dv < self.dv_cap
        self.on_prev = self.on
        # Mass depletes on THRUST time, not elapsed time.  Using elapsed time
        # here made the vehicle lose mass while coasting, which inflated every
        # delta-v by ~25 % and put the propellant column 26 % above the rocket
        # equation.  m(t) is also what sets the acceleration, so the force is
        # scaled by m0/m to give a = T/m with a constant hub mass.
        m = max(0.05 * self.m0, self.m0 - self.mdot * self.on_time)
        if self.on:
            self.dv += self.T / m * self.dt_eff
            self.on_time += self.dt_eff
        if (not need_more or self.dv >= self.dv_cap) and not self.done:
            self.done = True

        force = self.T * (self.m0 / m) if self.on else 0.0
        payload = messaging.CmdForceInertialMsgPayload()
        payload.forceRequestInertial = [float(x) for x in force * v / vm]
        self.fOut.write(payload, nanos)


class ApsisController(SysModel):
    """Low-thrust GTO->GEO: a dead-band controller on the two apsides.

    Physical basis:
      * prograde thrust near APOGEE raises the PERIGEE
      * retrograde thrust near PERIGEE lowers the APOGEE
    Alternate the two and the orbit walks toward a circle at the target radius.
    This is why all-electric GTO->GEO is flown with thrust arcs centred on the
    apsides rather than with continuous tangential thrusting - the latter raises
    both apsides together and spirals right past GEO (verified: a reached
    57 000 km with e still 0.52).
    """

    def __init__(self, thrust, m0, mdot, target_r, band=0.004,
                 arc_deg=45.0, dv_cap=6000.0):
        super().__init__()
        self.ModelTag = "apsisController"
        self.scIn = messaging.SCStatesMsgReader()
        self.fOut = messaging.CmdForceInertialMsg()
        self.T = thrust
        self.m0 = m0
        self.mdot = mdot
        self.target = target_r
        self.band = band
        self.arc = math.radians(arc_deg)
        self.dv_cap = dv_cap
        self.dv = 0.0
        self.on_time = 0.0
        self.done = False
        self.n_switch = 0
        self._last_mode = 0
        self.on_prev = False

    def UpdateState(self, nanos):
        s = self.scIn()
        r = np.array(s.r_BN_N)
        v = np.array(s.v_BN_N)
        rm = np.linalg.norm(r)
        vm = np.linalg.norm(v)
        h = np.cross(r, v)
        ev = np.cross(v, h) / MU - r / rm
        e = np.linalg.norm(ev)
        a = -MU / (2.0 * (0.5 * vm * vm - MU / rm))
        rp = a * (1.0 - e)
        ra = a * (1.0 + e)
        # mass follows THRUST time, not elapsed time (see the note above)
        m = max(0.05 * self.m0, self.m0 - self.mdot * self.on_time)

        f = math.acos(np.clip(np.dot(ev, r) / (e * rm), -1.0, 1.0)) if e > 1e-9 else 0.0
        near_perigee = f <= self.arc
        near_apogee = (math.pi - f) <= self.arc

        lo = self.target * (1.0 - self.band)
        hi = self.target * (1.0 + self.band)

        # decide the mode: +1 prograde (raise perigee), -1 retrograde (lower apogee)
        if rp < lo:
            mode = +1 if near_apogee else 0
        elif ra > hi:
            mode = -1 if near_perigee else 0
        else:
            mode = 0

        if mode != 0 and self.dv < self.dv_cap and not self.done:
            self.dv += self.T / m * self.dt_eff
            self.on_time += self.dt_eff
            if mode != self._last_mode:
                self.n_switch += 1
        self._last_mode = mode

        if lo <= rp and ra <= hi and not self.done:
            self.done = True

        force = 0.0
        if mode != 0 and not self.done:
            # scale force so that a = T/m(t) while the hub mass stays constant
            force = self.T * (self.m0 / m) * mode

        payload = messaging.CmdForceInertialMsgPayload()
        payload.forceRequestInertial = [float(x) for x in force * v / vm]
        self.fOut.write(payload, nanos)


# ======================================================================
#  One simulation segment (stays under the 104-day platform ceiling)
# ======================================================================
def _segment(days, prop, m0, r0, v0, t_offset, state, dt, controller_kind,
             band, arc_deg, viz_file=None, viz_live=False, viz_camera=None):
    """Run one segment. `state` carries dv/on_time across segments."""
    sim = SimulationBaseClass.SimBaseClass()
    proc = sim.CreateNewProcess("simProcess")
    proc.addTask(sim.CreateNewTask("dynTask", macros.sec2nano(dt)))

    sc = spacecraft.Spacecraft()
    sc.ModelTag = "geoRaiser"
    sc.hub.mHub = m0                                   # fixed; mass handled analytically
    sc.hub.IHubPntBc_B = [[2000, 0, 0], [0, 2000, 0], [0, 0, 2000]]
    sim.AddModelToTask("dynTask", sc)

    gf = simIncludeGravBody.gravBodyFactory()
    earth = gf.createEarth()
    earth.isCentralBody = True
    gf.addBodiesTo(sc)

    sc.hub.r_CN_NInit = list(r0)
    sc.hub.v_CN_NInit = list(v0)

    ext = extForceTorque.ExtForceTorque()
    ext.ModelTag = "thruster"
    sc.addDynamicEffector(ext)
    sim.AddModelToTask("dynTask", ext)

    mdot = prop["thrust"] / (prop["isp"] * G0)
    if controller_kind == "impulsive":
        ctl = ImpulsiveApogeeBurn(prop["thrust"], m0, mdot, arc_deg=arc_deg)
    else:
        ctl = ApsisController(prop["thrust"], m0, mdot, GEO_R, band=band,
                              arc_deg=arc_deg)
    ctl.dt_eff = dt
    ctl.t_offset = t_offset
    ctl.dv = state["dv"]
    ctl.on_time = state["on_time"]

    ctl.scIn.subscribeTo(sc.scStateOutMsg)
    ext.cmdForceInertialInMsg.subscribeTo(ctl.fOut)
    sim.AddModelToTask("dynTask", ctl)

    log = sc.scStateOutMsg.recorder(macros.sec2nano(LOG_PERIOD_S))
    sim.AddModelToTask("dynTask", log)

    # ---- optional Vizard output -----------------------------------------
    if viz_file is not None or viz_live:
        if not vizSupport.vizFound:
            print("WARNING: this Basilisk build has no vizInterface feature; "
                  "skipping Vizard output.")
        elif viz_live:
            viz = vizSupport.enableUnityVisualization(sim, "dynTask", sc,
                                                      liveStream=True)
        else:
            viz = vizSupport.enableUnityVisualization(sim, "dynTask", sc,
                                                      saveFile=viz_file)
        if viz_camera:
            # written into the first frame: aiming the camera at Earth makes it
            # orbit Earth, so the view holds still while the orbit swells
            viz.settings.mainCameraTarget = viz_camera

    sim.InitializeSimulation()
    sim.ConfigureStopTime(int(macros.sec2nano(days * 86400.0)))
    sim.ExecuteSimulation()

    r_end = np.array(sc.dynManager.getStateObject(sc.hub.nameOfHubPosition).getState()).ravel()
    v_end = np.array(sc.dynManager.getStateObject(sc.hub.nameOfHubVelocity).getState()).ravel()

    state["dv"] = ctl.dv
    state["on_time"] = ctl.on_time
    state["done"] = ctl.done
    return r_end, v_end, log


def converged(el, target=GEO_R, band=0.004, kind="lowthrust"):
    """Has the orbit reached the target circular orbit?

    Two different tests, because the two transfers finish differently:
      * impulsive  - the apogee engine shuts down; what matters is that the
                     orbit is circular enough (e < 1 %), not that its radius is
                     exact.  A finite burn loses ~1 % to gravity, and a real
                     mission trims the rest with station-keeping propellant.
      * lowthrust  - the controller is a dead-band, so it can hold both apsides
                     inside the band; demand exactly that.
    """
    if kind == "impulsive":
        return el["e"] < 0.010
    lo, hi = target * (1 - band), target * (1 + band)
    return lo <= el["rp"] and el["ra"] <= hi


def make_visualisation(key, m0=1500.0, days=60.0, dt=120.0, out_bin=None,
                       live=False, camera=None):
    """Run ONE continuous simulation to produce Vizard playback data.

    Why a separate run: the real transfer is flown in <=90-day segments (see
    the note at the top of this file), and each segment is its own simulation,
    so it would produce one .bin file per segment.  For viewing, a single
    continuous run of `days` (default 60) is far more useful: it shows the
    orbit stretching out of the GTO and the thruster starting to work.

    Set days <= 90 to stay inside the 104-day platform limit.
    """
    prop = PROPULSION[key]
    days = min(days, 90.0)
    oe = orbitalMotion.ClassicElements()
    oe.a = 0.5 * (GTO_RP + GTO_RA)
    oe.e = (GTO_RA - GTO_RP) / (GTO_RA + GTO_RP)
    oe.i = GTO_INC
    oe.Omega = 0.0
    oe.omega = 0.0
    oe.f = math.pi
    r0, v0 = orbitalMotion.elem2rv(MU, oe)

    state = dict(dv=0.0, on_time=0.0, done=False)
    arc = 8.0 if prop["kind"] == "impulsive" else 30.0
    if dt is None:
        dt = 10.0 if prop["kind"] == "impulsive" else 120.0
    _segment(days, prop, m0, r0, v0, 0.0, state, dt, prop["kind"],
             0.004, arc, viz_file=out_bin, viz_live=live, viz_camera=camera)
    return out_bin


def elements(r, v):
    rm = np.linalg.norm(r)
    vm = np.linalg.norm(v)
    h = np.cross(r, v)
    ev = np.cross(v, h) / MU - r / rm
    e = np.linalg.norm(ev)
    a = -MU / (2.0 * (0.5 * vm * vm - MU / rm))
    return dict(a=a, e=e, rp=a * (1 - e), ra=a * (1 + e), r=rm, v=vm)


def run_transfer(key, m0=1500.0, max_days=900.0, dt=None, band=0.004,
                 arc_deg=None):
    """Run a full GTO->GEO transfer, segmented as needed."""
    prop = PROPULSION[key]
    kind = prop["kind"]
    if kind == "impulsive":
        # a chemical GTO->GEO transfer is a matter of hours, not months; capping
        # the window keeps a misbehaving burn from integrating for days
        max_days = min(max_days, 10.0)
    if dt is None:
        # a 400 N burn with a 60 s step resolves the burn to ~16 m/s, which is
        # enough for a 2 % gravity-loss figure.  Low thrust tolerates 120 s.
        # A finite burn must be resolved finely enough that one step does not
        # jump the orbit.  Cap the velocity change per step at ~2 m/s, which
        # also keeps a 5 kN solid motor (3.3 m/s^2 at 1 500 kg) usable.
        dt = min(10.0, max(0.2, 2.0 * m0 / prop["thrust"])) if kind == "impulsive" else 120.0
    if arc_deg is None:
        arc_deg = 8.0 if kind == "impulsive" else 30.0

    # start AT apogee in the GTO (that is where the satellite is after the
    # launch vehicle's perigee burn, and where the chemical burn happens)
    oe = orbitalMotion.ClassicElements()
    oe.a = 0.5 * (GTO_RP + GTO_RA)
    oe.e = (GTO_RA - GTO_RP) / (GTO_RA + GTO_RP)
    oe.i = GTO_INC
    oe.Omega = 0.0
    oe.omega = 0.0
    oe.f = math.pi                                    # true anomaly: apogee
    r0, v0 = orbitalMotion.elem2rv(MU, oe)

    state = dict(dv=0.0, on_time=0.0, done=False)
    t_days = 0.0
    r, v = np.array(r0), np.array(v0)
    logs = []
    t_reach = None

    # chemical burns finish in hours, so segment finely and stop early;
    # electric transfers run for months and can use the full 90-day segment
    seg_len = 1.0 if kind == "impulsive" else SEGMENT_DAYS
    while t_days < max_days:
        seg = min(seg_len, max_days - t_days)
        r, v, log = _segment(seg, prop, m0, r, v, t_days * 86400.0, state,
                             dt, kind, band, arc_deg)
        logs.append((t_days, log))
        # The segment runs to its end even after the target is reached, so find
        # the FIRST instant inside the log at which the target orbit was met.
        # That gives the real transfer time instead of "the last segment edge".
        for rr, vv, tt in zip(log.r_BN_N, log.v_BN_N, log.times()):
            el_i = elements(np.array(rr), np.array(vv))
            if converged(el_i, band=band, kind=kind):
                t_reach = t_days + tt * macros.NANO2SEC / 86400.0
                r, v = np.array(rr), np.array(vv)
                break
        if t_reach is not None:
            state["done"] = True
            break
        t_days += seg

    el = elements(r, v)
    mdot = prop["thrust"] / (prop["isp"] * G0)
    prop_used = mdot * state["on_time"]
    duration_days = t_reach if t_reach is not None else max_days

    # power: one-line model, same as the LEO example
    P_stby = 50.0 if prop["power"] > 0 else 0.0
    p_avg = P_stby + (prop["power"] - P_stby) * (state["on_time"] / (duration_days * 86400.0))

    return dict(
        key=key, label=prop["label"], kind=kind, m0=m0,
        dv=state["dv"], prop_kg=prop_used,
        prop_frac=prop_used / m0 * 100.0,
        duration_days=duration_days,
        duty=state["on_time"] / (duration_days * 86400.0) * 100.0,
        on_hours=state["on_time"] / 3600.0,
        converged=t_reach is not None,
        p_avg=p_avg, p_peak=prop["power"],
        energy_kwh=p_avg * duration_days * 24.0 / 1000.0,
        a=el["a"], e=el["e"], rp=el["rp"], ra=el["ra"],
        thrust=prop["thrust"], isp=prop["isp"],
        logs=logs,
    )


# ======================================================================
#  Reporting
# ======================================================================
def report(results, m0):
    dv_plane = 2.0 * v_circ(GEO_R) * math.sin(GTO_INC / 2.0)
    print()
    print("=" * 100)
    print(f"GTO -> GEO transfer, wet mass {m0:.0f} kg "
          f"(GTO {GTO_RP/1e3:.0f} x {GTO_RA/1e3:.0f} km, i = {math.degrees(GTO_INC):.0f} deg)")
    print("=" * 100)
    print(f"{'propulsion':38} {'dv m/s':>8} {'prop kg':>8} {'frac %':>7} "
          f"{'time d':>8} {'duty %':>7} {'Pavg W':>8} {'ok':>4}")
    print("-" * 100)
    for r in results:
        print(f"{r['label']:38} {r['dv']:8.0f} {r['prop_kg']:8.1f} "
              f"{r['prop_frac']:7.1f} {r['duration_days']:8.1f} {r['duty']:7.1f} "
              f"{r['p_avg']:8.0f} {str(r['converged']):>4}")
    print("-" * 100)
    print(f"final orbits: " + ", ".join(
        f"{r['key']}: a={r['a']/1e3:.0f} e={r['e']:.3f} rp={r['rp']/1e3:.0f} "
        f"ra={r['ra']/1e3:.0f} km" for r in results))
    print(f"\nideal impulsive reference (Hohmann apogee burn) : "
          f"{v_circ(GEO_R) - math.sqrt(MU*(2/GEO_R - 1/(0.5*(GTO_RP+GTO_RA)))):.0f} m/s")
    print(f"inclination change 6 deg at GEO speed (NOT simulated): "
          f"{dv_plane:.0f} m/s -> add to the dv column for a fair total")
    print()
    return dv_plane


def plot(results, m0, run_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(13, 5))

    for r in results:
        t_all, rp_all, ra_all = [], [], []
        for t0, log in r["logs"]:
            t = t0 + log.times() * macros.NANO2SEC / 86400.0
            for rr, vv in zip(log.r_BN_N, log.v_BN_N):
                el = elements(np.array(rr), np.array(vv))
                rp_all.append(el["rp"] / 1e3)
                ra_all.append(el["ra"] / 1e3)
            t_all.append(t)
        t = np.concatenate(t_all)
        n = min(len(t), len(rp_all))
        ax[0].plot(t[:n], np.array(rp_all)[:n], lw=1.3, label=f"{r['key']}: perigee")
        ax[0].plot(t[:n], np.array(ra_all)[:n], lw=1.3, ls="--", label=f"{r['key']}: apogee")

    ax[0].axhline(GEO_R / 1e3, color="green", lw=1.0, ls=":")
    ax[0].set_xlabel("time [days]")
    ax[0].set_ylabel("apsis radius [km]")
    ax[0].set_title("apsides walking to GEO\n(dashed = apogee, solid = perigee)")
    ax[0].grid(alpha=0.4)
    ax[0].legend(fontsize=7)

    names = [r["key"] for r in results]
    dv = [r["dv"] for r in results]
    prop = [r["prop_kg"] for r in results]
    x = np.arange(len(names))
    ax[1].bar(x - 0.2, dv, width=0.4, label="delta-v [m/s]", color="crimson")
    ax[1].bar(x + 0.2, prop, width=0.4, label="propellant [kg]", color="#2f6fa8")
    ax[1].set_xticks(x)
    ax[1].set_xticklabels(names, rotation=20, fontsize=8)
    ax[1].set_title(f"delta-v vs propellant, {m0:.0f} kg bus")
    ax[1].grid(alpha=0.4, axis="y")
    ax[1].legend()

    fig.tight_layout()
    os.makedirs(run_dir, exist_ok=True)
    path = os.path.join(run_dir, "gto_to_geo.png")
    fig.savefig(path, dpi=130)
    print(f"figure saved -> {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mass", type=float, default=1500.0)
    ap.add_argument("--only", nargs="*", default=None,
                    help="thruster key(s) to run, from: "
                         + ", ".join(sorted(PROPULSION)))
    ap.add_argument("--max-days", type=float, default=900.0,
                    help="give up after this long (2.5 yr is already absurd for GTO->GEO)")
    ap.add_argument("--dt", type=float, default=None,
                    help="integration step [s] (default: 10 impulsive, 120 low-thrust; 300+ corrupts the orbit)")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--outdir", default=None,
                    help="output root; each run gets its own named subfolder here "
                         "(default: Sim_code/output)")
    ap.add_argument("--viz", metavar="FILE.bin", nargs="?", const="gto_geo.bin",
                    help="also write Vizard playback data for viewing (FILE.bin). "
                         "Use --only to choose which thruster is animated")
    ap.add_argument("--viz-days", type=float, default=60.0,
                    help="simulated days to put in the Vizard file (max 90)")
    ap.add_argument("--viz-camera", default="earth",
                    choices=["earth", "spacecraft", "none"],
                    help="what the camera orbits when the file opens: 'earth' "
                         "holds the view still while the orbit swells (default), "
                         "'spacecraft' follows it, 'none' = Vizard default")
    a = ap.parse_args()

    if a.viz:
        if a.only and len(a.only) > 1:
            print(f"NOTE: --viz draws ONE thruster per file; using "
                  f"{a.only[0]} of the {len(a.only)} you listed.\n"
                  f"      Run --viz once per thruster to compare them.\n")
        key = (a.only[0] if a.only else "hall_spt140")
        if key not in PROPULSION:
            sys.exit(f"unknown thruster '{key}'. Choose from:\n  "
                     + "\n  ".join(sorted(PROPULSION)))
        run_dir = run_utils.resolve_outdir(
            a.outdir, "GTO_GEO", f"viz - {key} - {a.viz_days:.0f} d")
        run_utils.write_run_info(run_dir, __file__, sys.argv)
        name = a.viz if a.viz.endswith(".bin") else a.viz + ".bin"
        out_bin = os.path.join(run_dir, os.path.basename(name))
        print(f"building Vizard playback data for {key} ({a.viz_days:.0f} days) ...")
        cam = {"none": None, "spacecraft": "geoRaiser"}.get(a.viz_camera,
                                                          a.viz_camera)
        make_visualisation(key, m0=a.mass, days=a.viz_days, out_bin=out_bin,
                           camera=cam)
        print()
        print(run_utils.vizard_hint(out_bin))
        return

    keys = a.only if a.only else list(PROPULSION)
    results = []
    for k in keys:
        print(f"\nrunning {k} ...")
        run_dir = run_utils.resolve_outdir(
            a.outdir, "GTO_GEO", f"{k} - {a.mass:.0f} kg")
        run_utils.write_run_info(run_dir, __file__, sys.argv)
        res = run_transfer(k, m0=a.mass, max_days=a.max_days, dt=a.dt)
        print(f"  dv={res['dv']:.0f} m/s, prop={res['prop_kg']:.1f} kg, "
              f"time={res['duration_days']:.1f} d, duty={res['duty']:.1f} %, "
              f"converged={res['converged']}")
        res["run_dir"] = run_dir
        write_metrics_csv(res, os.path.join(run_dir, "metrics.csv"))
        print(f"  -> {run_dir}")
        results.append(res)

    report(results, a.mass)
    if a.plot:
        cmp_dir = run_utils.resolve_outdir(
            a.outdir, "GTO_GEO", f"comparison - {a.mass:.0f} kg")
        run_utils.write_run_info(cmp_dir, __file__, sys.argv)
        plot(results, a.mass, cmp_dir)
        write_comparison_csv(results, os.path.join(cmp_dir, "comparison.csv"))


S2_COLUMNS = ["thruster", "label", "thrust_N", "isp_s", "power_W", "mass_kg",
              "dv_mps", "propellant_kg", "propellant_pct", "duration_days",
              "burn_time_days", "duty_cycle_pct", "p_avg_W", "p_peak_W",
              "energy_kWh", "a_km", "e", "rp_km", "ra_km", "converged"]


def _row(res):
    return dict(
        thruster=res["key"], label=res["label"], thrust_N=res["thrust"],
        isp_s=res["isp"], power_W=res["p_peak"], mass_kg=res["m0"],
        dv_mps=round(res["dv"], 1), propellant_kg=round(res["prop_kg"], 2),
        propellant_pct=round(res["prop_frac"], 1),
        duration_days=round(res["duration_days"], 2),
        burn_time_days=round(res["duty"] / 100.0 * res["duration_days"], 3),
        duty_cycle_pct=round(res["duty"], 1),
        p_avg_W=round(res["p_avg"], 0), p_peak_W=res["p_peak"],
        energy_kWh=round(res["energy_kwh"], 1),
        a_km=round(res["a"] / 1e3, 0), e=round(res["e"], 4),
        rp_km=round(res["rp"] / 1e3, 0), ra_km=round(res["ra"] / 1e3, 0),
        converged=res["converged"])


def write_metrics_csv(res, path):
    import csv
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=S2_COLUMNS)
        w.writeheader()
        w.writerow(_row(res))


def write_comparison_csv(results, path):
    import csv
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=S2_COLUMNS)
        w.writeheader()
        for r in results:
            w.writerow(_row(r))


if __name__ == "__main__":
    main()
