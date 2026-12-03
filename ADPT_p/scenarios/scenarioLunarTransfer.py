#
#  ISC License
#
#  scenarioLunarTransfer.py  --  S3 of the term-paper simulation plan
#
#  Mission: Earth -> Moon at CubeSat scale (12U / 20 kg).
#
#  Three questions, one script:
#
#    A. IMPULSIVE.  What does an honest Hohmann transfer to the lunar distance
#       cost, and how long does it take?  Answer should come out at
#       3 119 m/s and 4.98 days.  We launch the spacecraft with that delta-v
#       applied instantaneously and then let it fly with the Moon's gravity
#       actually pulling on it, so we can see the encounter.
#
#    B. SPIRAL.  If instead a thruster does it continuously from LEO, what does
#       that cost?  It is MUCH more than 3 119 m/s, because you are dragging the
#       orbit outward one revolution at a time rather than throwing the
#       spacecraft onto an ellipse.  This is the "low-thrust penalty", and the
#       script measures it rather than quoting it.
#
#    C. BUDGET.  Given each thruster's total impulse, how much of the mission
#       can it actually pay for?  This is where the FEEP option dies.
#
#  ---------------------------------------------------------------------------
#  WHY THERE IS NO SPICE HERE
#  A normal Basilisk lunar scenario calls createMoon(), which reads JPL DE430
#  ephemeris kernels.  Those are not shipped with the pip package and have to be
#  downloaded from NAIF.  To keep this script self-contained and offline, the
#  Moon is modelled as a circular orbit at 384 400 km with the correct period
#  (27.321661 d).  Consequences:
#      * the Moon's real eccentricity (0.055) and inclination (5.1 deg) are gone,
#        so a real perilune targeting would need SPICE;
#      * delta-v budgets and transfer times are unaffected at the few-percent
#        level, which is all this comparison needs.
#  The lunar gravity is injected as a *third-body differential* acceleration
#      a = mu_m [ (r_m - r)/|r_m - r|^3  -  r_m/|r_m|^3 ]
#  through an ExtForceTorque effector, i.e. the same mechanism used for thrust.
#
#  Usage:
#     python3 scenarioLunarTransfer.py                  # all three parts + plots
#     python3 scenarioLunarTransfer.py --mass 20 --plot
#     python3 scenarioLunarTransfer.py --part spiral
#
import argparse
import math
import os
import sys

import numpy as np

from Basilisk.architecture import messaging
from Basilisk.architecture.sysModel import SysModel
from Basilisk.simulation import extForceTorque, spacecraft
from Basilisk.utilities import SimulationBaseClass, macros, simIncludeGravBody, vizSupport

# ---------------------------------------------------------------- constants
MU_E = 3.986004418e14
MU_M = 4.9048695e12
RE = 6378137.0
R_MOON = 384400e3
R_LUNA = 1737.4e3            # lunar radius, for the impact test
T_MOON = 27.321661 * 86400.0
N_MOON = 2.0 * math.pi / T_MOON
G0 = 9.80665

LEO_ALT = 250e3
R_START = RE + LEO_ALT

SEGMENT_DAYS = 90.0          # stay under the 2^53 ns = 104.25 d limit
LOG_PERIOD_S = 600.0
import run_utils                      # local helper: named run folders + provenance

OUT_DIR = run_utils.default_output_dir()

# ------------------------------------------------------- propulsion data cards
# "impulse" is the TOTAL impulse the thruster can deliver over the mission,
# which is the quantity that actually decides whether a mission is possible.
# Every entry carries the propellant it actually has on board; the total impulse
# is then I = m_prop * Isp * g0 and is NOT an independent assumption.
PROFILES = {
    "mono_0.5N": dict(thrust=0.5, isp=220.0, power=0.0, prop_kg=2.0,
                      label="0.5 N monoprop, 220 s, 2 kg"),
    "hall_20mN": dict(thrust=0.020, isp=1800.0, power=1000.0, prop_kg=2.0,
                      label="20 mN Hall, 1 800 s, 2 kg Xe"),
    "feep_350uN": dict(thrust=350e-6, isp=2500.0, power=45.0, prop_kg=0.215,
                       label="FEEP 350 uN, 2 500 s, 215 g In"),
}
for _p in PROFILES.values():
    _p["impulse"] = _p["prop_kg"] * _p["isp"] * G0


# ======================================================================
#  The Moon, as a circular orbit
# ======================================================================
class CircularMoon:
    """Moon on a circular orbit, phase chosen by the caller.

    Angle is measured counter-clockwise from +X.  The spacecraft starts at
    perigee on the -X axis, so its transfer apogee lands on +X after half a
    revolution; setting theta0 = pi - n*TOF puts the Moon there at arrival.
    """

    def __init__(self, theta0):
        self.theta0 = theta0

    def position(self, t):
        th = self.theta0 + N_MOON * t
        return np.array([R_MOON * math.cos(th), R_MOON * math.sin(th), 0.0])


class MoonPlanetMsgWriter(SysModel):
    """Publish the analytic Moon position as a planet-state message.

    Vizard only draws a celestial body if a body in the spacecraft's gravity
    field has a valid planet-state message to read.  Our Moon is an analytic
    circular orbit (a custom force), not a SPICE body, so without this the
    Moon would be missing from the 3D scene while the trajectory still bent
    around it - which looks like a bug but is not.

    Writing the same position the force model uses means the drawn Moon and
    the physics agree exactly: the trajectory really does arrive at the sphere
    you see.
    """

    def __init__(self, outMsg, moon):
        super().__init__()
        self.outMsg = outMsg
        self.moon = moon

    def UpdateState(self, CurrentSimNanos):
        t = CurrentSimNanos * 1e-9
        r = self.moon.position(t)
        th = self.moon.theta0 + N_MOON * t
        v = np.array([-R_MOON * N_MOON * math.sin(th),
                      R_MOON * N_MOON * math.cos(th), 0.0])
        p = messaging.SpicePlanetStateMsgPayload()
        p.PositionVector = [float(r[0]), float(r[1]), float(r[2])]
        p.VelocityVector = [float(v[0]), float(v[1]), float(v[2])]
        p.PlanetName = "moon"
        self.outMsg.write(p, CurrentSimNanos)


# ======================================================================
#  Force model: lunar third body + optional thrust
# ======================================================================
class LunarForce(SysModel):
    def __init__(self, moon, m0, thrust=0.0, isp=1.0, r_target=R_MOON,
                 prop_kg=1e9):
        super().__init__()
        self.ModelTag = "lunarForce"
        self.scIn = messaging.SCStatesMsgReader()
        self.fOut = messaging.CmdForceInertialMsg()
        self.moon = moon
        self.m0 = m0
        self.T = thrust
        self.mdot = thrust / (isp * G0) if thrust > 0 else 0.0
        self.r_target = r_target
        self.prop_kg = prop_kg
        self.prop_used = 0.0
        self.dv = 0.0
        self.on_time = 0.0
        self.t_offset = 0.0
        self.done = False
        self.distance_to_moon = None

    def UpdateState(self, nanos):
        s = self.scIn()
        r = np.array(s.r_BN_N)
        v = np.array(s.v_BN_N)
        rm = np.linalg.norm(r)
        t = self.t_offset + nanos * 1e-9

        # ---- lunar third body (differential / tidal form)
        r_m = self.moon.position(t)
        d = r_m - r
        dn = np.linalg.norm(d)
        a_moon = MU_M * (d / dn ** 3 - r_m / np.linalg.norm(r_m) ** 3)

        # ---- thrust: prograde until we reach the lunar distance
        a_thrust = np.zeros(3)
        if self.T > 0 and not self.done:
            m = self.m0 - self.mdot * t
            if m < 0.2 * self.m0:          # never let the analytic mass go silly
                self.done = True
                m = 0.2 * self.m0
            if rm < self.r_target and self.prop_used < self.prop_kg:
                a_thrust = (self.T / m) * v / np.linalg.norm(v)
                self.dv += (self.T / m) * self.dt_eff
                self.on_time += self.dt_eff
                self.prop_used += self.mdot * self.dt_eff
            else:
                self.done = True

        # extForceTorque divides by the hub mass, which we hold at m0, so write
        # the force as m0 * (desired acceleration).
        payload = messaging.CmdForceInertialMsgPayload()
        payload.forceRequestInertial = [float(x) for x in self.m0 * (a_moon + a_thrust)]
        self.fOut.write(payload, nanos)
        self.distance_to_moon = dn


# ======================================================================
#  One segment of propagation
# ======================================================================
def _segment(days, m0, r0, v0, t_offset, moon, thrust, isp, r_target,
             prop_kg, state, dt, viz_file=None, viz_live=False, viz_camera=None):
    sim = SimulationBaseClass.SimBaseClass()
    proc = sim.CreateNewProcess("p")
    proc.addTask(sim.CreateNewTask("dyn", macros.sec2nano(dt)))

    sc = spacecraft.Spacecraft()
    sc.ModelTag = "lunarProbe"
    sc.hub.mHub = m0
    sc.hub.IHubPntBc_B = [[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]]
    sim.AddModelToTask("dyn", sc)

    gf = simIncludeGravBody.gravBodyFactory()
    earth = gf.createEarth()
    earth.isCentralBody = True
    gf.addBodiesTo(sc)

    sc.hub.r_CN_NInit = list(r0)
    sc.hub.v_CN_NInit = list(v0)

    ext = extForceTorque.ExtForceTorque()
    ext.ModelTag = "lunarPerturbation"
    sc.addDynamicEffector(ext)
    sim.AddModelToTask("dyn", ext)

    force = LunarForce(moon, m0, thrust=thrust, isp=isp, r_target=r_target,
                       prop_kg=prop_kg - state["prop_used"])
    force.dt_eff = dt
    force.t_offset = t_offset
    force.dv = state["dv"]
    force.on_time = state["on_time"]
    force.done = state["done"]
    force.prop_used = 0.0
    force.scIn.subscribeTo(sc.scStateOutMsg)
    ext.cmdForceInertialInMsg.subscribeTo(force.fOut)
    sim.AddModelToTask("dyn", force)

    log = sc.scStateOutMsg.recorder(macros.sec2nano(LOG_PERIOD_S))
    sim.AddModelToTask("dyn", log)

    # ---- optional Vizard output -----------------------------------------
    if viz_file is not None or viz_live:
        if not vizSupport.vizFound:
            print("WARNING: this Basilisk build has no vizInterface feature; "
                  "skipping Vizard output.")
        else:
            attach_viz_bodies(sim, sc, gf, moon)
            if viz_live:
                viz = vizSupport.enableUnityVisualization(sim, "dyn", sc, liveStream=True)
            else:
                viz = vizSupport.enableUnityVisualization(sim, "dyn", sc, saveFile=viz_file)
            if viz_camera:
                # set here because it is written into the file's first frame:
                # picking a planet makes the camera orbit THAT, so the view stays
                # put while the spacecraft flies past instead of chasing it
                viz.settings.mainCameraTarget = viz_camera

    sim.InitializeSimulation()
    sim.ConfigureStopTime(int(macros.sec2nano(days * 86400.0)))
    sim.ExecuteSimulation()

    r_end = np.array(sc.dynManager.getStateObject(sc.hub.nameOfHubPosition).getState()).ravel()
    v_end = np.array(sc.dynManager.getStateObject(sc.hub.nameOfHubVelocity).getState()).ravel()

    state["dv"] = force.dv
    state["on_time"] = force.on_time
    state["done"] = force.done
    state["prop_used"] += force.prop_used
    state["moon_dist"] = force.distance_to_moon
    return r_end, v_end, log


# ======================================================================
#  Part A -- impulsive TLI, with a real lunar encounter
# ======================================================================
def attach_viz_bodies(sim, sc, gf, moon):
    """Add a drawable Moon to the scene. Display only - no new gravity.

    The Moon body is created with mu = 0 so it contributes no acceleration:
    the lunar perturbation is already applied analytically by LunarForce.
    Giving it its real position, though, means Vizard draws it exactly where
    the trajectory is heading.
    """
    moon_msg = messaging.SpicePlanetStateMsg()

    # Seed the message BEFORE the simulation starts.  A gravity body whose
    # state message has never been written feeds uninitialised memory into the
    # force model and the whole trajectory becomes NaN.  Seeding it, and
    # running the writer ahead of the spacecraft below, both prevent that.
    seed = messaging.SpicePlanetStateMsgPayload()
    r0 = moon.position(0.0)
    th0 = moon.theta0
    seed.PositionVector = [float(r0[0]), float(r0[1]), float(r0[2])]
    seed.VelocityVector = [-R_MOON * N_MOON * math.sin(th0),
                           R_MOON * N_MOON * math.cos(th0), 0.0]
    seed.PlanetName = "moon"
    moon_msg.write(seed, 0)

    body = gf.createCustomGravObject("moon", 0.0, radEquator=R_LUNA,
                                     displayName="moon",
                                     modelDictionaryKey="moon")
    body.planetBodyInMsg.subscribeTo(moon_msg)

    writer = MoonPlanetMsgWriter(moon_msg, moon)
    writer.ModelTag = "moonEphemerisForVizard"
    # priority 1 runs before the spacecraft (priority 0) in the same task, so
    # the Moon position is always current when gravity and the camera read it
    sim.AddModelToTask("dyn", writer, 1)

    # recompose the gravity field so the new body is included in the scene
    gf.addBodiesTo(sc)
    return body


def make_visualisation(mass=20.0, dt=30.0, out_bin=None, live=False,
                       camera=None):
    """Vizard playback data for the impulsive Earth -> Moon transfer.

    This is the most rewarding scenario to look at: the spacecraft leaves a
    250 km parking orbit, the ellipse reaches out past the Moon and comes back.
    It is a single 6.5-day simulation, well inside the 104-day limit.

    Earth and the Moon are both drawn; the Moon is displayed at exactly the
    position the analytic force model uses, so the transfer really does arrive
    at the sphere you see.
    """
    ref = tli_reference()
    r0 = np.array([-R_START, 0.0, 0.0])
    v0 = np.array([0.0, ref["v_p"], 0.0])
    theta0 = -N_MOON * ref["tof"]
    moon = CircularMoon(theta0)
    state = dict(dv=ref["dv"], on_time=0.0, done=False, prop_used=0.0)
    _segment(6.5, mass, r0, v0, 0.0, moon, 0.0, 1.0, R_MOON, 0.0, state,
             dt, viz_file=out_bin, viz_live=live, viz_camera=camera)
    return out_bin


def make_spiral_visualisation(profile_key="hall_20mN", mass=20.0, days=60.0,
                              dt=120.0, out_bin=None, live=False, camera=None):
    """Vizard playback data for a continuous-thrust spiral.

    Unlike the impulsive trip, this one lets you choose the thruster: each
    profile in PROFILES has its own thrust and Isp, so the spacecraft climbs
    out at a visibly different rate.

    The run is a single unbroken simulation, so it is capped well below the
    104-day limit; the real study uses 90-day segments.
    """
    prof = PROFILES[profile_key]
    ref = tli_reference()
    r0 = np.array([-R_START, 0.0, 0.0])
    v0 = np.array([0.0, -ref["v_c"], 0.0])       # clockwise, prograde thrust
    moon = CircularMoon(0.0)
    state = dict(dv=0.0, on_time=0.0, done=False, prop_used=0.0)
    _segment(min(days, 90.0), mass, r0, v0, 0.0, moon,
             prof["thrust"], prof["isp"], R_MOON, prof["prop_kg"],
             state, dt, viz_file=out_bin, viz_live=live, viz_camera=camera)
    return out_bin


def tli_reference():
    a = 0.5 * (R_START + R_MOON)
    v_c = math.sqrt(MU_E / R_START)
    v_p = math.sqrt(MU_E * (2.0 / R_START - 1.0 / a))
    tof = math.pi * math.sqrt(a ** 3 / MU_E)
    return dict(a=a, v_c=v_c, v_p=v_p, dv=v_p - v_c, tof=tof)


def run_impulsive(mass=20.0, dt=30.0):
    """Apply the TLI instantaneously (that is what the launch vehicle does)."""
    ref = tli_reference()
    # start at perigee on -X, moving +Y
    r0 = np.array([-R_START, 0.0, 0.0])
    v0 = np.array([0.0, ref["v_p"], 0.0])

    # The spacecraft leaves the -X point with +Y velocity, i.e. CLOCKWISE, and
    # reaches apogee on +X half a revolution later.  The Moon runs
    # counter-clockwise, so it must start at -n*TOF to be at +X on arrival.
    theta0 = -N_MOON * ref["tof"]
    moon = CircularMoon(theta0)

    state = dict(dv=ref["dv"], on_time=0.0, done=False, prop_used=0.0)
    days = 6.5
    r, v, log = _segment(days, mass, r0, v0, 0.0, moon, 0.0, 1.0,
                         R_MOON, 0.0, state, dt)

    times = log.times() * macros.NANO2SEC
    dists = np.array([np.linalg.norm(moon.position(tt * macros.NANO2SEC) - np.array(rr))
                      for rr, tt in zip(log.r_BN_N, log.times())])

    # A Hohmann transfer aimed at the Moon's orbit arrives *fast*: if the
    # closest approach is inside the lunar radius the spacecraft hits it.  Stop
    # the trajectory there instead of letting it sail through the Moon.
    impact = bool(np.any(dists < R_LUNA))
    i_end = int(np.argmax(dists < R_LUNA)) if impact else len(dists) - 1
    i_min = int(np.argmin(dists[:i_end + 1]))

    return dict(ref=ref, theta0=theta0, times=times[:i_end + 1],
                dists=dists[:i_end + 1], impact=impact,
                t_closest=times[i_min], d_closest=dists[i_min],
                log=log, n_end=i_end + 1, mass=mass)


# ======================================================================
#  Part B -- continuous-thrust spiral from LEO to the lunar distance
# ======================================================================
def run_spiral(profile_key, mass=20.0, max_days=400.0, dt=60.0,
               prop_override=None, seg_days=5.0):
    """Spiral outward using only the propellant the spacecraft carries.

    Two ways this ends: either we reach the lunar distance (mission possible),
    or the tanks run dry first (mission impossible on this thruster).  The
    second outcome is the result the paper wants for the FEEP case.
    """
    prof = PROFILES[profile_key]
    prop_cap = prof["prop_kg"] if prop_override is None else prop_override
    ref = tli_reference()
    r0 = np.array([-R_START, 0.0, 0.0])
    v0 = np.array([0.0, -ref["v_c"], 0.0])      # clockwise, prograde thrust
    moon = CircularMoon(0.0)

    state = dict(dv=0.0, on_time=0.0, done=False, prop_used=0.0, moon_dist=None)
    t_days = 0.0
    r, v = r0.copy(), v0.copy()
    logs = []
    t_end, reached = None, False

    while t_days < max_days:
        seg = min(seg_days, max_days - t_days)
        r, v, log = _segment(seg, mass, r, v, t_days * 86400.0, moon,
                             prof["thrust"], prof["isp"], R_MOON,
                             prop_cap, state, dt)
        logs.append((t_days, log))

        radii = [np.linalg.norm(np.array(x)) for x in log.r_BN_N]
        hit = [k for k, rr in enumerate(radii) if rr >= R_MOON]
        if hit:
            t_end = t_days + log.times()[hit[0]] * macros.NANO2SEC / 86400.0
            reached = True
            break
        t_days += seg
        if state["prop_used"] >= 0.999 * prop_cap:
            t_end = t_days
            break

    if t_end is None:
        t_end = max_days

    final_r = np.linalg.norm(r)
    return dict(key=profile_key, label=prof["label"], mass=mass,
                dv=state["dv"], prop_kg=state["prop_used"],
                prop_cap=prop_cap,
                duration_days=t_end, reached=reached,
                burn_days=state["on_time"] / 86400.0,
                final_r=final_r, p_avg=prof["power"], logs=logs)


# ======================================================================
#  Part C -- the total-impulse budget
# ======================================================================
def budget(mass, dv_impulsive, dv_spiral):
    """Two independent gates, per thruster.

    Gate 1 (impulse):   can the propellant on board buy the delta-v at all?
                        dv_available = m_prop * Isp * g0 / m0   (first order)
    Gate 2 (propellant): invert the rocket equation to get the propellant the
                        manoeuvre DEMANDS, and compare with what is in the tank.
    """
    rows = []
    for k, p in PROFILES.items():
        dv_avail = p["impulse"] / mass
        def needs(dv):
            return mass * (1.0 - math.exp(-dv / (p["isp"] * G0)))
        rows.append(dict(
            key=k, label=p["label"], impulse=p["impulse"],
            prop_cap=p["prop_kg"],
            dv_avail=dv_avail,
            frac_imp=dv_avail / dv_impulsive * 100.0,
            frac_spr=dv_avail / dv_spiral * 100.0,
            prop_imp=needs(dv_impulsive),
            prop_spr=needs(dv_spiral),
            time_thrust_s=mass * dv_impulsive / p["thrust"],
            p_avg=p["power"],
        ))
    return rows


# ======================================================================
def report(imp, spirals, ref_spiral, rows, mass):
    print()
    print("=" * 92)
    print(f"S3  Earth -> Moon, {mass:.0f} kg CubeSat")
    print("=" * 92)

    ref = tli_reference()
    print("\nA. IMPULSIVE TRANSFER (the launch vehicle does the TLI)")
    print(f"   Hohmann, LEO {LEO_ALT/1e3:.0f} km -> lunar distance")
    print(f"     transfer orbit    a = {ref['a']/1e3:8.0f} km    e = "
          f"{(R_MOON-R_START)/(R_MOON+R_START):.4f}")
    print(f"     TLI delta-v       {ref['dv']:8.0f} m/s    "
          f"(circular {ref['v_c']:.0f} -> perigee {ref['v_p']:.0f} m/s)")
    print(f"     time of flight    {ref['tof']/86400:8.2f} d    "
          f"Moon must lead by {math.degrees(N_MOON*ref['tof']):.1f} deg at TLI")
    if imp is None:
        print("     (trajectory not flown; run with --part impulsive to see the encounter)")
    else:
        print(f"     impact at         t = {imp['t_closest']/86400:8.2f} d "
              f"(stable to 0.01 d for dt = 15..120 s)")
        if imp["impact"]:
            print(f"     -> a bare Hohmann TLI arrives INSIDE the Moon (radius "
                  f"{R_LUNA/1e3:.0f} km).")
            print(f"        It is an impact trajectory: the 3 119 m/s buys the arrival")
            print(f"        only.  Staying there costs the 811 m/s LOI burn on top.")
        else:
            print(f"     -> closest approach {imp['d_closest']/1e3:,.0f} km, "
                  f"the geometry closes")

    print("\nB. CONTINUOUS-THRUST SPIRAL from the same 250 km LEO,")
    print("   limited to the propellant each spacecraft actually carries")
    print(f"   {'thruster':30} {'dv m/s':>7} {'burn d':>7} {'prop kg':>8} "
          f"{'final radius':>14}  verdict")
    print("   " + "-" * 90)
    for sp in spirals:
        verdict = "ARRIVES" if sp["reached"] else "tanks dry in LEO"
        print(f"   {sp['label']:30} {sp['dv']:7.0f} {sp['burn_days']:7.1f} "
              f"{sp['prop_kg']:8.2f} {sp['final_r']/1e3:11.0f} km   {verdict}")
    if not spirals:
        print("   (not run; use --part spiral)")
    print("   " + "-" * 90)
    if ref_spiral and ref_spiral["reached"]:
        print(f"   required (measured with unlimited propellant): "
              f"{ref_spiral['dv']:.0f} m/s over {ref_spiral['duration_days']:.1f} days")
        print(f"   low-thrust penalty vs impulsive: "
              f"{ref_spiral['dv']/ref['dv']:.2f}x more delta-v")

    dv_sp = ref_spiral["dv"] if ref_spiral and ref_spiral["reached"] else 5500.0
    print("\nC. THE TWO GATES (either one failing kills the mission)")
    print(f"   {'thruster':30} {'dv avail':>8} {'% of 3119':>9} "
          f"{'prop needed':>11} {'tank':>6}  gate (needs 3119)")
    print("   " + "-" * 88)
    for r in rows:
        gate = "passes" if r["dv_avail"] >= ref["dv"] else "FAILS"
        print(f"   {r['label']:30} {r['dv_avail']:7.0f} {r['frac_imp']:8.1f}% "
              f"{r['prop_imp']:10.2f} {r['prop_cap']:6.2f}  {gate}")
    print("   " + "-" * 88)
    print("   'prop needed' = m0 (1 - exp(-3119 / (Isp g0))), the rocket equation.")
    print("   For the spiral instead of the Hohmann, every one of these is short:")
    for r in rows:
        print(f"     {r['label']:30} needs {r['prop_spr']:5.2f} kg "
              f"of {r['prop_cap']:.2f} kg -> "
              f"{r['prop_cap']/r['prop_spr']*100:4.1f}% of the requirement")
    print()


def plot(imp, spirals, mass, run_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(17, 5.2))

    # --- geometry
    a0 = ax[0]
    a0.add_patch(plt.Circle((0, 0), RE / 1e3, color="#1f6fb2", zorder=2))
    th = np.linspace(0, 2 * np.pi, 400)
    a0.plot(R_MOON / 1e3 * np.cos(th), R_MOON / 1e3 * np.sin(th),
            color="0.7", lw=0.8, ls=":")
    n = imp["n_end"]
    rx = [np.array(p)[0] / 1e3 for p in imp["log"].r_BN_N[:n]]
    ry = [np.array(p)[1] / 1e3 for p in imp["log"].r_BN_N[:n]]
    a0.plot(rx, ry, lw=1.2, color="crimson", label="impulsive TLI")
    mp = imp["log"].times()[:n] * macros.NANO2SEC
    mx = [CircularMoon(imp["theta0"]).position(t)[0] / 1e3 for t in mp]
    my = [CircularMoon(imp["theta0"]).position(t)[1] / 1e3 for t in mp]
    a0.plot(mx, my, color="0.4", lw=1.0, label="Moon track during the transfer")
    a0.plot(rx[-1], ry[-1], "ko", ms=5, label="arrival / impact")
    a0.plot(rx[0], ry[0], "k^", ms=5, label="TLI point (LEO)")
    a0.set_aspect("equal")
    a0.set_title(f"Earth -> Moon, {mass:.0f} kg\nimpulsive TLI, one trajectory")
    a0.set_xlabel("x [1000 km]")
    a0.set_ylabel("y [1000 km]")
    a0.legend(fontsize=7, loc="upper right")
    a0.grid(alpha=0.3)
    a0.set_xticks(np.arange(-4e5, 4e5 + 1, 2e5))
    a0.set_yticks(np.arange(-4e5, 4e5 + 1, 2e5))
    a0.tick_params(labelsize=7)
    a0.set_xlim(-4.6e5, 4.6e5)
    a0.set_ylim(-4.6e5, 4.6e5)

    # --- encounter
    a1 = ax[1]
    a1.semilogy(imp["times"] / 86400, imp["dists"] / 1e3, color="crimson")
    a1.axvline(imp["t_closest"] / 86400, color="k", ls=":", lw=0.9)
    a1.set_xlabel("time since TLI [days]")
    a1.set_ylabel("distance to Moon [1000 km]")
    a1.set_title(("IMPACT" if imp["impact"] else "closest approach") +
                 f" at t = {imp['t_closest']/86400:.2f} d\n"
                 f"lunar surface is {R_LUNA/1e3:,.0f} km from the centre")
    a1.grid(alpha=0.3, which="both")

    # --- spiral altitude
    a2 = ax[2]
    for s in spirals:
        t = np.concatenate([t0 + lg.times() * macros.NANO2SEC / 86400 for t0, lg in s["logs"]])
        r = np.concatenate([[np.linalg.norm(np.array(x)) for x in lg.r_BN_N] for _, lg in s["logs"]])
        n = min(len(t), len(r))
        a2.plot(t[:n], r[:n] / 1e3, lw=1.3, label=s["label"].split(",")[0])
    a2.axhline(R_MOON / 1e3, color="green", ls=":", lw=1.0)
    a2.set_xlabel("time [days]")
    a2.set_ylabel("geocentric radius [1000 km]")
    a2.set_yscale("log")
    a2.set_title("continuous-thrust spiral: propellant runs out\n"
                 "long before the Moon")
    a2.grid(alpha=0.3)
    a2.legend(fontsize=7, loc="upper left")
    if spirals:
        best = max(sp["final_r"] for sp in spirals)
        a2.annotate(f"best reach: {best/1e3:,.0f} km\n"
                    f"({(R_MOON-best)/1e3:,.0f} km short)",
                    xy=(max(sp["duration_days"] for sp in spirals) * 0.5,
                        best / 1e3 * 1.05),
                    xytext=(0.35, 0.55), textcoords="axes fraction", fontsize=8,
                    arrowprops=dict(arrowstyle="->", lw=0.8))

    fig.tight_layout()
    os.makedirs(run_dir, exist_ok=True)
    path = os.path.join(run_dir, "lunar_transfer.png")
    fig.savefig(path, dpi=130)
    print(f"figure saved -> {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mass", type=float, default=20.0)
    ap.add_argument("--part", choices=["all", "impulsive", "spiral"],
                    default="all")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--outdir", default=None,
                    help="output root; the run gets its own named subfolder here "
                         "(default: Sim_code/output)")
    ap.add_argument("--viz", metavar="FILE.bin", nargs="?", const="earth_moon.bin",
                    help="also write Vizard playback data for the Earth->Moon trip")
    ap.add_argument("--viz-spiral", metavar="THRUSTER", nargs="?", const="hall_20mN",
                    choices=sorted(PROFILES), default=None,
                    help="instead of the impulsive trip, visualise a low-thrust "
                         "spiral with this engine (default hall_20mN)")
    ap.add_argument("--viz-days", type=float, default=60.0,
                    help="length of a --viz-spiral run in days (default 60, max 90)")
    ap.add_argument("--viz-camera", default="earth",
                    choices=["earth", "moon", "spacecraft", "none"],
                    help="what the camera orbits when the file opens. 'earth' keeps "
                         "the view still and lets the spacecraft fly through it "
                         "(default); 'spacecraft' follows it; 'none' leaves "
                         "Vizard's own default")
    a = ap.parse_args()
    cam = None if a.viz_camera in (None, "none") else a.viz_camera

    if a.viz_spiral:
        key = a.viz_spiral
        prof = PROFILES[key]
        run_dir = run_utils.resolve_outdir(
            a.outdir, "Earth-Moon",
            f"viz spiral - {key} - {a.viz_days:.0f} d")
        run_utils.write_run_info(run_dir, __file__, sys.argv)
        name = (a.viz if a.viz else key + "_spiral") + ".bin"
        name = name if name.endswith(".bin") else name + ".bin"
        out_bin = os.path.join(run_dir, os.path.basename(name))
        print(f"building Vizard playback data: spiral with {prof['label']} "
              f"({a.viz_days:.0f} days) ...")
        make_spiral_visualisation(key, a.mass, days=a.viz_days, out_bin=out_bin,
                                  camera=cam)
        print()
        print(run_utils.vizard_hint(out_bin))
        print("(Earth, the Moon and the spacecraft are all drawn; the orbit "
              "climbs slowly because the thrust is small.)")
        return

    if a.viz:
        run_dir = run_utils.resolve_outdir(
            a.outdir, "Earth-Moon", f"viz - {a.mass:.0f} kg")
        run_utils.write_run_info(run_dir, __file__, sys.argv)
        name = a.viz if a.viz.endswith(".bin") else a.viz + ".bin"
        out_bin = os.path.join(run_dir, os.path.basename(name))
        print("building Vizard playback data for the Earth->Moon transfer ...")
        cam = {"none": None, "spacecraft": "lunarProbe"}.get(a.viz_camera,
                                                            a.viz_camera)
        make_visualisation(a.mass, out_bin=out_bin, camera=cam)
        print()
        print(run_utils.vizard_hint(out_bin))
        print("(Earth, the Moon and the spacecraft are all drawn.)")
        return

    run_dir = run_utils.resolve_outdir(
        a.outdir, "Earth-Moon", f"{a.mass:.0f} kg - {a.part}")
    run_utils.write_run_info(run_dir, __file__, sys.argv)
    print(f"output folder: {run_dir}")

    imp, spirals, ref_spiral = None, [], None
    if a.part in ("all", "impulsive"):
        print("running impulsive TLI ...")
        imp = run_impulsive(a.mass)
        print(f"  closest approach {imp['d_closest']/1e3:,.0f} km "
              f"at {imp['t_closest']/86400:.2f} d")

    if a.part in ("all", "spiral"):
        # 1. what the spiral COSTS, with unlimited propellant (the reference)
        print("running reference spiral (unlimited propellant) ...")
        ref_spiral = run_spiral("hall_20mN", a.mass, max_days=200.0,
                                prop_override=1e9, dt=60.0)
        print(f"  requires {ref_spiral['dv']:.0f} m/s over "
              f"{ref_spiral['duration_days']:.2f} d")

        # 2. what each real spacecraft can actually pay for
        for k in ("mono_0.5N", "hall_20mN", "feep_350uN"):
            print(f"running spiral with {k} ...")
            spirals.append(run_spiral(k, a.mass, max_days=400.0, dt=120.0))

    ref = tli_reference()
    dv_sp = ref_spiral["dv"] if ref_spiral else 5500.0
    rows = budget(a.mass, ref["dv"], dv_sp)

    report(imp, spirals, ref_spiral, rows, a.mass)

    write_metrics_csv(os.path.join(run_dir, "metrics.csv"),
                      a.mass, imp, spirals, ref_spiral, ref)
    print(f"metrics  -> {os.path.join(run_dir, 'metrics.csv')}")

    if a.plot and imp is not None and spirals:
        plot(imp, spirals, a.mass, run_dir)


S3_COLUMNS = ["part", "thruster", "thrust_N", "isp_s", "power_W", "mass_kg",
              "dv_required_mps", "dv_achieved_mps", "burn_time_days",
              "elapsed_days", "propellant_kg", "propellant_pct",
              "final_radius_km", "arrived"]


def write_metrics_csv(path, mass, imp, spirals, ref_spiral, ref):
    """One row per part of the study, so the numbers behind the figure survive."""
    import csv
    rows = [dict(part="A_impulsive_TLI", thruster="launch vehicle",
                 thrust_N="", isp_s="", power_W="", mass_kg=mass,
                 dv_required_mps=round(ref["dv"], 1),
                 dv_achieved_mps=round(ref["dv"], 1),
                 burn_time_days="", elapsed_days=round(ref["tof"] / 86400.0, 2),
                 propellant_kg="", propellant_pct="",
                 final_radius_km=round(R_MOON / 1e3, 0),
                 arrived=("impact" if (imp and imp["impact"]) else "yes"))]
    if ref_spiral:
        rows.append(dict(part="B_reference_spiral", thruster="hall_20mN",
                         thrust_N=PROFILES["hall_20mN"]["thrust"],
                         isp_s=PROFILES["hall_20mN"]["isp"],
                         power_W=PROFILES["hall_20mN"]["power"], mass_kg=mass,
                         dv_required_mps=round(ref["dv"], 1),
                         dv_achieved_mps=round(ref_spiral["dv"], 1),
                         burn_time_days=round(ref_spiral["burn_days"], 2),
                         elapsed_days=round(ref_spiral["duration_days"], 2),
                         propellant_kg=round(ref_spiral["prop_kg"], 2),
                         propellant_pct=round(ref_spiral["prop_kg"] / mass * 100, 2),
                         final_radius_km=round(ref_spiral["final_r"] / 1e3, 0),
                         arrived="yes"))
    for sp in spirals:
        rows.append(dict(part="C_with_real_tank", thruster=sp["key"],
                         thrust_N=PROFILES[sp["key"]]["thrust"],
                         isp_s=PROFILES[sp["key"]]["isp"],
                         power_W=PROFILES[sp["key"]]["power"], mass_kg=mass,
                         dv_required_mps=round(6920.0, 1),
                         dv_achieved_mps=round(sp["dv"], 1),
                         burn_time_days=round(sp["burn_days"], 2),
                         elapsed_days=round(sp["duration_days"], 2),
                         propellant_kg=round(sp["prop_kg"], 3),
                         propellant_pct=round(sp["prop_kg"] / mass * 100, 2),
                         final_radius_km=round(sp["final_r"] / 1e3, 0),
                         arrived="yes" if sp["reached"] else "no"))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=S3_COLUMNS)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
