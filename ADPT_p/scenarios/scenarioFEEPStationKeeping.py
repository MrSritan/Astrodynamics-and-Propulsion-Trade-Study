#
#  ISC License
#
#  scenarioFEEPStationKeeping.py
#
#  Worked example for the question:
#    "Can I simulate a 20 kg (or 50 kg) satellite holding its orbit with a single
#     350 uN FEEP thruster, using thrust-curve data from a datasheet, and test my
#     own control algorithm?"
#
#  Answer: yes.  This script does exactly that.
#
#  What is modelled
#    * 3-DOF orbit (position/velocity) about a point-mass Earth
#    * exponential atmosphere + cannonball drag   <- the disturbance to fight
#    * one FEEP-class thruster: 350 uN max thrust, Isp 2500 s
#    * a pulse-width-modulated on/off firing schedule (a real FEEP either throttles
#      between 10-350 uN or is pulsed; both are captured by the PWM + min-thrust model)
#    * a user-written Python flight-software module: deadbeat drag compensation on
#      the osculating semi-major axis, with sigma-delta PWM modulation
#
#  What is NOT modelled (deliberately, to keep the trade study clean)
#    * attitude pointing error  (the thruster is assumed perfectly pointed along v)
#      -> add a 6-DOF attitude loop + thrusterStateEffector if you need pointing losses
#    * mass depletion           (negligible here: ~1 g of indium per year at 400 km)
#
#  Usage:
#     python3 scenarioFEEPStationKeeping.py
#     python3 scenarioFEEPStationKeeping.py --mass 50 --days 10 --alt 400
#
import argparse
import os
import sys

import numpy as np

from Basilisk.architecture import messaging
from Basilisk.architecture.sysModel import SysModel
from Basilisk.simulation import dragDynamicEffector, exponentialAtmosphere
from Basilisk.simulation import extForceTorque, spacecraft
from Basilisk.utilities import SimulationBaseClass, macros, orbitalMotion
from Basilisk.utilities import simIncludeGravBody, vizSupport

# ---- thruster data card (ENPULSION NANO R3 class, /1/)
THRUST_MAX = 350.0e-6     # N    max thrust
THRUST_MIN = 10.0e-6      # N    minimum throttleable thrust (below this: pulse)
ISP = 2500.0              # s    specific impulse at nominal
G0 = 9.80665

# ---- electrical power data card (ENPULSION NANO R3 class) ----------------
# Datasheet: 45 W at nominal 350 uN incl. neutralizer, total system power
# 30-50 W, hot standby 4-7 W (heritage IFM Nano: 40 W / 8-40 W / 3.5 W).
P_STANDBY = 5.0           # W   hot standby: PPU + neutralizer + indium heater
P_AT_MAX = 45.0           # W   at THRUST_MAX, incl. neutralizer
SUNLIT_FRACTION = 0.60    # -   typical LEO fraction of the orbit in sunlight
ARRAY_MARGIN = 1.2        # -   array sizing margin (degradation, pointing, thermal)

# ---- neutral density vs altitude, kg/m^3 (mid-range solar activity, MSIS-like) ----
DENSITY_TABLE = np.array([
    [200e3, 2.5e-10], [250e3, 6.0e-11], [300e3, 2.0e-11], [350e3, 7.0e-12],
    [400e3, 3.0e-12], [450e3, 1.2e-12], [500e3, 6.0e-13], [550e3, 3.0e-13],
    [600e3, 1.5e-13], [650e3, 8.0e-14], [700e3, 4.0e-14], [800e3, 1.2e-14],
])


def density_at(alt):
    """Log-linear interpolation of the density table."""
    h = DENSITY_TABLE[:, 0]
    rho = np.log(DENSITY_TABLE[:, 1])
    return float(np.exp(np.interp(alt, h, rho)))


class StationKeepingFSW(SysModel):
    """Your control algorithm, written in Python.

    Deadbeat law: work out how much the semi-major axis is short of target, convert
    that into a required thrust, then modulate a fixed-thrust thruster on/off
    (sigma-delta PWM) so the *average* thrust equals the request.
    """

    def __init__(self, mu, aTarget, thrustMax, mass, dtSeconds, windowSeconds=60.0,
                 mode="pwm", thrustMin=THRUST_MIN, deadband=20.0):
        super().__init__()
        self.ModelTag = "stationKeepingFSW"
        # mode:
        #   "pwm"      - bang-bang: fire full thrust, duty-cycle the average (0 or maxThrust)
        #   "throttle" - ideal continuous throttling, force = request (0..maxThrust)
        #   "floor"    - realistic: continuous throttle, but never below the emission floor
        self.mode = mode
        self.thrustMin = thrustMin
        # hysteresis band [m of semi-major axis] used in "floor" mode. Without it
        # the controller chatters on/off hundreds of times a day near the floor.
        self.deadband = deadband
        self.firing = False
        self.nTransitions = 0
        self._wasOn = False
        self.scStateInMsg = messaging.SCStatesMsgReader()
        self.forceOutMsg = messaging.CmdForceInertialMsg()
        self.mu = mu
        self.aTarget = aTarget
        self.thrustMax = thrustMax
        self.mass = mass
        self.dt = dtSeconds
        self.window = windowSeconds
        self.pwmAccumulator = 0.0
        self.onTimeTotal = 0.0
        self.impulseDelivered = 0.0
        self.logT = []       # s
        self.logF = []       # N

    def UpdateState(self, CurrentSimNanos):
        sc = self.scStateInMsg()
        r_vec = np.array(sc.r_BN_N)
        v_vec = np.array(sc.v_BN_N)
        r = np.linalg.norm(r_vec)
        v = np.linalg.norm(v_vec)

        # 1. where are we?  osculating semi-major axis from vis-viva
        a = -self.mu / (2.0 * (0.5 * v * v - self.mu / r))

        # 2. how much semi-major axis do we need to recover?
        err = self.aTarget - a                      # m, positive = too low

        # 3. what continuous force, held for one control window, closes that gap?
        #    for a near-circular orbit:  da/dt = (2 a / v) * (F / m)
        daPerNewtonPerSec = 2.0 * a / v / self.mass
        fReq = err / (daPerNewtonPerSec * self.window)
        fReq = min(max(fReq, 0.0), self.thrustMax)   # cannot push retrograde here

        # 4. turn the continuous request into something the hardware can do
        if self.mode == "pwm":
            # bang-bang: accumulate requested impulse, fire a full-thrust step when
            # there is enough of it banked (first-order sigma-delta modulation)
            self.pwmAccumulator += fReq * self.dt
            if self.pwmAccumulator >= self.thrustMax * self.dt:
                forceMag = self.thrustMax
                self.pwmAccumulator -= self.thrustMax * self.dt
            else:
                forceMag = 0.0
        elif self.mode == "throttle":
            # ideal: the thruster delivers exactly what is asked, over the whole range
            forceMag = fReq
        elif self.mode == "floor":
            # real FEEP: emission is not stable below the floor, so the lowest
            # commandable level is thrustMin.  With no hysteresis this chatters
            # (measured: 255 switches/day), so use a deadband on the error.
            if self.firing:
                if err <= -0.5 * self.deadband:
                    self.firing = False
            else:
                if err >= 0.5 * self.deadband:
                    self.firing = True
            if self.firing:
                forceMag = min(max(fReq, self.thrustMin), self.thrustMax)
            else:
                forceMag = 0.0
        else:
            raise ValueError(f"unknown mode {self.mode!r}")

        if forceMag > 0.0:
            self.onTimeTotal += self.dt
        if (forceMag > 0.0) != self._wasOn:
            self.nTransitions += 1
            self._wasOn = forceMag > 0.0
        self.impulseDelivered += forceMag * self.dt
        self.logT.append(CurrentSimNanos * 1e-9)
        self.logF.append(forceMag)

        # 5. thrust along the velocity vector -> force expressed in the inertial frame
        force_N = forceMag * v_vec / v
        payload = messaging.CmdForceInertialMsgPayload()
        payload.forceRequestInertial = [float(x) for x in force_N]
        self.forceOutMsg.write(payload, CurrentSimNanos)


def run(mass=20.0, alt=400.0e3, days=10.0, useThruster=True, area=0.05, cd=2.2,
        rho_ref=None, h_scale=60.0e3, plot=False, outdir=".",
        viz_file=None, viz_live=False, log_every=600.0, mode="pwm", deadband=20.0,
        viz_camera=None):
    if rho_ref is None:
        rho_ref = density_at(alt)
    dtDyn = 10.0
    dtFsw = 10.0

    scSim = SimulationBaseClass.SimBaseClass()
    proc = scSim.CreateNewProcess("simProcess")
    proc.addTask(scSim.CreateNewTask("dynTask", macros.sec2nano(dtDyn)))
    proc.addTask(scSim.CreateNewTask("fswTask", macros.sec2nano(dtFsw)))

    # ---- spacecraft ---------------------------------------------------------
    scObject = spacecraft.Spacecraft()
    scObject.ModelTag = "feepSat"
    scObject.hub.mHub = mass
    scObject.hub.IHubPntBc_B = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    scSim.AddModelToTask("dynTask", scObject)

    gravFactory = simIncludeGravBody.gravBodyFactory()
    earth = gravFactory.createEarth()
    earth.isCentralBody = True
    mu = earth.mu
    gravFactory.addBodiesTo(scObject)

    oe = orbitalMotion.ClassicElements()
    oe.a = earth.radEquator + alt
    oe.e = 0.0
    oe.i = 51.6 * macros.D2R
    oe.Omega = 40.0 * macros.D2R
    oe.omega = 0.0
    oe.f = 0.0
    rN, vN = orbitalMotion.elem2rv(mu, oe)
    scObject.hub.r_CN_NInit = rN
    scObject.hub.v_CN_NInit = vN

    # ---- atmosphere + drag --------------------------------------------------
    atmo = exponentialAtmosphere.ExponentialAtmosphere()
    atmo.ModelTag = "atmo"
    # rho = baseDensity * exp(-altitude / scaleHeight), altitude above planetRadius
    # -> baseDensity is the SEA-LEVEL reference.  Back-solve it to hit rho_ref here.
    atmo.baseDensity = rho_ref * np.exp(alt / h_scale)
    atmo.scaleHeight = h_scale
    atmo.planetRadius = earth.radEquator
    atmo.addSpacecraftToModel(scObject.scStateOutMsg)
    scSim.AddModelToTask("dynTask", atmo)

    drag = dragDynamicEffector.DragDynamicEffector()
    drag.ModelTag = "drag"
    drag.coreParams.projectedArea = area
    drag.coreParams.dragCoeff = cd
    drag.atmoDensInMsg.subscribeTo(atmo.envOutMsgs[0])
    scObject.addDynamicEffector(drag)
    scSim.AddModelToTask("dynTask", drag)

    # ---- thruster (ideal pointing, force in the inertial frame) -------------
    extForce = extForceTorque.ExtForceTorque()
    extForce.ModelTag = "feepThruster"
    scObject.addDynamicEffector(extForce)
    scSim.AddModelToTask("dynTask", extForce)

    fsw = StationKeepingFSW(mu, earth.radEquator + alt, THRUST_MAX, mass, dtFsw,
                            mode=mode, deadband=deadband)
    fsw.scStateInMsg.subscribeTo(scObject.scStateOutMsg)
    extForce.cmdForceInertialInMsg.subscribeTo(fsw.forceOutMsg)
    if useThruster:
        scSim.AddModelToTask("fswTask", fsw)

    # ---- logging ------------------------------------------------------------
    scLog = scObject.scStateOutMsg.recorder(macros.sec2nano(log_every))
    rhoLog = atmo.envOutMsgs[0].recorder(macros.sec2nano(log_every))
    for m in (scLog, rhoLog):
        scSim.AddModelToTask("dynTask", m)

    # ---- optional Vizard output -------------------------------------------
    if viz_file is not None or viz_live:
        if not vizSupport.vizFound:
            print("WARNING: this Basilisk build has no vizInterface feature; "
                  "skipping Vizard output.")
        else:
            if viz_live:
                # live streaming: Basilisk waits for Vizard to connect, so keep
                # the simulated duration short (Vizard plays at ~real time).
                viz = vizSupport.enableUnityVisualization(
                    scSim, "dynTask", scObject, liveStream=True)
            else:
                viz = vizSupport.enableUnityVisualization(
                    scSim, "dynTask", scObject, saveFile=viz_file)
            if viz_camera:
                # aiming the camera at Earth makes it orbit Earth, so the view
                # holds still and the satellite goes round instead of the
                # camera chasing it
                viz.settings.mainCameraTarget = viz_camera

    # ---- run ----------------------------------------------------------------
    scSim.InitializeSimulation()
    scSim.ConfigureStopTime(macros.sec2nano(days * 86400.0))
    scSim.ExecuteSimulation()

    # ---- post-process -------------------------------------------------------
    r_log = scLog.r_BN_N
    v_log = scLog.v_BN_N
    t = scLog.times() * macros.NANO2SEC
    altLog = np.array([np.linalg.norm(r) for r in r_log]) - earth.radEquator
    aLog = np.array([-mu / (2.0 * (0.5 * np.dot(v, v) - mu / np.linalg.norm(r)))
                     for r, v in zip(r_log, v_log)])
    rhoLog_values = np.array(rhoLog.neutralDensity)
    forceMag = np.array(fsw.logF)
    tForce = np.array(fsw.logT)

    v0 = np.linalg.norm(v_log[0])
    dragF0 = 0.5 * rhoLog_values[0] * v0 * v0 * cd * area
    impulse = fsw.impulseDelivered
    propUsed = impulse / (ISP * G0)              # kg, from impulse and Isp
    # ---- electrical power estimate -----------------------------------------
    # Power is roughly linear in thrust between hot standby and full thrust, so
    # the orbit-average power follows the orbit-average thrust. This formula is
    # mode-independent: it works for pulsing and for continuous throttling.
    duration = days * 86400.0
    meanThrust = impulse / duration if duration > 0 else 0.0
    pAvg = P_STANDBY + (P_AT_MAX - P_STANDBY) * meanThrust / THRUST_MAX
    # peak depends on the mode: pulsing draws full power in bursts, throttling does not
    pPeak = P_AT_MAX if mode == "pwm" else pAvg
    energyPerYear = pAvg * 365.25 * 24.0 / 1000.0          # kWh/yr
    arrayPower = pAvg / SUNLIT_FRACTION * ARRAY_MARGIN     # W of solar array

    dvMean = impulse / mass                      # m/s of mean delta-v delivered
    duty = fsw.onTimeTotal / (days * 86400.0) * 100.0

    spanStr = f"{days*24:.1f} h" if days < 1.0 else f"{days:.0f} days"
    print(f"--- {'FEEP ON ' if useThruster else 'FEEP OFF'} | mode={mode} | {mass:.0f} kg | "
          f"{alt/1e3:.0f} km | {area:.3f} m^2 | Cd {cd} | rho0 {rho_ref:.1e} kg/m^3 "
          f"| {spanStr} ---")
    print(f"  altitude           {altLog[0]/1e3:8.3f} km -> {altLog[-1]/1e3:8.3f} km")
    print(f"  sma drift          {aLog[-1]-aLog[0]:+9.1f} m over {spanStr} "
          f"= {(aLog[-1]-aLog[0])/(days/365.25)/1e3:+8.2f} km/yr")
    print(f"  drag force @start  {dragF0*1e6:8.2f} uN     "
          f"(thrust/drag = {THRUST_MAX/dragF0:6.1f})")
    print(f"  thrust accel       {THRUST_MAX/mass*1e3:8.4f} mm/s^2")
    print(f"  mean dv needed     {dvMean/(days/365.25):8.2f} m/s per year")
    print(f"  duty cycle         {duty:8.2f} %  "
          f"({fsw.onTimeTotal/days/3600:6.3f} h of firing per day)")
    half = aLog[len(aLog) // 2:]
    print(f"  steady ripple      {(half.max()-half.min())*100:8.1f} cm peak-to-peak "
          f"(second half of run)")
    print(f"  on/off switches    {fsw.nTransitions:8.0f} in {spanStr} "
          f"= {fsw.nTransitions/days:6.1f} /day")
    print(f"  propellant         {propUsed*1e6:8.1f} mg over {spanStr} "
          f"= {propUsed/(days/365.25)*1e3:.2f} g/yr")
    print(f"  mean thrust        {meanThrust*1e6:8.2f} uN "
          f"({meanThrust/THRUST_MAX*100:5.1f} % of max)")
    print(f"  power (average)    {pAvg:8.2f} W   (standby {P_STANDBY:.1f} W "
          f"is the floor)")
    print(f"  power (peak)       {pPeak:8.2f} W   <- sizes battery + array, not average")
    print(f"  energy             {energyPerYear:8.1f} kWh/yr")
    print(f"  solar array needed {arrayPower:8.1f} W   "
          f"({SUNLIT_FRACTION*100:.0f} % sunlit, {ARRAY_MARGIN:.1f}x margin)")
    if mode == "throttle":
        print(f"  throttle check     ideal continuous throttle at {dragF0*1e6:.1f} uN "
              f"({dragF0/THRUST_MAX*100:.1f} % of max thrust)")
    elif mode == "floor":
        if dragF0 < THRUST_MIN:
            print(f"  throttle check     drag {dragF0*1e6:.1f} uN is BELOW the "
                  f"{THRUST_MIN*1e6:.0f} uN emission floor -> floor + "
                  f"{fsw.deadband:.0f} m deadband, "
                  f"{fsw.nTransitions/days:.1f} switches/day")
        else:
            print(f"  throttle check     drag {dragF0*1e6:.1f} uN is inside the "
                  f"throttleable band -> continuous throttling, no cycling needed")
    else:
        if dragF0 < THRUST_MIN:
            print(f"  throttle check     mean drag {dragF0*1e6:.1f} uN < min thrustable "
                  f"{THRUST_MIN*1e6:.0f} uN -> thruster MUST be pulsed (as done here)")
        else:
            print(f"  throttle check     mean drag {dragF0*1e6:.1f} uN > min thrustable "
                  f"{THRUST_MIN*1e6:.0f} uN -> could throttle down instead of pulsing")

    if plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
        ax[0].plot(t / 86400.0, (aLog - aLog[0]), label="osculating a - a(0)")
        ax[0].set_ylabel("semi-major axis error [m]")
        ax[0].grid(True)
        ax[0].legend()
        ax[1].plot(np.array(fsw.logT) / 86400.0, forceMag * 1e6,
                   lw=0.4, color="crimson")
        ax[1].set_ylabel("thrust command [uN]")
        ax[1].set_xlabel("time [days]")
        ax[1].grid(True)
        fig.suptitle(f"{mass:.0f} kg, {alt/1e3:.0f} km, 350 uN FEEP, "
                     f"{'thruster ON' if useThruster else 'thruster OFF'}")
        out = os.path.join(outdir, f"feep_sk_{mass:.0f}kg_"
                                   f"{'on' if useThruster else 'off'}.png")
        fig.tight_layout()
        fig.savefig(out, dpi=130)
        print(f"  figure saved -> {out}")

    return dict(t=t, r=r_log, v=v_log, alt=altLog, a=aLog, force=forceMag,
                tForce=tForce, mu=mu, earthRadius=earth.radEquator,
                transitions=fsw.nTransitions, mode=mode,
                pAvg=pAvg, pPeak=pPeak, meanThrust=meanThrust,
                energyPerYear=energyPerYear, arrayPower=arrayPower)


def plot_comparison(res_off, res_on, mass, alt, fname):
    """Two-panel figure: drift with/without the thruster, and the firing schedule."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 1, figsize=(10, 7.5))
    ax[0].plot(res_off["t"] / 86400.0, res_off["a"] - res_off["a"][0],
               color="0.45", label="thruster OFF (free decay)")
    ax[0].plot(res_on["t"] / 86400.0, res_on["a"] - res_on["a"][0],
               color="crimson", label="thruster ON (station keeping)")
    ax[0].set_ylabel("semi-major axis error [m]")
    ax[0].legend(loc="lower left")
    ax[0].grid(True)
    ax[0].set_title(f"{mass:.0f} kg satellite at {alt/1e3:.0f} km, one 350 uN / "
                    f"2500 s FEEP thruster, 50 cm^2 x Cd 2.2")

    # zoom on the first 6 h of the pulsing schedule
    tF = np.array(res_on["tForce"]) / 3600.0
    fF = np.array(res_on["force"]) * 1e6
    m = tF <= 6.0
    ax[1].plot(tF[m], fF[m], lw=0.8, color="crimson")
    ax[1].set_xlabel("time [h]  (first 6 h)")
    ax[1].set_ylabel("thrust command [uN]")
    ax[1].set_ylim(-10, 380)
    ax[1].grid(True)
    ax[1].set_title("fixed-thrust on/off scheduling (PWM): 0 or 350 uN, mean = the drag force",
                    fontsize=10)

    fig.tight_layout()
    fig.savefig(fname, dpi=130)
    print(f"figure saved -> {fname}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mass", type=float, default=20.0)
    ap.add_argument("--alt", type=float, default=400.0, help="km")
    ap.add_argument("--days", type=float, default=10.0)
    ap.add_argument("--area", type=float, default=0.05, help="m^2")
    ap.add_argument("--rho", type=float, default=None,
                    help="override neutral density at altitude [kg/m^3]")
    ap.add_argument("--mode", default="pwm", choices=["pwm", "throttle", "floor"],
                    help="pwm=bang-bang duty cycle, throttle=ideal continuous, "
                         "floor=continuous with the 10 uN emission floor")
    ap.add_argument("--compare", action="store_true",
                    help="run with and without the thruster")
    ap.add_argument("--plot", action="store_true", help="save PNG result figures")
    ap.add_argument("--outdir", default=None,
                    help="output ROOT; each run gets its own named subfolder here "
                         "(default: SimCode/output, or '.' if that is unavailable)")
    ap.add_argument("--viz", metavar="FILE.bin", nargs="?", const="vizard_data.bin",
                    help="write Vizard playback data to FILE.bin (default vizard_data.bin)")
    ap.add_argument("--viz-camera", default="earth",
                    choices=["earth", "spacecraft", "none"],
                    help="what the camera orbits when the file opens (default earth)")
    ap.add_argument("--viz-live", action="store_true",
                    help="stream live to Vizard (start Vizard first; keep --days small)")
    a = ap.parse_args()

    # Every run lands in its own named folder, e.g.
    #   output/Scenario LEO station keeping - 20 kg - 400 km - 2026-10-31 1612/
    try:
        import run_utils
        run_dir = run_utils.resolve_outdir(
            a.outdir, "LEO station keeping",
            f"{a.mass:.0f} kg - {a.alt:.0f} km - {a.mode}")
        run_utils.write_run_info(run_dir, __file__, sys.argv)
        a.outdir = run_dir
        print(f"output folder: {run_dir}")
    except Exception as exc:                      # keep the script usable stand-alone
        print(f"(could not create a named run folder: {exc}; using {a.outdir})")


    viz_camera = {"none": None, "spacecraft": "feepSat"}.get(a.viz_camera,
                                                            a.viz_camera)

    os.makedirs(a.outdir, exist_ok=True)
    viz_file = None
    if a.viz:
        viz_file = a.viz if a.viz.endswith(".bin") else a.viz + ".bin"
        viz_file = os.path.join(a.outdir, os.path.basename(viz_file))
        if a.viz_live:
            viz_file = None
    if viz_file is not None:
        print(f"Vizard playback data -> {viz_file}")

    if a.viz_live and a.days > 1.0:
        print(f"NOTE: live streaming runs at roughly real time; capping the "
              f"simulation at 1 day instead of {a.days:.0f} days.\n"
              f"      Use --viz FILE.bin for long runs (playback instead).")
        a.days = 1.0

    if a.compare:
        off = run(mass=a.mass, alt=a.alt * 1e3, days=a.days, area=a.area,
                  rho_ref=a.rho, useThruster=False, plot=a.plot, outdir=a.outdir,
                  mode=a.mode)
        print()
        on = run(mass=a.mass, alt=a.alt * 1e3, days=a.days, area=a.area,
                 rho_ref=a.rho, useThruster=True, plot=a.plot, outdir=a.outdir,
                 viz_file=viz_file, viz_live=a.viz_live, mode=a.mode,
                 viz_camera=viz_camera)
        if a.plot:
            plot_comparison(off, on, a.mass, a.alt * 1e3,
                            os.path.join(a.outdir,
                                         f"feep_stationkeeping_{a.mass:.0f}kg_"
                                         f"{a.alt:.0f}km.png"))
    else:
        run(mass=a.mass, alt=a.alt * 1e3, days=a.days, area=a.area, rho_ref=a.rho,
            useThruster=True, plot=a.plot, outdir=a.outdir,
            viz_file=viz_file, viz_live=a.viz_live, mode=a.mode,
            viz_camera=viz_camera)

    if viz_file is not None:
        print()
        try:
            import run_utils
            print(run_utils.vizard_hint(viz_file))
        except Exception:
            print(f'open it with:  <Vizard path>/Vizard -loadFile "{viz_file}"')
