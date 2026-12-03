#
#  scenarioOrbitRaise.py  --  raise a satellite from one circular orbit to
#                             another, then dispose of it properly
#
#  Mission modelled:
#      circular LEO at --from-alt
#          --> transfer  --> circular target at --to-alt
#          --> operational dwell of --orbits revolutions
#          --> disposal burn (deorbit, or graveyard) chosen from the altitude
#
#  Everything is simulated with Basilisk: the burns are finite, so gravity
#  losses show up and the delta-v is a little worse than the closed-form
#  Hohmann value.  That difference is the point of simulating rather than
#  using a spreadsheet.
#
#  Quick start (LEO 400 -> MEO 1100):
#      bsk-py scenarios/scenarioOrbitRaise.py
#      bsk-py scenarios/scenarioOrbitRaise.py --from-alt 400 --to-alt 1100 \
#              --only biprop cold_gas ion_xips25 --plot
#      bsk-py scenarios/scenarioOrbitRaise.py --orbits 3 --viz
#
#  The propellant accounting is the part worth understanding:
#      raise propellant      : simulated, from the burn time
#      disposal propellant   : needed to get from the final orbit to a safe one
#      total                 : the two added together
#      budget                : --prop-frac of the launch mass
#  If the total exceeds the budget the mission is FAILED, even if the satellite
#  did reach its target orbit - because it can then never be disposed of, and
#  that is not a mission you can fly.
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
                                simIncludeGravBody, vizSupport)

import run_utils

MU = 3.986004418e14
RE = 6378137.0
G0 = 9.80665

R_DEORBIT = RE + 80e3         # perigee that guarantees re-entry
# NOTE ON UNITS: the disposal policy is called with an ALTITUDE IN KILOMETRES,
# because that is what the user types.  Keeping the ceiling in km too stops the
# classic km-vs-m mistake: comparing 9 000 (km) against 2 000 000 (m) is always
# true and silently picks "deorbit" for every target.
LEO_CEILING_KM = 2000.0       # above this altitude the rule is graveyard, not deorbit
GRAVEYARD_OFFSET = 300e3      # IADC: +235 km minimum, +300 km is standard
LOG_PERIOD_S = 60.0
DV_STEP_CAP = 1.0             # m/s of impulse allowed per step inside DISPOSE
# Basilisk timestamps are nanoseconds in a 64-bit float, exact only to about
# 104 days, so no single run may be longer than that.  Missions are flown in
# segments of this length and the state is carried across.
SEGMENT_DAYS = 30.0
INC_TOL = 1e-3                # rad, "the plane is where we wanted it" (0.06 deg)
BETA_MAX = math.radians(80.0)  # never point the engine more than this off prograde
LOWTHRUST_PLANE_FACTOR = 1.45  # measured: spiral plane change vs the impulsive figure


# ======================================================================
#  The engines that can be flown, same numbers as propulsionSweep.py
# ======================================================================
THRUSTERS = {
    "cold_gas": dict(family="Cold gas", thrust=1.0, isp=65.0, power=0.0,
                     label="cold gas N2, 1 N"),
    "monoprop": dict(family="Monopropellant", thrust=0.5, isp=220.0, power=0.0,
                     label="hydrazine monoprop, 0.5 N"),
    "green_mono": dict(family="Green monopropellant", thrust=1.0, isp=235.0,
                       power=0.0, label="green monoprop, 1 N"),
    "biprop": dict(family="Bipropellant", thrust=400.0, isp=310.0, power=0.0,
                   label="MMH/NTO, 400 N"),
    "solid_kick": dict(family="Solid kick", thrust=5000.0, isp=290.0, power=0.0,
                       label="solid kick motor, 5 kN"),
    "resistojet": dict(family="Resistojet", thrust=0.2, isp=300.0, power=300.0,
                       label="resistojet, 0.2 N"),
    "arcjet": dict(family="Arcjet", thrust=0.2, isp=600.0, power=2000.0,
                   label="arcjet, 0.2 N"),
    "hall_spt140": dict(family="Hall", thrust=0.290, isp=1800.0, power=4500.0,
                        label="Hall SPT-140, 290 mN"),
    "hall_20mN": dict(family="Hall", thrust=0.020, isp=1800.0, power=1000.0,
                      label="small Hall, 20 mN"),
    "ion_xips25": dict(family="Gridded ion", thrust=0.165, isp=3500.0,
                       power=4500.0, label="gridded ion XIPS-25, 165 mN"),
    "feep_350uN": dict(family="FEEP", thrust=350e-6, isp=2500.0, power=45.0,
                       label="FEEP NANO R3, 350 uN"),
    "electrospray": dict(family="Electrospray", thrust=1e-3, isp=1200.0,
                         power=100.0, label="electrospray, 1 mN"),
    "ppt": dict(family="PPT", thrust=0.5e-3, isp=1000.0, power=100.0,
                label="PPT, 0.5 mN"),
}

# impulsive engines do a two-burn Hohmann; the rest spiral out continuously
IMPULSIVE = {"biprop", "solid_kick"}

DEFAULT_KEYS = ["biprop", "cold_gas", "monoprop", "hall_spt140", "ion_xips25"]


# ======================================================================
#  Orbit helpers
# ======================================================================
def apsides(r, v):
    """Return (a, e, rp, ra, r_dot) for a state vector."""
    rm = np.linalg.norm(r)
    vm = np.linalg.norm(v)
    h = np.cross(r, v)
    ev = np.cross(v, h) / MU - r / rm
    e = float(np.linalg.norm(ev))
    energy = 0.5 * vm * vm - MU / rm
    a = -MU / (2.0 * energy) if energy < 0 else float("inf")
    rp = a * (1.0 - e)
    ra = a * (1.0 + e)
    r_dot = float(np.dot(r, v) / rm)
    return a, e, rp, ra, r_dot


def circular_velocity(rr):
    return math.sqrt(MU / rr)


def period_of(a):
    return 2.0 * math.pi * math.sqrt(a ** 3 / MU)


def hohmann_dv(r1, r2):
    """Ideal two-burn transfer; the simulation will be a little worse."""
    a = 0.5 * (r1 + r2)
    dv1 = math.sqrt(MU * (2.0 / r1 - 1.0 / a)) - math.sqrt(MU / r1)
    dv2 = math.sqrt(MU / r2) - math.sqrt(MU * (2.0 / r2 - 1.0 / a))
    return abs(dv1), abs(dv2)


def plane_change_dv(v, di):
    """Speed needed to TURN the velocity vector by di radians, keeping speed v.

    Two equal impulses at the ends of a diameter would cost 2 v sin(di/2); a
    single impulse costs exactly that, which is why plane changes belong where
    the vehicle is slow.
    """
    return 2.0 * v * math.sin(abs(di) / 2.0)


def combined_dv(r1, r2, di):
    """Minimum delta-v for a Hohmann raise r1 -> r2 that also removes |di| of
    inclination.

    The two burns are not separate: each one both changes the speed and turns
    the plane, so its cost is the vector difference of the before/after
    velocities,

        dv = sqrt(v_before^2 + v_after^2 - 2 v_before v_after cos(delta_i))

    and the only question is how much of the plane change to take at each end.
    The answer is not "all of it at apogee", which is the usual rule of thumb:
    the first sliver of plane change at perigee is almost free (the derivative
    of the cost is zero at delta_i = 0), while every degree taken at apogee
    costs in proportion to the speed there.  So the optimum is a small bite at
    perigee and the rest at apogee, and the split is found by search.

    Returns a dict with the optimum and the two obvious alternatives, so the
    saving can be reported rather than asserted.
    """
    di = abs(di)
    a_t = 0.5 * (r1 + r2)
    vc1, vc2 = circular_velocity(r1), circular_velocity(r2)
    vp1 = math.sqrt(MU * (2.0 / r1 - 1.0 / a_t))   # perigee speed on transfer
    va2 = math.sqrt(MU * (2.0 / r2 - 1.0 / a_t))   # apogee speed on transfer

    def cost(d1):
        d2 = di - d1
        dv1 = math.sqrt(max(0.0, vc1 ** 2 + vp1 ** 2 - 2 * vc1 * vp1 * math.cos(d1)))
        dv2 = math.sqrt(max(0.0, vc2 ** 2 + va2 ** 2 - 2 * va2 * vc2 * math.cos(d2)))
        return dv1 + dv2

    # golden-section search on [0, di] - the cost is unimodal in d1
    lo, hi = 0.0, di
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    for _ in range(200):
        m1 = hi - gr * (hi - lo)
        m2 = lo + gr * (hi - lo)
        if cost(m1) < cost(m2):
            hi = m2
        else:
            lo = m1
    d1 = 0.5 * (lo + hi)
    return dict(dv=cost(d1), di1=d1, di2=di - d1,
                all_at_apogee=cost(0.0), all_at_perigee=cost(di),
                plane_at_target=plane_change_dv(vc2, di),
                raise_only=hohmann_dv(r1, r2)[0] + hohmann_dv(r1, r2)[1])


def deorbit_dv(r_now, r_target=R_DEORBIT):
    """Retrograde burn that drops perigee to r_target (one burn)."""
    a = 0.5 * (r_now + r_target)
    return abs(math.sqrt(MU / r_now) - math.sqrt(MU * (2.0 / r_now - 1.0 / a)))


def graveyard_dv(r_now, offset=GRAVEYARD_OFFSET):
    """Raise to r_now+offset and (loosely) circularise: two burns added."""
    r2 = r_now + offset
    a = 0.5 * (r_now + r2)
    dv1 = abs(math.sqrt(MU * (2.0 / r_now - 1.0 / a)) - math.sqrt(MU / r_now))
    dv2 = abs(math.sqrt(MU / r2) - math.sqrt(MU * (2.0 / r2 - 1.0 / a)))
    return dv1 + dv2


def propellant_for(dv, m0, isp):
    """Rocket equation. Propellant mass needed for dv starting at mass m0."""
    return m0 * (1.0 - math.exp(-dv / (isp * G0)))


def disposal_policy(final_alt_km, explicit="auto"):
    """Pick what a responsible operator would do from this orbit.

    Below the LEO ceiling there is no graveyard - the rule is to come down.
    Above it, raising out of the way is the practice, and from GEO deorbiting
    would cost ~1490 m/s, which is why nobody does it.

    Takes an altitude in KILOMETRES (what the user types), not metres.
    """
    if explicit != "auto":
        return explicit
    return "deorbit" if final_alt_km < LEO_CEILING_KM else "graveyard"


def prematch(key, m0, from_alt, to_alt, prop_budget, disposal="auto",
             orbits=3.0, di=0.0):
    """Cheap analytic screen, so hopeless thrusters fail in milliseconds.

    Simulating 90 days just to watch a cold-gas thruster run out of tank is
    minutes of compute for a foregone conclusion, so the rocket equation gets
    first say.  Anything that passes here is then flown for real.
    """
    thr = THRUSTERS[key]
    r1, r2 = RE + from_alt * 1e3, RE + to_alt * 1e3
    if key in IMPULSIVE:
        dv_raise = combined_dv(r1, r2, di)["dv"] if di else sum(hohmann_dv(r1, r2))
    else:
        # a slow tangential spiral: total delta-v ~ the drop in circular speed
        dv_raise = abs(circular_velocity(r1) - circular_velocity(r2))
        if di:
            # A spiral cannot put all its plane change where the vehicle is
            # slow, and it must thrust out of plane only near the nodes, so it
            # pays a large penalty over the impulsive figure.  Measured in this
            # scenario (see --inc-from below) at roughly 1.4x; the screen uses
            # that so a hopeless case still fails in milliseconds.
            v_mean = 0.5 * (circular_velocity(r1) + circular_velocity(r2))
            dv_raise += LOWTHRUST_PLANE_FACTOR * plane_change_dv(v_mean, di)

    prop_raise = propellant_for(dv_raise, m0, thr["isp"])
    m_after = max(1.0, m0 - prop_raise)
    policy = disposal_policy(to_alt, disposal)
    dv_disp = (deorbit_dv(r2) if policy == "deorbit"
               else graveyard_dv(r2, GRAVEYARD_OFFSET))
    prop_disp = propellant_for(dv_disp, m_after, thr["isp"])
    total = prop_raise + prop_disp

    accel = thr["thrust"] / max(m_after, 1.0)
    # the raise is continuous for a spiral, but the disposal burn is confined
    # to an arc around the apsis, so it only thrusts part of each orbit
    duty = 1.0 if key in IMPULSIVE else 1.0
    disp_duty = 1.0 if key in IMPULSIVE else 0.44
    days = (dv_raise / accel + dv_disp / accel / disp_duty) / 86400.0
    return dict(dv_raise=dv_raise, dv_disp=dv_disp, prop_raise=prop_raise,
                prop_disp=prop_disp, total=total, days=days, policy=policy)


# ======================================================================
#  The flight controller: one state machine for the whole mission
# ======================================================================
class MissionController(SysModel):
    """Raise, dwell, dispose - in one continuous simulation.

    Phases
    ------
    BURN1   (impulsive only) prograde until the apogee reaches the target
    COAST   (impulsive only) wait for apogee, then hand over to BURN2
    BURN2   (impulsive only) prograde until the orbit is circular at the target
    SPIRAL  (low thrust) prograde until the radius reaches the target
    DWELL   coast for a whole number of revolutions, nothing firing
    DISPOSE retrograde to drop perigee (deorbit) or prograde to raise (graveyard)
    DONE    mission over
    """

    def __init__(self, thr, m0, prop_budget, r_target, disposal, dwell_orbits,
                 offset=GRAVEYARD_OFFSET, max_days=90.0, inc_target=None,
                 beta1=0.0, node_arc=math.pi, inc0=0.0, inc_after_burn1=None,
                 t_offset=0.0, carry=None):
        super().__init__()
        self.ModelTag = "missionController"
        self.scIn = messaging.SCStatesMsgReader()
        self.fOut = messaging.CmdForceInertialMsg()

        self.T = thr["thrust"]
        self.m0 = m0
        self.mdot = thr["thrust"] / (thr["isp"] * G0)
        self.prop_budget = prop_budget
        self.r_target = r_target
        self.disposal = disposal
        self.offset = offset
        self.dwell_orbits = max(0.0, dwell_orbits)
        self.max_days = max_days

        # ---- plane change ------------------------------------------------
        # inc_target is None when no plane change was asked for, in which case
        # every routine below returns "thrust along the velocity" and the
        # simulation behaves exactly as it did before plane changes existed.
        self.inc_target = inc_target          # radians, 0 = equatorial
        self.inc0 = inc0                      # inclination we start from
        # The first burn is allocated only PART of the plane change (the small
        # bite the optimum wanted at perigee).  Waiting for the full change
        # before leaving BURN1 made the controller thrust at perigee forever -
        # 90 days and 4 100 m/s of nonsense in the first attempt.
        self.inc_after_burn1 = (inc_after_burn1 if inc_after_burn1 is not None
                                else inc_target)
        self.beta1 = beta1                    # yaw angle used in the first burn
        self.node_arc = node_arc              # half-arc around a node where a
        #                                       continuous thruster may tilt
        self.dv_plane = 0.0                   # delta-v spent turning the plane

        self.phase = "BURN1" if thr["key"] in IMPULSIVE else "SPIRAL"
        self._low_thrust = thr["key"] not in IMPULSIVE
        self.v_target = math.sqrt(MU / r_target)  # circular speed at the target
        self.on = False
        self.on_prev = False
        self.dv = 0.0
        self.on_time = 0.0
        self.exhausted = False

        self.dv_raise = 0.0          # accumulated during the raise
        self.prop_at_dwell = 0.0     # propellant burnt by the end of the raise
        self.dv_disp = 0.0
        self.dwell_end = None
        self.disp_kind = None
        self.disp_target = None
        self.finished = False
        self.timed_out = False

        self._rp_prev = None
        self._ra_prev = None
        self._drp = 0.0
        self._dra = 0.0
        self._t_raise_end = None
        self.phase_times = [(t_offset, self.phase)]  # (seconds, phase) transitions
        self.raise_state = None      # (r, v) at the moment the raise finished
        self.arc_perigee = math.radians(30.0)
        self.arc_apogee = math.radians(12.0)   # tighter: less apogee growth
        self.arc_apogee_pc = math.radians(6.0)  # still tighter when turning
        self.arc_dispose = math.radians(80.0)   # 44% duty cycle around the apsis
        self._burn_dir = None
        self._grave_stage = 1

        # The clock.  A long mission is flown in segments (see _fly_segment);
        # inside a segment time starts at zero again, so the offset is what
        # makes the mission timeline continuous.
        self.t_offset = t_offset
        self.trace = []

        if carry:
            self.restore(carry)

    # -- carrying a mission across a simulation restart -----------------
    CARRY_KEYS = (
        "phase", "dv", "dv_raise", "dv_disp", "dv_plane", "on_time",
        "prop_at_dwell", "dwell_end", "disp_kind", "disp_target",
        "finished", "exhausted", "timed_out", "phase_times", "raise_state",
        "inc_target", "inc_accept", "_t_raise_end", "_grave_stage",
        "_burn_dir", "on_prev",
    )

    def snapshot(self):
        """Everything the mission needs to survive a segment boundary."""
        out = {}
        for k in self.CARRY_KEYS:
            v = getattr(self, k, None)
            if isinstance(v, tuple):
                v = tuple(np.array(x) if isinstance(x, np.ndarray) else x
                          for x in v)
            elif isinstance(v, np.ndarray):
                v = np.array(v)
            elif isinstance(v, list):
                v = list(v)
            out[k] = v
        return out

    def restore(self, state):
        for k, v in state.items():
            if v is not None or k in ("disp_target", "disp_kind",
                                      "dwell_end", "_t_raise_end"):
                setattr(self, k, v)

    # -- helpers -------------------------------------------------------
    def _prop_used(self):
        return self.mdot * self.on_time

    def _mass(self):
        # emulated mass loss: the hub mass is fixed, so the applied force is
        # scaled by m0/m to give a = T/m(t)
        return max(0.02 * self.m0, self.m0 - self._prop_used())

    def _true_anomaly(self, r, v):
        rm = np.linalg.norm(r)
        h = np.cross(r, v)
        ev = np.cross(v, h) / MU - r / rm
        e = float(np.linalg.norm(ev))
        if e < 1e-9:
            return 0.0
        return math.acos(float(np.clip(np.dot(ev, r) / (e * rm), -1.0, 1.0)))

    @staticmethod
    def _inc(r, v):
        """Orbital inclination, radians, from the state vector."""
        h = np.cross(r, v)
        hn = float(np.linalg.norm(h))
        if hn < 1e-12:
            return 0.0
        return math.acos(float(np.clip(h[2] / hn, -1.0, 1.0)))

    def _out_of_plane(self, r, v):
        """Unit vector that turns the orbit plane towards the target.

        Thrusting along +-h (the orbit normal) rotates the plane about the node
        line, which is exactly a plane change.  Which sign helps depends on
        which side of the node the satellite is on: at the ascending node the
        velocity carries the satellite north, so pushing SOUTH (-h) removes
        inclination; at the descending node it is the other way round.  Hence
        the sign flips with sign(r . n), n being the ascending node direction -
        and the thrust does nothing useful near the antinodes, where r is
        perpendicular to n.
        """
        h = np.cross(r, v)
        hn = float(np.linalg.norm(h))
        if hn < 1e-12:
            return np.zeros(3)
        hhat = h / hn
        node = np.cross(np.array([0.0, 0.0, 1.0]), hhat)
        nn = float(np.linalg.norm(node))
        if nn < 1e-9:                     # equatorial orbit: no node line
            return np.zeros(3)
        node = node / nn
        # +1 on the ascending half of the orbit, -1 on the descending half
        side = 1.0 if float(np.dot(r, node)) >= 0.0 else -1.0
        need_down = self._inc(r, v) > self.inc_target
        sgn = -side if need_down else side
        return sgn * hhat

    def _yaw(self, r, v, rm):
        """How far off prograde to point, to finish the plane change and the
        speed change together.

        If dv_turn is still needed to rotate the plane and dv_speed to reach the
        target speed, the cheapest single direction satisfies
        tan(beta) = dv_turn / dv_speed - that is just the vector sum.
        """
        if self.inc_target is None:
            return 0.0
        d_inc = self.inc_target - self._inc(r, v)
        if abs(d_inc) < getattr(self, "inc_accept", INC_TOL):
            return 0.0
        vm = float(np.linalg.norm(v))
        # If the orbit is already the right shape there is nothing left to gain
        # by pointing anywhere except straight out of plane: a 80 deg yaw still
        # pushes 17 % of the thrust prograde, which over the many extra passes
        # needed to finish the turn grew a 9 000 km orbit to 9 796 km.
        _, _, rp, _, _ = apsides(r, v)
        shape_done = (rp >= self.r_target * 0.998 if not self._low_thrust
                      else float(np.linalg.norm(r)) >= self.r_target * 0.999)
        if shape_done:
            return 0.5 * math.pi
        if self.phase in ("BURN2", "SPIRAL") and self._low_thrust is False:
            # impulsive: reach the circular speed and the target plane at once.
            # d_inc is negative when the plane still has to come DOWN, and a
            # negative "turn" made this function return zero - which is why the
            # inclination sat at 26.4 deg through the whole second burn of the
            # first GEO attempt.  The sign of the turn is _out_of_plane's job.
            d_inc = abs(d_inc)
            dv_speed = self.v_target * math.cos(d_inc) - vm
            dv_turn = self.v_target * math.sin(d_inc)
        else:
            # continuous thrust: what is left of the spiral, and what is left
            # of the turn (v * d_inc is the impulse to rotate by d_inc)
            dv_speed = abs(math.sqrt(MU / rm) - self.v_target)
            dv_turn = vm * abs(d_inc)
        if dv_turn <= 0.0:
            return 0.0
        if dv_speed <= 1e-6:
            return BETA_MAX if abs(d_inc) > INC_TOL else 0.0
        return min(BETA_MAX, math.atan2(dv_turn, dv_speed))

    def _thrust_dir(self, r, v, beta, prograde=True):
        """Prograde (or retrograde) direction, yawed out of plane by beta."""
        vm = float(np.linalg.norm(v))
        if vm < 1e-12:
            return np.zeros(3)
        vhat = v / vm
        base = vhat if prograde else -vhat
        if beta == 0.0 or self.inc_target is None:
            return base
        out = self._out_of_plane(r, v)
        d = math.cos(beta) * base + math.sin(beta) * out
        n = float(np.linalg.norm(d))
        return d / n if n > 1e-12 else base

    def _at_node(self, r, v):
        """True when the satellite is close enough to a node to steer."""
        if self.node_arc >= math.pi:
            return True
        h = np.cross(r, v)
        hn = float(np.linalg.norm(h))
        if hn < 1e-12:
            return False
        node = np.cross(np.array([0.0, 0.0, 1.0]), h / hn)
        nn = float(np.linalg.norm(node))
        if nn < 1e-9:
            return True
        cosang = abs(float(np.dot(r, node / nn))) / float(np.linalg.norm(r))
        return cosang >= math.cos(self.node_arc)

    def _window_wide(self, f):
        """True when the true anomaly is inside the wide disposal window."""
        return f <= self.arc_dispose or f >= 2.0 * math.pi - self.arc_dispose

    def _near(self, r, rm, direction):
        """True when the spacecraft is within arc_dispose of a fixed direction."""
        cosang = float(np.dot(r, direction)) / rm
        return cosang >= math.cos(self.arc_dispose)

    def _set_phase(self, new, t):
        if new != self.phase:
            self.phase = new
            self.phase_times.append((t, new))

    def _finish(self, phase="DONE", t=None):
        if t is not None:
            self._set_phase(phase, t)
        else:
            self.phase = phase
        self.on = False
        self.finished = True

    # -- main loop -----------------------------------------------------
    def UpdateState(self, nanos):
        s = self.scIn()
        r = np.array(s.r_BN_N)
        v = np.array(s.v_BN_N)
        rm = float(np.linalg.norm(r))
        vm = float(np.linalg.norm(v))
        a, e, rp, ra, r_dot = apsides(r, v)
        t = nanos * 1e-9 + self.t_offset      # absolute mission time

        # rate of change of each apsis, for predicting one step ahead
        if self._rp_prev is not None:
            self._drp = rp - self._rp_prev
            self._dra = ra - self._ra_prev
        self._rp_prev, self._ra_prev = rp, ra

        rp_ahead = rp + max(0.0, self._drp)
        ra_ahead = ra + max(0.0, self._dra)

        # ---- propellant guard: no engine, no mission -----------------
        if self._prop_used() >= self.prop_budget and not self.finished:
            self.exhausted = True
            self._finish("EXHAUSTED", t)

        if not self.finished and t > self.max_days * 86400.0:
            self.timed_out = True
            self._finish("TIMEOUT", t)

        prograde = True
        fire = False
        beta = 0.0

        f = self._true_anomaly(r, v)          # 0 at perigee, pi at apogee
        near_perigee = f <= self.arc_perigee or f >= 2.0 * math.pi - self.arc_perigee
        near_apogee = abs(f - math.pi) <= (
            self.arc_apogee_pc if self.inc_target is not None
            else self.arc_apogee)

        # is the plane where it was asked to be?
        #
        # The dead band has to be wider than one step of the simulation can
        # resolve, or the controller chatters: at GEO one 10 s step of a 400 N
        # engine turns the velocity by 0.14 deg, so a 0.06 deg tolerance can
        # never be met, and the burn oscillates around the target - 631 m/s of
        # thrust spent to move the inclination by 0.18 deg in the wrong
        # direction.  The band is therefore at least three steps wide, and
        # whatever is inside it is simply accepted.
        inc_now = self._inc(r, v)
        self.inc_accept = max(INC_TOL, 3.0 * (self.T / self._mass())
                              * self.dt_eff / max(vm, 1.0))
        if (self.inc_target is not None
                and abs(inc_now - self.inc_target) <= self.inc_accept):
            self.inc_target = inc_now          # lock in what we have
        plane_done = (self.inc_target is None
                      or abs(inc_now - self.inc_target) <= self.inc_accept)

        # has the first burn delivered its allocated bite of plane change?
        if self.inc_target is None:
            bite_done = True
        else:
            bite_done = (abs(inc_now - self.inc_after_burn1) <= 8.0 * INC_TOL
                         or (inc_now - self.inc_after_burn1)
                         * (self.inc_target - self.inc0) > 0.0)

        node_ok = self._at_node(r, v) if self.inc_target is not None else True

        if self.phase == "BURN1":
            # raise apogee to the target radius, firing around perigee, and
            # taking the small bite of plane change the optimum asked for here.
            # The turn is only applied when the satellite is AT THE NODE: an
            # out-of-plane impulse 30 deg away from the node does not change
            # the inclination much, it drags the node round the orbit instead,
            # and that is what left the apsis line 34 deg off the node line in
            # the first GEO attempt.
            if ra_ahead >= self.r_target * 0.999 and bite_done:
                self._set_phase("COAST", t)
            elif near_perigee and (plane_done or node_ok):
                fire = True
                beta = self.beta1 if node_ok else 0.0

        elif self.phase == "COAST":
            # wait for apogee; the next prograde arc happens there
            if r_dot <= 0.0 and rm >= 0.9 * self.r_target:
                self._set_phase("BURN2", t)

        elif self.phase == "BURN2":
            # circularise, but only while near apogee: prograde thrust AT
            # apogee raises perigee, which is what a circularisation is.
            # Firing all the way round raises both apsides instead and the
            # orbit never becomes circular (verified: rp stuck near 400 km
            # while the satellite climbed past 1500 km).
            if rp_ahead >= self.r_target * 0.998 and plane_done:
                self._t_raise_end = t
                self._begin_dwell(a, t, r, v)
            elif near_apogee and (plane_done or node_ok):
                fire = True
                beta = self._yaw(r, v, rm) if not plane_done else 0.0
            elif not plane_done and node_ok \
                    and rm >= 0.9 * self.r_target:
                # Once the orbit is circular "apogee" is wherever the
                # eccentricity vector happens to point, and with e ~ 0 that
                # direction is numerical noise - the burn wandered away from
                # the node and the turn cost 700 m/s more than it should.  The
                # clean-up turn is gated on the NODE instead, which is always
                # well defined.
                fire = True
                beta = self._yaw(r, v, rm)

        elif self.phase == "SPIRAL":
            if rm >= self.r_target * 0.999 and plane_done:
                self._t_raise_end = t
                self._begin_dwell(a, t, r, v)
            else:
                fire = True
                # a continuous thruster can only usefully tilt near a node
                if not plane_done and self._at_node(r, v):
                    beta = self._yaw(r, v, rm)

        elif self.phase == "DWELL":
            if t >= self.dwell_end:
                # the graveyard is measured from the ORBIT, not from wherever
                # the satellite happens to be when the dwell ends: the dwell
                # orbit here is 8 922 x 9 147 km, so |r| at that instant can be
                # 200 km off the mean and the +300 km ring went that much too
                # high.
                self._begin_dispose(a if np.isfinite(a) else rm, t)

        elif self.phase == "DISPOSE":
            if self._burn_dir is None:
                self._burn_dir = r / rm

            if self.disp_kind == "deorbit":
                # retrograde thrust concentrated near one point lowers the
                # OPPOSITE side into the atmosphere.  Thrusting retrograde all
                # the way round instead just spirals the whole orbit down and
                # costs about twice the delta-v.
                if rp_ahead <= self.disp_target:
                    self._finish(t=t)
                elif self._near(r, rm, self._burn_dir):
                    fire, prograde = True, False
            else:
                # graveyard: raise apogee, then circularise at that apogee.
                #
                # Both burns are gated on TRUE ANOMALY, like the raise, and not
                # on a fixed inertial direction.  The old version fired inside a
                # +/-80 deg arc around wherever disposal happened to start; that
                # arc is right for the deorbit case (it is the only way a low
                # thrust engine finishes inside the horizon) but for a graveyard
                # burn it is ruinous - thrust spread over 160 deg of the orbit
                # raises BOTH apsides.  Stage 2 then stopped on perigee, by
                # which time apogee had passed 38 000 km: the executed disposal
                # was 1 144 m/s and 138 kg against a 48.8 m/s / 7 kg
                # requirement, and the mission was still reported PASS because
                # the verdict only ever looked at the requirement.
                if self._grave_stage == 1:
                    if ra_ahead >= self.disp_target:
                        self._grave_stage = 2
                    elif (self._window_wide(f) if self._low_thrust
                          else (f <= self.arc_apogee
                                or f >= 2.0 * math.pi - self.arc_apogee)):
                        # A tight window stops a 400 N engine overshooting (it
                        # once cost 64 m/s for a 49 m/s job).  A 290 mN engine
                        # has the opposite problem: a +-12 deg window is a 7 %
                        # duty cycle, so a 24 m/s burn takes a fortnight and a
                        # long mission spends two months disposing.  Low
                        # thrust gets the wide window instead.
                        fire = True
                else:
                    if rp_ahead >= self.disp_target * 0.999:
                        self._finish(t=t)
                    elif near_apogee:
                        fire = True

        # ---- bookkeeping --------------------------------------------
        # One simulation step of a 400 N engine is worth several m/s, and the
        # graveyard burn is only 49 m/s in total: at the coarse step the last
        # burn cannot be stopped in time and the disposal came out at 64 m/s,
        # 130 km high.  Inside DISPOSE the impulse per step is therefore capped
        # (a shorter burn, not a weaker one - the engine is just shut off
        # early), which costs no extra simulation steps.
        self.on = bool(fire)
        throttle = 1.0
        if self.on:
            dv_step = self.T / self._mass() * self.dt_eff
            if self.phase == "DISPOSE" and dv_step > DV_STEP_CAP:
                throttle = DV_STEP_CAP / dv_step
            dv_step *= throttle
            self.dv += dv_step
            self.dv_plane += dv_step * math.sin(beta)
            self.on_time += self.dt_eff * throttle
            if self.phase in ("BURN1", "BURN2", "SPIRAL"):
                self.dv_raise += dv_step
            elif self.phase == "DISPOSE":
                self.dv_disp += dv_step
        self.on_prev = self.on

        if os.environ.get("OR_DEBUG") and self.on:
            _h = np.cross(r, v); _h = _h / np.linalg.norm(_h)
            _n = np.cross(np.array([0.0, 0.0, 1.0]), _h)
            _n = _n / max(np.linalg.norm(_n), 1e-12)
            self.trace.append((t / 86400.0, self.phase,
                               math.degrees(self._inc(r, v)),
                               rm / 1e3 - RE / 1e3, self.dv_plane,
                               math.degrees(beta), math.degrees(f),
                               float(np.dot(r, _n)) / rm))

        force = self.T * throttle * (self.m0 / self._mass()) if self.on else 0.0
        direction = self._thrust_dir(r, v, beta, prograde)
        payload = messaging.CmdForceInertialMsgPayload()
        payload.forceRequestInertial = [float(x) for x in force * direction]
        self.fOut.write(payload, nanos)

    # -- phase changes -------------------------------------------------
    def _begin_dwell(self, a, t, r=None, v=None):
        self.prop_at_dwell = self._prop_used()
        if r is not None:
            self.raise_state = (np.array(r), np.array(v))
        p = period_of(a) if np.isfinite(a) else 0.0
        self.dwell_end = (self._t_raise_end or 0.0) + self.dwell_orbits * p
        if self.dwell_orbits <= 0:
            self.dwell_end = 0.0
        self._set_phase("DWELL", t)

    def _begin_dispose(self, r_clear, t):
        """r_clear is the radius the disposal must clear: semi-major axis for a
        graveyard raise, instantaneous radius for a deorbit (unused there)."""
        self.disp_kind = self.disposal
        if self.disposal == "deorbit":
            self.disp_target = R_DEORBIT
        else:
            self.disp_target = r_clear + self.offset
        self._set_phase("DISPOSE", t)


# ======================================================================
#  One simulated mission
# ======================================================================
def _fly_segment(key, thr, m0, prop_budget, r_target, policy, orbits, dt,
                 r0, v0, t_offset, carry, inc_target, beta1, node_arc,
                 inc0, inc_after_burn1, seg_days, chunk, viz_file=None,
                 viz_live=False, viz_camera=None, from_alt=0.0, to_alt=0.0):
    """One segment of the mission: a whole Basilisk simulation.

    Returns (controller, (r, v, t) arrays, final r, final v, finished).

    Everything mission-shaped lives in the controller, which is handed the
    state of the previous segment through `carry`, so the mission looks
    continuous even though the simulation underneath was restarted.
    """
    sim = SimulationBaseClass.SimBaseClass()
    proc = sim.CreateNewProcess("simProcess")
    proc.addTask(sim.CreateNewTask("dynTask", macros.sec2nano(dt)))

    sc = spacecraft.Spacecraft()
    sc.ModelTag = "orbitRaiser"
    sc.hub.mHub = m0
    sc.hub.IHubPntBc_B = [[1000, 0, 0], [0, 1000, 0], [0, 0, 1000]]
    sim.AddModelToTask("dynTask", sc)

    gf = simIncludeGravBody.gravBodyFactory()
    earth = gf.createEarth()
    earth.isCentralBody = True
    gf.addBodiesTo(sc)

    sc.hub.r_CN_NInit = [float(x) for x in r0]
    sc.hub.v_CN_NInit = [float(x) for x in v0]

    ext = extForceTorque.ExtForceTorque()
    ext.ModelTag = "thruster"
    sc.addDynamicEffector(ext)
    sim.AddModelToTask("dynTask", ext)

    ctl = MissionController(thr, m0, prop_budget, r_target, policy, orbits,
                            offset=GRAVEYARD_OFFSET, max_days=1e9,
                            inc_target=inc_target, beta1=beta1,
                            node_arc=(node_arc if key not in IMPULSIVE
                                      else math.radians(6.0)),
                            inc0=inc0, inc_after_burn1=inc_after_burn1,
                            t_offset=t_offset, carry=carry)
    ctl.dt_eff = dt
    ctl.scIn.subscribeTo(sc.scStateOutMsg)
    ext.cmdForceInertialInMsg.subscribeTo(ctl.fOut)
    sim.AddModelToTask("dynTask", ctl)

    rec = sc.scStateOutMsg.recorder(macros.sec2nano(LOG_PERIOD_S))
    sim.AddModelToTask("dynTask", rec)

    if (viz_file is not None or viz_live) and not carry:
        if not vizSupport.vizFound:
            print("WARNING: no vizInterface in this build; skipping Vizard "
                  "output.")
        else:
            if viz_live:
                viz = vizSupport.enableUnityVisualization(sim, "dynTask", sc,
                                                          liveStream=True)
            else:
                viz = vizSupport.enableUnityVisualization(sim, "dynTask", sc,
                                                          saveFile=viz_file)
            if viz_camera:
                viz.settings.mainCameraTarget = viz_camera

    # Run in slices and stop as soon as the mission is over.  Calling
    # ExecuteSimulation once with the whole segment would keep integrating a
    # parked satellite for weeks of simulated time - 6 minutes of compute for
    # a mission that finished in the first few.
    sim.InitializeSimulation()
    t_done = 0.0
    while t_done < seg_days and not ctl.finished:
        t_next = min(seg_days, t_done + chunk)
        sim.ConfigureStopTime(macros.sec2nano(t_next * 86400.0))
        sim.ExecuteSimulation()
        t_done = t_next

    r = np.array(rec.r_BN_N)
    v = np.array(rec.v_BN_N)
    # absolute mission seconds: inside a segment the clock starts at zero
    # again, and without the offset every panel would fold back on itself
    t = np.array(rec.times()) * 1e-9 + t_offset      # t_offset is seconds
    return ctl, (r, v, t), r[-1], v[-1], ctl.finished


def fly(key, m0, from_alt, to_alt, prop_budget, orbits=3.0, dt=None,
        max_days=400.0, disposal="auto", viz_file=None, viz_live=False,
        viz_camera=None, verbose=True, inc_from=0.0, inc_to=0.0,
        node_arc=math.pi):
    thr = dict(THRUSTERS[key])
    thr["key"] = key
    r1 = RE + from_alt * 1e3
    r2 = RE + to_alt * 1e3

    if dt is None:
        accel = thr["thrust"] / m0
        if key in IMPULSIVE:
            dt = float(np.clip(2.0 / accel, 0.5, 20.0))
        else:
            dt = 60.0

    # A perfectly equatorial orbit has no node line, so the out-of-plane
    # direction is undefined and no plane change can ever be started.  A
    # hundredth of a degree defines one and changes nothing else.
    inc_start = inc_from
    if inc_to > inc_from and inc_from < 0.01:
        inc_start = 0.01

    oe = orbitalMotion.ClassicElements()
    oe.a = r1
    oe.e = 1e-8
    oe.i = math.radians(inc_start)
    oe.Omega = 0.0
    oe.omega = 0.0
    oe.f = 0.0
    r0, v0 = orbitalMotion.elem2rv(MU, oe)

    policy = disposal_policy(to_alt, disposal)

    # how much of the plane change (if any) to take at the first burn
    di = abs(math.radians(inc_to) - math.radians(inc_from))
    inc_target = math.radians(inc_to) if di > 0.0 else None
    beta1 = 0.0
    inc_b1 = inc_target
    if di > 0.0:
        a_t = 0.5 * (r1 + r2)
        vp1 = math.sqrt(MU * (2.0 / r1 - 1.0 / a_t))
        vc1 = circular_velocity(r1)
        d1 = combined_dv(r1, r2, di)["di1"]
        if key in IMPULSIVE:
            # yaw for the first burn: reach the transfer perigee speed and
            # turn by d1 at the same time
            beta1 = math.atan2(vp1 * math.sin(d1), vp1 * math.cos(d1) - vc1)
        else:
            beta1, d1 = 0.0, 0.0
        # inclination the first burn should have reached
        sgn = 1.0 if inc_target > math.radians(inc_from) else -1.0
        inc_b1 = math.radians(inc_from) + sgn * d1

    # ------------------------------------------------------------------
    #  The flight, in segments
    # ------------------------------------------------------------------
    #  Basilisk timestamps are nanoseconds held in a 64-bit float, which stops
    #  being exact a little past 104 days.  A Hall thruster needs 93 days to
    #  reach 9 000 km and 175 days to reach GEO, so a single run cannot hold
    #  the mission.  The flight is therefore split into segments of at most
    #  SEGMENT_DAYS: each segment is a fresh simulation started from the state
    #  the previous one ended in, and the controller's own state (phase,
    #  accumulated delta-v, propellant burnt, where the dwell ends) is carried
    #  across so the mission is continuous from the controller's point of view.
    #
    #  The one thing that changes is the clock: each segment starts at t=0, so
    #  the controller is given a t_offset and reports absolute times.
    est_days = prematch(key, m0, from_alt, to_alt, prop_budget, disposal,
                        di=math.radians(abs(inc_to - inc_from)))["days"]
    # Stop early: an engine that will not arrive should not be integrated all
    # the way to the horizon.  But the analytic estimate is only a guide - it
    # assumes the burn can run continuously, while a chemical engine may only
    # fire in a 12-degree arc at perigee - so the early stop never cuts below
    # 90 days, which is what the old hard horizon was.  Cutting below that
    # silently truncated a monoprop mission in a regression run.
    horizon = min(max_days, max(90.0, 1.3 * est_days + 10.0))
    chunk = float(np.clip(est_days / 8.0, 0.02, 2.0))     # days per slice

    carry = None
    t_abs = 0.0
    r_cur, v_cur = r0, v0
    logs = []

    while t_abs < horizon and (carry is None or not carry.get("finished")):
        seg_days = min(SEGMENT_DAYS, horizon - t_abs)
        ctl, log_seg, r_cur, v_cur, finished = _fly_segment(
            key=key, thr=thr, m0=m0, prop_budget=prop_budget, r_target=r2,
            policy=policy, orbits=orbits, dt=dt, r0=r_cur, v0=v_cur,
            t_offset=t_abs * 86400.0, carry=carry, inc_target=inc_target,
            beta1=beta1,
            node_arc=node_arc, inc0=math.radians(inc_from),
            inc_after_burn1=inc_b1, seg_days=seg_days, chunk=chunk,
            viz_file=(viz_file if t_abs == 0.0 else None),
            viz_live=viz_live, viz_camera=viz_camera,
            to_alt=to_alt, from_alt=from_alt)
        logs.append(log_seg)
        carry = ctl.snapshot()
        t_abs += seg_days
        if verbose and horizon > SEGMENT_DAYS:
            print(f"    segment {len(logs)}: up to {t_abs:.0f} days, "
                  f"{ctl.phase}", flush=True)

    if viz_file is not None and len(logs) > 1:
        print("    NOTE: Vizard playback only holds the first "
              f"{SEGMENT_DAYS:.0f} days of a long campaign.")

    # stitch the segments into one recorder-like object
    class _Log:
        pass

    log = _Log()
    log.r_BN_N = np.vstack([g[0] for g in logs])
    log.v_BN_N = np.vstack([g[1] for g in logs])
    # nanoseconds, exactly like a Basilisk recorder, so every existing reader
    # (the plots, macros.NANO2SEC) keeps working unchanged
    log._times = np.concatenate([g[2] for g in logs]) * 1e9
    log.times = lambda: log._times
    r_end = np.array(log.r_BN_N)[-1]
    v_end = np.array(log.v_BN_N)[-1]

    # the orbit the mission actually reached, before any disposal burn - this
    # is what "did it get there?" must be judged on, not the graveyard/deorbit
    # state at the very end of the run
    if ctl.raise_state is not None:
        r_raise, v_raise = ctl.raise_state
    else:
        r_raise, v_raise = r_end, v_end
    a_r, e_r, rp_r, ra_r, _ = apsides(r_raise, v_raise)
    inc_end = math.degrees(MissionController._inc(r_raise, v_raise))
    _, e_end, rp_end, ra_end, _ = apsides(r_end, v_end)

    # Everything is derived from the simulated delta-v of each phase, so the
    # two columns and their sum always agree with each other.
    prop_raise_eq = propellant_for(ctl.dv_raise, m0, thr["isp"])
    prop_disp_used = propellant_for(ctl.dv_disp,
                                    max(1.0, m0 - prop_raise_eq), thr["isp"])

    # what disposal WOULD need from the orbit actually reached, at the mass we
    # actually have - this is the number the feasibility test needs
    m_after = max(1.0, m0 - prop_raise_eq)
    r_orbit = a_r if np.isfinite(a_r) else float(np.linalg.norm(r_raise))
    if policy == "deorbit":
        dv_disp_needed = deorbit_dv(r_orbit)
    else:
        dv_disp_needed = graveyard_dv(r_orbit, GRAVEYARD_OFFSET)
    prop_disp_needed = propellant_for(dv_disp_needed, m_after, thr["isp"])

    total_needed = prop_raise_eq + prop_disp_needed

    # What the mission actually flew.  The two are not the same: a low-thrust
    # graveyard burn is spread over an arc, and even a high-thrust one cannot
    # stop on a dime, so the flown disposal is a few per cent above the
    # requirement.  Reporting only the requirement made a 64 m/s, 138 kg
    # disposal look like the 49 m/s, 7 kg it was costed at.
    prop_raise_used = ctl.prop_at_dwell if ctl.prop_at_dwell > 0.0 else prop_raise_eq
    prop_total_used = prop_raise_used + prop_disp_used
    disp_overspend_pct = (100.0 * (ctl.dv_disp - dv_disp_needed) / dv_disp_needed
                          if dv_disp_needed > 0 else 0.0)

    # "Did it get there?" must be judged on the ORBIT - its semi-major axis and
    # eccentricity - not on the instantaneous radius at the moment the burn
    # ended.  Judging on |r| made the same mission pass or fail depending on
    # where in the orbit the last burn stopped: biprop was reported as stopping
    # at 9 326 km for a 9 000 km target although the orbit it had actually
    # reached was 8 945 x 9 346 km, i.e. 1.6% off.
    a_km = a_r / 1e3 - RE / 1e3 if np.isfinite(a_r) else float("nan")
    reached = (np.isfinite(a_r) and abs(a_r - r2) / r2 < 0.02 and e_r < 0.05)
    disposed = ctl.phase == "DONE" and ctl.disp_kind is not None
    dry_mass = m0 - total_needed

    # order matters: report WHY it stopped, before reporting that it did not
    # arrive.  A timeout was previously hidden behind "did not reach".
    if ctl.exhausted and not reached:
        reached_alt = (np.linalg.norm(r_raise) / 1e3 - RE / 1e3)
        verdict = (f"FAIL: ran out of the {prop_budget:.0f} kg of propellant "
                   f"at {reached_alt:,.0f} km - needs {prop_raise_eq:,.0f} kg "
                   f"just to raise")
    elif ctl.timed_out:
        est = prematch(key, m0, from_alt, to_alt, prop_budget, disposal,
                       di=math.radians(abs(inc_to - inc_from)))
        verdict = (f"FAIL: needs about {est['days']:.0f} days of thrusting, "
                   f"horizon is {max_days:.0f} d - raise --max-days to fly it")
    elif not reached:
        verdict = (f"FAIL: did not reach the target orbit (reached "
                   f"{rp_r/1e3 - RE/1e3:,.0f} x {ra_r/1e3 - RE/1e3:,.0f} km, "
                   f"e={e_r:.3f})")
    elif total_needed > prop_budget:
        verdict = (f"FAIL: raise {prop_raise_eq:.1f} + disposal "
                   f"{prop_disp_needed:.1f} = {total_needed:.1f} kg exceeds the "
                   f"{prop_budget:.1f} kg budget")
    elif not disposed:
        verdict = "FAIL: reached the orbit but could not be disposed of"
    else:
        verdict = (f"PASS: {prop_total_used:.1f} kg flown of the "
                   f"{prop_budget:.0f} kg budget ({total_needed:.1f} kg "
                   f"required), {dry_mass:.0f} kg dry left; disposal flown "
                   f"{ctl.dv_disp:.1f} m/s vs {dv_disp_needed:.1f} needed "
                   f"({disp_overspend_pct:+.0f}%)")

    return dict(
        key=key, family=thr["family"], label=thr["label"],
        thrust=thr["thrust"], isp=thr["isp"], power=thr["power"], mass=m0,
        from_km=from_alt, to_km=to_alt, dt=dt,
        dv_raise=ctl.dv_raise, dv_disp=ctl.dv_disp,
        dv_disp_needed=dv_disp_needed,
        prop_raise=prop_raise_eq, prop_disp=prop_disp_needed,
        prop_disp_used=prop_disp_used,
        prop_raise_used=prop_raise_used, prop_total_used=prop_total_used,
        disp_overspend_pct=disp_overspend_pct,
        prop_total=total_needed, budget=prop_budget,
        prop_pct=total_needed / m0 * 100.0,
        policy=policy, orbits=orbits,
        dwell_days=(ctl.dwell_end or 0.0) / 86400.0,
        dry_mass=dry_mass, mass_after_raise=m_after,
        final_alt=a_km,
        final_e=e_r, final_rp=rp_r / 1e3 - RE / 1e3,
        final_ra=ra_r / 1e3 - RE / 1e3,
        disp_perigee=rp_end / 1e3 - RE / 1e3,
        disp_apogee=ra_end / 1e3 - RE / 1e3,
        reached=reached, disposed=disposed, flown=True,
        exhausted=ctl.exhausted, timed_out=ctl.timed_out,
        phase=ctl.phase, verdict=verdict,
        phase_times=list(ctl.phase_times),
        prop_at_dwell=ctl.prop_at_dwell,
        inc_from=inc_from, inc_to=inc_to, inc_reached=inc_end,
        dv_min=(combined_dv(r1, r2, di)["dv"] if di > 0.0
                else sum(hohmann_dv(r1, r2))),
        trace=ctl.trace,
        dv_plane=ctl.dv_plane,
        t_end_days=(ctl.phase_times[-1][0] / 86400.0 if ctl.phase_times else 0.0),
        log=log, budget_kg=prop_budget)


# ======================================================================
#  Reports
# ======================================================================
def print_report(results, mass, prop_budget, from_alt, to_alt, orbits,
                 inc_from=0.0, inc_to=0.0):
    print()
    print("=" * 104)
    print(f"LEO {from_alt:,.0f} km  ->  {to_alt:,.0f} km   |   "
          f"launch mass {mass:,.0f} kg = {mass - prop_budget:,.0f} kg dry + "
          f"{prop_budget:,.0f} kg propellant   |   dwell {orbits:.0f} orbits")
    print("=" * 104)
    print(f"{'thruster':13} | {'raise':^18} | {'disposal flown/needed':^25} | "
          f"{'total':^16} | {'orbit reached':^24} | verdict")
    print(f"{'':13} | {'dv m/s':>8} {'kg':>9} | {'dv m/s':>13} {'kg':>11} | "
          f"{'kg':>7} {'budget':>8} | {'rp x ra km':>24} |")
    print("-" * 140)
    for r in results:
        if not r.get("flown", True):
            # never simulated: show the raise requirement, dash everything that
            # depends on having actually arrived
            print(f"{r['key']:13} | {r['dv_raise']:8.1f} {r['prop_raise']:9.2f} | "
                  f"{'--':>8} {'--':>8} | {'--':>7} {r['budget']:8.1f} | "
                  f"{'not flown':>24} | {r['verdict'][:34]}")
            continue
        orb = (f"{r['final_rp']:,.0f} x {r['final_ra']:,.0f} e={r['final_e']:.3f}"
               if r["reached"] else "not reached")
        dv_disp = r.get("dv_disp", float("nan"))
        dv_need = r.get("dv_disp_needed", float("nan"))
        kg_used = r.get("prop_disp_used", float("nan"))
        kg_need = r["prop_disp"]
        print(f"{r['key']:13} | {r['dv_raise']:8.1f} {r['prop_raise']:9.2f} | "
              f"{dv_disp:6.1f}/{dv_need:6.1f} {kg_used:5.2f}/{kg_need:5.2f} | "
              f"{r['prop_total']:7.2f} {r['budget']:8.1f} | {orb:>24} | "
              f"{r['verdict'][:44]}")
    print("-" * 140)
    print(f"{'':13} want the two columns to agree: the left figure is what the "
          f"simulation flew, the right what the orbit needs")
    print(f"{'':13} {'mass at launch':>15} {'after the raise':>16} "
          f"{'dry, after disposal':>20}")
    for r in results:
        if not r.get("flown", True):
            continue
        after = r["mass"] - r.get("prop_raise_used", r["prop_raise"])
        dry = r["mass"] - r.get("prop_total_used", r["prop_total"])
        print(f"{r['key']:13} {r['mass']:15,.1f} {after:16,.1f} {dry:20,.1f}")
    print("-" * 104)
    npass = sum(1 for r in results if r["verdict"].startswith("PASS"))
    print(f"{npass} of {len(results)} thrusters can complete the mission "
          f"including disposal")

    r1, r2 = RE + from_alt * 1e3, RE + to_alt * 1e3
    di = abs(math.radians(inc_to) - math.radians(inc_from))
    ideal = sum(hohmann_dv(r1, r2))
    sim = [r["dv_raise"] for r in results if r["reached"]]

    if di > 0.0:
        # the closed-form minimum, and the three obvious ways of doing worse
        c = combined_dv(r1, r2, di)
        print()
        print(f"minimum delta-v for this mission  ({from_alt:,.0f} -> "
              f"{to_alt:,.0f} km, {math.degrees(di):.2f} deg of plane change)")
        print(f"  raise only, no plane change              "
              f"{ideal:9,.1f} m/s")
        print(f"  turn alone, at the target orbit          "
              f"{c['plane_at_target']:9,.1f} m/s   "
              f"(2 v sin(di/2) at {circular_velocity(r2):,.0f} m/s)")
        print(f"  raise, then turn (two separate missions) "
              f"{ideal + c['plane_at_target']:9,.1f} m/s")
        print(f"  all of the turn at apogee, one burn      "
              f"{c['all_at_apogee']:9,.1f} m/s")
        print(f"  all of the turn at perigee               "
              f"{c['all_at_perigee']:9,.1f} m/s")
        print(f"  BEST SPLIT  {math.degrees(c['di1']):5.2f} deg at perigee + "
              f"{math.degrees(c['di2']):5.2f} deg at apogee  "
              f"{c['dv']:9,.1f} m/s   <- the minimum")
        print(f"  (the best split beats doing it all at apogee by "
              f"{c['all_at_apogee'] - c['dv']:.1f} m/s, and doing the two "
              f"separately by {ideal + c['plane_at_target'] - c['dv']:,.0f} m/s)")
        if sim:
            extra = 100.0 * (min(sim) - c["dv"]) / c["dv"]
            print(f"  what the simulation flew                 "
                  f"{min(sim):9,.1f} m/s   ({extra:+.1f}% - finite burns, "
                  f"node-gated burns)")
    if sim and di == 0.0:
        # Which benchmark is fair depends on the engine.  A two-burn Hohmann
        # is the cheapest way to change orbit with impulses; a continuous
        # spiral cannot coast, and its cost is the drop in circular speed -
        # 4 593 m/s to GEO rather than 3 854.  Quoting only the Hohmann figure
        # made every electric thruster look 19 % worse than it is.
        spiral = abs(circular_velocity(r1) - circular_velocity(r2))
        print(f"ideal two-burn Hohmann raise : {ideal:,.1f} m/s "
              f"(the impulsive benchmark)")
        print(f"ideal continuous spiral      : {spiral:,.1f} m/s "
              f"(the low-thrust benchmark)")
        best_imp = [r["dv_raise"] for r in results
                    if r["reached"] and r["key"] in IMPULSIVE]
        best_lo = [r["dv_raise"] for r in results
                   if r["reached"] and r["key"] not in IMPULSIVE]
        if best_imp:
            print(f"best simulated biprop/solid  : {min(best_imp):,.1f} m/s "
                  f"({100.0*(min(best_imp)-ideal)/ideal:+.1f}% - finite burns)")
        if best_lo:
            print(f"best simulated electric      : {min(best_lo):,.1f} m/s "
                  f"({100.0*(min(best_lo)-spiral)/spiral:+.1f}% - that is how "
                  f"close a spiral gets to the ideal)")


def write_csv(path, results):
    cols = ["thruster", "family", "label", "thrust_N", "isp_s", "power_W",
            "mass_kg", "from_alt_km", "to_alt_km", "dv_raise_mps",
            "prop_raise_kg", "dwell_orbits", "dwell_days", "disposal",
            "dv_disposal_mps", "dv_disposal_needed_mps", "prop_disposal_kg",
            "prop_disposal_used_kg", "prop_raise_used_kg", "prop_total_kg",
            "prop_total_used_kg", "disposal_overspend_pct",
            "inc_from_deg", "inc_to_deg", "inc_reached_deg", "dv_plane_mps",
            "dv_min_mps", "prop_budget_kg", "prop_total_pct",
            # final_* is the orbit the RAISE produced (the arrival test);
            # disposal_* is where the mission left the satellite
            "final_alt_km", "final_e", "final_perigee_km", "final_apogee_km",
            "disposal_perigee_km", "disposal_apogee_km", "dry_mass_kg",
            "reached", "disposed", "flown", "verdict"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in results:
            w.writerow([
                r["key"], r["family"], r["label"], r["thrust"], r["isp"],
                r["power"], r["mass"], r["from_km"], r["to_km"],
                round(r["dv_raise"], 1), round(r["prop_raise"], 3),
                r["orbits"], round(r["dwell_days"], 4), r["policy"],
                round(r["dv_disp"], 1),
                round(r.get("dv_disp_needed", float("nan")), 1),
                round(r["prop_disp"], 3),
                round(r.get("prop_disp_used", float("nan")), 3),
                round(r.get("prop_raise_used", float("nan")), 3),
                round(r["prop_total"], 3),
                round(r.get("prop_total_used", float("nan")), 3),
                round(r.get("disp_overspend_pct", float("nan")), 1),
                round(r.get("inc_from", 0.0), 3),
                round(r.get("inc_to", 0.0), 3),
                round(r.get("inc_reached", float("nan")), 3),
                round(r.get("dv_plane", float("nan")), 1),
                round(r.get("dv_min", float("nan")), 1),
                round(r["budget"], 3),
                round(r["prop_pct"], 2), round(r["final_alt"], 1),
                round(r["final_e"], 5), round(r["final_rp"], 1),
                round(r["final_ra"], 1),
                round(r.get("disp_perigee", float("nan")), 1),
                round(r.get("disp_apogee", float("nan")), 1),
                round(r["dry_mass"], 1),
                r["reached"], r["disposed"], r.get("flown", True),
                r["verdict"]])


def plot_trajectory(res, from_alt, to_alt, path):
    """The picture a reader expects: the path, from above.

    Three panels, because one cannot carry it:
      (a) the trajectory in the inertial x-y plane, with Earth to scale and the
          start/target circles drawn - this is where "it went round Earth and
          came back down" becomes obvious
      (b) radius against time, with the mission phases shaded, so the raise,
          the dwell and the disposal are separable by eye
      (c) mass against time, which is the propellant story in one line
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    from matplotlib.lines import Line2D

    log = res["log"]
    r = np.asarray(log.r_BN_N)
    t_days = np.asarray(log.times()) * macros.NANO2SEC / 86400.0
    x, y = r[:, 0] / 1e3, r[:, 1] / 1e3
    rad = np.linalg.norm(r, axis=1) / 1e3

    fig = plt.figure(figsize=(13.5, 5.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.25, 1])

    # ---- (a) the path -------------------------------------------------
    ax = fig.add_subplot(gs[0, 0])
    ax.add_patch(Circle((0, 0), RE / 1e3, color="#1f77b4", zorder=1))
    refs = []
    for rad_km, label, col in (
            (RE / 1e3 + from_alt, f"start {from_alt:,.0f} km", "0.45"),
            (RE / 1e3 + to_alt, f"target {to_alt:,.0f} km", "#d62728")):
        ax.add_patch(Circle((0, 0), rad_km, fill=False, linestyle="--",
                            linewidth=1.0, color=col, zorder=2))
        refs.append(Line2D([], [], color=col, linestyle="--", lw=1.0,
                           label=label))

    # colour the path by phase so the burn arcs are distinguishable
    bounds = [p for _, p in res.get("phase_times", [])]
    times = [t for t, _ in res.get("phase_times", [])]
    if len(times) >= 2:
        times.append(t_days[-1] * 86400.0 if t_days.size else times[-1])
    palette = {"BURN1": "#2ca02c", "BURN2": "#2ca02c", "SPIRAL": "#2ca02c",
               "COAST": "#7f7f7f", "DWELL": "#9467bd", "DISPOSE": "#d62728",
               "DONE": "#d62728", "EXHAUSTED": "#d62728", "TIMEOUT": "#d62728"}
    if len(times) >= 2:
        for i, ph in enumerate(bounds):
            t0 = times[i] / 86400.0
            t1 = times[i + 1] / 86400.0
            m = (t_days >= t0) & (t_days <= t1)
            if m.sum() > 1:
                ax.plot(x[m], y[m], color=palette.get(ph, "0.3"), linewidth=1.4)
    else:
        ax.plot(x, y, color="#2ca02c", linewidth=1.4)

    ax.plot(x[0], y[0], "o", color="black", markersize=4, zorder=4)
    ax.plot(x[-1], y[-1], "s", color="black", markersize=4, zorder=4)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x [1000 km]", fontsize=8.5)
    ax.set_ylabel("y [1000 km]", fontsize=8.5)
    ax.set_title(f"path seen from above: {res['key']}", fontsize=10)
    ax.legend(handles=[Line2D([], [], color=palette["BURN1"], lw=1.6, label="thrusting"),
                       Line2D([], [], color=palette["COAST"], lw=1.6, label="coast / dwell"),
                       Line2D([], [], color=palette["DWELL"], lw=1.6, label="dwell"),
                       Line2D([], [], color=palette["DISPOSE"], lw=1.6, label="disposal"),
                       Line2D([], [], marker="o", color="black", lw=0, label="start"),
                       Line2D([], [], marker="s", color="black", lw=0, label="end")]
                      + refs,
              fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.20),
              ncol=4, frameon=False, handlelength=1.4, columnspacing=1.1,
              labelspacing=0.2)
    ax.grid(alpha=0.3, linewidth=0.5)

    # ---- (b) radius against time, phases shaded -----------------------
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(t_days, rad - RE / 1e3, color="#1f77b4", linewidth=1.3)
    ax2.axhline(to_alt, color="#d62728", linestyle="--", linewidth=1.0,
                label=f"target {to_alt:,.0f} km")
    # headroom so the phase names sit inside the axes instead of on the axis
    lo, hi = ax2.get_ylim()
    ax2.set_ylim(lo, hi + 0.22 * (hi - lo))
    top = hi + 0.14 * (hi - lo)
    for i, (t0, ph) in enumerate(res.get("phase_times", [])):
        t0d = t0 / 86400.0
        t1d = (res["phase_times"][i + 1][0] / 86400.0
               if i + 1 < len(res["phase_times"]) else t_days[-1])
        if t1d <= t0d:
            continue
        ax2.axvspan(t0d, t1d, alpha=0.13, color=palette.get(ph, "0.5"))
        mid = 0.5 * (t0d + t1d)
        if t1d - t0d < 0.06 * (t_days[-1] or 1.0):
            # too narrow for a word: mark it with a tick above instead
            ax2.annotate(ph, xy=(mid, hi), xytext=(mid, top), fontsize=6.5,
                         ha="center", va="bottom", color="0.35", rotation=90)
        else:
            ax2.text(mid, top, ph, fontsize=7, ha="center", va="bottom",
                     color="0.30")
    ax2.set_xlabel("time [days]", fontsize=8.5)
    ax2.set_ylabel("geocentric altitude [km]", fontsize=8.5)
    ax2.set_title("altitude, with mission phases", fontsize=10)
    ax2.legend(fontsize=7.5)
    ax2.grid(alpha=0.3, linewidth=0.5)

    # ---- (c) mass against time ----------------------------------------
    # Plot the three states the simulation actually knows: launch, end of the
    # raise, end of disposal.  Nothing in between is invented.
    ax3 = fig.add_subplot(gs[0, 2])
    if res.get("flown", True):
        m0 = res["mass"]
        p_raise = res.get("prop_raise_used", res["prop_raise"])
        p_total = res.get("prop_total_used", res["prop_total"])
        t_raise_days = t_days[-1] if t_days.size else 0.0
        for tmark, ph in res.get("phase_times", []):
            if ph == "DWELL":
                t_raise_days = tmark / 86400.0
                break
        # Only the three states the simulation knows are plotted; a smooth
        # curve between them would be an invention (a linear-in-time guess made
        # the graveyard look like a 139 kg burn once).
        t_last = t_days[-1] if t_days.size else 0.0
        ax3.plot([0.0, t_raise_days], [m0, m0 - p_raise], color="#2ca02c",
                 linewidth=1.4)
        ax3.plot([t_raise_days, t_last], [m0 - p_raise, m0 - p_total],
                 color="#d62728", linewidth=1.4)
        ax3.plot([0.0, t_raise_days, t_last], [m0, m0 - p_raise, m0 - p_total],
                 "o", color="black", markersize=3.5, zorder=4)
        ax3.axhline(m0 - p_total, color="0.5", linestyle=":", linewidth=1.0,
                    label=f"after disposal {m0 - p_total:,.0f} kg")
        ax3.set_title(f"mass: {p_raise:,.0f} kg to raise, "
                      f"{p_total - p_raise:,.0f} kg to dispose", fontsize=10)
        ax3.annotate(f"{m0:,.0f} kg at launch", xy=(0.0, m0), xytext=(3, -9),
                     textcoords="offset points", fontsize=7, color="0.25")

    ax3.set_xlabel("time [days]", fontsize=8.5)
    ax3.set_ylabel("spacecraft mass [kg]", fontsize=8.5)
    ax3.legend(fontsize=7.5)
    ax3.grid(alpha=0.3, linewidth=0.5)

    fig.tight_layout()
    fig.savefig(path, dpi=135)
    plt.close(fig)
    return path


def plot(results, from_alt, to_alt, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    keys = [r["key"] for r in results]
    x = np.arange(len(keys))

    ax[0].bar(x, [r["prop_raise"] for r in results], label="raising the orbit")
    ax[0].bar(x, [r["prop_disp"] for r in results], bottom=[r["prop_raise"] for r in results],
              label="disposal")
    budget = results[0]["budget"] if results else 0
    ax[0].axhline(budget, color="crimson", linestyle="--", linewidth=1.3,
                  label=f"budget {budget:.0f} kg")
    ax[0].set_xticks(x)
    ax[0].set_xticklabels(keys, rotation=45, ha="right", fontsize=8)
    ax[0].set_ylabel("propellant [kg]")
    ax[0].set_title(f"LEO {from_alt:,.0f} -> {to_alt:,.0f} km: fuel for the raise "
                    f"and for disposal", fontsize=10)
    ax[0].legend(fontsize=8)
    ax[0].grid(True, axis="y", alpha=0.3)

    ax[1].bar(x, [r["dv_raise"] for r in results], label="raise")
    ax[1].bar(x, [r.get("dv_disp_needed", r["dv_disp"]) for r in results],
              bottom=[r["dv_raise"] for r in results], label="disposal")
    # mark the ones that were never flown (failed the cheap pre-check) so a
    # missing raise bar is not read as "the raise is free"
    for i, r in enumerate(results):
        if not r["reached"]:
            ax[0].axvspan(i - 0.4, i + 0.4, color="0.85", alpha=0.5, zorder=0)
            ax[1].axvspan(i - 0.4, i + 0.4, color="0.85", alpha=0.5, zorder=0)
    ax[1].set_xticks(x)
    ax[1].set_xticklabels(keys, rotation=45, ha="right", fontsize=8)
    ax[1].set_ylabel("delta-v [m/s]")
    ax[1].set_title("The same mission in delta-v", fontsize=10)
    ax[1].legend(fontsize=8)
    ax[1].grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print(f"figure saved -> {path}")


# ======================================================================
def main():
    ap = argparse.ArgumentParser(
        description="Raise a satellite from one circular orbit to another, "
                    "dwell there, then dispose of it.")
    ap.add_argument("--from-alt", type=float, default=400.0,
                    help="starting circular altitude, km (default 400)")
    ap.add_argument("--to-alt", type=float, default=1100.0,
                    help="target circular altitude, km (default 1100 = MEO)")
    ap.add_argument("--mass", type=float, default=1000.0,
                    help="launch mass, kg (default 1000)")
    ap.add_argument("--only", nargs="*", default=None,
                    help="thruster keys, from: " + ", ".join(sorted(THRUSTERS)))
    ap.add_argument("--prop-frac", type=float, default=0.20,
                    help="propellant budget as a fraction of launch mass "
                         "(default 0.20 = 20%%)")
    ap.add_argument("--prop-kg", type=float, default=None,
                    help="propellant budget in kg (overrides --prop-frac)")
    ap.add_argument("--inc-from", type=float, default=0.0,
                    help="starting inclination, deg (default 0 = equatorial)")
    ap.add_argument("--inc-to", type=float, default=None,
                    help="target inclination, deg. Default: same as --inc-from, "
                         "i.e. no plane change. 28.5 -> 0 is a Cape Canaveral "
                         "launch to GEO; 0 -> 28.5 is the same mission flown "
                         "backwards and costs the same")
    ap.add_argument("--orbits", type=float, default=3.0,
                    help="revolutions to fly in the final orbit before "
                         "disposal (default 3)")
    ap.add_argument("--disposal", default="auto",
                    choices=["auto", "deorbit", "graveyard", "none"],
                    help="auto: deorbit below 2000 km, graveyard above "
                         "(default auto)")
    ap.add_argument("--max-days", type=float, default=400.0,
                    help="give up after this long (default 400). There is no "
                         "104-day limit any more: longer missions are flown in "
                         "30-day segments with the state carried across")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--outdir", default=None,
                    help="output root; the run gets its own named subfolder here")
    ap.add_argument("--viz", metavar="FILE.bin", nargs="?", const="orbit_raise.bin",
                    help="write Vizard playback data for ONE thruster")
    ap.add_argument("--viz-thruster", default=None,
                    help="which thruster the --viz file should show")
    ap.add_argument("--viz-camera", default="earth",
                    choices=["earth", "spacecraft", "none"])
    a = ap.parse_args()

    if a.inc_to is None:
        a.inc_to = a.inc_from
    di_deg = abs(a.inc_to - a.inc_from)

    keys = a.only if a.only else DEFAULT_KEYS
    bad = [k for k in keys if k not in THRUSTERS]
    if bad:
        sys.exit(f"unknown thruster(s): {', '.join(bad)}\nchoose from: "
                 + ", ".join(sorted(THRUSTERS)))

    budget = a.prop_kg if a.prop_kg else a.prop_frac * a.mass

    # mass here is the WHOLE spacecraft: dry structure + propellant.  The two
    # are coupled, so an impossible pair has to be rejected rather than
    # producing a negative dry mass somewhere downstream.
    if budget >= a.mass:
        sys.exit(f"--mass {a.mass:g} kg is the TOTAL spacecraft mass, so it "
                 f"cannot contain {budget:g} kg of propellant.\n"
                 f"The dry mass (structure + payload + engines) must stay "
                 f"positive.")
    dry = a.mass - budget
    if budget / a.mass > 0.60:
        print(f"WARNING: {budget/a.mass*100:.0f}% of the launch mass is "
              f"propellant, leaving only {dry:.0f} kg of dry mass.\n"
              f"         Real spacecraft rarely exceed ~50-60% "
              f"(GEO comsats sit near 50%).\n")
    print(f"mass        {a.mass:,.0f} kg total = {dry:,.0f} kg dry + "
          f"{budget:,.0f} kg propellant")
    if di_deg > 0.0:
        print(f"plane       {a.inc_from:.2f} deg -> {a.inc_to:.2f} deg "
              f"(a {di_deg:.2f} deg turn, included in every dv below)")

    # --viz-thruster used to be silently ignored unless --viz was also given,
    # so asking for "the Vizard file for biprop" quietly ran the normal
    # comparison instead.  Naming the thruster is enough to mean "make the file".
    if a.viz_thruster and not a.viz:
        a.viz = "orbit_raise.bin"

    if a.viz:
        key = a.viz_thruster or (keys[0] if keys else "biprop")
        if key not in THRUSTERS:
            sys.exit(f"unknown --viz-thruster '{key}'")
        run_dir = run_utils.resolve_outdir(
            a.outdir, "Orbit raise",
            f"viz - {a.from_alt:.0f} to {a.to_alt:.0f} km - {key}")
        run_utils.write_run_info(run_dir, __file__, sys.argv)
        name = a.viz if a.viz.endswith(".bin") else a.viz + ".bin"
        out_bin = os.path.join(run_dir, os.path.basename(name))
        cam = {"none": None, "spacecraft": "orbitRaiser"}.get(a.viz_camera,
                                                             a.viz_camera)
        print(f"building Vizard playback data: {a.from_alt:.0f} -> "
              f"{a.to_alt:.0f} km with {key} ...")
        res = fly(key, a.mass, a.from_alt, a.to_alt, budget, orbits=a.orbits,
                  max_days=a.max_days, disposal=a.disposal, viz_file=out_bin,
                  viz_camera=cam)
        print(f"  raise  : {res['dv_raise']:.1f} m/s, "
              f"{res['prop_raise']:.1f} kg of propellant")
        print(f"  dwell  : {res['dwell_days']*24:.2f} h "
              f"({a.orbits:.0f} orbits)")
        print(f"  disposal ({res['policy']}): "
              f"{res.get('dv_disp_needed', float('nan')):.1f} m/s needed, "
              f"{res['prop_disp']:.1f} kg")
        print(f"  verdict: {res['verdict']}")
        print()
        print(run_utils.vizard_hint(out_bin))
        print("(the whole mission is in one file: raise, dwell, disposal)")
        return

    run_dir = run_utils.resolve_outdir(
        a.outdir, "Orbit raise",
        f"{a.from_alt:.0f} to {a.to_alt:.0f} km - {a.mass:.0f} kg")
    run_utils.write_run_info(run_dir, __file__, sys.argv)
    print(f"output folder: {run_dir}")

    results = []
    for key in keys:
        pre = prematch(key, a.mass, a.from_alt, a.to_alt, budget,
                       disposal=a.disposal, orbits=a.orbits,
                       di=math.radians(di_deg))
        if pre["prop_raise"] > budget:
            # no point simulating: it cannot even fill the transfer
            thr = THRUSTERS[key]
            msg = (f"FAIL: raising alone needs {pre['prop_raise']:.1f} kg, "
                   f"more than the {budget:.1f} kg budget")
            print(f"{key:13} {msg}")
            results.append(dict(
                key=key, family=thr["family"], label=thr["label"],
                thrust=thr["thrust"], isp=thr["isp"], power=thr["power"],
                mass=a.mass, from_km=a.from_alt, to_km=a.to_alt, dt=0.0,
                dv_raise=pre["dv_raise"], dv_disp=float("nan"),
                dv_disp_needed=float("nan"),
                prop_raise=pre["prop_raise"], prop_disp=float("nan"),
                prop_disp_used=0.0, prop_total=pre["prop_raise"],
                budget=budget, prop_pct=pre["prop_raise"] / a.mass * 100.0,
                policy=pre["policy"], orbits=a.orbits, dwell_days=0.0,
                final_alt=float("nan"), final_e=float("nan"),
                final_rp=float("nan"), final_ra=float("nan"),
                disp_perigee=float("nan"), disp_apogee=float("nan"),
                dry_mass=a.mass - pre["prop_raise"],
                mass_after_raise=a.mass - pre["prop_raise"],
                reached=False, disposed=False, flown=False,
                exhausted=False, timed_out=False, phase="NOT_FLOWN",
                verdict=msg))
            continue

        print(f"flying {key} ...", end=" ", flush=True)
        res = fly(key, a.mass, a.from_alt, a.to_alt, budget, orbits=a.orbits,
                  max_days=a.max_days, disposal=a.disposal,
                  inc_from=a.inc_from, inc_to=a.inc_to)
        print(res["verdict"][:60])
        results.append(res)

    print_report(results, a.mass, budget, a.from_alt, a.to_alt, a.orbits,
                 inc_from=a.inc_from, inc_to=a.inc_to)

    path = os.path.join(run_dir, "metrics.csv")
    write_csv(path, results)
    print(f"\nmetrics  -> {path}")
    if a.plot:
        plot(results, a.from_alt, a.to_alt,
             os.path.join(run_dir,
                          f"orbit_raise_{a.from_alt:.0f}_{a.to_alt:.0f}.png"))
        # one trajectory figure per thruster that was actually flown
        for res in results:
            if not res.get("flown", True):
                continue
            plot_trajectory(
                res, a.from_alt, a.to_alt,
                os.path.join(run_dir,
                             f"trajectory_{a.from_alt:.0f}_{a.to_alt:.0f}"
                             f"_{res['key']}.png"))


if __name__ == "__main__":
    main()
