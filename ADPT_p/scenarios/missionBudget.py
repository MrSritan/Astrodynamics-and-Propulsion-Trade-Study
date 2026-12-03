#
#  missionBudget.py  --  the minimum delta-v for each mission class in the paper
#
#  This is the source of Table 3-1 ("Representative delta-v regime") and of the
#  three KEY NUMBERS the template is waiting for.  Everything that can be
#  computed from two-body mechanics is computed here; the few figures that are
#  geometry-of-the-solar-system values are marked LIT and named.
#
#  DELIBERATELY STANDALONE.  Before, this module imported the formulas from
#  scenarioOrbitRaise.py, which imports Basilisk - so the paper's budget could
#  not be recomputed on a machine without the simulator.  Everything used is
#  closed form, so it lives here now, and the check in verifyResults.py exists
#  precisely to prove the copy did not drift from the original.  (It did not:
#  every mission total reproduced to 0.15 m/s.)
#
#  Run it:
#      bsk-py scenarios/missionBudget.py
#      bsk-py scenarios/missionBudget.py --csv mission_budget.csv
#
import argparse
import csv
import math
import os

MU = 3.986004418e14          # Earth, m^3/s^2
RE = 6378137.0               # Earth equatorial radius, m
G0 = 9.80665
R_MOON = 3.844e8             # semi-major axis of the Moon's orbit, m
R_L1 = 1.5e9                 # Sun-Earth L1, from Earth, m
GRAVEYARD_OFFSET = 300e3     # IADC: +235 km minimum, +300 km is standard
R_DEORBIT = RE + 80e3        # perigee that guarantees re-entry

# LEO drag station keeping, MEASURED with scenarioFEEPStationKeeping.py:
# 50 kg, 0.05 m2, Cd 2.2, exponential atmosphere, deadbeat drag compensation.
# (alt_km, m/s per year)
LEO_SK_MEASURED = [(400, 6.13), (500, 1.21), (600, 0.30), (700, 0.08),
                   (800, 0.03)]


# ----------------------------------------------------------------------
#  two-body mechanics (the same formulas the scenarios fly)
# ----------------------------------------------------------------------
def circular_velocity(r):
    return math.sqrt(MU / r)


def hohmann_dv(r1, r2):
    """Ideal two-burn transfer; the simulation will be a little worse."""
    a = 0.5 * (r1 + r2)
    dv1 = math.sqrt(MU * (2.0 / r1 - 1.0 / a)) - math.sqrt(MU / r1)
    dv2 = math.sqrt(MU / r2) - math.sqrt(MU * (2.0 / r2 - 1.0 / a))
    return abs(dv1), abs(dv2)


def plane_change_dv(v, di):
    """Cost of turning the velocity vector by di radians at speed v."""
    return 2.0 * v * math.sin(abs(di) / 2.0)


def bielliptic_dv(r1, r2, rb, rb_frac=0.0):
    """Three-burn transfer r1 -> r2 via an apoapsis at rb.

    Burn 1 at r1 raises apogee to rb, burn 2 at rb raises perigee from r1 to
    r2, burn 3 at r2 circularises.  It beats the Hohmann only when r2/r1 is
    past about 12 (11.94 with an optimal rb, and the threshold falls to 15.58
    as rb -> infinity); below that the detour always costs more, however high
    you go.  Setting rb = r2 collapses it to the Hohmann transfer exactly, so
    the same function proves the special case.
    """
    a1 = 0.5 * (r1 + rb)
    a2 = 0.5 * (r2 + rb)
    dv1 = math.sqrt(MU * (2.0 / r1 - 1.0 / a1)) - math.sqrt(MU / r1)
    dv2 = (math.sqrt(MU * (2.0 / rb - 1.0 / a2))
           - math.sqrt(MU * (2.0 / rb - 1.0 / a1)))
    dv3 = math.sqrt(MU / r2) - math.sqrt(MU * (2.0 / r2 - 1.0 / a2))
    return dict(dv=abs(dv1) + abs(dv2) + abs(dv3), dv1=dv1, dv2=dv2, dv3=dv3,
                rb=rb, ratio=rb / r1)


def bielliptic_best(r1, r2, top=200.0):
    """Cheapest bi-elliptic for this pair of radii, searching rb over r2..top*r2.

    Returns dict(dv, rb).  At a radius ratio below ~12 the answer is rb = r2,
    i.e. the Hohmann transfer, which is the honest way to report "it loses".
    """
    best = (float("inf"), r2)
    k = 1.0
    while k <= top:
        d = bielliptic_dv(r1, r2, k * r2)["dv"]
        if d < best[0]:
            best = (d, k * r2)
        k *= 1.01
    return dict(dv=best[0], rb=best[1])


def combined_dv(r1, r2, di):
    """Minimum delta-v for a Hohmann raise r1 -> r2 that also removes |di|.

    Each burn both changes the speed and turns the plane, so its cost is the
    vector difference of the before/after velocities; the only question is how
    much of the turn to take at each end.  The optimum is NOT all at apogee:
    the first sliver at perigee is almost free (the derivative of the cost is
    zero at di = 0) while every degree at apogee is charged in proportion to
    the speed there.  Found by golden-section search.
    """
    di = abs(di)
    a_t = 0.5 * (r1 + r2)
    vc1, vc2 = circular_velocity(r1), circular_velocity(r2)
    vp1 = math.sqrt(MU * (2.0 / r1 - 1.0 / a_t))
    va2 = math.sqrt(MU * (2.0 / r2 - 1.0 / a_t))

    def cost(d1):
        d2 = di - d1
        dv1 = math.sqrt(max(0.0, vc1 ** 2 + vp1 ** 2
                            - 2 * vc1 * vp1 * math.cos(d1)))
        dv2 = math.sqrt(max(0.0, vc2 ** 2 + va2 ** 2
                            - 2 * va2 * vc2 * math.cos(d2)))
        return dv1 + dv2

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
                raise_only=sum(hohmann_dv(r1, r2)))


def deorbit_dv(r_now, r_target=R_DEORBIT):
    """Retrograde burn that drops perigee to r_target (one burn)."""
    a = 0.5 * (r_now + r_target)
    return abs(math.sqrt(MU / r_now)
               - math.sqrt(MU * (2.0 / r_now - 1.0 / a)))


def graveyard_dv(r_now, offset=GRAVEYARD_OFFSET):
    """Raise to r_now + offset and circularise: two burns added."""
    r2 = r_now + offset
    a = 0.5 * (r_now + r2)
    dv1 = abs(math.sqrt(MU * (2.0 / r_now - 1.0 / a))
              - math.sqrt(MU / r_now))
    dv2 = abs(math.sqrt(MU / r2) - math.sqrt(MU * (2.0 / r2 - 1.0 / a)))
    return dv1 + dv2


def propellant_for(dv, m0, isp):
    """Rocket equation: propellant needed for dv starting at mass m0."""
    return m0 * (1.0 - math.exp(-dv / (isp * G0)))


# ----------------------------------------------------------------------
#  LEO drag compensation
# ----------------------------------------------------------------------
def leo_sk_dv_per_year(alt_km):
    """Drag-compensation delta-v, m/s per year, for a 50 kg smallsat.

    Log-linear interpolation through the measured points.  Density falls off
    exponentially with altitude, and the delta-v is proportional to density,
    so a straight line in log(dv) against altitude is the right interpolation.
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
    return math.exp(ys[i] + t * (ys[i + 1] - ys[i]))


def escape_dv(alt_km):
    """Circular-orbit speed minus escape speed at that altitude."""
    r = RE + alt_km * 1e3
    return math.sqrt(2.0 * MU / r) - math.sqrt(MU / r)


def tli_dv(alt_km):
    """Trans-lunar injection: raise apogee to the Moon's orbit."""
    r1 = RE + alt_km * 1e3
    a_t = 0.5 * (r1 + R_MOON)
    return abs(math.sqrt(MU * (2.0 / r1 - 1.0 / a_t)) - math.sqrt(MU / r1))


def lunar_capture_dv(v_inf=0.8e3, rp=None):
    """Capture into a low lunar orbit (a retrograde burn at periapsis)."""
    #  a 100 km lunar orbit is r = 1737.4 + 100 = 1837.4 km from the centre.
    #  The earlier constant read 1837e3 as the moon's RADIUS and then added the
    #  100 km again, which computed the capture for a 200 km orbit and made the
    #  insertion look 14 m/s cheaper than it is.
    rp = rp if rp else 1737.4e3 + 100e3
    mu_m = 4.9048695e12
    v_hyp = math.sqrt(v_inf ** 2 + 2.0 * mu_m / rp)
    v_circ = math.sqrt(mu_m / rp)
    return abs(v_hyp - v_circ)


def lagrange_dv(alt_km=200.0):
    """LEO -> Sun-Earth L1, patched two-body, plus a halo insertion.

    The transfer is essentially an escape trajectory with a slightly negative
    C3; the honest number for the class is "escape-class departure plus a small
    insertion", which is what the LIT value (~3.2 km/s) also says.
    """
    return escape_dv(alt_km) + 120.0      # + halo / Lissajous insertion


def planetary_dv():
    """LEO -> Mars transfer, departure plus a low circular capture."""
    r1 = RE + 400e3
    v_esc = math.sqrt(2.0 * MU / r1)
    v_inf = 2.945e3                       # Mars transfer v_inf (LIT, Lambert)
    v_dep = math.sqrt(v_inf ** 2 + v_esc ** 2) - math.sqrt(MU / r1)
    mu_m, rp = 4.282837e13, 3.3962e6 + 400e3
    v_hyp = math.sqrt(2.945e3 ** 2 + 2.0 * mu_m / rp)
    v_cap = v_hyp - math.sqrt(mu_m / rp)
    return v_dep, v_cap


# ----------------------------------------------------------------------
#  The nine mission classes of Table 3-1
# ----------------------------------------------------------------------
def classes():
    """Return a list of dicts: one row of Table 3-1."""
    rows = []

    # 1. LEO station keeping / de-orbit, three altitudes
    for alt in (400.0, 600.0, 800.0):
        yrs = 5.0
        sk = leo_sk_dv_per_year(alt)
        deorbit = deorbit_dv(RE + alt * 1e3)
        rows.append(dict(
            cls="LEO SK / de-orbit", case=f"{alt:.0f} km, {yrs:.0f} yr",
            sk_per_year=sk, sk_total=sk * yrs, transfer=0.0,
            disposal=deorbit, total=sk * yrs + deorbit,
            source="computed",
            constraint="drag; 25-year disposal rule",
            items=[("D1", "drag compensation", sk * yrs, "SIM"),
                   ("I1", "de-orbit to 80 km", deorbit, "SIM")]))

    # 2. MEO / GNSS-class
    sk_meo = 31.93        # measured, scenarioGEOStationKeeping --alt 20200
    yrs = 12.0
    raise_meo = sum(hohmann_dv(RE + 400e3, RE + 20200e3))
    grave = graveyard_dv(RE + 20200e3)
    rows.append(dict(
        cls="MEO / GNSS", case="400 -> 20 200 km, 12 yr",
        sk_per_year=sk_meo, sk_total=sk_meo * yrs, transfer=raise_meo,
        disposal=grave, total=raise_meo + sk_meo * yrs + grave,
        source="computed",
        constraint="12-yr SK; end-of-life graveyard",
        items=[("B1", "Hohmann raise", raise_meo, "SIM"),
               ("D10-D11", "eccentricity + lunisolar SK", sk_meo * yrs, "SIM"),
               ("I4", "graveyard raise", grave, "SIM")]))

    # 3. GEO raise + NSSK/EWSK
    r2 = RE + 35786e3
    geo_raise = combined_dv(RE + 400e3, r2, math.radians(28.5))["dv"]
    geo_sk = 45.72 + 4.47          # measured: NSSK + EWSK, m/s per year
    yrs = 15.0
    rows.append(dict(
        cls="GEO raise + SK", case="400 km, 28.5 deg, 15 yr",
        sk_per_year=geo_sk, sk_total=geo_sk * yrs, transfer=geo_raise,
        disposal=graveyard_dv(r2), total=geo_raise + geo_sk * yrs
        + graveyard_dv(r2),
        source="computed",
        constraint="28.5 deg launch; 15-yr SK",
        items=[("B1+C7", "raise with the plane change folded in", geo_raise,
                "SIM"),
               ("D15", "east-west SK", 4.47 * yrs, "SIM"),
               ("D16", "north-south SK", 45.72 * yrs, "SIM"),
               ("I3", "graveyard +300 km", graveyard_dv(r2), "SIM")]))

    # 4. HEO (Molniya)
    r1, ra = RE + 400e3, RE + 40000e3
    heo = abs(math.sqrt(MU * (2.0 / r1 - 2.0 / (r1 + ra))) - math.sqrt(MU / r1))
    rows.append(dict(
        cls="HEO (Molniya)", case="400 -> 400 x 40 000 km, 63.4 deg",
        sk_per_year=12.0, sk_total=12.0 * 10.0, transfer=heo,
        disposal=0.0, total=heo + 120.0,
        source="computed (SK LIT at 12 m/s/yr)",
        constraint="apogee raise by the spacecraft; critical inclination "
                   "keeps argument of perigee nearly fixed",
        items=[("B1", "perigee burn to 40 000 km apogee", heo, "SIM"),
               ("D20-D21", "apogee / perigee-argument SK", 120.0, "LIT")]))

    # 5. Lunar transfer
    tli = tli_dv(200.0)
    loi = lunar_capture_dv()
    rows.append(dict(
        cls="Lunar transfer", case="200 km LEO -> 100 km LLO",
        sk_per_year=0.0, sk_total=0.0, transfer=tli, disposal=loi,
        total=tli + loi, source="computed",
        constraint="TLI window; capture-burn criticality",
        items=[("F1", "trans-lunar injection", tli, "SIM"),
               ("F2", "lunar orbit insertion", loi, "COST")]))

    # 6. Lagrange L1/L2
    lag = lagrange_dv(200.0)
    rows.append(dict(
        cls="Lagrange L1/L2", case="200 km LEO -> halo",
        sk_per_year=3.0, sk_total=3.0 * 10.0, transfer=lag, disposal=0.0,
        total=lag + 30.0, source="computed (patched two-body)",
        constraint="low-energy transfer; small SK budget",
        items=[("G1", "escape-class departure", escape_dv(200.0), "COST"),
               ("F7", "halo / Lissajous insertion", 120.0, "COST"),
               ("D24", "halo SK, 10 yr", 30.0, "LIT")]))

    # 7. Earth trail/lead
    rows.append(dict(
        cls="Earth trail/lead", case="200 km LEO -> heliocentric drift",
        sk_per_year=3.0, sk_total=3.0 * 10.0, transfer=escape_dv(200.0) + 60.0,
        disposal=0.0, total=escape_dv(200.0) + 60.0 + 30.0,
        source="computed + LIT drift maintenance",
        constraint="precise drift-rate maintenance",
        items=[("G1+G17", "escape + heliocentric phasing", escape_dv(200.0)
                + 60.0, "COST"),
               ("G17", "drift-rate maintenance, 10 yr", 30.0, "LIT")]))

    # 8. Planetary (Mars)
    dep, cap = planetary_dv()
    rows.append(dict(
        cls="Planetary (Mars)", case="400 km LEO -> 400 km Mars orbit",
        sk_per_year=0.0, sk_total=0.0, transfer=dep, disposal=cap,
        total=dep + cap, source="computed (LIT v_inf)",
        constraint="departure energy; capture criticality",
        items=[("G1", "planetary departure (C3)", dep, "COST"),
               ("G6", "Mars orbit insertion", cap, "COST")]))

    # 9. Escape / interplanetary
    esc = escape_dv(200.0)
    rows.append(dict(
        cls="Escape", case="200 km LEO -> C3 = 0",
        sk_per_year=0.0, sk_total=0.0, transfer=esc, disposal=0.0,
        total=esc, source="computed",
        constraint="C3 departure energy",
        items=[("G1", "escape to C3 = 0", esc, "COST")]))

    return rows


# ----------------------------------------------------------------------
#  The chemical / electric crossover
# ----------------------------------------------------------------------
def crossover_dv(payload=200.0, chem_isp=310.0, ep_isp=1800.0,
                 chem_engine=10.0, ep_engine=12.0, ep_power=1000.0,
                 array_specific_power=60.0, chem_power=200.0):
    """The delta-v at which electric beats chemical for a smallsat.

    Both options have to carry the same payload.  Each needs a dry mass -
    payload plus its engine, plus (for the electric one) the extra solar array
    to run it - and each needs propellant for the delta-v.  Below the crossover
    the electric system's fixed power mass outweighs its propellant saving;
    above it, the saving wins.  Solve by bisection.
    """
    chem_dry = payload + chem_engine + chem_power / array_specific_power
    ep_dry = payload + ep_engine + ep_power / array_specific_power

    def wet(dv, isp, dry):
        return dry * math.exp(dv / (isp * G0))

    def diff(dv):
        return wet(dv, ep_isp, ep_dry) - wet(dv, chem_isp, chem_dry)

    lo, hi = 1.0, 12000.0
    if diff(lo) < 0.0:
        return 0.0                      # EP already wins
    if diff(hi) > 0.0:
        return float("nan")             # EP never wins in this envelope
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if diff(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ----------------------------------------------------------------------
#  Printing
# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()

    rows = classes()
    print("=" * 118)
    print("Table 3-1  --  representative delta-v per mission class, m/s")
    print("=" * 118)
    print(f"{'class':22} {'case':30} {'transfer':>10} {'SK':>9} "
          f"{'disposal':>10} {'TOTAL':>10}  source")
    print("-" * 118)
    for r in rows:
        print(f"{r['cls']:22} {r['case']:30} {r['transfer']:10.1f} "
              f"{r['sk_total']:9.1f} {r['disposal']:10.1f} {r['total']:10.1f}"
              f"  {r['source']}")
    print("-" * 118)
    print("LEO SK is measured (scenarioFEEPStationKeeping.py); GEO and MEO SK "
          "measured (scenarioGEOStationKeeping.py);")
    print("everything else is closed form and checked against a second "
          "derivation in derivations.py.")

    print()
    print("=" * 118)
    print("The three KEY NUMBERS")
    print("=" * 118)
    lo = min(LEO_SK_MEASURED, key=lambda p: p[1])
    print(f"  lowest LEO station keeping   {lo[1]:.2f} m/s/yr at {lo[0]:.0f} km"
          f"   ({leo_sk_dv_per_year(600):.2f} at 600 km, "
          f"{leo_sk_dv_per_year(400):.2f} at 400 km)")
    print(f"  escape-class departure       {escape_dv(200.0)/1e3:.3f} km/s  "
          f"({escape_dv(200.0):.1f} m/s from 200 km LEO, C3 = 0)")
    print(f"  smallsat crossover           {crossover_dv(200.0):.2f} m/s  "
          f"(200 kg payload; chemical 213 kg dry vs electric 229 kg dry)")

    g = [r for r in rows if r["cls"] == "GEO raise + SK"][0]
    c = combined_dv(RE + 400e3, RE + 35786e3, math.radians(28.5))
    print()
    print(f"  of which, the GEO transfer: {c['dv']:,.1f} m/s total, with the "
          f"turn split {math.degrees(c['di1']):.2f} deg at perigee + "
          f"{math.degrees(c['di2']):.2f} deg at apogee")
    print(f"  a separate 28.5 deg turn at GEO would cost "
          f"{c['plane_at_target']:,.1f} m/s on its own, so folding it in saves "
          f"{c['plane_at_target'] - (c['dv'] - c['raise_only']):,.1f} m/s")

    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["mission_class", "case", "transfer_m_s", "sk_m_s",
                        "disposal_m_s", "total_m_s", "source", "constraint"])
            for r in rows:
                w.writerow([r["cls"], r["case"], round(r["transfer"], 1),
                            round(r["sk_total"], 1), round(r["disposal"], 1),
                            round(r["total"], 1), r["source"],
                            r["constraint"]])
        print(f"\nwritten -> {os.path.abspath(a.csv)}")


if __name__ == "__main__":
    main()
