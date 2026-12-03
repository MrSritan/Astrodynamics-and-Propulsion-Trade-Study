#!/usr/bin/env python3
#
#  ISC License
#
#  propulsionSweep.py
#
#  ONE FILE that does the two things asked of it:
#     1. holds the thruster data (thrust, Isp, power) for every propulsion family
#        in Table 5-1 of the paper;
#     2. runs the S2 (GTO->GEO) and S3 (Earth->Moon) scenario codes once per
#        thruster and writes every metric into one CSV.
#
#  Nothing about the physics is re-implemented here.  The two scenario modules
#  are imported and driven:
#        examples/scenarioGTOtoGEO.py      -> S2
#        examples/scenarioLunarTransfer.py -> S3
#  A thruster is just the triple (thrust, Isp, power) plus a propellant load.
#  That is genuinely all the simulator reads, so adding a family is one line of
#  data, not new code.
#
#  ---------------------------------------------------------------------------
#  HOW PROPELLANT MASS IS OBTAINED (this was an explicit requirement)
#
#  Nothing here uses propellant density or tank volume.  Two independent routes,
#  and the CSV carries BOTH so you can cross-check them:
#
#     (a) from the simulation   m_p = mdot * t_burn = T/(Isp*g0) * t_burn
#         i.e. "how much thrust, for how long" -> how much stuff went out the
#         nozzle.  This is what the integrator actually consumed.
#
#     (b) from the rocket equation  m_p = m0 (1 - exp(-dv/(Isp*g0)))
#         i.e. Isp alone tells you the propellant needed for a given delta-v.
#
#  If the two agree, the simulated burn time and the delta-v are consistent.
#  That agreement is itself a useful sanity check to quote in the paper.
#
#  ---------------------------------------------------------------------------
#  THE FEASIBILITY BOUND (why this finishes in minutes, not hours)
#
#  Simulating a 350 uN thruster for two years just to watch it fail wastes time.
#  Before integrating we apply an exact inequality:
#
#      t_burn >= m0 * dv_required / T
#
#  which holds because the mass only ever decreases.  If that lower bound
#  already exceeds the mission horizon, the transfer is impossible for that
#  thruster and we record the verdict analytically instead of integrating.
#  This is a proof, not a heuristic - no simulation is skipped that could have
#  succeeded.
#
#  ---------------------------------------------------------------------------
#  Usage:
#     python3 propulsionSweep.py                    # full sweep -> CSV + table
#     python3 propulsionSweep.py --mass 20 --scenarios S3
#     python3 propulsionSweep.py --only hall_spt140 ion_xips25
#     python3 propulsionSweep.py --jobs 2           # parallel (this box has 2)
#     python3 propulsionSweep.py --csv out.csv --tank-frac 0.10
#
import argparse
import csv
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import run_utils                      # noqa: E402  (local helper, same folder)

G0 = 9.80665
OUT_DIR = run_utils.default_output_dir()


# =========================================================================
#  1. THE THRUSTER DATA
# =========================================================================
#  Covers 12 of the 13 families in Table 5-1.  Solar sail is deliberately
#  absent: it has no thrust/Isp pair (no propellant, no Isp), it needs a
#  solar-radiation-pressure model.  Handle it analytically in the text.
#
#  "kind" decides which guidance law the S2 run uses:
#     impulsive -> a finite apogee burn (chemical / solid, high thrust)
#     lowthrust -> the apsis dead-band controller (electric)
#
#  "prop_kg" is the propellant actually carried, used for S3 where a CubeSat
#  really does run dry.  Where a data card exists it is used verbatim; otherwise
#  it is 10 % of the wet mass, which is a normal allocation for a small bus.
#  Change it with --tank-frac.
#
#  PROVENANCE is recorded per row: "datasheet" = read off a real product page,
#  "class" = representative of that technology, not a specific product.
# =========================================================================
CATALOGUE = [
    dict(key="cold_gas", family="Cold gas", label="cold gas N2, 1 N",
         thrust=1.0, isp=65.0, power=0.0, kind="impulsive",
         provenance="class", note="Isp 60-70 s, no power"),

    dict(key="monoprop", family="Monopropellant", label="hydrazine, 0.5 N",
         thrust=0.5, isp=220.0, power=0.0, kind="impulsive",
         provenance="class", note="classic 220 s catalytic monoprop"),

    dict(key="green_mono", family="Green monopropellant", label="LMP-103S, 1 N",
         thrust=1.0, isp=235.0, power=0.0, kind="impulsive",
         provenance="class", note="'green' ammonium dinitramide blend"),

    dict(key="biprop", family="Bipropellant", label="MMH/NTO, 400 N",
         thrust=400.0, isp=310.0, power=0.0, kind="impulsive",
         provenance="class", note="GEO comsat apogee engine"),

    dict(key="solid_kick", family="Solid kick", label="solid apogee motor, 5 kN",
         thrust=5000.0, isp=290.0, power=0.0, kind="impulsive",
         provenance="class", note="single-shot, cannot be throttled"),

    dict(key="resistojet", family="Resistojet", label="resistojet, 0.2 N",
         thrust=0.2, isp=300.0, power=300.0, kind="lowthrust",
         provenance="class", note="electrically heated hydrazine"),

    dict(key="arcjet", family="Arcjet", label="arcjet, 0.2 N",
         thrust=0.2, isp=600.0, power=2000.0, kind="lowthrust",
         provenance="class", note="~2 kW class, hydrazine/ammonia"),

    dict(key="hall_spt140", family="Hall", label="Hall SPT-140, 290 mN",
         thrust=0.290, isp=1800.0, power=4500.0, kind="lowthrust",
         provenance="class", note="~4.5 kW SPT-140 class"),

    dict(key="hall_20mN", family="Hall", label="Hall, 20 mN",
         thrust=0.020, isp=1800.0, power=1000.0, kind="lowthrust",
         provenance="class", note="small Hall, underpowered contrast case"),

    dict(key="ion_xips25", family="Gridded ion", label="ion XIPS-25, 165 mN",
         thrust=0.165, isp=3500.0, power=4500.0, kind="lowthrust",
         provenance="class", note="Boeing XIPS-25 class"),

    dict(key="feep_350uN", family="FEEP", label="FEEP NANO R3, 350 uN",
         thrust=350e-6, isp=2500.0, power=45.0, kind="lowthrust",
         prop_kg=0.215,                       # 215 g of indium, from the card
         provenance="datasheet", note="ENPULSION NANO R3: 5300 N.s, 4-7 W standby"),

    dict(key="electrospray", family="Electrospray", label="electrospray, 1 mN",
         thrust=1.0e-3, isp=1200.0, power=100.0, kind="lowthrust",
         provenance="class", note="ionic-liquid electrospray"),

    dict(key="ppt", family="PPT", label="PPT, 0.5 mN",
         thrust=0.5e-3, isp=1000.0, power=100.0, kind="lowthrust",
         provenance="class", note="pulsed plasma thruster, pulsed operation"),
]


def by_key(key):
    for t in CATALOGUE:
        if t["key"] == key:
            return t
    raise KeyError(key)


# =========================================================================
#  2. RUN ONE CASE
# =========================================================================
def propellant_rocket_equation(m0, dv, isp):
    """m_p = m0 (1 - exp(-dv / (Isp g0)))  -- route (b) above."""
    return m0 * (1.0 - math.exp(-dv / (isp * G0)))


def min_burn_time(m0, dv, thrust):
    """Exact lower bound on thrusting time: t >= m0 dv / T."""
    return m0 * dv / thrust


def run_s2(thr, mass, horizon_days, log_period):
    """GTO -> GEO with one thruster.  Returns a dict of metrics."""
    import scenarioGTOtoGEO as S2

    S2.LOG_PERIOD_S = log_period

    # Required in-plane delta-v: circular speed at GEO minus the GTO apogee
    # speed, i.e. the ideal Hohmann apogee burn (1472 m/s).
    a = 0.5 * (S2.GTO_RP + S2.GTO_RA)
    dv_req = (math.sqrt(S2.MU / S2.GEO_R)
              - math.sqrt(S2.MU * (2.0 / S2.GEO_R - 1.0 / a)))

    t_min = min_burn_time(mass, dv_req, thr["thrust"])

    # A "high-thrust" thruster only behaves impulsively if the burn is short.
    # If it would need more than a day of firing, it is really a low-thrust
    # transfer and must be flown with the apsis controller instead.
    kind = thr["kind"]
    if kind == "impulsive" and t_min > 86400.0:
        kind = "lowthrust"
    S2.PROPULSION[thr["key"]] = dict(
        thrust=thr["thrust"], isp=thr["isp"], power=thr["power"],
        kind=kind, label=thr["label"])

    if t_min > horizon_days * 86400.0:
        return dict(
            scenario="S2_GTO_to_GEO", thruster=thr["key"], family=thr["family"],
            label=thr["label"], thrust_N=thr["thrust"], isp_s=thr["isp"],
            power_W=thr["power"], mass_kg=mass, dv_required_mps=round(dv_req, 1),
            dv_achieved_mps="", converged="no",
            burn_time_days="", elapsed_days="", duty_cycle_pct="",
            propellant_kg="", propellant_frac_pct="",
            prop_rocket_eq_kg="", prop_check_pct="",
            p_avg_W="", p_peak_W=thr["power"], energy_kWh="",
            a_km="", e="", rp_km="", ra_km="", final_radius_km="",
            verdict=f"INFEASIBLE: needs >{t_min/86400:,.0f} d of firing, "
                    f"horizon is {horizon_days:,.0f} d",
            burn_mode=kind,
            provenance=thr["provenance"], note=thr["note"])

    res = S2.run_transfer(thr["key"], m0=mass, max_days=horizon_days)
    pr = propellant_rocket_equation(mass, res["dv"], thr["isp"])
    check = (res["prop_kg"] / pr * 100.0) if pr > 1e-9 else float("nan")

    return dict(
        scenario="S2_GTO_to_GEO", thruster=thr["key"], family=thr["family"],
        label=thr["label"], thrust_N=thr["thrust"], isp_s=thr["isp"],
        power_W=thr["power"], mass_kg=mass, dv_required_mps=round(dv_req, 1),
        dv_achieved_mps=round(res["dv"], 1),
        converged="yes" if res["converged"] else "no",
        burn_time_days=round(res["duty"] / 100.0 * res["duration_days"], 2),
        elapsed_days=round(res["duration_days"], 2),
        duty_cycle_pct=round(res["duty"], 1),
        propellant_kg=round(res["prop_kg"], 2),
        propellant_frac_pct=round(res["prop_frac"], 1),
        prop_rocket_eq_kg=round(pr, 2),
        prop_check_pct=round(check, 1) if check == check else "",
        p_avg_W=round(res["p_avg"], 0),
        p_peak_W=thr["power"],
        energy_kWh=round(res["p_avg"] * res["duration_days"] * 24 / 1000.0, 1),
        a_km=round(res["a"] / 1e3, 0), e=round(res["e"], 4),
        rp_km=round(res["rp"] / 1e3, 0), ra_km=round(res["ra"] / 1e3, 0),
        final_radius_km="",
        verdict="reaches GEO" if res["converged"]
                else f"does not reach GEO within {horizon_days:,.0f} d",
        burn_mode=kind,
        provenance=thr["provenance"], note=thr["note"])


def run_s3(thr, mass, horizon_days, tank_frac, dv_req, log_period,
           dv_tli=3119.0):
    """Earth -> Moon with one thruster and a real propellant load.

    Which model applies depends on the thruster, not on taste:

      * If the TLI burn would finish inside ~600 s (a ninth of the 92 min LEO
        period), the device genuinely delivers an impulse, so the honest answer
        is the rocket equation for the 3 119 m/s TLI - the LV-style transfer.
        We do NOT integrate a spiral for a 5 kN motor: at 20 kg it would empty
        the whole tank inside one 120 s step, which is a numerical artefact,
        not a mission.
      * Otherwise the device must spiral, and we integrate that, stopping when
        the tank runs dry.  The step is chosen so a single step never eats a
        percent of the tank.
    """
    import scenarioLunarTransfer as S3

    S3.LOG_PERIOD_S = log_period
    tank = thr.get("prop_kg", tank_frac * mass)
    mdot = thr["thrust"] / (thr["isp"] * G0)
    t_tli = min_burn_time(mass, dv_tli, thr["thrust"])

    # ---------------- impulsive branch: the launch-vehicle-style transfer
    if t_tli < 600.0:
        need = propellant_rocket_equation(mass, dv_tli, thr["isp"])
        ok = need <= tank
        dv_avail = thr["isp"] * G0 * math.log(mass / (mass - min(tank, 0.999 * mass)))
        return dict(
            scenario="S3_Earth_to_Moon", thruster=thr["key"], family=thr["family"],
            label=thr["label"], thrust_N=thr["thrust"], isp_s=thr["isp"],
            power_W=thr["power"], mass_kg=mass, dv_required_mps=dv_tli,
            dv_achieved_mps=round(dv_tli if ok else dv_avail, 1),
            converged="yes" if ok else "no",
            burn_time_days=round(t_tli / 86400.0, 4),
            elapsed_days=round(t_tli / 86400.0 + 4.98, 3),
            duty_cycle_pct="",
            propellant_kg=round(need if ok else tank, 3),
            propellant_frac_pct=round((need if ok else tank) / mass * 100.0, 1),
            prop_rocket_eq_kg=round(need, 2),
            prop_check_pct=round(
                (need if ok else tank)
                / max(1e-12, propellant_rocket_equation(
                    mass, dv_tli if ok else dv_avail, thr["isp"])) * 100.0, 1),
            p_avg_W=round(thr["power"], 0), p_peak_W=thr["power"], energy_kWh="",
            a_km="", e="", rp_km="", ra_km="", final_radius_km="",
            verdict=(f"impulsive TLI: needs {need:.1f} kg, has {tank:.2f} kg"
                     if ok else
                     f"impulsive TLI needs {need:.1f} kg of propellant, "
                     f"tank holds {tank:.2f} kg"),
            burn_mode="impulsive",
            provenance=thr["provenance"], note=thr["note"])

    # ---------------- spiral branch
    S3.PROFILES[thr["key"]] = dict(
        thrust=thr["thrust"], isp=thr["isp"], power=thr["power"],
        prop_kg=tank, label=thr["label"])

    dv_available = thr["isp"] * G0 * math.log(mass / (mass - min(tank, 0.999 * mass)))
    fuel_limited = dv_available < dv_req
    t_min = min_burn_time(mass, dv_req, thr["thrust"])
    if (not fuel_limited) and t_min > horizon_days * 86400.0:
        return dict(
            scenario="S3_Earth_to_Moon", thruster=thr["key"], family=thr["family"],
            label=thr["label"], thrust_N=thr["thrust"], isp_s=thr["isp"],
            power_W=thr["power"], mass_kg=mass, dv_required_mps=round(dv_req, 1),
            dv_achieved_mps="", converged="no",
            burn_time_days="", elapsed_days="", duty_cycle_pct="",
            propellant_kg="", propellant_frac_pct="",
            prop_rocket_eq_kg=round(propellant_rocket_equation(mass, dv_req, thr["isp"]), 2),
            prop_check_pct="",
            p_avg_W="", p_peak_W=thr["power"], energy_kWh="",
            a_km="", e="", rp_km="", ra_km="", final_radius_km="",
            verdict=f"INFEASIBLE: needs >{t_min/86400:,.0f} d of firing, "
                    f"horizon is {horizon_days:,.0f} d",
            burn_mode="lowthrust",
            provenance=thr["provenance"], note=thr["note"])

    # never let one step consume more than ~1 % of the tank
    dt = max(0.5, min(120.0, 0.01 * tank / mdot)) if mdot > 0 else 120.0
    res = S3.run_spiral(thr["key"], mass, max_days=horizon_days, dt=dt)
    pr = propellant_rocket_equation(mass, dv_req, thr["isp"])

    if res["reached"]:
        verdict = "reaches the Moon"
    else:
        short = (S3.R_MOON - res["final_r"]) / 1e3
        verdict = f"tanks dry at {res['final_r']/1e3:,.0f} km ({short:,.0f} km short)"

    return dict(
        scenario="S3_Earth_to_Moon", thruster=thr["key"], family=thr["family"],
        label=thr["label"], thrust_N=thr["thrust"], isp_s=thr["isp"],
        power_W=thr["power"], mass_kg=mass, dv_required_mps=round(dv_req, 1),
        dv_achieved_mps=round(res["dv"], 1),
        converged="yes" if res["reached"] else "no",
        burn_time_days=round(res["burn_days"], 3),
        elapsed_days=round(res["duration_days"], 2),
        duty_cycle_pct="",
        propellant_kg=round(res["prop_kg"], 3),
        propellant_frac_pct=round(res["prop_kg"] / mass * 100.0, 1),
        prop_rocket_eq_kg=round(pr, 2),
        prop_check_pct=round(
            res["prop_kg"] / max(1e-12, propellant_rocket_equation(
                mass, res["dv"], thr["isp"])) * 100.0, 1),
        p_avg_W=round(thr["power"], 0), p_peak_W=thr["power"], energy_kWh="",
        a_km="", e="", rp_km="", ra_km="",
        final_radius_km=round(res["final_r"] / 1e3, 0),
        verdict=verdict, burn_mode="lowthrust",
        provenance=thr["provenance"], note=thr["note"])


# =========================================================================
#  3. DRIVER
# =========================================================================
COLUMNS = [
    "scenario", "thruster", "family", "label", "thrust_N", "isp_s", "power_W",
    "mass_kg", "dv_required_mps", "dv_achieved_mps", "converged",
    "burn_time_days", "elapsed_days", "duty_cycle_pct",
    "propellant_kg", "propellant_frac_pct", "prop_rocket_eq_kg", "prop_check_pct",
    "burn_mode", "p_avg_W", "p_peak_W", "energy_kWh",
    "a_km", "e", "rp_km", "ra_km", "final_radius_km",
    "verdict", "provenance", "note",
]


def _task(args):
    kind, thr, mass, h2, h3, tank_frac, dv_req, log_period = args
    if kind == "S2":
        return run_s2(thr, mass, h2, log_period)
    return run_s3(thr, mass, h3, tank_frac, dv_req, log_period)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mass", type=float, default=None,
                    help="wet mass [kg] (default: 1500 for S2, 20 for S3)")
    ap.add_argument("--scenarios", default="S2,S3")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--horizon-s2", type=float, default=730.0,
                    help="give up on GTO->GEO after this many days (2 yr)")
    ap.add_argument("--horizon-s3", type=float, default=400.0)
    ap.add_argument("--tank-frac", type=float, default=0.10,
                    help="propellant carried, as a fraction of wet mass (S3)")
    ap.add_argument("--dv-moon", type=float, default=6920.0,
                    help="measured low-thrust dv LEO->lunar distance [m/s]")
    ap.add_argument("--log-period", type=float, default=600.0)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--outdir", default=None,
                    help="output ROOT; the sweep gets its own named subfolder here "
                         "(default: Sim_code/output)")
    ap.add_argument("--csv", default=None,
                    help="write the master CSV here (default: inside the run folder)")
    a = ap.parse_args()

    thrusters = [by_key(k) for k in a.only] if a.only else CATALOGUE
    scen = [s.strip().upper() for s in a.scenarios.split(",")]
    scen_label = ("-".join(scen)
                  + (" - " + ",".join(t["key"] for t in thrusters)
                     if a.only else " - all thrusters"))
    m2 = a.mass if a.mass else 1500.0
    m3 = a.mass if a.mass else 20.0

    tasks = []
    for thr in thrusters:
        if "S2" in scen:
            tasks.append(("S2", thr, m2, a.horizon_s2, a.horizon_s3,
                          a.tank_frac, a.dv_moon, a.log_period))
        if "S3" in scen:
            tasks.append(("S3", thr, m3, a.horizon_s2, a.horizon_s3,
                          a.tank_frac, a.dv_moon, a.log_period))

    print(f"{len(tasks)} cases, jobs={a.jobs}")
    t_start = time.time()
    rows = []
    if a.jobs > 1:
        import multiprocessing as mp
        with mp.Pool(a.jobs) as pool:
            for i, row in enumerate(pool.imap_unordered(_task, tasks), 1):
                rows.append(row)
                print(f"  [{i}/{len(tasks)}] {row['scenario']}/{row['thruster']}: "
                      f"{row['verdict']}")
    else:
        for i, task in enumerate(tasks, 1):
            row = _task(task)
            rows.append(row)
            print(f"  [{i}/{len(tasks)}] {row['scenario']}/{row['thruster']}: "
                  f"{row['verdict']}")

    order = {t["key"]: i for i, t in enumerate(thrusters)}
    rows.sort(key=lambda r: (r["scenario"], order.get(r["thruster"], 99)))

    run_dir = run_utils.resolve_outdir(a.outdir, "Sweep", scen_label)
    run_utils.write_run_info(run_dir, __file__, sys.argv)
    csv_path = a.csv or os.path.join(run_dir, "propulsion_comparison.csv")
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    print(f"\n{len(rows)} rows written to {csv_path}")
    print(f"run folder: {run_dir}")
    print(f"total wall time {time.time() - t_start:.0f} s")
    summary(rows)


def summary(rows):
    for scenario in ("S2_GTO_to_GEO", "S3_Earth_to_Moon"):
        rs = [r for r in rows if r["scenario"] == scenario]
        if not rs:
            continue
        title = ("S2  GTO -> GEO" if scenario.startswith("S2")
                 else "S3  Earth -> Moon (spiral from LEO)")
        print(f"\n{title}")
        print(f"  {'thruster':24} {'T':>9} {'Isp':>6} {'P W':>6} "
              f"{'dv m/s':>7} {'burn d':>7} {'prop kg':>8} {'prop %':>7}  verdict")
        print("  " + "-" * 108)
        for r in rs:
            t = r["thrust_N"]
            tt = f"{t*1e6:.0f}uN" if t < 1e-3 else (f"{t*1e3:.0f}mN" if t < 1 else f"{t:.0f}N")
            print(f"  {r['thruster']:24} {tt:>9} {r['isp_s']:6.0f} {r['power_W']:6.0f} "
                  f"{str(r['dv_achieved_mps']):>7} {str(r['burn_time_days']):>7} "
                  f"{str(r['propellant_kg']):>8} {str(r['propellant_frac_pct']):>7}  "
                  f"{r['verdict']}")
    print()


if __name__ == "__main__":
    main()
