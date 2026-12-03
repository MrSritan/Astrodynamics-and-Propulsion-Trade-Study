#
#  missionDv.py  --  the minimum delta-v for a set of missions
#
#  The paper needs one number per mission class: what is the LEAST delta-v with
#  which that mission can be flown.  Delta-v is a property of the trajectory,
#  not of the engine - the engine only decides how many kilograms that costs
#  and how long it takes - so this table is computed once, in closed form, and
#  then reused by every thruster column in the paper.
#
#  The interesting entry is the plane change.  A launch from Cape Canaveral
#  reaches orbit at 28.5 deg and GEO is equatorial, and the cheapest way to
#  remove that turn is not a separate burn: it is to fold it into the transfer
#  burns, taking a small bite at perigee and the rest at apogee.  The split
#  below is found by search, not assumed.
#
#  Run it:
#      bsk-py scenarios/missionDv.py
#      bsk-py scenarios/missionDv.py --csv out.csv
#
import argparse
import csv
import math
import os
import sys

import missionBudget as mb


MU = mb.MU
RE = mb.RE


# label, from altitude km, to altitude km, inclination from, inclination to
MISSIONS = [
    ("LEO 400 -> LEO 1 100 km, no turn",        400, 1100,   0.0,  0.0),
    ("LEO 400 -> LEO 1 100 km, 5 deg turn",     400, 1100,   0.0,  5.0),
    ("LEO 400 -> MEO 9 000 km, no turn",        400, 9000,   0.0,  0.0),
    ("LEO 400 -> MEO 9 000 km, 10 deg turn",    400, 9000,  10.0,  0.0),
    ("LEO 400 -> MEO 20 200 km, 28.5 deg turn", 400, 20200, 28.5,  0.0),
    ("LEO 400 -> GEO, no turn",                 400, 35786,  0.0,  0.0),
    ("LEO 400 -> GEO, 28.5 deg turn",           400, 35786, 28.5,  0.0),
    ("LEO 250 -> GEO, 28.5 deg turn",           250, 35786, 28.5,  0.0),
    ("GEO -> graveyard +300 km",                35786, 36086, 0.0, 0.0),
]


def row(label, a1, a2, i1, i2):
    """Closed-form minimum for one mission."""
    r1, r2 = RE + a1 * 1e3, RE + a2 * 1e3
    di = abs(math.radians(i2) - math.radians(i1))
    raise_only = sum(mb.hohmann_dv(r1, r2))
    out = dict(label=label, from_km=a1, to_km=a2, inc_from=i1, inc_to=i2,
               di_deg=math.degrees(di), raise_only=raise_only)
    if di <= 0.0:
        out.update(minimum=raise_only, turn_alone=0.0, separate=raise_only,
                   all_apogee=raise_only, all_perigee=raise_only,
                   di1=0.0, di2=0.0)
        return out
    c = mb.combined_dv(r1, r2, di)
    out.update(minimum=c["dv"], turn_alone=c["plane_at_target"],
               separate=raise_only + c["plane_at_target"],
               all_apogee=c["all_at_apogee"], all_perigee=c["all_at_perigee"],
               di1=math.degrees(c["di1"]), di2=math.degrees(c["di2"]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", default=None, help="also write the table as CSV")
    a = ap.parse_args()

    rows = [row(*m) for m in MISSIONS]

    print("=" * 118)
    print("minimum delta-v per mission  (two-burn Hohmann, plane change "
          "distributed by search)")
    print("=" * 118)
    print(f"{'mission':40} {'di':>5} {'raise':>8} {'turn alone':>10} "
          f"{'separate':>9} {'all@apo':>8} {'MINIMUM':>8}  split per/apo")
    print("-" * 118)
    for r in rows:
        print(f"{r['label']:40} {r['di_deg']:5.1f} {r['raise_only']:8.1f} "
              f"{r['turn_alone']:10.1f} {r['separate']:9.1f} "
              f"{r['all_apogee']:8.1f} {r['minimum']:8.1f}  "
              f"{r['di1']:5.2f} / {r['di2']:5.2f}")
    print("-" * 118)
    print("turn alone  = 2 v sin(di/2) at the target circular speed")
    print("separate    = raise first, then turn (the expensive way)")
    print("all@apo     = the whole turn folded into the apogee burn")
    print("MINIMUM     = the best split, found by search; the 'split' columns "
          "say where it goes")
    print()
    print("Reading it: a 28.5 deg turn at GEO costs 1,513.7 m/s on its own, "
          "but only\n           342.3 m/s once it is folded into the transfer "
          "- a factor of 4.4.")

    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            for r in rows:
                w.writerow({k: (round(v, 3) if isinstance(v, float) else v)
                            for k, v in r.items()})
        print(f"\nwritten -> {os.path.abspath(a.csv)}")


if __name__ == "__main__":
    main()
