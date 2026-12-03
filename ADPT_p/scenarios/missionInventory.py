#
#  missionInventory.py  --  every mission row, itemised by catalogue ID
#
#  The catalogue (term_paper_maneuver_catalog.md) has 109 manoeuvre IDs in ten
#  families (A-J) and carries no delta-v.  Table 3-1 has delta-v and no IDs.
#  This script joins the two: for each mission class it prints the manoeuvres
#  that make up the total, their catalogue IDs, their delta-v and whether each
#  one is simulated, costed, or literature.
#
#  It reads the same functions as missionBudget.py, so the itemised column and
#  the total column can never drift apart.
#
#  Run it:
#      bsk-py scenarios/missionInventory.py
#      bsk-py scenarios/missionInventory.py --csv inventories.csv
#
import argparse
import csv
import os

import missionBudget as mb


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()

    rows = mb.classes()
    out = []
    for r in rows:
        print("=" * 92)
        print(f"{r['cls']}   ({r['case']})")
        print(f"  dominant constraint: {r['constraint']}")
        print("=" * 92)
        print(f"  {'ID':12} {'manoeuvre':44} {'dv m/s':>9}  status")
        print("  " + "-" * 88)
        total = 0.0
        for mid, name, dv, status in r.get("items", []):
            print(f"  {mid:12} {name:44} {dv:9.1f}  {status}")
            total += dv
            out.append(dict(mission=r["cls"], case=r["case"], id=mid,
                            manoeuvre=name, dv=round(dv, 1), status=status))
        print("  " + "-" * 88)
        flag = "" if abs(total - r["total"]) < 0.05 else \
            f"   <-- inventory sums to {total:.1f}, table says {r['total']:.1f}"
        print(f"  {'':12} {'TOTAL':44} {total:9.1f}{flag}")
        print()

    print("=" * 92)
    print("coverage of the inventory")
    print("=" * 92)
    counts = {}
    dv_by = {}
    for row in out:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
        dv_by[row["status"]] = dv_by.get(row["status"], 0.0) + row["dv"]
    tot_dv = sum(dv_by.values())
    for k in sorted(counts):
        print(f"  {k:6} {counts[k]:3d} items   {dv_by[k]:9.1f} m/s   "
              f"{100*dv_by[k]/tot_dv:5.1f}% of the itemised delta-v")
    print(f"  {'all':6} {len(out):3d} items   {tot_dv:9.1f} m/s")
    print()
    print("  Note: the shares are of the nine mission rows, so a mission that")
    print("  appears twice (LEO at three altitudes) is weighted three times.")

    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0]))
            w.writeheader()
            for r in out:
                w.writerow(r)
        print(f"\nwritten -> {os.path.abspath(a.csv)}")


if __name__ == "__main__":
    main()
