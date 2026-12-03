#
#  run_utils.py  --  shared helpers for where results are written
#
#  Every scenario writes into its own folder under Sim_code/output/, named after
#  what it actually did, e.g.
#
#      output/Scenario GTO_GEO - biprop - 1500 kg - 2026-10-31 1612/
#
#  Runs never overwrite each other: repeat runs get a " (2)", " (3)" suffix.
#  Each run folder gets a run_info.txt recording exactly what produced it, so a
#  figure or a CSV is always traceable back to its arguments.
#
import datetime
import os
import platform
import sys


def package_root(start=None):
    """The Sim_code folder, i.e. the parent of this scenarios/ directory."""
    here = os.path.dirname(os.path.abspath(start or __file__))
    if os.path.basename(here) == "scenarios":
        return os.path.dirname(here)
    return here


def default_output_dir():
    return os.path.join(package_root(), "output")


def _clean(text):
    """Make a string safe for a folder name on Linux, macOS and Windows."""
    bad = '<>:"/\\|?*'
    out = "".join("-" if c in bad else c for c in str(text))
    return " ".join(out.split())          # collapse runs of spaces


def make_run_dir(scenario, detail=None, base=None):
    """Create and return output/<Scenario ... >/<detail>/ .

    scenario : a short label like "GTO_GEO" or "Earth-Moon"
    detail   : optional extra description, e.g. "biprop - 1500 kg"
    base     : override the output root (defaults to Sim_code/output)
    """
    base = base or default_output_dir()
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H%M")
    parts = [_clean("Scenario " + scenario)]
    if detail:
        parts.append(_clean(detail))
    parts.append(stamp)
    name = " - ".join(parts)

    os.makedirs(base, exist_ok=True)
    path = os.path.join(base, name)
    n = 2
    while os.path.exists(path):
        path = os.path.join(base, f"{name} ({n})")
        n += 1
    os.makedirs(path)
    return path


def write_run_info(run_dir, script, args):
    """Drop a run_info.txt into the run folder.

    This is the provenance record: six months from now, the CSV and the PNG in
    this folder can still be explained.
    """
    lines = [
        "Sim_code run record",
        "=" * 60,
        f"script      : {os.path.basename(script)}",
        f"arguments   : {' '.join(args)}",
        f"started     : {datetime.datetime.now().isoformat(timespec='seconds')}",
        f"output dir  : {run_dir}",
        "",
        "environment",
        "-" * 60,
        f"python      : {sys.version.split()[0]}  ({sys.executable})",
        f"platform    : {platform.platform()}",
    ]
    try:
        import Basilisk
        lines.append(f"basilisk    : {Basilisk.__file__}")
        try:
            from Basilisk import __version__ as bsk_ver
            lines.append(f"bsk version : {bsk_ver}")
        except Exception:
            pass
    except Exception as exc:                       # pragma: no cover
        lines.append(f"basilisk    : NOT IMPORTABLE ({exc})")
    lines += ["", "files in this folder are described in Sim_code/guide.html",
              "(section: 'What the output files mean').", ""]

    with open(os.path.join(run_dir, "run_info.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


def resolve_outdir(root, scenario, detail=None):
    """Make a fresh, descriptively named run folder.

    `root` is the --outdir value: the OUTPUT ROOT that run folders go inside
    (default Sim_code/output).  Each call creates a new subfolder, so runs never
    overwrite one another.
    """
    return make_run_dir(scenario, detail, base=root)


def vizard_launcher():
    """Best guess at the Vizard executable on this machine, or None.

    Vizard is a zip that unpacks to a folder whose name depends on the release
    (Vizard_Linux/, Vizard/, .app bundle...), so hard-coding one path in the
    instructions is how users end up chasing a file that is not there.  Look in
    the places it actually lands, then on PATH.
    """
    import glob
    import shutil

    home = os.path.expanduser("~")
    roots = [
        os.path.join(home, "applications", "Vizard"),
        os.path.join(home, "Applications", "Vizard"),
        os.path.join(home, "Vizard"),
        "/opt/Vizard",
    ]
    for root in roots:
        for pat in ("Vizard.x86_64", "Vizard", "*/Vizard.x86_64", "*/*/Vizard.x86_64",
                    "*/Vizard", "*/*/Vizard"):
            hits = [h for h in glob.glob(os.path.join(root, pat))
                    if os.path.isfile(h) and os.access(h, os.X_OK)]
            if hits:
                return sorted(hits, key=len)[0]
    return shutil.which("Vizard") or shutil.which("vizard")


def vizard_hint(bin_path):
    """Printed instructions for opening a playback file - honest about paths."""
    exe = vizard_launcher()
    lines = [f'Vizard file -> {bin_path}', ""]
    if exe:
        lines.append('open it with:')
        lines.append(f'  "{exe}" -loadFile "{bin_path}"')
    else:
        lines.append("open it with:")
        lines.append(f'  <path to Vizard>/Vizard -loadFile "{bin_path}"')
        lines.append("")
        lines.append("Vizard was not found in the usual places. If it is "
                     "installed, locate it with:")
        lines.append('  find "$HOME/applications" -name "Vizard*" -type f -perm -u+x')
        lines.append("then point VZ at it:  export VZ=/that/path")
    return "\n".join(lines)
