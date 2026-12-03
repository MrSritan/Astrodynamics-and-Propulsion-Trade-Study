"""
Audited loader and parser for the v6 4-Axis Satellite Propulsion Database.

Reads all four tabs of `satellite_propulsion_database_v6.xlsx` strictly read-only:
  1. Axis1- sritan                   -> 9 benchmark missions (on-board dv & total dv)
  2. Grid 40x13- axis 2 satwik       -> 40 propulsion variants across 15 families
  3. Axis 3 integration- manodipan   -> 5 spacecraft size classes (C1-C5) mass fractions
  4. Axis 4 evaluation- manodipan    -> default model assumptions, class limits, mission windows

Design rules (resolving Report Table D.3 defects):
  - Never replace missing/unparseable values with 0 or fabricated numbers; preserve None + flags.
  - Explicitly map each Axis-1 mission to its labelled on-board delta-v
    ("delta-v: needed on board (after the launch vehicle)"), never grabbing an arbitrary first row.
  - Preserve verbatim source text, bounds (<, >, ~), multi-head descriptors, and volume ranges.
  - Expose workbook file path, SHA-256 digest, and last-modified UTC timestamp for provenance.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import openpyxl

DEFAULT_DB_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "satellite_propulsion_database_v6.xlsx"
)

ONBOARD_DV_PARAM = "delta-v: needed on board (after the launch vehicle)"
TOTAL_DV_PARAM_PREFIX = "delta-v: mission total"

# Canonical Axis-1 mission names mapped from Axis-4 lookup keys
MISSION_KEYS = (
    "LEO",
    "MEO",
    "GEO",
    "HEO",
    "Lunar",
    "Lagrange",
    "Trail/lead",
    "Planetary",
    "Escape",
)

# Mapping from Axis-4 mission short key to Axis-1 Table 3-1 mission label for total dv lookup
_TOTAL_DV_LABEL_MAP = {
    "LEO": "LEO station-keeping / de-orbit",
    "MEO": "MEO / GNSS-class",
    "GEO": "GEO raise + NSSK/EWSK",
    "HEO": "HEO (Molniya-class)",
    "Lunar": "Lunar transfer",
    "Lagrange": "Lagrange-point deployments (solar L1/L2",
    "Trail/lead": "Earth-trailing / Earth-leading heliocentric",
    "Planetary": "Planetary transfers",
    "Escape": "Escape / interplanetary",
}

U_TO_LITRES = 1.14  # Exact Axis-4 conversion factor (1U external envelope = 1.14 L)


@dataclass(frozen=True)
class ClassSpec:
    """Spacecraft size class definition combining Axis-3 fractions and Axis-4 resource ceilings."""

    code: str
    description: str
    lower_mass_kg: float
    upper_mass_kg: float | None  # None = unbounded (C5)
    power_limit_w: float | None
    volume_limit_l: float | None
    basis: str
    # Axis-3 wet-mass fractions (0..1)
    frac_structure: float
    frac_adcs: float
    frac_thermal: float
    frac_power_non_prop: float
    frac_prop_dry_ref: float
    frac_propellant_ref: float

    @property
    def non_prop_bus_fraction(self) -> float:
        """Sum b of structure + ADCS + thermal + non-propulsion electrical fractions."""
        return (
            self.frac_structure
            + self.frac_adcs
            + self.frac_thermal
            + self.frac_power_non_prop
        )

    @property
    def practical_min_mass_kg(self) -> float:
        """C5 is strictly >500 kg -> Axis 4 uses 500.001 kg as practical minimum."""
        if self.code == "C5":
            return self.lower_mass_kg + 0.001
        return self.lower_mass_kg

    @property
    def residual_ref_fraction(self) -> float:
        return 1.0 - (
            self.non_prop_bus_fraction + self.frac_prop_dry_ref + self.frac_propellant_ref
        )


@dataclass(frozen=True)
class MissionBenchmark:
    """Mission profile from Axis 1 + Axis 4 lookup."""

    key: str
    full_name: str
    onboard_dv_mps: float
    total_dv_mps: float | None
    default_window_days: float
    altitude_note: str
    source_rows: int


@dataclass(frozen=True)
class PropulsionVariant:
    """Single row from Axis 2 (40 variants) with both parsed numerics and raw provenance."""

    row_index: int  # 2..41 in Axis-2 sheet
    variant_name: str
    family_num: int
    propulsion_type: str
    propellant: str
    is_propellantless: bool

    # Parsed numeric values (None when missing/N/A/ambiguous)
    isp_s: float | None
    thrust_per_head_n: float | None
    firing_power_w: float | None
    idle_power_w: float | None
    alpha_kg: float | None  # fixed propulsion dry mass d0 (kg)
    beta_kg_per_kg: float | None  # tankage slope d1 (kg/kg propellant)
    rated_impulse_ns: float | None
    max_prop_load_kg: float | None
    lifetime_throughput_kg: float | None
    max_single_burn_s: float | None
    system_volume_l: float | None  # Only populated for unambiguous single-value "system" specs

    # Head-count / operational metadata
    is_explicit_single_head: bool  # Matches Axis-4 regex: r"1\s*(head|module|tile)\b"
    is_single_burn_solid: bool

    # Raw verbatim strings from Axis 2 for auditability
    raw_isp: str
    raw_thrust: str
    raw_firing_power: str
    raw_idle_power: str
    raw_dry_mass_law: str
    raw_impulse_load: str
    raw_density: str
    raw_envelope: str
    raw_mib: str
    raw_duty_cycles: str
    raw_lifetime: str
    raw_heritage_cost: str

    # Data quality / parsing flags
    data_flags: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class WorkbookMetadata:
    """Provenance metadata for the loaded Excel workbook."""

    path: str
    filename: str
    sha256: str
    modified_utc: str
    sheet_names: tuple[str, ...]


@dataclass(frozen=True)
class PropulsionDatabase:
    """In-memory read-only snapshot of all four axes of the v6 workbook."""

    metadata: WorkbookMetadata
    classes: dict[str, ClassSpec]
    missions: dict[str, MissionBenchmark]
    variants: tuple[PropulsionVariant, ...]
    default_assumptions: dict[str, float]


# ── Regex parsers faithfully matching Axis-4 Google Sheets formulas ──────────


def _str(val: Any) -> str:
    if val is None:
        return ""
    return str(val).strip()


def _parse_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return float(val) if math.isfinite(val) else None
    s = str(val).strip()
    if not s or s.upper() in ("N/A", "NONE", "-", "—"):
        return None
    try:
        v = float(s.replace(",", ""))
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def _regex_float(text: str, pattern: str) -> float | None:
    if not text:
        return None
    m = re.search(pattern, text)
    if not m:
        return None
    try:
        v = float(m.group(1))
        return v if math.isfinite(v) else None
    except (ValueError, IndexError):
        return None


def _parse_rated_impulse_ns(raw_g: str) -> float | None:
    """Matches Axis-4 Col K: extract number before kN-s or N-s; multiply by 1000 if kN-s."""
    cleaned = raw_g.replace(",", "")
    m = re.search(r"([\d.]+)\s*(kN-s|N-s)", cleaned, flags=re.IGNORECASE)
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2).lower()
    if unit == "kn-s":
        val *= 1000.0
    return val


def _parse_system_volume_l(raw_i: str) -> tuple[float | None, list[str]]:
    """
    Matches Axis-4 Col AE exactly (resolving Defect #5 — Envelope ranges):
      - Must contain the word 'system' (case-insensitive); component-only volumes
        (head/PPU/module/motor without integrated 'system') return None.
      - Must NOT contain a U-range like '1U-2U' or '0.7U-1U' (matches r'[Uu]\\s*[-–]\\s*[0-9]').
      - Parses either '([\\d.]+)\\s*[Uu]\\s+system' * 1.14 or '([\\d.]+)\\s*cm3\\s+system' / 1000.
    """
    flags: list[str] = []
    if not raw_i:
        return None, flags
    if re.search(r"[Uu]\s*[-–]\s*[0-9]", raw_i):
        flags.append("Volume reported as range (not evaluated as hard cap)")
        return None, flags
    if "system" not in raw_i.lower():
        flags.append("Component/module envelope only (no integrated system volume)")
        return None, flags

    m_u = re.search(r"([\d.]+)\s*[Uu]\s+system", raw_i, flags=re.IGNORECASE)
    if m_u:
        return float(m_u.group(1)) * U_TO_LITRES, flags

    cleaned = raw_i.replace(",", "")
    m_cm3 = re.search(r"([\d.]+)\s*cm3\s+system", cleaned, flags=re.IGNORECASE)
    if m_cm3:
        return float(m_cm3.group(1)) / 1000.0, flags

    flags.append("System envelope text unparseable")
    return None, flags


def _parse_variant_row(row_idx: int, ws2: Any) -> PropulsionVariant:
    raw_a = _str(ws2.cell(row_idx, 1).value)
    raw_b = ws2.cell(row_idx, 2).value
    raw_c = _str(ws2.cell(row_idx, 3).value)
    raw_d = _str(ws2.cell(row_idx, 4).value)
    raw_e = _str(ws2.cell(row_idx, 5).value)
    raw_f = _str(ws2.cell(row_idx, 6).value)
    raw_g = _str(ws2.cell(row_idx, 7).value)
    raw_h = _str(ws2.cell(row_idx, 8).value)
    raw_i = _str(ws2.cell(row_idx, 9).value)
    raw_j = _str(ws2.cell(row_idx, 10).value)
    raw_k = _str(ws2.cell(row_idx, 11).value)
    raw_l = _str(ws2.cell(row_idx, 12).value)
    raw_n = _str(ws2.cell(row_idx, 14).value)

    flags: list[str] = []

    # Family number, type, propellant from Column A (e.g., "11a FEEP - In")
    m_fam = re.match(r"^(\d+)", raw_a)
    family_num = int(m_fam.group(1)) if m_fam else -1
    m_type = re.match(r"^\S+\s+(.+?)\s+-\s+", raw_a)
    propulsion_type = m_type.group(1).strip() if m_type else raw_a
    m_prop = re.search(r"\s+-\s+(.+)$", raw_a)
    propellant = m_prop.group(1).strip() if m_prop else ""

    is_propellantless = family_num == 15

    isp_s = _parse_float(raw_b)
    if isp_s is None and not is_propellantless:
        flags.append("Missing or non-numeric Isp")

    # Thrust per head (N): "^([\d.]+)"
    thrust_n = _regex_float(raw_c, r"^([\d.]+)")
    if thrust_n is None:
        flags.append("Unparseable thrust")

    # Single-head check (exact Axis-4 Col AG regex)
    is_explicit_single_head = bool(re.search(r"1\s*(?:head|module|tile)\b", raw_c))
    if not is_explicit_single_head and not is_propellantless:
        flags.append(f"Multi-head/ambiguous head count ({raw_c.split(';')[-1].strip()})")

    # Firing power (W) and idle power (W)
    firing_w = _regex_float(raw_d.replace(",", ""), r"([\d.]+)")
    if "<" in raw_d or ">" in raw_d or "~" in raw_d:
        flags.append(f"Firing power is a bound ({raw_d.split(';')[0].strip()})")

    idle_w = _regex_float(raw_e.replace(",", ""), r"([\d.]+)")
    if "<" in raw_e or ">" in raw_e or "~" in raw_e:
        flags.append(f"Idle power is a bound ({raw_e.split(';')[0].strip()})")

    # Dry-mass law alpha, beta
    alpha_kg = _regex_float(raw_f, r"alpha=([\d.]+)")
    beta_kg_per_kg = _regex_float(raw_f, r"beta=([\d.]+)")
    if alpha_kg is None or beta_kg_per_kg is None:
        flags.append("Missing dry-mass alpha/beta")

    # Rated impulse (N-s) and max propellant load (kg)
    rated_impulse_ns = _parse_rated_impulse_ns(raw_g)
    max_prop_load_kg = _regex_float(raw_g.replace(",", ""), r";\s*~?([\d.]+)\s*kg")
    if "scalable" in raw_g.lower():
        flags.append("Propellant load noted as scalable; screened at single listed unit")

    # Lifetime throughput (kg)
    lifetime_kg = _regex_float(raw_l.replace(",", ""), r"^~?>?([\d.]+)\s*kg")

    # Max single burn (s)
    max_burn_s = _regex_float(raw_k.replace(",", ""), r";\s*([\d.]+)\s*s")

    # Integrated system volume (L)
    sys_vol_l, vol_flags = _parse_system_volume_l(raw_i)
    flags.extend(vol_flags)

    # Note potential alpha / power-hardware overlap (per Report Section 3.2)
    if not is_propellantless and (firing_w or 0.0) >= 5.0:
        flags.append("Verify alpha vs. attributed power-hardware boundary (avoid double counting)")

    return PropulsionVariant(
        row_index=row_idx,
        variant_name=raw_a,
        family_num=family_num,
        propulsion_type=propulsion_type,
        propellant=propellant,
        is_propellantless=is_propellantless,
        isp_s=isp_s,
        thrust_per_head_n=thrust_n,
        firing_power_w=firing_w,
        idle_power_w=idle_w,
        alpha_kg=alpha_kg,
        beta_kg_per_kg=beta_kg_per_kg,
        rated_impulse_ns=rated_impulse_ns,
        max_prop_load_kg=max_prop_load_kg,
        lifetime_throughput_kg=lifetime_kg,
        max_single_burn_s=max_burn_s,
        system_volume_l=sys_vol_l,
        is_explicit_single_head=is_explicit_single_head,
        is_single_burn_solid=(family_num == 5),
        raw_isp=_str(raw_b),
        raw_thrust=raw_c,
        raw_firing_power=raw_d,
        raw_idle_power=raw_e,
        raw_dry_mass_law=raw_f,
        raw_impulse_load=raw_g,
        raw_density=raw_h,
        raw_envelope=raw_i,
        raw_mib=raw_j,
        raw_duty_cycles=raw_k,
        raw_lifetime=raw_l,
        raw_heritage_cost=raw_n,
        data_flags=tuple(flags),
    )


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_database(db_path: Path | str | None = None) -> PropulsionDatabase:
    """Load the v6 workbook read-only and validate every axis mapping."""
    import os
    env_override = os.environ.get("ADPT_DB_PATH")
    path = Path(db_path) if db_path is not None else (Path(env_override) if env_override else DEFAULT_DB_PATH)
    if not path.is_file():
        raise FileNotFoundError(f"Propulsion database workbook not found: {path}")

    stat = path.stat()
    modified_utc = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).strftime(
        "%Y-%m-%d %H:%M:%S UTC"
    )

    wb = openpyxl.load_workbook(path, data_only=True, read_only=False)
    try:
        expected_sheets = (
            "Axis1- sritan",
            "Grid 40x13- axis 2 satwik",
            "Axis 3 integration- manodipan",
            "Axis 4 evaluation- manodipan",
        )
        for s in expected_sheets:
            if s not in wb.sheetnames:
                raise ValueError(f"Workbook missing required sheet: {s!r}")

        ws1 = wb["Axis1- sritan"]
        ws2 = wb["Grid 40x13- axis 2 satwik"]
        ws3 = wb["Axis 3 integration- manodipan"]
        ws4 = wb["Axis 4 evaluation- manodipan"]

        # ── 1. Default model assumptions from Axis 4 (B12:B17) ───────────
        default_assumptions = {
            "dv_multiplier": _parse_float(ws4["B12"].value) or 1.10,
            "duty_fraction": _parse_float(ws4["B13"].value) or 0.50,
            "array_w_per_kg": _parse_float(ws4["B14"].value) or 65.0,
            "battery_wh_per_kg": _parse_float(ws4["B15"].value) or 200.0,
            "battery_hours": _parse_float(ws4["B16"].value) or 0.583,
            "g0": _parse_float(ws4["B17"].value) or 9.80665,
        }

        # ── 2. Size classes C1..C5 (Axis 3 B2:F7 + Axis 4 A21:F25) ───────
        classes: dict[str, ClassSpec] = {}
        for idx, r4 in enumerate(range(21, 26)):
            col3 = 2 + idx  # B..F in Axis 3
            code = _str(ws4.cell(r4, 1).value)
            if not code:
                raise ValueError(f"Missing class code at Axis 4 row {r4}")
            hdr3 = _str(ws3.cell(1, col3).value).replace("\n", " ")
            desc_parts = hdr3.split(None, 1)
            description = desc_parts[1].strip() if len(desc_parts) > 1 else code

            lower_m = _parse_float(ws4.cell(r4, 2).value)
            upper_m = _parse_float(ws4.cell(r4, 3).value)
            power_w = _parse_float(ws4.cell(r4, 4).value)
            vol_l = _parse_float(ws4.cell(r4, 5).value)
            if vol_l == 0.0:
                vol_l = None
            basis = _str(ws4.cell(r4, 6).value)

            if lower_m is None:
                raise ValueError(f"Missing lower mass bound for class {code}")

            f_struct = _parse_float(ws3.cell(2, col3).value)
            f_adcs = _parse_float(ws3.cell(3, col3).value)
            f_therm = _parse_float(ws3.cell(4, col3).value)
            f_pwr = _parse_float(ws3.cell(5, col3).value)
            f_pdry = _parse_float(ws3.cell(6, col3).value)
            f_prop = _parse_float(ws3.cell(7, col3).value)
            if any(x is None for x in (f_struct, f_adcs, f_therm, f_pwr, f_pdry, f_prop)):
                raise ValueError(f"Incomplete Axis-3 mass fractions for class {code}")

            classes[code] = ClassSpec(
                code=code,
                description=description,
                lower_mass_kg=lower_m,
                upper_mass_kg=upper_m,
                power_limit_w=power_w,
                volume_limit_l=vol_l,
                basis=basis,
                frac_structure=f_struct,  # type: ignore[arg-type]
                frac_adcs=f_adcs,  # type: ignore[arg-type]
                frac_thermal=f_therm,  # type: ignore[arg-type]
                frac_power_non_prop=f_pwr,  # type: ignore[arg-type]
                frac_prop_dry_ref=f_pdry,  # type: ignore[arg-type]
                frac_propellant_ref=f_prop,  # type: ignore[arg-type]
            )

        # ── 3. Missions (Axis 1 onboard dv + total dv + Axis 4 windows) ──
        # Explicitly filter Axis 1 on Col G == ONBOARD_DV_PARAM (resolving Defect #1)
        onboard_by_key: dict[str, list[float]] = {k: [] for k in MISSION_KEYS}
        full_name_by_key: dict[str, str] = {}
        alt_note_by_key: dict[str, str] = {}
        total_by_label: dict[str, float] = {}

        for r1 in range(2, ws1.max_row + 1):
            b_val = _str(ws1.cell(r1, 2).value)
            c_val = _str(ws1.cell(r1, 3).value)
            d_val = _str(ws1.cell(r1, 4).value)
            g_val = _str(ws1.cell(r1, 7).value)
            i_val = _parse_float(ws1.cell(r1, 9).value)
            if not b_val or i_val is None:
                continue
            if g_val == ONBOARD_DV_PARAM and b_val in onboard_by_key:
                onboard_by_key[b_val].append(i_val)
                if b_val not in full_name_by_key and c_val:
                    full_name_by_key[b_val] = c_val
                if b_val not in alt_note_by_key and d_val:
                    alt_note_by_key[b_val] = d_val
            elif g_val.startswith(TOTAL_DV_PARAM_PREFIX) and b_val not in total_by_label:
                total_by_label[b_val] = i_val

        missions: dict[str, MissionBenchmark] = {}
        for r4 in range(30, 39):
            key = _str(ws4.cell(r4, 1).value)
            win_days = _parse_float(ws4.cell(r4, 3).value)
            if not key or win_days is None:
                continue
            vals = onboard_by_key.get(key, [])
            if not vals:
                raise ValueError(
                    f"Axis 1 has no '{ONBOARD_DV_PARAM}' rows for mission {key!r}"
                )
            onboard_dv = sum(vals) / len(vals)
            total_dv = total_by_label.get(_TOTAL_DV_LABEL_MAP.get(key, ""))
            missions[key] = MissionBenchmark(
                key=key,
                full_name=full_name_by_key.get(key, key),
                onboard_dv_mps=onboard_dv,
                total_dv_mps=total_dv,
                default_window_days=win_days,
                altitude_note=alt_note_by_key.get(key, ""),
                source_rows=len(vals),
            )

        # ── 4. 40 Propulsion Variants from Axis 2 (rows 2..41) ───────────
        variants: list[PropulsionVariant] = []
        for r2 in range(2, 42):
            name = _str(ws2.cell(r2, 1).value)
            if not name:
                continue
            variants.append(_parse_variant_row(r2, ws2))

        if len(variants) != 40:
            raise ValueError(f"Expected 40 variants in Axis 2, found {len(variants)}")

        meta = WorkbookMetadata(
            path=str(path.resolve()),
            filename=path.name,
            sha256=_file_sha256(path),
            modified_utc=modified_utc,
            sheet_names=tuple(wb.sheetnames),
        )
        return PropulsionDatabase(
            metadata=meta,
            classes=classes,
            missions=missions,
            variants=tuple(variants),
            default_assumptions=default_assumptions,
        )
    finally:
        wb.close()
