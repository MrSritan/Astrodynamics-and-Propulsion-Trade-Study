# ADPT — Project Overview & Propulsion Database Guide

## 1. Engineering Objective

**ADPT** (*Astrodynamics & Propulsion Trade-Study*) provides a unified, auditable workflow for preliminary spacecraft propulsion selection and orbital maneuver design. Rather than separating mission astrodynamics from propulsion subsystem sizing—or relying on black-box spreadsheets—ADPT links three tightly coupled layers:

1. **Layer 1 — Mission Astrodynamics (`engine/kepler.py`, `engine/mission_math.py`)**
   Computes exact 6-element Keplerian maneuver plans, launch vehicle handover splits, station-keeping budgets, and post-mission disposal $\Delta v$ for both impulsive and continuous low-thrust propulsion architectures.
2. **Layer 2 — Parametric Subsystem Sizing & 8-Gate Screening (`engine/database.py`, `engine/screening.py`)**
   Reads all spacecraft class budgets and propulsion hardware parameters directly from a single versioned Excel workbook (`data/satellite_propulsion_database_v6.xlsx`), performs closed-form mass/power/impulse sizing across all 40 propulsion variants, and evaluates 8 quantitative feasibility gates.
3. **Layer 3 — Live 3-DOF Numerical Verification (`engine/sim_runner.py`, `scenarios/`)**
   Validates top shortlisted propulsion candidates inside the **Basilisk** astrodynamics simulator (`bsk`) with finite-burn arcs, time-varying spacecraft mass, node-gated burn execution, Edelbaum low-thrust steering, and 3D Vizard playback export.

---

## 2. System Architecture & Data Flow

```text
  data/satellite_propulsion_database_v6.xlsx  (or ADPT_DB_PATH override)
                     │
                     ▼  [engine/database.py — SHA-256 verified]
        PropulsionDatabase (5 Classes · 9 Benchmarks · 40 Variants)
                     │
                     ▼
   ┌─────────────────────────────────────────────────────────────────────┐
   │  Tab 1: Satellite Properties    (Class C1-C5, Payload, Bus Battery) │
   │  Tab 2: Mission Details         (Preset / Auto Best Plan / MechJeb) │
   │  Tab 3: Model Assumptions       (Margins, W/kg, W/m², Prop Battery) │
   └─────────────────────────────────────────────────────────────────────┘
                     │
                     ▼  [engine/kepler.py + engine/mission_math.py]
            MissionAnalysis (6-El Orbits, Maneuver Sequence, LV Split)
                     │
                     ▼  [engine/screening.py]
      40-Variant Sizing & 8-Gate Evaluation -> Ranked Top-5 Shortlist
                     │
          ┌──────────┴──────────┐
          ▼                     ▼
  [engine/plotting.py]   [engine/sim_runner.py — optional Stage 2]
  3-Axis Orbit Figs,     Live Basilisk 3-DOF Integration (SSE stream)
  Δv & Mass Charts       + 3D ECI Overlay + Vizard .bin Export
          │                     │
          └──────────┬──────────┘
                     ▼  [engine/exporter.py]
  Timestamped Archival Bundle in output/reports/<timestamp>/
  (report.html · complete_analysis.csv · report_summary.json · run_info.txt · PNGs)
```

### Design Principles

- **Strict Provenance Separation:** Every computed quantity is tagged `ANALYTIC`, `LIT`, or `SIMULATED (Basilisk)` so closed-form screening outputs are never conflated with numerical 3-DOF trajectory integration.
- **Battery Subsystem Isolation:** Payload/Bus eclipse battery mass (Tab 1) is strictly decoupled from the propulsion firing buffer battery mass (Tab 3), preventing double-counting in spacecraft dry-mass rollups.
- **Reproducible Exports:** Every export records the exact SHA-256 hash of the Excel workbook, Python/Basilisk versions, all input parameters, and all model assumptions in `run_info.txt` and `report_summary.json`.
- **Dual-Mode Visual Ergonomics:** The interactive 4-tab analysis workspace uses a low-glare dark shell (with 6 selectable accent themes, defaulting to Muted Sage), while Tab 4's formal technical report, Print/PDF output, and exported `report.html` always render in crisp publication-grade Light Mode using each theme's paired report palette.

---

## 3. Codebase Module Reference

| File / Directory | Role |
| :--- | :--- |
| `app.py` | Flask HTTP server, live per-tab preview APIs (`/api/preview/*`), full screening endpoint (`/api/analyze`), background SSE Basilisk job runner (`/api/sim/*`), preset CRUD (`/api/presets/*`), and bundle export (`/api/export-bundle`). |
| `engine/database.py` | Strict read-only loader for the 4-Axis Excel workbook, regex hardware parser, SHA-256 hashing, and optional `ADPT_DB_PATH` environment override. |
| `engine/kepler.py` | 6-element `KeplerianOrbit`, `coe_to_rv` ↔ `rv_to_coe`, 3D plane dihedral angles, equatorial/relative node solvers, node-aligned 3-axis projection basis, and the 14-operation MechJeb-style maneuver executor (`execute_maneuver_plan`). |
| `engine/mission_math.py` | Mission presets, Auto Best Plan optimal impulsive/spiral transfer solver, circular-to-elliptical split optimization, Earth-SOI-capped bi-elliptic solver, launch vehicle handover model, station keeping, and EOL disposal budgets. |
| `engine/screening.py` | Closed-form propulsion mass/power/time sizing, 8-gate feasibility evaluation, conditional/data-flag tracking, 19-column trade matrix rows, and multi-objective ranking (`isp`, `wet_mass`, `time`). |
| `engine/sim_runner.py` | Live Basilisk 3-DOF simulation engine: `ManeuverChainExecutorFSW` (singularity-free 3D ECI node triggering), `orbit_transfer_hohmann`, `orbit_transfer_spiral` (Edelbaum yaw), `leo_drag_sk`, `geo_sk`, and Vizard `.bin` exporter. |
| `engine/plotting.py` | Matplotlib technical figure suite (3-Axis Orthogonal Orbit Projections with dynamic legend clearance, $\Delta v$ breakdown, 8-component mass stack, subsystem comparison, and Basilisk trajectory overlays). |
| `engine/exporter.py` | Builds archival `report.html`, structured multi-section `complete_analysis.csv`, `report_summary.json`, `run_info.txt`, and Section 4 Glossary. |
| `engine/presets.py` | Organizes saved JSON configurations into `output/presets/{satellite,mission,assumptions,full_config}/` with schema validation and path-traversal protection. |
| `scenarios/` | Standalone Basilisk reference simulation scripts (`S1`–`S5`: LEO drag/FEEP SK, GTO→GEO, GEO SK, lunar transfer, orbit raise) and parametric sweep utilities. |
| `tests/` | 80 automated tests spanning workbook parity, Keplerian accuracy, Auto Best Plan, MechJeb planner, chart rendering, API contracts, bundle exports, and Basilisk 3-DOF execution. |

---

## 4. Excel Propulsion Database — Location, Structure & Customization

### 4.1 Workbook Location & Custom Path Override

The default database workbook resides at:

```text
ADPT_p/data/satellite_propulsion_database_v6.xlsx
```

To test or run ADPT against a modified copy without overwriting the baseline workbook, set the `ADPT_DB_PATH` environment variable before launching:

```bash
ADPT_DB_PATH=/path/to/my_custom_propulsion_db.xlsx ./run.sh
```

ADPT reads the workbook **read-only** on startup (`data_only=True`) and stamps its SHA-256 fingerprint onto every generated report and CSV export.

> **Important:** When editing formulas in Excel or LibreOffice Calc, always **save the workbook after recalculating** so cached numeric values are stored in the `.xlsx` file (since `openpyxl` reads cached formula values when `data_only=True`).

---

### 4.2 The Four Required Worksheets

`engine/database.py` expects four exact worksheet names:

| # | Sheet Name | Engineering Content | Primary Ranges Read by ADPT |
| :-: | :--- | :--- | :--- |
| 1 | `Axis1- sritan` | Mission $\Delta v$ benchmark catalog (LEO, MEO, GEO, HEO, Lunar, Mars, Lagrange, Escape, Trail/Lead) | Rows `2..end`: Col `B` (mission key), `C` (full name), `D` (altitude note), `G` (parameter tag), `I` (numeric $\Delta v$ in m/s) |
| 2 | `Grid 40x13- axis 2 satwik` | **40 Propulsion Variants** across 15 propulsion families | Rows `2..41` (40 rows), Columns `A..N` (exact format detailed below) |
| 3 | `Axis 3 integration- manodipan` | Spacecraft bus subsystem wet-mass fractions for classes `C1`–`C5` | Header Row `1` (`B1:F1`) and subsystem fractions Rows `2..7` (`B2:F7`) |
| 4 | `Axis 4 evaluation- manodipan` | Global model defaults, `C1`–`C5` mass/power/volume caps, and mission default time windows | Defaults `B12:B17`, Class bounds `A21:F25`, Mission windows `A30:C38` |

---

### 4.3 Detailed Schema of Axis 2 (`Grid 40x13- axis 2 satwik`, Rows 2–41)

Each row in `rows 2..41` defines one propulsion variant. Because Axis 2 stores structured engineering strings alongside numeric values, follow the exact syntax below when editing or replacing a variant so the parser extracts every parameter cleanly without raising data flags:

| Col | Header | Expected Format / Syntax | Example | Parsed Field(s) |
| :-: | :--- | :--- | :--- | :--- |
| **A** | `Engine variant` | `<family_num><letter> <Type> - <Propellant>` | `9a Hall - Xe` | `family_num` (`9`), `propulsion_type`, `propellant` (Family `15` = propellantless; Family `5` = single-burn solid) |
| **B** | `Isp @ op point (s)` | Numeric $I_{sp}$ in seconds (or blank/N/A for family 15) | `1600` | `isp_s` |
| **C** | `Thrust per head (N); throttle; heads` | Leading numeric thrust in Newtons; semicolon-separated throttle & head count (`1 head` / `1 module` / `1 tile` for explicit single-head) | `0.080; throttle 0.04-0.10; 1 head` | `thrust_per_head_n`, `is_explicit_single_head` |
| **D** | `Firing power (W); W per N` | Leading numeric firing power in Watts (supports commas; `<`, `>`, `~` flagged as bounds) | `1,350 W; 16,875 W/N` | `firing_power_w` |
| **E** | `Idle/housekeeping P (W); PPU eff.` | Leading numeric idle power in Watts | `15 W; 92%` | `idle_power_w` |
| **F** | `Dry-mass law: alpha (kg); beta (kg/kg)` | Exact keys `alpha=<num>` and `beta=<num>` | `alpha=6.50 kg; beta=0.12 kg/kg` | `alpha_kg` (fixed hardware mass), `beta_kg_per_kg` (tankage fraction of $m_p$) |
| **G** | `Total impulse per unit (N-s); max prop load (kg)` | Rated total impulse (`N-s`, `kN-s`, or `MN-s`) followed by `; <num> kg` max propellant load | `1.5 MN-s; 95 kg` | `rated_impulse_ns`, `max_prop_load_kg` |
| **H** | `Propellant density; storage state` | Informative reference string | `1.6 kg/L; Supercritical gas` | `raw_density` (displayed in audit notes) |
| **I** | `Envelope vol head/PPU/tank (cm3 or U)` | Volume in `U` (`1U = 1.0 L`), `L`, or `cm3` (`1000 cm3 = 1.0 L`) | `4.5U system` or `2,500 cm3` | `system_volume_l` (Volume Gate) |
| **J** | `Min impulse bit (N-s); pulse-mode cap.` | Informative reference string | `1.0e-3 N-s; Yes` | `raw_mib` |
| **K** | `Duty cycle / max single burn (s)` | Optional `; <num> s` max single-burn duration | `Continuous; 3600 s` | `max_single_burn_s` |
| **L** | `Lifetime throughput (kg)` | Leading `<num> kg` (supports `~`, `>`, commas) | `120 kg` | `lifetime_throughput_kg` (Lifetime Gate) |
| **N** | `Heritage / cost notes` | Informative TRL/cost summary | `Flight proven (TRL 9)` | `raw_heritage_cost` |

---

### 4.4 Detailed Schema of Axis 3 & Axis 4 (Spacecraft Classes & Defaults)

**Axis 3 (`Axis 3 integration- manodipan`, Columns `B..F` = `C1..C5`):**

| Row | Subsystem Wet-Mass Fraction | Description |
| :-: | :--- | :--- |
| `2` | `structure` | Primary & secondary spacecraft structure fraction of launch wet mass |
| `3` | `attitude control (reaction wheels)` | ADCS hardware wet-mass fraction |
| `4` | `thermal system` | Passive/active thermal control wet-mass fraction |
| `5` | `batteries + power generation (excl. propulsion share)` | Non-propulsion bus power wet-mass fraction |
| `6` | `propulsion dry (reference)` | Reference propulsion dry fraction (used for baseline comparison) |
| `7` | `propellant (reference)` | Reference propellant fraction (used for baseline comparison) |

**Axis 4 (`Axis 4 evaluation- manodipan`):**

- **Global Model Defaults (`B12:B17`):**
  - `B12`: $\Delta v$ design multiplier (default `1.10`)
  - `B13`: Duty fraction (default `0.50`)
  - `B14`: Propulsion solar array specific power, `W/kg` (default `65.0`)
  - `B15`: Propulsion buffer battery specific energy, `Wh/kg` (default `200.0`)
  - `B16`: Propulsion buffer battery duration, `h` (default `0.583` ≈ 35 min eclipse/firing buffer)
  - `B17`: Standard gravity $g_0$, `m/s²` (default `9.80665`)
- **Spacecraft Size-Class Envelopes (`A21:F25`):**
  - Col `A`: Class code (`C1`–`C5`)
  - Col `B`: Lower wet-mass bound (`kg`)
  - Col `C`: Upper wet-mass bound (`kg`; blank/empty for unbounded `C5`)
  - Col `D`: Max propulsion firing power limit (`W`)
  - Col `E`: Max propulsion volume limit (`L`; `0` or blank = unscreened)
  - Col `F`: Engineering basis note
- **Default Mission Time Windows (`A30:C38`):**
  - Col `A`: Mission key (matches Axis 1 Col `B`)
  - Col `C`: Default mission time window (`days`)

---

### 4.5 How to Customize the Database Safely

1. **Modifying an existing thruster's specs (e.g., updating a Hall thruster's $I_{sp}$, thrust, or $\alpha/\beta$):**
   - Open `data/satellite_propulsion_database_v6.xlsx` → sheet `Grid 40x13- axis 2 satwik`.
   - Edit the target row (`2..41`) preserving the unit/delimiter conventions in Section 4.3.
   - Save the workbook and restart ADPT (or point `ADPT_DB_PATH` to your edited copy).
2. **Changing spacecraft class limits or bus mass fractions:**
   - For temporary trade-study sensitivity sweeps, use **Tab 3 — Model Assumptions → Per-Class Constraint Overrides** in the UI without touching the Excel file.
   - For permanent baseline changes, edit `Axis 3` (`B2:F7`) or `Axis 4` (`A21:F25` / `B12:B17`) and save.
3. **Adding beyond 40 variants:**
   - Currently `engine/database.py` validates `len(variants) == 40` over rows `2..41` to guarantee strict parity with the v6 40-variant benchmark table. To expand to $N$ rows in a custom fork, replace the row loop `range(2, 42)` and the `len(variants) != 40` check in `engine/database.py` (`load_database`) with a dynamic non-empty row scan.
4. **Validating your customized workbook:**
   - Run `PYTHONPATH=. .venv/bin/python -c "from engine.database import load_database; db = load_database(); print(len(db.variants), 'variants loaded, sha256=', db.metadata.sha256[:12])"` to confirm zero parse errors before running full studies.
