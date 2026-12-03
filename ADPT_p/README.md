# ADPT — Astrodynamics & Propulsion Trade-Study

**ADPT** is a self-contained spacecraft astrodynamics and propulsion trade-study engineering project built in Python. It couples a **6-element Keplerian maneuver engine**, an **8-gate propulsion subsystem screening model** backed by a 40-variant Excel propulsion database, and **live 3-DOF Basilisk numerical orbital verification**.

> **Documentation Map**
> - **[`PROJECT_OVERVIEW.md`](PROJECT_OVERVIEW.md)** — System architecture, 4-stage engineering workflow, repository layout, and the complete **Excel propulsion database schema & customization guide**.
> - **[`VALIDATION_AND_PHYSICS.md`](VALIDATION_AND_PHYSICS.md)** — Astrodynamics formulations, Auto Best Plan optimal strategies, all 14 MechJeb-style maneuver operations, propulsion sizing equations, and measured **Basilisk 3-DOF validation benchmarks**.
> - **[`HOW_TO_INSTALL_AND_USE.md`](HOW_TO_INSTALL_AND_USE.md)** — Cross-platform virtual environment setup (Linux, macOS, Windows), test verification, and local browser workflow.

---

## Key Capabilities

1. **Full 6-Element Classical Keplerian Orbital Mechanics (`engine/kepler.py`, `engine/mission_math.py`)**
   - Exact `coe_to_rv` ↔ `rv_to_coe` 3D transformations validated to machine precision ($<10^{-10}\text{ km}$, $<10^{-12}\text{ deg}$) across circular, elliptical, equatorial, inclined, polar, and retrograde orbits.
   - **Auto Best Plan (`mode="custom"`):** Automatically evaluates and selects the minimum-$\Delta v$ impulsive strategy across coplanar Hohmann, golden-section optimal-split inclined Hohmann ($\Delta\theta_1 + \Delta\theta_2$), 3-burn Earth-SOI-capped bi-elliptic ($r_2/r_1 > 11.94$), single-burn GTO→GEO combined apogee circularization, and 2-burn split Circular→Elliptical perigee raise + apogee plane change — alongside continuous low-thrust Edelbaum spirals.
   - **Composable MechJeb-Style Maneuver Planner (`mode="planner"`):** Chains arbitrary sequences across **14 orbital operations** (including simultaneous combined transfer + plane change, combined apsidal + plane burn, apsis/SMA/eccentricity shaping, node-gated inclination/RAAN/plane matching, apsidal rotation, bi-elliptic, and resonant phasing) with full 6-element state propagation and RTN/ECI burn vectors.
   - **Launch Vehicle Delivery Split & Mission Overhead:** Parameterized Launch Vehicle handover (`0%–100%` transfer share), station keeping (LEO atmospheric drag, MEO/GEO NSSK+EWSK), and post-mission disposal (de-orbit or +300 km graveyard).

2. **40-Variant Propulsion Database & 8-Gate Trade-Study Engine (`engine/database.py`, `engine/screening.py`)**
   - Reads `data/satellite_propulsion_database_v6.xlsx` (4-Axis database covering 40 propulsion variants across 15 families from cold gas, chemical monoprop/biprop, green propellants, and resistojets through Hall, gridded ion, FEEP, PPT, VAT, MPD, and propellantless systems).
   - Sizes spacecraft wet mass, propellant mass (Tsiolkovsky with design margin), fixed dry mass ($\alpha$), tankage ($\beta m_p$), propulsion-dedicated solar array mass/area (`W/kg`, `W/m²`), and propulsion firing buffer battery (strictly separated from Payload/Bus eclipse battery).
   - Screens every variant through **8 quantitative engineering gates** (Mass Envelope, Time Window, Power Limit, Rated Impulse, Propellant Load, Lifetime Throughput, Volume Envelope, and Operational Mode) and outputs a **19-column Table 3.1 trade matrix**.

3. **Live Basilisk 3-DOF Numerical Verification (`engine/sim_runner.py`, `scenarios/`)**
   - Executes real 3-DOF translational Basilisk simulations with 30-day segmentation, exact mass-depletion force scaling ($F_{\text{cmd}} = T \cdot m_0/m(t)$), singularity-free 3D ECI node triggering (`ManeuverChainExecutorFSW`), Edelbaum low-thrust yaw spirals, and LEO/GEO station-keeping controllers.
   - Exports 3D trajectory binaries (`.bin`) compatible with Basilisk **Vizard**.

4. **Technical Figures & Reproducible Report Bundles (`engine/plotting.py`, `engine/exporter.py`)**
   - Generates node-aligned **3-Axis Orthogonal Orbit Projections** (`AN–DN`, `North–South`, `Cross`), mission $\Delta v$ comparisons, 8-component mass-stack charts, and Basilisk telemetry overlays.
   - Exports timestamped light-mode archival bundles (`report.html`, `complete_analysis.csv`, `report_summary.json`, `run_info.txt` with workbook SHA-256 provenance, and high-DPI PNG figures) plus a structured **Section 4 Glossary**.

---

## Quick Start

### Linux / macOS

```bash
# 1. Core setup (analytic screening, figures, web interface, tests)
./setup_venv.sh

#    Or full setup including Basilisk 3-DOF orbital simulator (Python 3.10-3.12):
./setup_venv.sh --with-basilisk

# 2. Run the 80-test verification suite
PYTHONPATH=. .venv/bin/pytest -v tests/

# 3. Launch the local interface at http://127.0.0.1:5000
./run.sh
```

### Windows

```bat
setup_venv.bat --with-basilisk
set PYTHONPATH=.
.venv\Scripts\pytest.exe -v tests\
run.bat
```

---

## Repository Structure

```text
ADPT_p/
├── app.py                              # Flask backend, preview APIs, SSE Basilisk runner & bundle export
├── data/
│   └── satellite_propulsion_database_v6.xlsx   # 4-Axis propulsion & spacecraft-class workbook (editable)
├── engine/
│   ├── database.py                     # Strict 4-Axis Excel parser + SHA-256 provenance
│   ├── kepler.py                       # 6-element Keplerian mechanics & 14-op MechJeb planner
│   ├── mission_math.py                 # Auto Best Plan, presets, LV handover, SK & EOL budgets
│   ├── screening.py                    # Mass/power sizing, 8-gate screening & ranking engine
│   ├── sim_runner.py                   # Live Basilisk 3-DOF verification & Vizard .bin exporter
│   ├── plotting.py                     # 3-Axis orbit projections, Δv & mass-breakdown figures
│   ├── exporter.py                     # Archival report.html, CSV, JSON & run_info.txt bundler
│   └── presets.py                      # Structured JSON preset manager
├── scenarios/                          # Standalone Basilisk reference scripts (S1-S5 & sweeps)
├── templates/index.html                # 4-tab technical interface + light-mode formal report view
├── static/{style.css,app.js}           # Valyrian Steel dark workspace + 6 paired dark/light palettes
├── tests/                              # 80 automated verification tests (analytic, UI, export, Basilisk)
├── output/                             # Generated reports, Vizard .bin files & saved JSON presets
├── PROJECT_OVERVIEW.md                 # Architecture & Excel database customization guide
├── VALIDATION_AND_PHYSICS.md           # Astrodynamics math, sizing equations & Basilisk benchmarks
├── HOW_TO_INSTALL_AND_USE.md           # Installation & operational workflow guide
├── requirements.txt                    # Core Python dependencies
├── requirements-basilisk.txt           # Core + Basilisk (bsk) dependencies
├── setup_venv.{sh,bat}                 # Virtual environment setup scripts
└── run.{sh,bat}                        # Local launch scripts
```
