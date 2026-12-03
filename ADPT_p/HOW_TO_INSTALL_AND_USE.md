# ADPT — Installation & Operational Guide

**ADPT** (*Astrodynamics & Propulsion Trade-Study*) is a self-contained, cross-platform (Linux, macOS, and Windows) engineering analysis project combining:

- **Stage 1 — Analytic Astrodynamics & 8-Gate Propulsion Screening** driven by the 4-Axis Excel database (`data/satellite_propulsion_database_v6.xlsx`).
- **Stage 2 — Live 3-DOF Basilisk Orbital Verification** (`engine/sim_runner.py` and standalone scripts in `scenarios/`), with optional 3D Vizard (`.bin`) export.

After initial virtual environment setup, the project runs **100% offline**.

---

## 1. Prerequisites

- **Python 3.10, 3.11, or 3.12** (Python 3.11 or 3.12 is recommended when installing prebuilt Basilisk `bsk` wheels).
- Internet access during initial `.venv` installation.
- *(Optional)* If you already maintain a separate Basilisk virtual environment, set `BSK_VENV=/path/to/basilisk/.venv` and install `requirements.txt` into it once — `run.sh` will use it automatically without duplicating Basilisk.

---

## 2. Environment Setup

### Linux / macOS

```bash
cd /path/to/ADPT_p

# Core installation (Analytic astrodynamics, Excel loader, screening, figures, tests):
./setup_venv.sh

# Full installation (Core + Basilisk 3-DOF orbital simulator):
./setup_venv.sh --with-basilisk
```

### Windows (10 / 11)

Open **Command Prompt** or **PowerShell** inside `ADPT_p\`:

```bat
cd C:\path\to\ADPT_p

REM Core installation (Analytic mode):
setup_venv.bat

REM Full installation (Core + Basilisk 3-DOF simulator):
setup_venv.bat --with-basilisk
```

---

## 3. Running the Verification Test Suite

**Linux / macOS:**
```bash
PYTHONPATH=. .venv/bin/pytest -v tests/
```

**Windows:**
```bat
set PYTHONPATH=.
.venv\Scripts\pytest.exe -v tests\
```

The test suite (80 automated tests) validates exact numerical parity with `data/satellite_propulsion_database_v6.xlsx`, 6-element Keplerian math, Auto Best Plan optimal strategies, all 14 MechJeb-style maneuver operations, chart rendering, report bundle export, and Basilisk 3-DOF numerical execution.

---

## 4. Launching the Local Interface

**Linux / macOS:**
```bash
./run.sh
```

**Windows:**
```bat
run.bat
```

Open **http://127.0.0.1:5000** in any modern browser.

### Environment Variables

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `HOST` | `0.0.0.0` | Network interface bind address |
| `PORT` | `5000` | Local HTTP port |
| `ADPT_DB_PATH` | `data/satellite_propulsion_database_v6.xlsx` | Optional path override for a customized propulsion Excel workbook |
| `BSK_VENV` | *(unset)* | Optional path to an existing external Basilisk virtual environment (`run.sh`) |

---

## 5. Engineering Workflow (4 Tabs)

1. **Tab 1 — Satellite Properties:** Select spacecraft wet-mass class (`C1`–`C5`), payload mass, cross-sectional drag area, and Payload/Bus eclipse battery sizing (kept strictly separate from the propulsion firing buffer battery). Click **Save & Confirm** to update the live spacecraft envelope preview.
2. **Tab 2 — Mission Details:** Choose **Mission Preset**, **Auto Best Plan** (custom 6-element initial & target Keplerian orbits with automatic optimal-split Hohmann / bi-elliptic / circular-to-elliptic optimization), or **MechJeb Maneuver Planner** (composable sequential burn chain across 14 astrodynamics operations). Configure launch vehicle delivery split (`LV Share %`), station keeping, and end-of-life disposal.
3. **Tab 3 — Model Assumptions:** Configure $\Delta v$ design margin, firing duty cycle, solar array specific power (`W/kg`) and areal density (`W/m²`), propulsion firing buffer battery sizing (`Wh/kg`, DoD, buffer hours), and optional per-class constraint overrides.
4. **Tab 4 — Report & Analysis:** Run Stage 1 trade-study screening across all 40 propulsion variants, optionally execute Stage 2 live Basilisk 3-DOF verification on the top-5 shortlist, inspect the 19-column Table 3.1 mass/performance matrix and Section 4 Glossary, print to PDF, or export a timestamped engineering report bundle (`complete_analysis.csv`, `report.html`, `report_summary.json`, `run_info.txt`, and figures) into `output/reports/`.
