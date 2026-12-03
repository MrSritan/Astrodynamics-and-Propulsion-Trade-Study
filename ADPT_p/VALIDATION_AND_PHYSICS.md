# ADPT — Physics Formulations & Validation Benchmarks

This document details the analytical astrodynamics equations, propulsion subsystem sizing laws, 8-gate screening criteria, and **Basilisk 3-DOF numerical validation results** implemented and verified in **ADPT** (*Astrodynamics & Propulsion Trade-Study*).

---

## 1. Physical Constants & Reference Frames

| Constant | Symbol | Value |
| :--- | :---: | :--- |
| Earth standard gravitational parameter | $\mu_\oplus$ | $3.986004418 \times 10^{14}\text{ m}^3/\text{s}^2$ |
| Earth equatorial radius | $R_\oplus$ | $6{,}378{,}137.0\text{ m}$ ($6{,}378.137\text{ km}$) |
| Standard gravity | $g_0$ | $9.80665\text{ m/s}^2$ |
| Earth practical SOI cap (bi-elliptic) | $r_{\text{SOI}}$ | $900{,}000\text{ km}$ |

### Coordinate Frames

1. **ECI (Earth-Centered Inertial, $X, Y, Z$):** Inertial Cartesian frame used for all 3D state vectors $(\mathbf{r}, \mathbf{v})$ and Basilisk integration.
2. **RTN (Local Orbital Radial–Transverse–Normal):**
   $$\hat{\mathbf{r}} = \frac{\mathbf{r}}{\|\mathbf{r}\|}, \qquad \hat{\mathbf{h}} = \frac{\mathbf{r} \times \mathbf{v}}{\|\mathbf{r} \times \mathbf{v}\|}, \qquad \hat{\mathbf{t}} = \hat{\mathbf{h}} \times \hat{\mathbf{r}}$$
   Every impulsive burn is decomposed into both $\Delta\mathbf{v}_{\text{RTN}} = [\Delta v_R, \Delta v_T, \Delta v_N]$ and $\Delta\mathbf{v}_{\text{ECI}}$.
3. **Node-Aligned 3-Axis Projection Frame (Figure 2.1):**
   To make orbital inclination, RAAN, and apsidal geometry visually unambiguous, ADPT projects all 3D trajectories onto three orthogonal axes aligned with the initial orbit's line of nodes:
   - **Axis 1 ($\hat{\mathbf{n}}$):** Line of Nodes ($\text{AN} \leftrightarrow \text{DN}$), $[\cos\Omega, \sin\Omega, 0]^T$
   - **Axis 2 ($\hat{\mathbf{z}}$):** North–South Polar Axis, $[0, 0, 1]^T$
   - **Axis 3 ($\hat{\mathbf{k}}$):** Equatorial Cross-Product Axis, $\hat{\mathbf{n}} \times \hat{\mathbf{z}}$

---

## 2. 6-Element Classical Keplerian Mechanics (`engine/kepler.py`)

Every orbit is represented by its full 6-element classical orbital state $(a, e, i, \Omega, \omega, \nu)$ (interchangeably specified via perigee/apogee altitudes $h_p, h_a$):

$$r_p = R_\oplus + h_p, \qquad r_a = R_\oplus + h_a, \qquad a = \frac{r_p + r_a}{2}, \qquad e = \frac{r_a - r_p}{r_a + r_p}, \qquad p = a(1 - e^2)$$

### 2.1 `coe_to_rv` ↔ `rv_to_coe` Round-Trip Verification

Equatorial ($i = 0^\circ$), circular ($e = 0$), polar ($i = 90^\circ$), and retrograde ($i > 90^\circ$) edge cases are handled without singularities using explicit node-vector and eccentricity-vector guards. Measured round-trip precision across all six canonical orbital regimes:

| Test Regime | Orbit $(h_p \times h_a\text{ km},\ i,\ \Omega,\ \omega,\ \nu)$ | $|\Delta h_p|$ (km) | $|\Delta h_a|$ (km) | $|\Delta i|$ (deg) | $|\Delta u|$ (deg) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| LEO Circular | $400 \times 400,\ 28.5^\circ,\ 30^\circ,\ 0^\circ,\ 45^\circ$ | $9.09 \times 10^{-13}$ | $2.73 \times 10^{-12}$ | $1.42 \times 10^{-14}$ | $0.00$ |
| GTO Elliptical | $250 \times 35{,}786,\ 28.5^\circ,\ 120^\circ,\ 178^\circ,\ 90^\circ$ | $1.82 \times 10^{-12}$ | $5.09 \times 10^{-11}$ | $0.00$ | $1.14 \times 10^{-13}$ |
| SSO Retrograde | $600 \times 620,\ 97.8^\circ,\ 245^\circ,\ 60^\circ,\ 210^\circ$ | $1.82 \times 10^{-12}$ | $1.82 \times 10^{-12}$ | $0.00$ | $5.68 \times 10^{-14}$ |
| Molniya HEO | $500 \times 39{,}873,\ 63.4^\circ,\ 45^\circ,\ 270^\circ,\ 15^\circ$ | $1.82 \times 10^{-12}$ | $8.00 \times 10^{-11}$ | $0.00$ | $0.00$ |
| GEO Equatorial | $35{,}786 \times 35{,}786,\ 0^\circ,\ 0^\circ,\ 0^\circ,\ 135^\circ$ | $1.46 \times 10^{-11}$ | $0.00$ | $0.00$ | $0.00$ |
| Polar Circular | $700 \times 700,\ 90^\circ,\ 180^\circ,\ 0^\circ,\ 300^\circ$ | $9.09 \times 10^{-13}$ | $9.09 \times 10^{-13}$ | $0.00$ | $0.00$ |

### 2.2 3D Orbital Plane Dihedral Angle & Relative Nodes

The exact 3D dihedral angle $\theta$ between two orbital planes $(i_1, \Omega_1)$ and $(i_2, \Omega_2)$ is computed from their unit angular-momentum vectors $\hat{\mathbf{h}}_1, \hat{\mathbf{h}}_2$:

$$\hat{\mathbf{h}}(i, \Omega) = \begin{bmatrix} \sin i \sin\Omega \\ -\sin i \cos\Omega \\ \cos i \end{bmatrix}, \qquad \theta = \arccos\!\left(\mathrm{clip}(\hat{\mathbf{h}}_1 \cdot \hat{\mathbf{h}}_2,\ -1,\ 1)\right)$$

The line of intersection (relative nodes) between two planes is $\mathbf{n}_{\text{rel}} = \hat{\mathbf{h}}_1 \times \hat{\mathbf{h}}_2$, mapped to exact true anomalies $(\nu_{\text{AN}}, \nu_{\text{DN}})$ on the current orbit. When `time_ref = OPTIMAL`, ADPT automatically evaluates orbital speed at both nodes and fires at the **higher, slower node** (for example, on a $400 \times 3{,}000\text{ km},\ \omega = 45^\circ$ orbit changing inclination $28.5^\circ \to 45^\circ$, auto-selecting Equatorial DN at $h = 2{,}501\text{ km}$ costs $1{,}810.1\text{ m/s}$ vs. $2{,}275.0\text{ m/s}$ at Equatorial AN at $h = 687\text{ km}$, saving **20.4% $\Delta v$**).

---

## 3. Auto Best Plan (`mode="custom"`) — Impulsive & Low-Thrust Optimization

Given initial and target orbits, `compute_mission_analysis` automatically compares all applicable transfer strategies and selects the minimum-$\Delta v$ impulsive plan alongside the continuous low-thrust spiral budget:

1. **Coplanar Hohmann ($r_1 \to r_2$, $\theta = 0$):**
   $$a_t = \frac{r_1 + r_2}{2}, \quad \Delta v_1 = \left|\sqrt{\mu\!\left(\frac{2}{r_1} - \frac{1}{a_t}\right)} - \sqrt{\frac{\mu}{r_1}}\right|, \quad \Delta v_2 = \left|\sqrt{\frac{\mu}{r_2}} - \sqrt{\mu\!\left(\frac{2}{r_2} - \frac{1}{a_t}\right)}\right|$$
2. **Golden-Section Optimal-Split Inclined Hohmann ($\theta > 0$):**
   Splits the 3D dihedral angle $\theta = \theta_1 + \theta_2$ across perigee and apogee to minimize total combined burn $\Delta v$:
   $$\min_{\theta_1 \in [0, \theta]} \left[\sqrt{v_{c1}^2 + v_{pt}^2 - 2 v_{c1} v_{pt}\cos\theta_1} + \sqrt{v_{at}^2 + v_{c2}^2 - 2 v_{at} v_{c2}\cos(\theta - \theta_1)}\right]$$
   *Benchmark (`LEO 400 km @ 28.5° → GEO 35,786 km @ 0°`):* Optimal split is $2.23^\circ$ at perigee + $26.27^\circ$ at apogee $\implies \mathbf{4{,}196.3\text{ m/s}}$ (vs. $4{,}221.5\text{ m/s}$ all-at-apogee, $5{,}367.6\text{ m/s}$ separate raise + turn, and $6{,}401.8\text{ m/s}$ all-at-perigee).
3. **3-Burn Bi-Elliptic Transfer ($r_2/r_1 > 11.94$, $\theta \approx 0$):**
   Searches intermediate apoapsis $r_b$ up to Earth's practical Hill sphere ($900{,}000\text{ km}$) and selects bi-elliptic automatically whenever it strictly beats 2-burn Hohmann.
   *Benchmark (`200 km → 100,000 km coplanar`):* Bi-elliptic ($r_b = 893{,}622\text{ km}$) = $\mathbf{4{,}063.2\text{ m/s}}$ vs. Hohmann $4{,}174.1\text{ m/s}$ (saves $110.9\text{ m/s}$ while staying inside Earth's SOI).
4. **Elliptic Transfer to Circular Apogee (`GTO → GEO`):**
   Single-burn vector apogee circularization combining speed raise and plane turn:
   $$\Delta v_{\text{comb}} = \sqrt{v_{a1}^2 + v_{c2}^2 - 2 v_{a1} v_{c2}\cos\theta}$$
   *Benchmark (`GTO 250 × 35,786 km @ 28.5° → GEO 0°`):* $\mathbf{1{,}833.3\text{ m/s}}$ (vs. $2{,}985.7\text{ m/s}$ for separate circularization + plane change — saving $1{,}152.4\text{ m/s}$).
5. **Circular Parking to Elliptical Target (`LEO → HEO / Molniya`):**
   Compares direct 1-burn perigee injection against a **2-burn golden-section optimal split** (Burn 1 raises apogee at perigee with small $\theta_1$; Burn 2 completes $\theta_2 = \theta - \theta_1$ cheaply at slow apogee $v_{a2}$):
   $$\min_{\theta_1 \in [0, \theta]} \left[\sqrt{v_{c1}^2 + v_{p2}^2 - 2 v_{c1} v_{p2}\cos\theta_1} + 2 v_{a2}\sin\!\left(\frac{\theta - \theta_1}{2}\right)\right]$$
   *Benchmark (`LEO 400 km @ 28.5° → HEO 400 × 35,786 km @ 0°`):* Optimal 2-burn split ($2.86^\circ$ perigee + $25.64^\circ$ apogee) = $\mathbf{3{,}155.4\text{ m/s}}$ vs. $4{,}945.4\text{ m/s}$ single-burn perigee injection (**saves $1{,}790.0\text{ m/s}$ / 36.2%**).
6. **Continuous Low-Thrust Spiral (Edelbaum):**
   $$\Delta v_{\text{Edelbaum}} = \sqrt{v_1^2 + v_2^2 - 2 v_1 v_2 \cos\!\left(\frac{\pi}{2}\theta\right)}$$
   Reduces identically to $|v_1 - v_2|$ for coplanar transfers ($\theta = 0$).

---

## 4. MechJeb-Style Composable Maneuver Planner (`mode="planner"`)

`execute_maneuver_plan` chains any sequence of the **14 orbital operations** below, applying exact 3D impulsive velocity increments $\mathbf{v}^+ = \mathbf{v}^- + \Delta\mathbf{v}_{\text{ECI}}$ at each burn and propagating the full 6-element state `(a, e, i, Ω, ω, ν)` into the next step:

| Category | Operation Code | Physics Summary & Verified Behavior |
| :--- | :--- | :--- |
| **Combined Simultaneous** | `COMBINED_TRANSFER_PLANE` | 2-burn golden-section split altitude transfer + 3D $(i, \Omega)$ rotation via spherical linear interpolation of $\hat{\mathbf{h}}$; quantifies exact $\Delta v$ savings vs. separate burns. |
| | `COMBINED_APSIDAL_PLANE` | Single node-aligned burn simultaneously changing opposite apsis altitude and rotating $(i, \Omega)$. |
| **Apsis & Shape** | `CHANGE_AP` | Tangential burn (default at periapsis) targeting new apoapsis altitude. |
| | `CHANGE_PE` | Tangential burn (default at apoapsis) targeting new periapsis altitude ($\ge 100\text{ km}$). |
| | `CIRCULARIZE` | Sets $v = \sqrt{\mu/r}$, $\gamma = 0$ at `APOAPSIS`, `PERIAPSIS`, `AT_ALTITUDE` (alias `AT_ALT`), or `FIXED_NU`. |
| | `ELLIPTICIZE` | Single burn setting both target $h_p$ and $h_a$ by solving exact radial & transverse $(v_r, v_t)$ components. |
| | `CHANGE_SMA` | Tangential speed change at chosen true anomaly targeting exact semi-major axis $a$. |
| **Plane & Orientation** | `CHANGE_INC` | Pure inclination change at optimal/slower equatorial node (`OPTIMAL`, `EQ_AN`/`AN`, `EQ_DN`/`DN`, `NEAREST_NODE`). |
| | `CHANGE_LAN` | Pure RAAN ($\Omega$) rotation at cheapest relative node (`OPTIMAL`, `REL_AN`, `REL_DN`). |
| | `MATCH_PLANES` | Simultaneous $(i, \Omega)$ plane matching at cheapest relative node. |
| | `CHANGE_ARG_PE` | Pure in-plane apsidal rotation $\Delta\omega$ at the higher-altitude exact ellipse intersection ($\nu = \Delta\omega/2 + 180^\circ$), preserving $(a, e, i, \Omega)$. |
| **Multi-Burn Transfers** | `HOHMANN` | 2-burn transfer to target circular altitude (node-aligned if plane changes). |
| | `BIELLIPTIC` | 3-burn transfer via high intermediate apoapsis $h_b$; aligns Burn 1 with the optimal relative node whenever $\theta > 0.05^\circ$ so Burn 2 at $h_b$ hits exact target $(i, \Omega)$ to $<0.05^\circ$. |
| | `RESONANT` | Sets orbital period to $(p/q)\,T_0$ via $a_{\text{new}} = a_0 (p/q)^{2/3}$ for constellation phasing. |

---

## 5. Propulsion Sizing & 8-Gate Screening (`engine/screening.py`)

For each of the 40 propulsion variants in `data/satellite_propulsion_database_v6.xlsx`, ADPT solves the closed-form spacecraft mass closure under class bus wet-mass fraction $f_{\text{bus}} = f_{\text{struct}} + f_{\text{ADCS}} + f_{\text{therm}} + f_{\text{pwr,bus}}$:

1. **Design $\Delta v$ & Propellant Mass Fraction:**
   $$\Delta v_{\text{design}} = m_{\Delta v} \cdot \Delta v_{\text{onboard}}, \qquad \phi_p = 1 - \exp\!\left(-\frac{\Delta v_{\text{design}}}{I_{sp}\,g_0}\right)$$
2. **Propulsion-Dedicated Power Hardware Mass:**
   $$m_{\text{array}} = \frac{P_{\text{fire}}}{\rho_{\text{array}}\;(\text{W/kg})}, \qquad A_{\text{array}} = \frac{P_{\text{fire}}}{\sigma_{\text{array}}\;(\text{W/m}^2)}, \qquad m_{\text{batt,prop}} = \frac{P_{\text{fire}}\,t_{\text{buf}}}{\text{DoD}\cdot e_{\text{batt}}\;(\text{Wh/kg})}$$
   *(Payload/Bus eclipse battery mass from Tab 1 is tracked separately and never mixed into $m_{\text{batt,prop}}$.)*
3. **Closed-Form Spacecraft Wet-Mass Closure:**
   $$M_{\text{fixed}} = M_{\text{payload}} + M_{\text{batt,payload}} + \alpha + m_{\text{array}} + m_{\text{batt,prop}}$$
   $$M_{\text{wet}} = \frac{M_{\text{fixed}}}{1 - f_{\text{bus}} - (1 + \beta)\,\phi_p}, \qquad m_p = \phi_p\,M_{\text{wet}}$$
   A positive denominator is required for physical mass closure; otherwise the variant fails the Mass Gate.
4. **Burn Time & Total Impulse:**
   $$I_{\text{tot}} = m_p\,I_{sp}\,g_0, \qquad t_{\text{burn}} = \frac{I_{\text{tot}}}{F}, \qquad t_{\text{elapsed}} = \frac{t_{\text{burn}}}{\eta_{\text{duty}}}$$
5. **8 Quantitative Feasibility Gates:**
   - **Gate 1 — Mass Envelope:** $M_{\text{wet,min}} \le M_{\text{wet}} \le M_{\text{wet,max}}$ (and positive closure denominator).
   - **Gate 2 — Time Window:** $t_{\text{elapsed}} \le T_{\text{window}}$ (mission schedule limit).
   - **Gate 3 — Power Limit:** $P_{\text{fire}} \le P_{\text{max,class}}$.
   - **Gate 4 — Rated Impulse:** $I_{\text{tot}} \le I_{\text{rated,unit}}$ (flags single-unit vs. scalable).
   - **Gate 5 — Max Propellant Load:** $m_p \le m_{p,\text{max}}$.
   - **Gate 6 — Lifetime Throughput:** $m_p \le m_{\text{life}}$.
   - **Gate 7 — Volume Envelope:** $V_{\text{sys}} \le V_{\text{max,class}}$ (when specified).
   - **Gate 8 — Operational Mode:** Single-burn solid rockets (`family 5`) fail multi-burn/SK missions; propellantless systems (`family 15`) are flagged appropriately.

All surviving candidates are labeled `CONDITIONAL` pending physical packaging, thermal dissipation, plume impingement, and ADCS disturbance verification.

---

## 6. Basilisk 3-DOF Numerical Validation Results

Stage 2 (`engine/sim_runner.py`) integrates shortlisted candidates in **Basilisk** (`bsk`) with two-body Earth gravity (`gravBodyFactory`), 30-day segmentation (staying safely below Basilisk's $2^{53}\text{ ns} \approx 104.25\text{ d}$ float nanosecond ceiling), and exact mass-depletion force scaling:

$$\mathbf{F}_{\text{cmd}}(t) = T \cdot \frac{m_0}{m(t)}\,\hat{\mathbf{u}}_{\text{ECI}}(t), \qquad m(t) = m_0 - \dot{m}\,t_{\text{active}}$$

### 6.1 Singularity-Free 3D Node Triggering (`ManeuverChainExecutorFSW`)

For composable MechJeb maneuver plans, each planned burn passes its exact analytical 3D ECI burn unit position $\hat{\mathbf{r}}_{\text{burn,ECI}}$ to `ManeuverChainExecutorFSW`. Thrust fires whenever $\hat{\mathbf{r}}(t) \cdot \hat{\mathbf{r}}_{\text{burn,ECI}} \ge \cos(32^\circ)$ along the local RTN burn unit vector, eliminating coordinate singularities for equatorial/circular orbits while tracking curved finite-burn arcs cleanly.

### 6.2 Measured Stage 1 (Analytic) vs. Stage 2 (Basilisk 3-DOF) Benchmarks

The table below reports actual measured verification runs executed via `run_basilisk_verification` in ADPT (C3/C4 spacecraft, `bsk` 3-DOF integration):

| Test Scenario | Candidate Thruster | Basilisk Mode | Analytic $\Delta v$ (m/s) | Basilisk $\Delta v$ (m/s) | Target Orbit | Achieved Basilisk Orbit | Outcome |
| :--- | :--- | :--- | :---: | :---: | :--- | :--- | :---: |
| **Auto Best Plan:** Coplanar LEO Raise ($400 \to 1{,}100\text{ km},\ 28.5^\circ$) | `2a Monoprop - hydrazine` | `orbit_transfer_spiral` | $367.5$ | $369.6$ ($+0.56\%$ grav. loss) | $1{,}100 \times 1{,}100\text{ km},\ 28.5^\circ$ | $1{,}094.5 \times 1{,}105.0\text{ km},\ 28.50^\circ$ | **PASS** |
| **Auto Best Plan:** Coplanar LEO Raise ($400 \to 1{,}100\text{ km},\ 28.5^\circ$) | `7a Resistojet - N2H4` | `orbit_transfer_spiral` | $367.5$ | $370.8$ ($+0.88\%$ grav. loss) | $1{,}100 \times 1{,}100\text{ km},\ 28.5^\circ$ | $1{,}097.6 \times 1{,}100.8\text{ km},\ 28.50^\circ$ | **PASS** |
| **MechJeb 2-Step:** `CHANGE_AP(1200)` + `CIRCULARIZE(Ap)` | `2a Monoprop - hydrazine` | `maneuver_chain` | $415.7$ | $415.7$ ($+0.00\%$) | $1{,}200 \times 1{,}200\text{ km},\ 28.5^\circ$ | $1{,}195.9 \times 1{,}204.0\text{ km},\ 28.50^\circ$ | **PASS** |
| **MechJeb Combined:** `COMBINED_TRANSFER_PLANE` ($400@28.5^\circ \to 900@32.5^\circ$, C3 1 N) | `2a Monoprop - hydrazine` | `maneuver_chain` (40 finite burns) | $589.3$ | $589.3$ ($+0.00\%$) | $900 \times 900\text{ km},\ 32.5^\circ$ | $876.5 \times 886.7\text{ km},\ 32.33^\circ$ | **PASS** |
| **MechJeb Combined:** `COMBINED_TRANSFER_PLANE` ($400@28.5^\circ \to 1{,}000@33.5^\circ$, C4) | `2a Monoprop - hydrazine` | `maneuver_chain` | $726.6$ | $726.6$ ($+0.00\%$) | $1{,}000 \times 1{,}000\text{ km},\ 33.5^\circ$ | $961.5 \times 979.3\text{ km},\ 33.39^\circ$ | **PASS** |

*Note on finite-burn arcs:* On `1 N` monopropellant thrusters executing multi-hundred m/s transfers, finite burn arcs naturally introduce $0.5\%$–$3\%$ gravity/cosine losses (visible as slightly lower achieved altitude of $876$–$979\text{ km}$ for a fixed impulsive $\Delta v$ budget), demonstrating why Stage 2 numerical verification provides real engineering value beyond impulsive Stage 1 screening.

### 6.3 Automated Test Suite Verification

All analytical, UI, export, and Basilisk 3-DOF checks are enforced by **80 automated tests** in `tests/`:

- `test_sprint1_parity.py` — Exact workbook parity against `satellite_propulsion_database_v6.xlsx` (40 variants, 5 classes, 8 gates).
- `test_sprint2_mission_math.py` — Hohmann, optimal-split plane change, bi-elliptic, Edelbaum spiral, SK & EOL budgets.
- `test_sprint3_web.py` & `test_v2_sprint3_ui_api.py` — Flask API endpoints, preview contracts, and UI template checks.
- `test_sprint4_basilisk_runner.py` & `test_v2_sprint5_basilisk_kepler.py` — Live 3-DOF Basilisk execution (`maneuver_chain`, Edelbaum yaw spiral, Vizard `.bin` export).
- `test_sprint5_charts_vizard.py` & `test_v2_sprint2_charts.py` — 3-Axis Orthogonal Orbit Projections, mass-stack & $\Delta v$ figures.
- `test_sprint6_exporter_e2e.py`, `test_sprint7_lv_share_and_orbit_shape.py`, `test_v2_sprint4_report_export.py` — LV handover, archival `report.html`, CSV, JSON, paired light-mode themes, and Section 4 Glossary.
- `test_v2_sprint1_engine.py` — 6-element Keplerian round-trips, all 14 MechJeb operations, 3D bi-elliptic plane nodes, Circular→Elliptical split optimization, Earth-SOI cap, and JSON preset CRUD.
