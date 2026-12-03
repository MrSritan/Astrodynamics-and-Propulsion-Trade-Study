"""
Sprint 5: Publication-Grade Engineering Charts (engine/plotting.py).

Uses Matplotlib's object-oriented Figure + FigureCanvasAgg API directly (no global
pyplot state) so chart rendering is 100% thread-safe under Flask and never leaks
figure handles.

Generates 4 core formal technical figures (plus 1 Basilisk 3-DOF telemetry figure
when Stage 2 verification data is present):

  1. orbit_geometry     — Figure 2.1: Orbital Transfer Geometry Schematic
                          (Earth, initial orbit, target orbit, transfer ellipse,
                          and live Basilisk 3-DOF ECI trajectory overlay if present)
  2. dv_breakdown       — Figure 2.2: Mission Δv Budget & Strategy Comparison
  3. mass_composition   — Figure 3.1: Spacecraft Wet Mass Stack across Top-5 Families
  4. pareto_prop_time   — Figure 3.2: Propellant Mass vs. Elapsed Time Trade-Off
  5. basilisk_altitude  — Figure 3.3: Basilisk 3-DOF Perigee/Apogee Altitude History
"""

from __future__ import annotations

import base64
import io
import math
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # Headless rendering for Windows/Linux servers

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Patch

from .kepler import (
    KeplerianOrbit,
    node_frame_basis,
    project_eci_to_node_frame,
    sample_orbit_3d_km,
)

R_EARTH_KM = 6378.137

ChartTheme = Literal["light", "dark"]

# Restrained aerospace technical report palette (Light Mode — Tab 4 Report & Print/PDF)
PALETTE = {
    "navy": "#143054",
    "slate": "#52667a",
    "teal": "#0f766e",
    "amber": "#c77800",
    "emerald": "#15803d",
    "crimson": "#9f1239",
    "violet": "#6d28d9",
    "sky": "#0284c7",
    "indigo": "#4338ca",
    "light_bg": "#f8fafc",
    "grid": "#d7e0ea",
    "earth": "#dbeafe",
    "earth_edge": "#2563eb",
    "ink": "#18222f",
    "muted": "#516072",
}

THEMES: Dict[str, Dict[str, str]] = {
    "light": {
        "fig_bg": "#ffffff",
        "ax_bg": "#fbfdff",
        "card_bg": "#f8fafc",
        "ink": "#18222f",
        "title": "#143054",
        "muted": "#516072",
        "spine": "#94a3b8",
        "grid": "#d7e0ea",
        "earth_fill": "#dbeafe",
        "earth_edge": "#2563eb",
        "init_orbit": "#64748b",
        "target_orbit": "#143054",
        "transfer": "#d97706",
        "handover": "#7c3aed",
        "burn_1": "#d97706",
        "burn_2": "#be123c",
        "basilisk": "#15803d",
        "node_axis": "#94a3b8",
        "edge": "#ffffff",
        "ceiling": "#9f1239",
        "legend_bg": "#ffffff",
        # 8-component mass stack colors (distinct, print-friendly)
        "m_payload": "#143054",
        "m_pay_batt": "#4338ca",
        "m_bus": "#64748b",
        "m_alpha": "#0f766e",
        "m_tank": "#0284c7",
        "m_array": "#eab308",
        "m_prop_batt": "#7c3aed",
        "m_propellant": "#d97706",
        "m_margin": "#cbd5e1",
    },
    "dark": {
        # GTK3 Valyrian Steel / Molten Steel Matplotlib Theme (Tab 2 live previews)
        "fig_bg": "#111317",
        "ax_bg": "#181c23",
        "card_bg": "#1f242d",
        "ink": "#eceff4",
        "title": "#eceff4",
        "muted": "#9aa4b4",
        "spine": "#343c4a",
        "grid": "#272d38",
        "earth_fill": "#1c2d30",
        "earth_edge": "#83c9c2",
        "init_orbit": "#9aa4b4",
        "target_orbit": "#2dd4bf",
        "transfer": "#f59e0b",
        "handover": "#cbd5e1",
        "burn_1": "#ff8547",
        "burn_2": "#ef4444",
        "basilisk": "#38c172",
        "node_axis": "#4b5563",
        "edge": "#111317",
        "ceiling": "#ef4444",
        "legend_bg": "#181c23",
        # 8-component mass stack colors (Valyrian & Molten Steel contrast)
        "m_payload": "#7aa2c4",
        "m_pay_batt": "#94a3b8",
        "m_bus": "#525d70",
        "m_alpha": "#38c172",
        "m_tank": "#cbd5e1",
        "m_array": "#f59e0b",
        "m_prop_batt": "#ff944d",
        "m_propellant": "#f97316",
        "m_margin": "#475569",
    },
}

BSK_SERIES_COLORS = ["#15803d", "#0369a1", "#b45309", "#7c3aed", "#be123c"]


def _get_theme(theme: ChartTheme = "light") -> Dict[str, str]:
    return THEMES["dark"] if theme == "dark" else THEMES["light"]


def _fig_to_png_bytes(fig: Figure, dpi: int = 150) -> bytes:
    buf = io.BytesIO()
    FigureCanvasAgg(fig)
    fig.savefig(buf, format="png", dpi=dpi, facecolor=fig.get_facecolor(), bbox_inches="tight", pad_inches=0.14)
    return buf.getvalue()


def _png_to_data_uri(png_bytes: bytes) -> str:
    b64 = base64.b64encode(png_bytes).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _style_axis(ax, theme: ChartTheme = "light") -> None:
    th = _get_theme(theme)
    ax.set_facecolor(th["ax_bg"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(th["spine"])
    ax.spines["bottom"].set_color(th["spine"])
    ax.tick_params(colors=th["ink"], labelsize=8.5)
    ax.grid(True, linestyle="--", linewidth=0.55, color=th["grid"], alpha=0.85)
    ax.set_axisbelow(True)


def _ellipse_xy(rp_km: float, ra_km: float, n: int = 240, rotate_rad: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """Compute 2D orbital ellipse coordinates (focus at origin, perigee at +x)."""
    a = 0.5 * (rp_km + ra_km)
    e = (ra_km - rp_km) / max(1e-6, (ra_km + rp_km))
    nu = np.linspace(0.0, 2.0 * math.pi, n)
    r = a * (1.0 - e * e) / (1.0 + e * np.cos(nu))
    x = r * np.cos(nu + rotate_rad)
    y = r * np.sin(nu + rotate_rad)
    return x, y


def _compress_radius(r_km: np.ndarray, use_log: bool) -> np.ndarray:
    """Optional radial log-compression above Earth surface when GEO/Lunar dwarfs LEO."""
    if not use_log:
        return r_km
    # Map Earth radius -> 1.0, higher radii -> 1.0 + log10(r / R_E) * 2.2
    ratio = np.maximum(1.0, r_km / R_EARTH_KM)
    return R_EARTH_KM * (1.0 + 2.2 * np.log10(ratio))


def _map_xy(x: np.ndarray, y: np.ndarray, use_log: bool) -> Tuple[np.ndarray, np.ndarray]:
    if not use_log:
        return x, y
    r = np.hypot(x, y)
    r_new = _compress_radius(r, True)
    scale = np.where(r > 1e-6, r_new / r, 1.0)
    return x * scale, y * scale


# =============================================================================
# Figure 2.1 — Orbital Transfer Geometry & Live Basilisk 3-DOF Overlay
# =============================================================================

def render_orbit_geometry_png(
    report: Dict[str, Any],
    basilisk_results: Optional[Dict[str, Any]] = None,
) -> bytes:
    inp = report["inputs"]
    mission = report["mission"]

    hp1 = float(inp["hp1_km"])
    ha1 = max(hp1, float(inp["ha1_km"]))
    hp2 = float(inp["hp2_km"])
    ha2 = max(hp2, float(inp["ha2_km"]))
    rp1, ra1 = R_EARTH_KM + hp1, R_EARTH_KM + ha1
    rp2, ra2 = R_EARTH_KM + hp2, R_EARTH_KM + ha2

    r_max = max(ra1, ra2)
    use_log = (r_max / R_EARTH_KM) > 4.2

    fig = Figure(figsize=(5.6, 4.4), dpi=150, facecolor="#ffffff")
    ax = fig.add_subplot(111)
    ax.set_facecolor("#fbfdff")
    ax.set_aspect("equal", adjustable="box")

    # Earth disk
    earth = Circle(
        (0.0, 0.0),
        R_EARTH_KM,
        facecolor=PALETTE["earth"],
        edgecolor=PALETTE["earth_edge"],
        linewidth=1.2,
        zorder=2,
        label="Earth (R_E = 6,378 km)",
    )
    ax.add_patch(earth)
    ax.text(0.0, 0.0, "Earth", ha="center", va="center", fontsize=8.5, fontweight="bold", color=PALETTE["navy"], zorder=5)

    # Initial orbit
    x1, y1 = _map_xy(*_ellipse_xy(rp1, ra1), use_log)
    ax.plot(
        x1, y1,
        color=PALETTE["slate"],
        linestyle="--",
        linewidth=1.5,
        label=f"Initial: {hp1:,.0f}×{ha1:,.0f} km ({inp['inc1_deg']:g}°)",
        zorder=3,
    )

    # Target orbit (or disposal ring if station-keeping-only)
    is_xfer = bool(mission.get("is_orbit_transfer", False))
    if is_xfer:
        x2, y2 = _map_xy(*_ellipse_xy(rp2, ra2), use_log)
        ax.plot(
            x2, y2,
            color=PALETTE["navy"],
            linestyle="-",
            linewidth=1.8,
            label=f"Target: {hp2:,.0f}×{ha2:,.0f} km ({inp['inc2_deg']:g}°)",
            zorder=4,
        )

        # Option A LV Separation / Handover Orbit (when Part LV / Part Sat is selected)
        ho = mission.get("handover_orbit")
        if (
            mission.get("effective_lv_delivery") == "partial_lv"
            and ho
            and inp.get("deep_space_type", "none") == "none"
        ):
            rp_sep = R_EARTH_KM + float(ho["hp_km"])
            ra_sep = R_EARTH_KM + max(float(ho["ha_km"]), float(ho["hp_km"]))
            xs_ho, ys_ho = _map_xy(*_ellipse_xy(rp_sep, ra_sep), use_log)
            ax.plot(
                xs_ho, ys_ho,
                color=PALETTE["violet"],
                linestyle="-.",
                linewidth=1.65,
                label=f"LV Separation ({ho['lv_share_pct']:.0f}%): {ho['hp_km']:,.0f}×{ho['ha_km']:,.0f} km",
                zorder=5,
            )

        # Hohmann transfer ellipse connecting perigee of inner to apogee of outer
        r_tx_p = min(rp1, rp2)
        r_tx_a = max(ra1, ra2)
        if abs(r_tx_a - r_tx_p) > 20.0:
            xt, yt = _map_xy(*_ellipse_xy(r_tx_p, r_tx_a), use_log)
            half = len(xt) // 2 + 1
            ax.plot(
                xt[:half], yt[:half],
                color=PALETTE["amber"],
                linestyle=":",
                linewidth=1.9,
                label=f"Hohmann Transfer ({mission['transfer_dv_impulsive_mps']:,.0f} m/s)",
                zorder=5,
            )
            # Mark Δv1 and Δv2 burn nodes
            ax.scatter([xt[0]], [yt[0]], color=PALETTE["amber"], s=34, zorder=6)
            ax.scatter([xt[half - 1]], [yt[half - 1]], color=PALETTE["crimson"], s=34, zorder=6)
    else:
        # Station-keeping / disposal orbit view
        disp = mission.get("disposal_resolved", "none")
        if disp == "graveyard":
            xg, yg = _map_xy(*_ellipse_xy(rp1 + 300.0, ra1 + 300.0), use_log)
            ax.plot(xg, yg, color=PALETTE["amber"], linestyle=":", linewidth=1.4, label="Graveyard (+300 km)", zorder=3)
        elif disp == "deorbit":
            xd, yd = _map_xy(*_ellipse_xy(R_EARTH_KM + 80.0, ra1), use_log)
            ax.plot(xd, yd, color=PALETTE["crimson"], linestyle=":", linewidth=1.3, label="De-orbit Perigee (80 km)", zorder=3)

    # Overlay live Basilisk 3-DOF orbital-plane trajectory (anti-aliased)
    bsk_plotted = False
    if basilisk_results:
        for vname, vr in basilisk_results.items():
            if vr.get("provenance") != "SIMULATED (Basilisk)":
                continue
            tel = vr.get("telemetry") or {}
            hp_arr = tel.get("hp_km") or []
            ha_arr = tel.get("ha_km") or []
            xs = tel.get("x_km") or []
            ys = tel.get("y_km") or []
            mode = vr.get("sim_mode", "")
            short_code = vname.split(" ")[0]

            if mode == "orbit_transfer_spiral" and len(hp_arr) >= 4:
                # Reconstruct a smooth, non-aliased orbital-plane spiral directly from
                # Basilisk's simulated semi-major axis history r(t) = R_E + 0.5*(hp + ha).
                r_prof = R_EARTH_KM + 0.5 * (np.asarray(hp_arr, dtype=float) + np.asarray(ha_arr, dtype=float))
                revs_sim = float(vr.get("sim_revs_count") or 5.0)
                draw_turns = min(max(3.0, revs_sim), 6.5)
                s_src = np.linspace(0.0, 1.0, len(r_prof))
                s_dst = np.linspace(0.0, 1.0, 900)
                r_smooth = np.interp(s_dst, s_src, r_prof)
                theta = s_dst * (2.0 * math.pi * draw_turns)
                bx, by = _map_xy(r_smooth * np.cos(theta), r_smooth * np.sin(theta), use_log)
                rev_lbl = f"{int(round(revs_sim)):,} revs" if revs_sim >= 1 else "spiral"
                ax.plot(
                    bx, by,
                    color=PALETTE["emerald"],
                    linewidth=1.15,
                    alpha=0.88,
                    label=f"Basilisk 3-DOF Spiral ({short_code} · {rev_lbl})",
                    zorder=6,
                )
                bsk_plotted = True
                break

            if mode == "orbit_transfer_impulsive" and len(xs) >= 8:
                bx, by = _map_xy(np.asarray(xs, dtype=float), np.asarray(ys, dtype=float), use_log)
                ax.plot(
                    bx, by,
                    color=PALETTE["emerald"],
                    linewidth=1.5,
                    alpha=0.9,
                    label=f"Basilisk 3-DOF Finite-Burn ({short_code})",
                    zorder=6,
                )
                bsk_plotted = True
                break

            if mode in ("leo_station_keeping", "geo_station_keeping") and len(hp_arr) >= 3:
                r_mean = R_EARTH_KM + float(np.mean(0.5 * (np.asarray(hp_arr) + np.asarray(ha_arr))))
                bx, by = _map_xy(*_ellipse_xy(r_mean, r_mean), use_log)
                ax.plot(
                    bx, by,
                    color=PALETTE["emerald"],
                    linewidth=1.7,
                    linestyle="-",
                    alpha=0.9,
                    label=f"Basilisk 3-DOF Held Orbit ({short_code})",
                    zorder=6,
                )
                bsk_plotted = True
                break

    # Axis limits
    max_mapped = float(_compress_radius(np.array([r_max]), use_log)[0])
    lim = max(max_mapped * 1.18, R_EARTH_KM * 1.38)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94a3b8")
    ax.spines["bottom"].set_color("#94a3b8")
    ax.grid(True, linestyle="--", linewidth=0.5, color=PALETTE["grid"], alpha=0.75)

    if use_log:
        ax.set_xlabel("Log-Compressed Orbital-Plane Schematic (not to linear scale)", fontsize=8.3, color=PALETTE["muted"], labelpad=6)
        ax.set_ylabel("Orbital-Plane Y (compressed)", fontsize=8.3, color=PALETTE["muted"])
        ax.set_xticks([])
        ax.set_yticks([])
    else:
        ax.set_xlabel("Orbital-Plane X (km)", fontsize=8.5, color=PALETTE["ink"], labelpad=6)
        ax.set_ylabel("Orbital-Plane Y (km)", fontsize=8.5, color=PALETTE["ink"])
        ax.tick_params(labelsize=8)

    title_suffix = " + Basilisk 3-DOF Overlay" if bsk_plotted else ""
    ax.set_title(f"Orbital Geometry Schematic{title_suffix}", fontsize=10, fontweight="bold", color=PALETTE["navy"], pad=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=True, facecolor="#ffffff", edgecolor=PALETTE["grid"], fontsize=7.4)

    return _fig_to_png_bytes(fig)


# =============================================================================
# Figure 2.2 — Mission Δv Budget Breakdown & Strategy Comparison
# =============================================================================

def render_dv_breakdown_png(report: Dict[str, Any]) -> bytes:
    mission = report["mission"]
    inp = report["inputs"]

    fig = Figure(figsize=(6.0, 4.6), dpi=150, facecolor="#ffffff")
    gs = fig.add_gridspec(2, 1, height_ratios=[0.95, 1.35], hspace=0.92)

    # Top subplot: Component Δv Budget (horizontal stacked bar: LV vs On-board + Margin)
    ax1 = fig.add_subplot(gs[0])
    _style_axis(ax1)

    xfer_imp = float(mission["transfer_dv_impulsive_mps"])
    sk_dv = float(mission["sk_dv_total_mps"])
    disp_dv = float(mission["disposal_dv_mps"])
    lv_dv = float(mission["lv_contribution_dv_mps"])
    onboard_imp = float(mission["onboard_dv_impulsive_mps"])
    design_dv = float(mission["design_dv_mps"])
    margin_dv = max(0.0, design_dv - onboard_imp)

    # If benchmark mission has onboard_dv without explicit transfer/SK/disp split
    accounted = xfer_imp + sk_dv + disp_dv
    other_onboard = max(0.0, onboard_imp - accounted) if lv_dv == 0 else 0.0

    # Stack bars for On-board Design Budget vs Total Mission
    bars = [
        ("On-Board\nDesign Δv", [
            ("Transfer", max(0.0, xfer_imp - lv_dv), PALETTE["navy"]),
            ("Station Keeping", sk_dv, PALETTE["teal"]),
            ("Disposal", disp_dv, PALETTE["amber"]),
            ("Benchmark Alloc.", other_onboard, "#475569"),
            ("Design Margin", margin_dv, "#94a3b8"),
        ]),
    ]
    if lv_dv > 0.5:
        bars.append((
            "Launch Vehicle\nContribution",
            [("LV Injection", lv_dv, "#60a5fa")],
        ))

    y_pos = np.arange(len(bars))
    legend_handles: Dict[str, Patch] = {}
    max_x = max(design_dv, lv_dv, 10.0)

    for yi, (_, segs) in enumerate(bars):
        left = 0.0
        for name, val, color in segs:
            if val <= 0.05:
                continue
            ax1.barh(yi, val, left=left, height=0.52, color=color, edgecolor="#ffffff", linewidth=0.6)
            left += val
            if name not in legend_handles:
                legend_handles[name] = Patch(facecolor=color, label=name)
        ax1.text(left + max_x * 0.015, yi, f"{left:,.1f} m/s", va="center", ha="left", fontsize=8.5, fontweight="bold", color=PALETTE["ink"])

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([b[0] for b in bars], fontsize=8.5)
    ax1.set_xlim(0, max_x * 1.24)
    ax1.set_xlabel("Velocity Increment Δv (m/s)", fontsize=8.5, color=PALETTE["ink"])
    ax1.set_title("Mission Δv Budget Allocation", fontsize=9.8, fontweight="bold", color=PALETTE["navy"], pad=6)
    if legend_handles:
        ax1.legend(handles=list(legend_handles.values()), loc="upper center", bbox_to_anchor=(0.5, -0.44), ncol=3, frameon=False, fontsize=7.6)

    # Bottom subplot: Transfer Strategy Comparison
    ax2 = fig.add_subplot(gs[1])
    _style_axis(ax2)

    strategies = mission.get("strategies") or []
    if strategies:
        labels = []
        vals = []
        colors = []
        for st in strategies:
            nm = st["name"]
            if len(nm) > 22:
                # Wrap cleanly at word boundary onto 2 lines
                words = nm.split()
                line1, line2 = [], []
                for wd in words:
                    if sum(len(w) + 1 for w in line1) + len(wd) <= 22:
                        line1.append(wd)
                    else:
                        line2.append(wd)
                nm = (" ".join(line1) + "\n" + " ".join(line2)).strip()
            labels.append(nm)
            vals.append(float(st["dv_mps"]))
            if st.get("is_optimal_impulsive"):
                colors.append(PALETTE["emerald"])
            elif "spiral" in st["name"].lower():
                colors.append(PALETTE["amber"])
            else:
                colors.append(PALETTE["slate"])

        y2 = np.arange(len(labels))
        ax2.barh(y2, vals, height=0.58, color=colors, edgecolor="#ffffff", linewidth=0.6)
        vmax = max(vals) if vals else 10.0
        for yi, v in enumerate(vals):
            ax2.text(v + vmax * 0.015, yi, f"{v:,.1f} m/s", va="center", ha="left", fontsize=8, color=PALETTE["ink"])
        ax2.set_yticks(y2)
        ax2.set_yticklabels(labels, fontsize=7.8)
        ax2.invert_yaxis()
        ax2.set_xlim(0, vmax * 1.24)
    else:
        ax2.text(0.5, 0.5, "Single-phase mission (no alternate transfer strategies).", ha="center", va="center", fontsize=8.5, color=PALETTE["muted"], transform=ax2.transAxes)

    ax2.set_xlabel("Strategy Δv (m/s)", fontsize=8.5, color=PALETTE["ink"])
    ax2.set_title("Transfer Strategy Comparison (Green = Impulsive Optimum)", fontsize=9.2, fontweight="bold", color=PALETTE["navy"], pad=6)

    fig.subplots_adjust(left=0.28, right=0.96, top=0.92, bottom=0.10, hspace=0.95)
    return _fig_to_png_bytes(fig)


# =============================================================================
# Figure 3.1 — Spacecraft Wet Mass Composition Stack (Top-5 Shortlist)
# =============================================================================

def render_mass_composition_png(report: Dict[str, Any]) -> bytes:
    inp = report["inputs"]
    shortlist = report["screening"].get("shortlist_top5") or []
    m_max = inp["mass_range_kg"][1]
    b_frac = float(inp["non_prop_bus_fraction"])
    payload_kg = float(inp["payload_kg"])

    fig = Figure(figsize=(5.8, 4.3), dpi=150, facecolor="#ffffff")
    ax = fig.add_subplot(111)
    _style_axis(ax)

    if not shortlist:
        ax.text(
            0.5, 0.5,
            "No propulsion family survived all screening gates.\nAdjust payload, class, or mission window to inspect mass stacks.",
            ha="center", va="center", fontsize=9, color=PALETTE["muted"], transform=ax.transAxes,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title("Spacecraft Wet Mass Composition — Top-5 Shortlist", fontsize=10, fontweight="bold", color=PALETTE["navy"])
        fig.tight_layout()
        return _fig_to_png_bytes(fig)

    labels = []
    pl_arr = []
    bus_arr = []
    prop_dry_arr = []
    prop_arr = []
    res_arr = []
    totals = []

    for row in shortlist:
        short_name = f"#{row['rank']} {row['propulsion_type']}\n({row['propellant']})"
        labels.append(short_name)
        m_wet = float(row["satellite_wet_kg"])
        m_prop = float(row["propellant_kg"])
        # Note: Axis-4 propulsion_dry_kg already includes power_addon_kg (p)
        m_prop_dry = float(row["propulsion_dry_kg"])
        m_bus = b_frac * m_wet
        m_res = max(0.0, m_wet - (payload_kg + m_bus + m_prop_dry + m_prop))

        pl_arr.append(payload_kg)
        bus_arr.append(m_bus)
        prop_dry_arr.append(m_prop_dry)
        prop_arr.append(m_prop)
        res_arr.append(m_res)
        totals.append(m_wet)

    x = np.arange(len(labels))
    w = 0.56
    pl_a = np.array(pl_arr)
    bus_a = np.array(bus_arr)
    pd_a = np.array(prop_dry_arr)
    pr_a = np.array(prop_arr)
    rs_a = np.array(res_arr)

    ax.bar(x, pl_a, width=w, color=PALETTE["navy"], label="Payload", edgecolor="#ffffff", linewidth=0.6)
    ax.bar(x, bus_a, width=w, bottom=pl_a, color=PALETTE["slate"], label=f"Non-Prop Bus ({b_frac*100:.1f}%)", edgecolor="#ffffff", linewidth=0.6)
    ax.bar(x, pd_a, width=w, bottom=pl_a + bus_a, color=PALETTE["teal"], label="Propulsion Dry + Power", edgecolor="#ffffff", linewidth=0.6)
    ax.bar(x, pr_a, width=w, bottom=pl_a + bus_a + pd_a, color=PALETTE["amber"], label="Propellant", edgecolor="#ffffff", linewidth=0.6)
    if np.any(rs_a > 0.05):
        ax.bar(x, rs_a, width=w, bottom=pl_a + bus_a + pd_a + pr_a, color="#cbd5e1", label="Class-Floor Margin", edgecolor="#ffffff", linewidth=0.6)

    y_top = max(totals) * 1.22
    if m_max is not None:
        ax.axhline(float(m_max), color=PALETTE["crimson"], linestyle="--", linewidth=1.3, label=f"{inp['class_code']} Ceiling ({m_max:g} kg)")
        y_top = max(y_top, float(m_max) * 1.12)

    for xi, tot in enumerate(totals):
        ax.text(xi, tot + y_top * 0.018, f"{tot:.2f} kg", ha="center", va="bottom", fontsize=8, fontweight="bold", color=PALETTE["ink"])

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylim(0, y_top)
    ax.set_ylabel("Spacecraft Mass (kg)", fontsize=8.5, color=PALETTE["ink"])
    ax.set_title(f"Spacecraft Wet Mass Composition — {inp['class_code']} Shortlist", fontsize=10, fontweight="bold", color=PALETTE["navy"], pad=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=3, frameon=False, fontsize=7.4)

    fig.tight_layout()
    return _fig_to_png_bytes(fig)


# =============================================================================
# Figure 3.2 — Propellant Mass vs. Transfer / Burn Time Pareto Trade-Off
# =============================================================================

def render_pareto_png(report: Dict[str, Any]) -> bytes:
    screening = report["screening"]
    all_winners = screening.get("all_family_winners") or screening.get("shortlist_top5") or []
    top5_names = {r["variant_name"] for r in (screening.get("shortlist_top5") or [])}

    fig = Figure(figsize=(5.8, 4.3), dpi=150, facecolor="#ffffff")
    ax = fig.add_subplot(111)
    _style_axis(ax)

    pts = [
        r for r in all_winners
        if r.get("elapsed_burn_days") is not None
        and r.get("propellant_kg") is not None
        and float(r["elapsed_burn_days"]) > 0
        and float(r["propellant_kg"]) > 0
    ]

    if not pts:
        ax.text(
            0.5, 0.5,
            "No surviving propulsion families with finite burn time & propellant mass.",
            ha="center", va="center", fontsize=9, color=PALETTE["muted"], transform=ax.transAxes,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title("Propellant Mass vs. Elapsed Time Trade-Off", fontsize=10, fontweight="bold", color=PALETTE["navy"])
        fig.tight_layout()
        return _fig_to_png_bytes(fig)

    # Separate chemical/thermal (Isp < 500 s) vs. electric (Isp >= 500 s)
    chem_x, chem_y = [], []
    ep_x, ep_y = [], []
    for r in pts:
        t_d = float(r["elapsed_burn_days"])
        m_p = float(r["propellant_kg"])
        if float(r["isp_s"]) >= 500.0:
            ep_x.append(t_d)
            ep_y.append(m_p)
        else:
            chem_x.append(t_d)
            chem_y.append(m_p)

    # Compute Pareto-optimal frontier (minimize BOTH elapsed_days AND propellant_kg)
    sorted_pts = sorted(pts, key=lambda r: (float(r["elapsed_burn_days"]), float(r["propellant_kg"])))
    pareto_x, pareto_y = [], []
    best_prop = float("inf")
    for r in sorted_pts:
        mp = float(r["propellant_kg"])
        if mp < best_prop:
            best_prop = mp
            pareto_x.append(float(r["elapsed_burn_days"]))
            pareto_y.append(mp)

    if len(pareto_x) >= 2:
        ax.plot(pareto_x, pareto_y, color=PALETTE["emerald"], linestyle="--", linewidth=1.35, alpha=0.85, label="Pareto Frontier", zorder=2)

    if chem_x:
        ax.scatter(chem_x, chem_y, s=65, marker="s", color=PALETTE["amber"], edgecolor="#ffffff", linewidth=0.8, label="Chemical / Thermal (<500 s)", zorder=4)
    if ep_x:
        ax.scatter(ep_x, ep_y, s=75, marker="o", color=PALETTE["navy"], edgecolor="#ffffff", linewidth=0.8, label="Electric (≥500 s)", zorder=4)

    # Annotate Top-5 shortlisted families cleanly inside plot bounds
    all_t = [float(r["elapsed_burn_days"]) for r in pts]
    t_mid_log = 0.5 * (math.log10(min(all_t)) + math.log10(max(all_t)))
    ann_idx = 0
    for r in sorted_pts:
        if r["variant_name"] not in top5_names:
            continue
        t_d = float(r["elapsed_burn_days"])
        m_p = float(r["propellant_kg"])
        on_right = math.log10(t_d) > t_mid_log
        dx = -8 if on_right else 8
        dy = (9 if ann_idx % 2 == 0 else -11)
        ha = "right" if on_right else "left"
        label = f"#{r['rank']} {r['propulsion_type']} ({r['isp_s']:.0f} s)"
        ax.annotate(
            label,
            xy=(t_d, m_p),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.3,
            fontweight="bold",
            color=PALETTE["ink"],
            ha=ha,
            va="center",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#ffffff", edgecolor=PALETTE["grid"], alpha=0.90),
            zorder=5,
        )
        ann_idx += 1

    ax.set_xscale("log")
    ax.set_xlim(min(all_t) * 0.65, max(all_t) * 1.8)
    # Use log-y if propellant spans > 12x
    all_mp = [float(r["propellant_kg"]) for r in pts]
    if max(all_mp) / max(1e-9, min(all_mp)) > 12.0:
        ax.set_yscale("log")
    else:
        ax.set_ylim(0, max(all_mp) * 1.25)

    ax.set_xlabel("Elapsed Burn / Transfer Time (days, log scale)", fontsize=8.5, color=PALETTE["ink"])
    ax.set_ylabel("Propellant Mass (kg)", fontsize=8.5, color=PALETTE["ink"])
    ax.set_title("Propellant Mass vs. Transfer Time (Pareto Trade-Off)", fontsize=10, fontweight="bold", color=PALETTE["navy"], pad=8)
    ax.legend(loc="best", frameon=True, facecolor="#ffffff", edgecolor=PALETTE["grid"], fontsize=7.6)

    fig.tight_layout()
    return _fig_to_png_bytes(fig)


# =============================================================================
# Figure 3.3 — Basilisk 3-DOF Altitude History (Stage 2 Verified Candidates)
# =============================================================================

def render_basilisk_altitude_png(basilisk_results: Optional[Dict[str, Any]]) -> Optional[bytes]:
    if not basilisk_results:
        return None

    series = []
    for vname, vr in basilisk_results.items():
        if vr.get("provenance") != "SIMULATED (Basilisk)":
            continue
        tel = vr.get("telemetry") or {}
        t_days = tel.get("t_days") or []
        hp_km = tel.get("hp_km") or []
        ha_km = tel.get("ha_km") or []
        if len(t_days) >= 3 and len(hp_km) == len(t_days):
            series.append((vname, t_days, hp_km, ha_km, vr.get("sim_mode", "")))

    if not series:
        return None

    fig = Figure(figsize=(10.2, 3.3), dpi=150, facecolor="#ffffff")
    ax = fig.add_subplot(111)
    _style_axis(ax)

    for idx, (vname, t_d, hp, ha, _) in enumerate(series):
        c = BSK_SERIES_COLORS[idx % len(BSK_SERIES_COLORS)]
        short = vname.split(" - ")[0]
        ax.plot(t_d, ha, color=c, linewidth=1.6, label=f"{short} — Apogee (ha)")
        # Plot perigee dashed if orbit is noticeably eccentric
        diff = max(abs(a - p) for a, p in zip(ha, hp))
        if diff > 15.0:
            ax.plot(t_d, hp, color=c, linewidth=1.1, linestyle="--", alpha=0.75, label=f"{short} — Perigee (hp)")

    ax.set_xlabel("Basilisk 3-DOF Simulated Time (days)", fontsize=8.5, color=PALETTE["ink"])
    ax.set_ylabel("Orbit Altitude Above Earth (km)", fontsize=8.5, color=PALETTE["ink"])
    ax.set_title("Basilisk 3-DOF Simulated Perigee & Apogee Altitude Evolution", fontsize=10, fontweight="bold", color=PALETTE["navy"], pad=7)
    ax.legend(loc="best", ncol=min(3, len(series)), frameon=True, facecolor="#ffffff", edgecolor=PALETTE["grid"], fontsize=7.6)

    fig.tight_layout()
    return _fig_to_png_bytes(fig)


# =============================================================================
# V2 Figure 2.1 — 3-Axis Node-Aligned Orthogonal Orbit Projections (Dark & Light)
# =============================================================================

def _map_3d_radial_log(pts_eci_km: np.ndarray, use_log: bool) -> np.ndarray:
    """
    Apply optional radial log-compression in 3D space (preserving exact 3D direction
    cosines — inclination, RAAN, and line-of-nodes geometry remain exact!).
    """
    pts = np.atleast_2d(np.asarray(pts_eci_km, dtype=float))
    if not use_log:
        return pts
    r = np.linalg.norm(pts, axis=1, keepdims=True)
    r_new = _compress_radius(r, True)
    scale = np.where(r > 1e-6, r_new / r, 1.0)
    return pts * scale


def _kepler_from_dict_or_fields(
    d: Optional[Dict[str, Any]],
    hp_km: float,
    ha_km: float,
    inc_deg: float,
    raan_deg: float = 0.0,
    argp_deg: float = 0.0,
    nu_deg: float = 0.0,
) -> KeplerianOrbit:
    if isinstance(d, dict) and "hp_km" in d and "ha_km" in d:
        return KeplerianOrbit.from_apsides(
            float(d["hp_km"]),
            max(float(d["hp_km"]), float(d["ha_km"])),
            float(d.get("inc_deg", inc_deg)),
            float(d.get("raan_deg", raan_deg)),
            float(d.get("argp_deg", argp_deg)),
            float(d.get("nu_deg", nu_deg)),
        )
    return KeplerianOrbit.from_apsides(
        float(hp_km),
        max(float(hp_km), float(ha_km)),
        float(inc_deg),
        float(raan_deg),
        float(argp_deg),
        float(nu_deg),
    )


def render_orbit_projections_3axis_png(
    report: Dict[str, Any],
    basilisk_results: Optional[Dict[str, Any]] = None,
    theme: ChartTheme = "light",
) -> bytes:
    """
    Workbench V2 — Figure 2.1: 3-Axis Node-Aligned Orthogonal Orbit Projections.

    Orthonormal frame aligned to the Ascending–Descending Line of Nodes:
      • Axis 1 (n̂)        : Ascending–Descending Line of Nodes (equatorial)
      • Axis 2 (ẑ)        : Earth North–South Polar Axis
      • Axis 3 (k̂ = n̂×ẑ) : Equatorial Cross-Product Axis

    Subplots:
      [1] Equatorial Top View      : AN–DN (n̂) vs. Cross (n̂ × ẑ)
      [2] Edge-On Inclination View : Cross (n̂ × ẑ) vs. North–South (ẑ)
      [3] Line-of-Nodes Side View  : AN–DN (n̂) vs. North–South (ẑ)

    Supports both `theme="dark"` (live Tab 2 Workbench preview) and `theme="light"`
    (Tab 4 Formal Engineering Report & Print/PDF).
    """
    th = _get_theme(theme)
    inp = report.get("inputs", {})
    mission = report.get("mission", {})

    hp1 = float(inp.get("hp1_km", 400.0))
    ha1 = max(hp1, float(inp.get("ha1_km", hp1)))
    inc1 = float(inp.get("inc1_deg", 0.0))
    raan1 = float(inp.get("raan1_deg", 0.0))
    argp1 = float(inp.get("argp1_deg", 0.0))
    nu1 = float(inp.get("nu1_deg", 0.0))

    hp2 = float(inp.get("hp2_km", hp1))
    ha2 = max(hp2, float(inp.get("ha2_km", hp2)))
    inc2 = float(inp.get("inc2_deg", inc1))
    raan2 = float(inp.get("raan2_deg", raan1))
    argp2 = float(inp.get("argp2_deg", argp1))
    nu2 = float(inp.get("nu2_deg", nu1))

    orb_init = _kepler_from_dict_or_fields(
        mission.get("initial_kepler"), hp1, ha1, inc1, raan1, argp1, nu1
    )
    is_xfer = bool(mission.get("is_orbit_transfer", False))
    plan_dict = mission.get("maneuver_plan_result")
    has_plan = isinstance(plan_dict, dict) and bool(plan_dict.get("burns"))

    if has_plan and isinstance(plan_dict.get("final_orbit"), dict):
        orb_final = _kepler_from_dict_or_fields(plan_dict["final_orbit"], hp2, ha2, inc2, raan2, argp2, nu2)
    elif mission.get("final_kepler"):
        orb_final = _kepler_from_dict_or_fields(mission["final_kepler"], hp2, ha2, inc2, raan2, argp2, nu2)
    else:
        orb_final = _kepler_from_dict_or_fields(None, hp2, ha2, inc2, raan2, argp2, nu2)

    # Pick reference Line-of-Nodes RAAN: prefer non-zero inclined initial orbit, else target orbit
    if orb_init.inc_deg > 0.05:
        raan_ref = orb_init.raan_deg
    elif orb_final.inc_deg > 0.05:
        raan_ref = orb_final.raan_deg
    else:
        raan_ref = 0.0

    # Collect all curves (3D ECI km) so we can decide unified scale & log-compression
    curves_eci: List[Tuple[str, np.ndarray, Dict[str, Any]]] = []
    markers_eci: List[Tuple[str, np.ndarray, str, str]] = []  # (label, xyz_km, color, marker)

    pts_init = sample_orbit_3d_km(orb_init, n_pts=240)
    curves_eci.append((
        f"Initial: {orb_init.hp_km:,.0f}×{orb_init.ha_km:,.0f} km (i={orb_init.inc_deg:.1f}°, Ω={orb_init.raan_deg:.0f}°)",
        pts_init,
        {"color": th["init_orbit"], "linestyle": "--", "linewidth": 1.5, "zorder": 3},
    ))

    # Intermediate maneuver-planner orbits & burn points
    if has_plan:
        burns = plan_dict.get("burns") or []
        for idx, b in enumerate(burns):
            b_pos = b.get("burn_pos_eci_km")
            if b_pos and len(b_pos) == 3:
                col = th["burn_1"] if idx % 2 == 0 else th["burn_2"]
                markers_eci.append((
                    f"{b.get('burn_id', f'M{idx+1}')} ({float(b.get('dv_mps', 0.0)):,.0f} m/s)",
                    np.asarray(b_pos, dtype=float),
                    col,
                    "o",
                ))
            # Intermediate transfer ellipses (all except last, which is final_orbit)
            if idx < len(burns) - 1 and isinstance(b.get("orbit_after"), dict):
                orb_mid = _kepler_from_dict_or_fields(b["orbit_after"], hp1, ha1, inc1)
                pts_mid = sample_orbit_3d_km(orb_mid, n_pts=200)
                lbl_mid = f"Transfer Arc {idx+1}: {orb_mid.hp_km:,.0f}×{orb_mid.ha_km:,.0f} km (i={orb_mid.inc_deg:.1f}°)"
                curves_eci.append((
                    lbl_mid if idx == 0 else "_nolegend_",
                    pts_mid,
                    {"color": th["transfer"], "linestyle": ":", "linewidth": 1.65, "zorder": 4},
                ))
    elif is_xfer:
        # Option A LV Separation / Handover orbit
        ho = mission.get("handover_orbit")
        if (
            mission.get("effective_lv_delivery") == "partial_lv"
            and ho
            and inp.get("deep_space_type", "none") == "none"
        ):
            orb_ho = KeplerianOrbit.from_apsides(
                float(ho["hp_km"]),
                max(float(ho["hp_km"]), float(ho["ha_km"])),
                float(ho["inc_deg"]),
                raan_ref,
                argp1,
                0.0,
            )
            curves_eci.append((
                f"LV Separation ({ho['lv_share_pct']:.0f}%): {ho['hp_km']:,.0f}×{ho['ha_km']:,.0f} km (i={ho['inc_deg']:.1f}°)",
                sample_orbit_3d_km(orb_ho, n_pts=200),
                {"color": th["handover"], "linestyle": "-.", "linewidth": 1.6, "zorder": 4},
            ))

        # Analytic Hohmann / split-plane transfer ellipse
        r_tx_p = min(orb_init.hp_km, orb_final.hp_km)
        r_tx_a = max(orb_init.ha_km, orb_final.ha_km)
        if abs(r_tx_a - r_tx_p) > 20.0:
            di1 = float(mission.get("opt_di1_deg", 0.0))
            inc_mid = orb_init.inc_deg - di1 if orb_init.inc_deg >= orb_final.inc_deg else orb_init.inc_deg + di1
            orb_tx = KeplerianOrbit.from_apsides(r_tx_p, r_tx_a, max(0.0, inc_mid), raan_ref, argp1, 0.0)
            pts_tx = sample_orbit_3d_km(orb_tx, n_pts=240)
            half = len(pts_tx) // 2 + 1
            curves_eci.append((
                f"Transfer Ellipse ({float(mission.get('transfer_dv_impulsive_mps', 0.0)):,.0f} m/s, i_mid={inc_mid:.1f}°)",
                pts_tx[:half],
                {"color": th["transfer"], "linestyle": ":", "linewidth": 1.9, "zorder": 5},
            ))
            markers_eci.append(("Δv₁ (Injection)", pts_tx[0], th["burn_1"], "o"))
            markers_eci.append(("Δv₂ (Insertion)", pts_tx[half - 1], th["burn_2"], "s"))

    if is_xfer or has_plan:
        pts_final = sample_orbit_3d_km(orb_final, n_pts=240)
        curves_eci.append((
            f"Target: {orb_final.hp_km:,.0f}×{orb_final.ha_km:,.0f} km (i={orb_final.inc_deg:.1f}°, Ω={orb_final.raan_deg:.0f}°)",
            pts_final,
            {"color": th["target_orbit"], "linestyle": "-", "linewidth": 1.95, "zorder": 5},
        ))
    else:
        disp = mission.get("disposal_resolved", "none")
        if disp == "graveyard":
            orb_g = KeplerianOrbit.from_apsides(orb_init.hp_km + 300.0, orb_init.ha_km + 300.0, orb_init.inc_deg, orb_init.raan_deg, orb_init.argp_deg)
            curves_eci.append((
                "Graveyard (+300 km)",
                sample_orbit_3d_km(orb_g, n_pts=200),
                {"color": th["transfer"], "linestyle": ":", "linewidth": 1.5, "zorder": 4},
            ))
        elif disp == "deorbit":
            orb_d = KeplerianOrbit.from_apsides(100.0, max(100.0, orb_init.ha_km), orb_init.inc_deg, orb_init.raan_deg, orb_init.argp_deg)
            curves_eci.append((
                "De-orbit Perigee (100 km)",
                sample_orbit_3d_km(orb_d, n_pts=200),
                {"color": th["burn_2"], "linestyle": ":", "linewidth": 1.5, "zorder": 4},
            ))

    # Optional Basilisk 3-DOF telemetry overlay in 3D
    bsk_plotted = False
    if basilisk_results:
        for vname, vr in basilisk_results.items():
            if vr.get("provenance") != "SIMULATED (Basilisk)":
                continue
            tel = vr.get("telemetry") or {}
            xs = tel.get("x_km") or []
            ys = tel.get("y_km") or []
            zs = tel.get("z_km") or []
            hp_arr = tel.get("hp_km") or []
            ha_arr = tel.get("ha_km") or []
            mode = vr.get("sim_mode", "")
            short_code = vname.split(" ")[0]

            if len(xs) >= 8 and len(ys) == len(xs) and len(zs) == len(xs) and mode != "orbit_transfer_spiral":
                pts_bsk = np.column_stack([np.asarray(xs, float), np.asarray(ys, float), np.asarray(zs, float)])
                curves_eci.append((
                    f"Basilisk 3-DOF ({short_code})",
                    pts_bsk,
                    {"color": th["basilisk"], "linestyle": "-", "linewidth": 1.5, "alpha": 0.92, "zorder": 6},
                ))
                bsk_plotted = True
                break
            elif mode == "orbit_transfer_spiral" and len(hp_arr) >= 4:
                # Reconstruct smooth 3D spiral with linearly varying inclination from orb_init -> orb_final
                r_prof = R_EARTH_KM + 0.5 * (np.asarray(hp_arr, float) + np.asarray(ha_arr, float))
                revs_sim = float(vr.get("sim_revs_count") or 5.0)
                draw_turns = min(max(3.0, revs_sim), 6.0)
                s_src = np.linspace(0.0, 1.0, len(r_prof))
                s_dst = np.linspace(0.0, 1.0, 720)
                r_s = np.interp(s_dst, s_src, r_prof)
                inc_s = np.radians(orb_init.inc_deg + s_dst * (orb_final.inc_deg - orb_init.inc_deg))
                theta = s_dst * (2.0 * math.pi * draw_turns)
                n_hat, z_hat, k_hat = node_frame_basis(raan_ref)
                # Build 3D ECI spiral points in node-aligned frame
                pts_bsk = (
                    (r_s * np.cos(theta))[:, None] * n_hat[None, :]
                    + (r_s * np.sin(theta) * np.cos(inc_s))[:, None] * (-k_hat[None, :])
                    + (r_s * np.sin(theta) * np.sin(inc_s))[:, None] * z_hat[None, :]
                )
                rev_lbl = f"{int(round(revs_sim)):,} revs" if revs_sim >= 1 else "spiral"
                curves_eci.append((
                    f"Basilisk 3-DOF Spiral ({short_code} · {rev_lbl})",
                    pts_bsk,
                    {"color": th["basilisk"], "linestyle": "-", "linewidth": 1.25, "alpha": 0.90, "zorder": 6},
                ))
                bsk_plotted = True
                break

    # Determine max radius across all curves for unified scale & log-compression
    r_max = max(
        float(np.max(np.linalg.norm(pts, axis=1))) for _, pts, _ in curves_eci
    )
    use_log = (r_max / R_EARTH_KM) > 4.2
    max_mapped = float(_compress_radius(np.array([r_max]), use_log)[0])
    lim = max(max_mapped * 1.16, R_EARTH_KM * 1.38)

    # Estimate legend rows upfront so figure height & bottom margin guarantee generous clearance
    n_leg_items = len(curves_eci) + len(markers_eci)
    leg_ncol = min(3, max(2, n_leg_items)) if n_leg_items else 2
    leg_rows = max(1, math.ceil(n_leg_items / leg_ncol)) if n_leg_items else 1
    fig_h = 5.25 + 0.34 * max(0, leg_rows - 1)

    # Create 1x3 synchronized orthogonal projection figure
    fig = Figure(figsize=(12.6, fig_h), dpi=150, facecolor=th["fig_bg"])
    axes = [fig.add_subplot(1, 3, i) for i in (1, 2, 3)]

    panel_specs = [
        ("1. Equatorial Top View", "AN–DN Line of Nodes (n̂)", "Cross Axis (n̂ × ẑ)", (0, 1)),
        ("2. Edge-On Inclination View", "Cross Axis (n̂ × ẑ)", "North–South Polar Axis (ẑ)", (1, 2)),
        ("3. Line-of-Nodes Side View", "AN–DN Line of Nodes (n̂)", "North–South Polar Axis (ẑ)", (0, 2)),
    ]

    unit_suffix = " (log-r)" if use_log else " (km)"

    for ax_idx, (ax, (p_title, xl, yl, (ci, cj))) in enumerate(zip(axes, panel_specs)):
        ax.set_facecolor(th["ax_bg"])
        ax.set_aspect("equal", adjustable="box")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(th["spine"])
        ax.spines["bottom"].set_color(th["spine"])
        ax.grid(True, linestyle="--", linewidth=0.5, color=th["grid"], alpha=0.75)
        ax.set_axisbelow(True)

        # Reference axes: Equator & Line-of-Nodes dashed crosshairs
        ax.axhline(0.0, color=th["node_axis"], linestyle=":", linewidth=0.75, alpha=0.65, zorder=1)
        ax.axvline(0.0, color=th["node_axis"], linestyle=":", linewidth=0.75, alpha=0.65, zorder=1)

        # Earth sphere
        earth = Circle(
            (0.0, 0.0),
            R_EARTH_KM,
            facecolor=th["earth_fill"],
            edgecolor=th["earth_edge"],
            linewidth=1.15,
            zorder=2,
            label="Earth (R_E)" if ax_idx == 0 else "_nolegend_",
        )
        ax.add_patch(earth)
        earth_ty = 0.0 if ax_idx == 0 else -R_EARTH_KM * 0.52
        ax.text(0.0, earth_ty, "Earth", ha="center", va="center", fontsize=7.4, fontweight="bold", color=th["title"], zorder=5)

        # Pole / Node directional micro-badges
        badge_kw = dict(
            fontsize=6.9,
            color=th["muted"],
            bbox=dict(boxstyle="round,pad=0.14", facecolor=th["ax_bg"], edgecolor="none", alpha=0.80),
            zorder=8,
        )
        if ax_idx == 0:
            ax.text(lim * 0.96, lim * 0.09, "AN (+n̂)", ha="right", va="bottom", **badge_kw)
            ax.text(-lim * 0.96, lim * 0.09, "DN (−n̂)", ha="left", va="bottom", **badge_kw)
        elif ax_idx == 1:
            ax.text(lim * 0.05, lim * 0.94, "N (+ẑ)", ha="left", va="top", **badge_kw)
            ax.text(lim * 0.05, -lim * 0.94, "S (−ẑ)", ha="left", va="bottom", **badge_kw)
            ax.text(lim * 0.96, lim * 0.08, "Eq.", ha="right", va="bottom", **badge_kw)
        else:
            ax.text(lim * 0.05, lim * 0.94, "N (+ẑ)", ha="left", va="top", **badge_kw)
            ax.text(lim * 0.96, lim * 0.08, "AN", ha="right", va="bottom", **badge_kw)
            ax.text(-lim * 0.96, lim * 0.08, "DN", ha="left", va="bottom", **badge_kw)

        # Plot all 3D curves projected onto (ci, cj)
        for lbl, pts_eci, style in curves_eci:
            pts_mapped = _map_3d_radial_log(pts_eci, use_log)
            c_node, c_cross, c_ns = project_eci_to_node_frame(pts_mapped, raan_ref)
            coords = (c_node, c_cross, c_ns)
            ax.plot(
                coords[ci],
                coords[cj],
                label=lbl if ax_idx == 0 else "_nolegend_",
                **style,
            )

        # Plot burn markers projected onto (ci, cj)
        for m_lbl, xyz_km, m_col, m_sym in markers_eci:
            p_m = _map_3d_radial_log(xyz_km.reshape(1, 3), use_log)
            c_n, c_c, c_z = project_eci_to_node_frame(p_m, raan_ref)
            coords = (c_n[0], c_c[0], c_z[0])
            ax.scatter(
                [coords[ci]],
                [coords[cj]],
                color=m_col,
                marker=m_sym,
                s=36,
                edgecolor=th["edge"],
                linewidth=0.7,
                label=m_lbl if ax_idx == 0 else "_nolegend_",
                zorder=7,
            )

        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        if use_log:
            ax.set_xticks([])
            ax.set_yticks([])
        else:
            ax.tick_params(colors=th["ink"], labelsize=7.5)
        ax.set_xlabel(xl + unit_suffix, fontsize=8.0, color=th["ink"], labelpad=4)
        ax.set_ylabel(yl + unit_suffix, fontsize=8.0, color=th["ink"], labelpad=3)
        ax.set_title(p_title, fontsize=9.3, fontweight="bold", color=th["title"], pad=7)

    # Unified header & bottom legend
    scale_note = "Radial log-compressed (exact inclination & node angles preserved)" if use_log else "True linear scale (km)"
    bsk_tag = " + Basilisk 3-DOF Overlay" if bsk_plotted else ""
    fig.suptitle(
        f"3-Axis Orthogonal Orbit Projections (Node Frame Ω_ref = {raan_ref:.1f}°){bsk_tag}  —  {scale_note}",
        fontsize=10.2,
        fontweight="bold",
        color=th["title"],
        y=0.985,
    )

    handles, labels = axes[0].get_legend_handles_labels()
    bottom_margin = min(0.38, 0.27 + 0.042 * max(0, leg_rows - 1))
    fig.subplots_adjust(left=0.055, right=0.985, top=0.86, bottom=bottom_margin, wspace=0.28)

    if handles:
        # Anchor legend by its top edge well below the x-axis labels (clear breathing room)
        leg_top_y = max(0.01, bottom_margin - 0.135)
        leg = fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, leg_top_y),
            ncol=leg_ncol,
            frameon=True,
            facecolor=th["legend_bg"],
            edgecolor=th["grid"],
            fontsize=7.5,
            columnspacing=1.3,
            handletextpad=0.6,
            borderpad=0.55,
        )
        for text in leg.get_texts():
            text.set_color(th["ink"])

    return _fig_to_png_bytes(fig)


# =============================================================================
# V2 Figure 3.1A — 8-Component Stacked Spacecraft Mass Distribution (Top-5)
# =============================================================================

def _extract_8comp_row(row: Dict[str, Any], payload_kg: float, b_frac: float) -> Dict[str, float]:
    """
    Extract exact 8-component mass breakdown from a serialized shortlist row,
    with graceful fallback if older V1-serialized dicts omit the explicit fields.
    """
    m_wet = float(row["satellite_wet_kg"])
    m_prop = float(row["propellant_kg"])
    m_bus = b_frac * m_wet
    m_pay_batt = float(row.get("payload_battery_mass_kg") or 0.0)

    # Explicit V2 propulsion dry sub-components
    m_alpha = row.get("fixed_prop_dry_kg")
    m_tank = row.get("tank_mass_kg")
    m_array = row.get("prop_array_mass_kg")
    m_prop_batt = row.get("prop_battery_mass_kg")

    if m_alpha is not None and m_tank is not None and m_array is not None and m_prop_batt is not None:
        m_alpha_f = float(m_alpha)
        m_tank_f = float(m_tank)
        m_array_f = float(m_array)
        m_prop_batt_f = float(m_prop_batt)
    else:
        # Backward-compatible split from V1 fields
        m_prop_dry = float(row["propulsion_dry_kg"])
        m_pwr = float(row.get("power_addon_kg") or 0.0)
        m_alpha_f = max(0.0, m_prop_dry - m_pwr)
        m_tank_f = 0.0
        m_array_f = m_pwr
        m_prop_batt_f = 0.0

    m_prop_dry_sum = m_alpha_f + m_tank_f + m_array_f + m_prop_batt_f
    m_margin = max(0.0, m_wet - (payload_kg + m_pay_batt + m_bus + m_prop_dry_sum + m_prop))
    m_dry = m_wet - m_prop

    return {
        "payload": payload_kg,
        "payload_battery": m_pay_batt,
        "bus": m_bus,
        "fixed_prop_alpha": m_alpha_f,
        "tank_beta_mp": m_tank_f,
        "prop_array": m_array_f,
        "prop_battery": m_prop_batt_f,
        "propellant": m_prop,
        "margin": m_margin,
        "wet": m_wet,
        "dry": m_dry,
    }


def render_mass_distribution_8comp_png(
    report: Dict[str, Any],
    theme: ChartTheme = "light",
) -> bytes:
    """
    Workbench V2 — Figure 3.1A: 8-Component Stacked Spacecraft Mass Distribution
    across Top-5 Surviving Families.

    Strictly separates Payload Battery (user-defined) from Propulsion Battery
    (dynamically sized from propulsion power requirement inside propulsion dry mass).
    """
    th = _get_theme(theme)
    inp = report["inputs"]
    shortlist = report["screening"].get("shortlist_top5") or []
    m_max = inp["mass_range_kg"][1]
    b_frac = float(inp["non_prop_bus_fraction"])
    payload_kg = float(inp["payload_kg"])

    fig = Figure(figsize=(7.6, 4.7), dpi=150, facecolor=th["fig_bg"])
    ax = fig.add_subplot(111)
    _style_axis(ax, theme=theme)

    if not shortlist:
        ax.text(
            0.5, 0.5,
            "No propulsion family survived all screening gates.\nAdjust payload, class, or mission window to inspect the 8-component mass stack.",
            ha="center", va="center", fontsize=9, color=th["muted"], transform=ax.transAxes,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title("8-Component Spacecraft Mass Distribution — Top-5 Shortlist", fontsize=10, fontweight="bold", color=th["title"])
        fig.subplots_adjust(left=0.12, right=0.96, top=0.90, bottom=0.12)
        return _fig_to_png_bytes(fig)

    labels = []
    rows_comp = []
    for row in shortlist:
        labels.append(f"#{row['rank']} {row['propulsion_type']}\n({row['propellant']})")
        rows_comp.append(_extract_8comp_row(row, payload_kg, b_frac))

    x = np.arange(len(labels))
    w = 0.54
    bottoms = np.zeros(len(labels), dtype=float)

    layers = [
        ("payload", "Payload", th["m_payload"], True),
        ("payload_battery", "Payload Battery (Separate)", th["m_pay_batt"], False),
        ("bus", f"Non-Prop Bus ({b_frac*100:.1f}%)", th["m_bus"], True),
        ("fixed_prop_alpha", "Fixed Prop. Hardware (α)", th["m_alpha"], True),
        ("tank_beta_mp", "Propellant Tank (β·m_p)", th["m_tank"], True),
        ("prop_array", "Propulsion Solar Array", th["m_array"], True),
        ("prop_battery", "Propulsion Battery (Dynamic)", th["m_prop_batt"], True),
        ("propellant", "Propellant (m_p)", th["m_propellant"], True),
        ("margin", "Class-Floor Margin", th["m_margin"], False),
    ]

    for key, lbl, col, always_show in layers:
        vals = np.array([c[key] for c in rows_comp], dtype=float)
        if not always_show and not np.any(vals > 1e-4):
            continue
        ax.bar(
            x, vals, width=w, bottom=bottoms, color=col,
            edgecolor=th["edge"], linewidth=0.55, label=lbl, zorder=3,
        )
        bottoms = bottoms + vals

    totals = [c["wet"] for c in rows_comp]
    drys = [c["dry"] for c in rows_comp]
    y_top = max(totals) * 1.24
    if m_max is not None:
        ax.axhline(
            float(m_max), color=th["ceiling"], linestyle="--", linewidth=1.35,
            label=f"{inp['class_code']} Max Mass ({m_max:g} kg)", zorder=4,
        )
        y_top = max(y_top, float(m_max) * 1.12)

    for xi, (tot, dry) in enumerate(zip(totals, drys)):
        ax.text(
            xi, tot + y_top * 0.016,
            f"{tot:.2f} kg\n(Dry {dry:.2f})",
            ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=th["ink"],
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6, color=th["ink"])
    ax.set_ylim(0, y_top)
    ax.set_ylabel("Spacecraft Mass (kg)", fontsize=8.6, color=th["ink"])
    ax.set_title(
        f"Figure 3.1A — 8-Component Spacecraft Mass Distribution ({inp['class_code']} Shortlist)",
        fontsize=10.0, fontweight="bold", color=th["title"], pad=9,
    )
    leg = ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=3,
        frameon=True, facecolor=th["legend_bg"], edgecolor=th["grid"], fontsize=7.3,
    )
    for text in leg.get_texts():
        text.set_color(th["ink"])

    fig.subplots_adjust(left=0.11, right=0.97, top=0.90, bottom=0.28)
    return _fig_to_png_bytes(fig)


# =============================================================================
# V2 Figure 3.1B — Top-Ranked Candidate Subsystem Breakdown + Metrics Card
# =============================================================================

def render_top_subsystem_breakdown_png(
    report: Dict[str, Any],
    variant_name: Optional[str] = None,
    theme: ChartTheme = "light",
) -> bytes:
    """
    Workbench V2 — Figure 3.1B: Detailed Subsystem Mass & Performance Breakdown
    for the #1 Ranked (or selected) Propulsion Candidate.

    Left panel:  Horizontal bar chart of all separated mass items (kg and % of wet mass),
                 annotating Propulsion Solar Array with both kg AND required area (m²).
    Right panel: Structured Engineering Performance Card showing Total Impulse, Isp,
                 Thrust, S/C Wet T/W, Prop Wet/Dry T/W, Solar Array Area (m²), and Wet/Dry Mass.
    """
    th = _get_theme(theme)
    inp = report["inputs"]
    shortlist = report["screening"].get("shortlist_top5") or []
    b_frac = float(inp["non_prop_bus_fraction"])
    payload_kg = float(inp["payload_kg"])

    row = None
    if variant_name:
        for cand in (report["screening"].get("all_evaluations") or shortlist):
            if cand.get("variant_name") == variant_name:
                row = cand
                break
    if row is None and shortlist:
        row = shortlist[0]

    fig = Figure(figsize=(9.5, 4.5), dpi=150, facecolor=th["fig_bg"])

    if row is None or row.get("satellite_wet_kg") is None:
        ax = fig.add_subplot(111)
        _style_axis(ax, theme=theme)
        ax.text(
            0.5, 0.5,
            "No surviving candidate available for detailed subsystem breakdown.",
            ha="center", va="center", fontsize=9, color=th["muted"], transform=ax.transAxes,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        fig.subplots_adjust(left=0.08, right=0.96, top=0.90, bottom=0.12)
        return _fig_to_png_bytes(fig)

    comp = _extract_8comp_row(row, payload_kg, b_frac)
    m_wet = max(1e-9, comp["wet"])
    arr_m2 = float(row.get("prop_array_area_m2") or 0.0)
    arr_w_m2 = float((inp.get("assumptions") or {}).get("array_w_per_m2") or inp.get("array_w_per_m2") or 280.0)

    gs = fig.add_gridspec(1, 2, width_ratios=[1.42, 1.15], wspace=0.12)
    ax_bar = fig.add_subplot(gs[0])
    _style_axis(ax_bar, theme=theme)

    items: List[Tuple[str, float, str, str]] = [
        ("Payload", comp["payload"], th["m_payload"], ""),
    ]
    if comp["payload_battery"] > 1e-4:
        items.append(("Payload Battery (Separate)", comp["payload_battery"], th["m_pay_batt"], ""))
    items.extend([
        (f"Non-Prop Bus ({b_frac*100:.1f}%)", comp["bus"], th["m_bus"], ""),
        ("Fixed Prop. Hardware (α)", comp["fixed_prop_alpha"], th["m_alpha"], ""),
        ("Propellant Tank (β·m_p)", comp["tank_beta_mp"], th["m_tank"], ""),
        (
            "Propulsion Solar Array",
            comp["prop_array"],
            th["m_array"],
            f" · {arr_m2:.3f} m²" if arr_m2 > 0 else "",
        ),
        ("Propulsion Battery", comp["prop_battery"], th["m_prop_batt"], ""),
        ("Propellant (m_p)", comp["propellant"], th["m_propellant"], ""),
    ])
    if comp["margin"] > 0.02:
        items.append(("Class-Floor Margin", comp["margin"], th["m_margin"], ""))

    y = np.arange(len(items))
    vals = [it[1] for it in items]
    cols = [it[2] for it in items]
    lbls = [it[0] for it in items]
    xmax = max(vals) if vals else 1.0

    ax_bar.barh(y, vals, height=0.62, color=cols, edgecolor=th["edge"], linewidth=0.6, zorder=3)
    for yi, (_, val, _, extra) in enumerate(items):
        pct = (val / m_wet) * 100.0
        ax_bar.text(
            val + xmax * 0.02, yi,
            f"{val:.3f} kg ({pct:.1f}%){extra}",
            va="center", ha="left", fontsize=7.6, fontweight="bold", color=th["ink"],
        )

    ax_bar.set_yticks(y)
    ax_bar.set_yticklabels(lbls, fontsize=7.8, color=th["ink"])
    ax_bar.invert_yaxis()
    ax_bar.set_xlim(0, xmax * 1.48)
    ax_bar.set_xlabel("Subsystem Mass (kg)", fontsize=8.4, color=th["ink"])
    ax_bar.set_title(
        f"Mass Breakdown — #{row.get('rank', 1)} {row['propulsion_type']} ({row['propellant']})",
        fontsize=9.4, fontweight="bold", color=th["title"], pad=8,
    )

    # Right panel: Structured Engineering Performance Card
    ax_card = fig.add_subplot(gs[1])
    ax_card.set_facecolor(th["card_bg"])
    for sp in ax_card.spines.values():
        sp.set_color(th["grid"])
        sp.set_linewidth(1.0)
    ax_card.set_xticks([])
    ax_card.set_yticks([])

    def _fmt_sci(v: Optional[float]) -> str:
        if v is None:
            return "—"
        if v >= 1e-2:
            return f"{v:.4f}"
        return f"{v:.2e}"

    deliv_kns = (float(row["delivered_impulse_ns"]) / 1000.0) if row.get("delivered_impulse_ns") is not None else 0.0
    thrust_n = float(row.get("thrust_per_head_n") or row.get("thrust_n") or 0.0)
    thrust_str = f"{thrust_n:.2f} N" if thrust_n >= 1.0 else f"{thrust_n*1000.0:.2f} mN"
    pmf_pct = (comp["propellant"] / m_wet) * 100.0

    # Derive T/W even if row came from legacy dict without V2 fields
    g0 = 9.80665
    sc_tw = row.get("sc_tw_wet")
    if sc_tw is None and thrust_n > 0:
        sc_tw = thrust_n / (m_wet * g0)
    prop_wet = float(row.get("propulsion_wet_kg") or 0.0)
    prop_dry = float(row.get("propulsion_dry_kg") or 0.0)
    prop_tw_w = row.get("prop_tw_wet") if row.get("prop_tw_wet") is not None else (thrust_n / (prop_wet * g0) if prop_wet > 0 else None)
    prop_tw_d = row.get("prop_tw_dry") if row.get("prop_tw_dry") is not None else (thrust_n / (prop_dry * g0) if prop_dry > 0 else None)

    metrics = [
        ("Specific Impulse (Isp)", f"{float(row.get('isp_s') or 0.0):,.0f} s"),
        ("Thrust (1 Head)", thrust_str),
        ("Total Impulse", f"{deliv_kns:,.2f} kN·s"),
        ("S/C Wet / Dry", f"{m_wet:.2f} / {comp['dry']:.2f} kg"),
        ("Prop. Wet / Dry", f"{prop_wet:.2f} / {prop_dry:.2f} kg"),
        ("Propellant Frac.", f"{pmf_pct:.1f}% ({comp['propellant']:.2f} kg)"),
        ("S/C T/W (Wet)", _fmt_sci(sc_tw)),
        ("Prop. T/W (Wet)", _fmt_sci(prop_tw_w)),
        ("Prop. T/W (Dry)", _fmt_sci(prop_tw_d)),
        (f"Array ({arr_w_m2:.0f} W/m²)", f"{comp['prop_array']:.2f} kg · {arr_m2:.3f} m²"),
        ("Prop / Pay Batt.", f"{comp['prop_battery']:.2f} / {comp['payload_battery']:.2f} kg"),
    ]

    ax_card.text(
        0.5, 0.94, "KEY PROPULSION METRICS",
        ha="center", va="top", fontsize=8.4, fontweight="bold", color=th["title"],
        transform=ax_card.transAxes,
    )
    ax_card.plot([0.06, 0.94], [0.875, 0.875], color=th["grid"], linewidth=0.9, transform=ax_card.transAxes)

    y_cursor = 0.82
    y_step = 0.072
    for k_lbl, k_val in metrics:
        ax_card.text(0.06, y_cursor, k_lbl, ha="left", va="center", fontsize=7.2, color=th["muted"], transform=ax_card.transAxes)
        ax_card.text(0.94, y_cursor, k_val, ha="right", va="center", fontsize=7.5, fontweight="bold", color=th["ink"], transform=ax_card.transAxes)
        y_cursor -= y_step

    fig.suptitle(
        f"Figure 3.1B — Selected Candidate Subsystem & Propulsion Metrics ({row.get('variant_name', '')})",
        fontsize=9.6, fontweight="bold", color=th["title"], y=0.985,
    )
    fig.subplots_adjust(left=0.22, right=0.98, top=0.86, bottom=0.14, wspace=0.14)
    return _fig_to_png_bytes(fig)


# =============================================================================
# Public API: Generate All Charts (Data URIs for Web UI or PNG Files for Export)
# =============================================================================

def generate_report_charts(
    report: Dict[str, Any],
    basilisk_results: Optional[Dict[str, Any]] = None,
    save_dir: Optional[Path] = None,
    theme: ChartTheme = "light",
) -> Dict[str, Any]:
    """
    Generate all engineering report charts (V1 + V2 figures).

    Returns dict with:
      - data_uris: {chart_key: "data:image/png;base64,..."}
      - saved_files: {chart_key: "/path/to/file.png"} (when save_dir is given)
    """
    raw_pngs: Dict[str, bytes] = {
        "orbit_geometry": render_orbit_geometry_png(report, basilisk_results),
        "orbit_projections_3axis": render_orbit_projections_3axis_png(report, basilisk_results, theme=theme),
        "dv_breakdown": render_dv_breakdown_png(report),
        "mass_composition": render_mass_composition_png(report),
        "mass_distribution_8comp": render_mass_distribution_8comp_png(report, theme=theme),
        "top_subsystem_breakdown": render_top_subsystem_breakdown_png(report, theme=theme),
        "pareto_prop_time": render_pareto_png(report),
    }

    bsk_alt = render_basilisk_altitude_png(basilisk_results)
    if bsk_alt is not None:
        raw_pngs["basilisk_altitude"] = bsk_alt

    data_uris = {k: _png_to_data_uri(v) for k, v in raw_pngs.items()}
    saved_files: Dict[str, str] = {}

    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        file_names = {
            "orbit_geometry": "fig_2_1_orbit_geometry.png",
            "orbit_projections_3axis": "fig_2_1_orbit_projections_3axis.png",
            "dv_breakdown": "fig_2_2_dv_breakdown.png",
            "mass_composition": "fig_3_1_mass_composition.png",
            "mass_distribution_8comp": "fig_3_1a_mass_distribution_stack.png",
            "top_subsystem_breakdown": "fig_3_1b_top_subsystem_breakdown.png",
            "pareto_prop_time": "fig_3_2_pareto_prop_time.png",
            "basilisk_altitude": "fig_3_3_basilisk_3dof_altitude.png",
        }
        for key, png_bytes in raw_pngs.items():
            out_path = save_dir / file_names[key]
            out_path.write_bytes(png_bytes)
            saved_files[key] = str(out_path)

    return {"data_uris": data_uris, "saved_files": saved_files}
