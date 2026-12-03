/* ==========================================================================
   Workbench V2 — Multi-Tab Dark-Mode Controller + Light-Mode Report Engine
   ========================================================================== */

(function () {
  "use strict";

  const state = {
    config: null,
    activeTab: "satellite",
    missionMode: "preset",       // "preset" | "custom" | "planner"
    orbit1Shape: "circular",
    orbit2Shape: "circular",
    lvDelivery: "onboard_full",
    payloadBattMode: "bundled",  // "bundled" | "explicit"
    sortBy: "isp",
    maneuverPlan: [
      {
        op: "COMBINED_TRANSFER_PLANE",
        time_ref: "OPTIMAL",
        target_alt_km: 35786,
        target_inc_deg: 0,
        target_raan_deg: 0,
      },
    ],
    confirmed: { satellite: false, mission: false, assumptions: false },
    saved: { satellite: false, mission: false, assumptions: false },
    lastReport: null,
    lastBasilisk: null,
    lastJobId: null,
    activeEventSource: null,
    pendingPresetCategory: null,
    dirCurrentPath: "",
  };

  const $ = (id) => document.getElementById(id);
  const qsa = (sel) => Array.from(document.querySelectorAll(sel));

  function esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmt(val, dec = 2, fallback = "—") {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return fallback;
    return Number(val).toLocaleString(undefined, {
      minimumFractionDigits: dec,
      maximumFractionDigits: dec,
    });
  }

  function fmtSci(val) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
    const n = Number(val);
    if (Math.abs(n) >= 0.01) return n.toFixed(4);
    return n.toExponential(2);
  }

  function fmtThrust(n) {
    if (n === null || n === undefined) return "—";
    const v = Number(n);
    return v >= 1.0 ? `${v.toFixed(2)} N` : `${(v * 1000).toFixed(2)} mN`;
  }

  let toastTimer = null;
  function showToast(msg, isError = false) {
    const el = $("wb-toast");
    if (!el) return;
    el.textContent = msg;
    el.classList.toggle("err", isError);
    el.classList.remove("hidden");
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.add("hidden"), 4200);
  }

  function numOrNull(id) {
    const el = $(id);
    if (!el) return null;
    const s = String(el.value).trim();
    if (s === "") return null;
    const n = Number(s);
    return Number.isFinite(n) ? n : null;
  }

  // =========================================================================
  // Tab Switching & Status Dots
  // =========================================================================

  function switchTab(tabName) {
    state.activeTab = tabName;
    qsa(".wb-tab").forEach((btn) => {
      const on = btn.dataset.tab === tabName;
      btn.classList.toggle("active", on);
      btn.setAttribute("aria-selected", on ? "true" : "false");
    });
    qsa(".wb-panel").forEach((sec) => {
      sec.classList.toggle("active", sec.dataset.panel === tabName);
    });
    if (tabName === "report" && !state.lastReport) {
      runFullAnalysis();
    }
  }

  function updateTabDot(tabName, status) {
    const dot = $(`dot-${tabName}`);
    if (dot) {
      dot.classList.remove("changed", "saved", "confirmed");
      if (status === "confirmed") {
        dot.classList.add("confirmed");
        dot.title = "Finalised & calculated";
      } else if (status === "saved") {
        dot.classList.add("saved");
        dot.title = "Saved — click Save & Confirm to finalise";
      } else if (status === "changed") {
        dot.classList.add("changed");
        dot.title = "Changed — unsaved settings";
      }
    }
    const st = $(`status-${tabName}`);
    if (st) {
      st.classList.remove("changed", "saved", "confirmed");
      if (status) st.classList.add(status);
    }
  }

  function markTabChanged(tabName) {
    if (!["satellite", "mission", "assumptions"].includes(tabName)) return;
    state.saved[tabName] = false;
    state.confirmed[tabName] = false;
    updateTabDot(tabName, "changed");
    const st = $(`status-${tabName}`);
    if (st) st.textContent = "● Unsaved changes";
    // If a report was previously generated, flag it as needing re-run (yellow)
    if (state.lastReport) {
      updateTabDot("report", "changed");
    }
  }

  function markTabSaved(tabName, label) {
    state.saved[tabName] = true;
    state.confirmed[tabName] = false;
    updateTabDot(tabName, "saved");
    const st = $(`status-${tabName}`);
    if (st) st.textContent = label || `● Saved at ${new Date().toLocaleTimeString()} (confirm to finalise)`;
    if (state.lastReport) {
      updateTabDot("report", "changed");
    }
  }

  function markTabConfirmed(tabName, label) {
    state.saved[tabName] = true;
    state.confirmed[tabName] = true;
    updateTabDot(tabName, "confirmed");
    const st = $(`status-${tabName}`);
    if (st) st.textContent = label || `✓ Finalised & calculated at ${new Date().toLocaleTimeString()}`;
  }

  // =========================================================================
  // Payload Collectors (Per-Tab & Unified)
  // =========================================================================

  function collectSatelliteData() {
    return {
      class_code: $("class_code").value,
      payload_kg: numOrNull("payload_kg") ?? 0.5,
      drag_area_m2: numOrNull("drag_area_m2") ?? 0.05,
      payload_battery_mode: state.payloadBattMode,
      payload_eclipse_power_w: numOrNull("payload_eclipse_power_w") ?? 0.0,
      payload_eclipse_hours: numOrNull("payload_eclipse_hours") ?? 0.6,
      payload_batt_dod: numOrNull("payload_batt_dod") ?? 0.8,
      payload_battery_direct_wh: numOrNull("payload_battery_direct_wh"),
      payload_battery_direct_kg: numOrNull("payload_battery_direct_kg"),
    };
  }

  function collectMissionData() {
    const common = {
      mode: state.missionMode,
      label: ($("mission_label")?.value || "").trim(),
      lv_delivery: state.lvDelivery,
      lv_dv_pct: numOrNull("lv_dv_pct") ?? 50,
      sk_mode: $("sk_mode").value,
      mission_years: numOrNull("mission_years") ?? 0,
      disposal: $("disposal").value,
      mission_window_days: numOrNull("mission_window_days") ?? 365,
      apply_spiral_dv_penalty: Boolean($("apply_spiral_dv_penalty").checked),
    };
    if (state.missionMode === "preset") {
      return { ...common, preset_key: $("preset_key").value };
    }
    if (state.missionMode === "custom") {
      const hp1 = numOrNull("hp1_km") ?? 400;
      const ha1 = state.orbit1Shape === "circular" ? hp1 : (numOrNull("ha1_km") ?? hp1);
      const hp2 = numOrNull("hp2_km") ?? 1100;
      const ha2 = state.orbit2Shape === "circular" ? hp2 : (numOrNull("ha2_km") ?? hp2);
      return {
        ...common,
        orbit1_shape: state.orbit1Shape,
        orbit2_shape: state.orbit2Shape,
        hp1_km: hp1,
        ha1_km: ha1,
        inc1_deg: numOrNull("inc1_deg") ?? 0,
        raan1_deg: numOrNull("raan1_deg") ?? 0,
        argp1_deg: numOrNull("argp1_deg") ?? 0,
        nu1_deg: numOrNull("nu1_deg") ?? 0,
        hp2_km: hp2,
        ha2_km: ha2,
        inc2_deg: numOrNull("inc2_deg") ?? 0,
        raan2_deg: numOrNull("raan2_deg") ?? 0,
        argp2_deg: numOrNull("argp2_deg") ?? 0,
        nu2_deg: numOrNull("nu2_deg") ?? 0,
      };
    }
    // mode === "planner"
    const hp1 = numOrNull("pl_hp1_km") ?? 400;
    const ha1 = Math.max(hp1, numOrNull("pl_ha1_km") ?? hp1);
    return {
      ...common,
      hp1_km: hp1,
      ha1_km: ha1,
      inc1_deg: numOrNull("pl_inc1_deg") ?? 28.5,
      raan1_deg: numOrNull("pl_raan1_deg") ?? 0,
      argp1_deg: numOrNull("pl_argp1_deg") ?? 0,
      nu1_deg: numOrNull("pl_nu1_deg") ?? 0,
      maneuver_plan: state.maneuverPlan.map((s) => ({ ...s })),
    };
  }

  function collectAssumptionsData() {
    return {
      dv_multiplier: numOrNull("dv_multiplier") ?? 1.1,
      duty_fraction: numOrNull("duty_fraction") ?? 0.5,
      array_w_per_kg: numOrNull("array_w_per_kg") ?? 65,
      array_w_per_m2: numOrNull("array_w_per_m2") ?? 280,
      battery_wh_per_kg: numOrNull("battery_wh_per_kg") ?? 200,
      battery_hours: numOrNull("battery_hours") ?? 0.583,
      prop_batt_dod: numOrNull("prop_batt_dod") ?? 1.0,
      g0: numOrNull("g0_val") ?? 9.80665,
      override_lower_mass_kg: numOrNull("override_lower_mass_kg"),
      override_upper_mass_kg: numOrNull("override_upper_mass_kg"),
      override_power_limit_w: numOrNull("override_power_limit_w"),
      override_volume_limit_l: numOrNull("override_volume_limit_l"),
    };
  }

  function collectFullPayload() {
    const sat = collectSatelliteData();
    const assump = {
      ...collectAssumptionsData(),
      payload_battery_mode: sat.payload_battery_mode,
      payload_eclipse_power_w: sat.payload_eclipse_power_w,
      payload_eclipse_hours: sat.payload_eclipse_hours,
      payload_batt_dod: sat.payload_batt_dod,
      payload_battery_direct_wh: sat.payload_battery_direct_wh,
      payload_battery_direct_kg: sat.payload_battery_direct_kg,
    };
    return {
      class_code: sat.class_code,
      payload_kg: sat.payload_kg,
      drag_area_m2: sat.drag_area_m2,
      sort_by: state.sortBy,
      output_dir: ($("output_dir")?.value || "").trim(),
      mission: collectMissionData(),
      assumptions: assump,
    };
  }

  // =========================================================================
  // Apply Loaded Preset Data Back into Form Controls
  // =========================================================================

  function applySatelliteData(d) {
    if (!d) return;
    if (d.class_code) $("class_code").value = d.class_code;
    if (d.payload_kg !== undefined) $("payload_kg").value = d.payload_kg;
    if (d.drag_area_m2 !== undefined) $("drag_area_m2").value = d.drag_area_m2;
    setPayloadBattMode(d.payload_battery_mode === "explicit" ? "explicit" : "bundled");
    if (d.payload_eclipse_power_w !== undefined) $("payload_eclipse_power_w").value = d.payload_eclipse_power_w;
    if (d.payload_eclipse_hours !== undefined) $("payload_eclipse_hours").value = d.payload_eclipse_hours;
    if (d.payload_batt_dod !== undefined) $("payload_batt_dod").value = d.payload_batt_dod;
    $("payload_battery_direct_wh").value = d.payload_battery_direct_wh ?? "";
    $("payload_battery_direct_kg").value = d.payload_battery_direct_kg ?? "";
    updateClassHint();
  }

  function applyMissionData(d) {
    if (!d) return;
    if (d.label !== undefined) $("mission_label").value = d.label || "";
    setMissionMode(d.mode || "preset");
    if (d.preset_key) {
      $("preset_key").value = d.preset_key;
      syncPresetDescription();
    }
    if (d.orbit1_shape) setOrbitShape(1, d.orbit1_shape);
    if (d.orbit2_shape) setOrbitShape(2, d.orbit2_shape);
    const mapIds = [
      ["hp1_km", "hp1_km"], ["ha1_km", "ha1_km"], ["inc1_deg", "inc1_deg"],
      ["raan1_deg", "raan1_deg"], ["argp1_deg", "argp1_deg"], ["nu1_deg", "nu1_deg"],
      ["hp2_km", "hp2_km"], ["ha2_km", "ha2_km"], ["inc2_deg", "inc2_deg"],
      ["raan2_deg", "raan2_deg"], ["argp2_deg", "argp2_deg"], ["nu2_deg", "nu2_deg"],
      ["hp1_km", "pl_hp1_km"], ["ha1_km", "pl_ha1_km"], ["inc1_deg", "pl_inc1_deg"],
      ["raan1_deg", "pl_raan1_deg"], ["argp1_deg", "pl_argp1_deg"], ["nu1_deg", "pl_nu1_deg"],
    ];
    mapIds.forEach(([k, id]) => {
      if (d[k] !== undefined && $(id)) $(id).value = d[k];
    });
    if (Array.isArray(d.maneuver_plan)) {
      state.maneuverPlan = d.maneuver_plan.map((s) => ({ ...s }));
      renderManeuverChain();
    }
    if (d.lv_delivery) setLVDelivery(d.lv_delivery);
    if (d.lv_dv_pct !== undefined) {
      $("lv_dv_pct").value = d.lv_dv_pct;
      syncLVSliderLabel();
    }
    if (d.sk_mode) $("sk_mode").value = d.sk_mode;
    if (d.mission_years !== undefined) $("mission_years").value = d.mission_years;
    if (d.disposal) $("disposal").value = d.disposal;
    if (d.mission_window_days !== undefined) $("mission_window_days").value = d.mission_window_days;
    if (d.apply_spiral_dv_penalty !== undefined) $("apply_spiral_dv_penalty").checked = Boolean(d.apply_spiral_dv_penalty);
  }

  function applyAssumptionsData(d) {
    if (!d) return;
    const fields = [
      ["dv_multiplier", "dv_multiplier"],
      ["duty_fraction", "duty_fraction"],
      ["array_w_per_kg", "array_w_per_kg"],
      ["array_w_per_m2", "array_w_per_m2"],
      ["battery_wh_per_kg", "battery_wh_per_kg"],
      ["battery_hours", "battery_hours"],
      ["prop_batt_dod", "prop_batt_dod"],
      ["g0", "g0_val"],
      ["override_lower_mass_kg", "override_lower_mass_kg"],
      ["override_upper_mass_kg", "override_upper_mass_kg"],
      ["override_power_limit_w", "override_power_limit_w"],
      ["override_volume_limit_l", "override_volume_limit_l"],
    ];
    fields.forEach(([k, id]) => {
      if (d[k] !== undefined && $(id)) $(id).value = d[k] === null ? "" : d[k];
    });
  }

  // =========================================================================
  // UI Toggle Helpers
  // =========================================================================

  function setPayloadBattMode(mode) {
    state.payloadBattMode = mode;
    qsa("#payload-batt-mode-toggle .seg-btn").forEach((b) =>
      b.classList.toggle("active", b.dataset.val === mode)
    );
    const acc = $("acc-payload-batt");
    if (acc) acc.open = mode === "explicit";
  }

  function setMissionMode(mode) {
    state.missionMode = mode;
    qsa("#mission-mode-toggle .seg-btn").forEach((b) =>
      b.classList.toggle("active", b.dataset.mode === mode)
    );
    $("mission-preset-box").classList.toggle("hidden", mode !== "preset");
    $("mission-custom-box").classList.toggle("hidden", mode !== "custom");
    $("mission-planner-box").classList.toggle("hidden", mode !== "planner");
  }

  function setOrbitShape(which, shape) {
    const isCirc = shape === "circular";
    if (which === 1) {
      state.orbit1Shape = shape;
      qsa("#orbit1-shape-toggle .seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.shape === shape));
      const wrap = $("wrap-ha1");
      const ha = $("ha1_km");
      const lock = $("lock-ha1");
      if (wrap) wrap.classList.toggle("locked-circular", isCirc);
      if (ha) {
        ha.readOnly = isCirc;
        if (isCirc) ha.value = $("hp1_km").value;
      }
      if (lock) lock.classList.toggle("hidden", !isCirc);
    } else {
      state.orbit2Shape = shape;
      qsa("#orbit2-shape-toggle .seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.shape === shape));
      const wrap = $("wrap-ha2");
      const ha = $("ha2_km");
      const lock = $("lock-ha2");
      if (wrap) wrap.classList.toggle("locked-circular", isCirc);
      if (ha) {
        ha.readOnly = isCirc;
        if (isCirc) ha.value = $("hp2_km").value;
      }
      if (lock) lock.classList.toggle("hidden", !isCirc);
    }
  }

  function setLVDelivery(lv) {
    state.lvDelivery = lv;
    qsa("#lv-share-toggle .seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.lv === lv));
    $("lv-pct-wrap").classList.toggle("hidden", lv !== "partial_lv");
  }

  function syncLVSliderLabel() {
    const pct = Number($("lv_dv_pct").value || 50);
    $("lv-pct-val").textContent = `${pct}%`;
    $("sat-pct-val").textContent = `${100 - pct}%`;
  }

  function updateClassHint() {
    if (!state.config) return;
    const c = state.config.classes.find((x) => x.code === $("class_code").value);
    if (!c) return;
    const hi = c.upper_mass_kg ? `${c.upper_mass_kg} kg` : "unlimited";
    const pwr = c.power_limit_w ? `${c.power_limit_w} W` : "—";
    const vol = c.volume_limit_l ? `${c.volume_limit_l} L` : "no limit";
    $("class-envelope-hint").textContent =
      `${c.description} · Mass ${c.lower_mass_kg}–${hi} · Power ≤ ${pwr} · Vol ${vol} · Non-Prop Bus b = ${(c.non_prop_bus_fraction * 100).toFixed(1)}%`;
  }

  function syncPresetDescription() {
    if (!state.config) return;
    const p = state.config.presets.find((x) => x.key === $("preset_key").value);
    if (!p) return;
    $("preset-desc").textContent = p.short_description;
    $("sk_mode").value = p.sk_mode;
    $("mission_years").value = p.mission_years;
    $("disposal").value = p.disposal;
    $("mission_window_days").value = p.default_window_days;
    const mappedLv = p.lv_delivery === "lv_to_gto" ? "partial_lv" : p.lv_delivery;
    setLVDelivery(mappedLv);
    if (mappedLv === "partial_lv") {
      $("lv_dv_pct").value = p.default_lv_dv_pct || 50;
      syncLVSliderLabel();
    }
  }

  // =========================================================================
  // MechJeb Maneuver Sequence Builder (14 Operations)
  // =========================================================================

  function opFieldDefs(op) {
    switch (op) {
      case "COMBINED_TRANSFER_PLANE":
        return [
          { k: "target_alt_km", lbl: "Target Alt (km)", def: 35786 },
          { k: "target_inc_deg", lbl: "Target Inc (°)", def: 0 },
          { k: "target_raan_deg", lbl: "Target Ω (°)", def: 0 },
        ];
      case "COMBINED_APSIDAL_PLANE":
        return [
          { k: "target_alt_km", lbl: "Opposite Apsis (km)", def: 35786 },
          { k: "target_inc_deg", lbl: "Target Inc (°)", def: 0 },
          { k: "target_raan_deg", lbl: "Target Ω (°)", def: 0 },
        ];
      case "CHANGE_AP":
        return [{ k: "target_ha_km", lbl: "Target Apogee (km)", def: 1200 }];
      case "CHANGE_PE":
        return [{ k: "target_hp_km", lbl: "Target Perigee (km)", def: 800 }];
      case "CIRCULARIZE":
        return [{ k: "target_alt_km", lbl: "Burn Alt (if AT_ALT)", def: 1200 }];
      case "ELLIPTICIZE":
        return [
          { k: "target_hp_km", lbl: "Target Pe (km)", def: 400 },
          { k: "target_ha_km", lbl: "Target Ap (km)", def: 2000 },
        ];
      case "CHANGE_SMA":
        return [{ k: "target_a_km", lbl: "Target SMA a (km)", def: 8000 }];
      case "CHANGE_INC":
        return [{ k: "target_inc_deg", lbl: "Target Inc (°)", def: 0 }];
      case "CHANGE_LAN":
        return [{ k: "target_raan_deg", lbl: "Target RAAN Ω (°)", def: 30 }];
      case "MATCH_PLANES":
        return [
          { k: "target_inc_deg", lbl: "Target Inc (°)", def: 28.5 },
          { k: "target_raan_deg", lbl: "Target RAAN Ω (°)", def: 45 },
        ];
      case "CHANGE_ARG_PE":
        return [{ k: "target_argp_deg", lbl: "Target Arg. Pe ω (°)", def: 90 }];
      case "HOHMANN":
        return [{ k: "target_alt_km", lbl: "Target Alt (km)", def: 1200 }];
      case "BIELLIPTIC":
        return [
          { k: "target_alt_km", lbl: "Target Alt (km)", def: 35786 },
          { k: "intermediate_ap_km", lbl: "Boost Apogee (km)", def: 90000 },
          { k: "target_inc_deg", lbl: "Target Inc (°)", def: 0 },
        ];
      case "RESONANT":
        return [
          { k: "ratio_num", lbl: "Period Num (p)", def: 3 },
          { k: "ratio_den", lbl: "Period Den (q)", def: 2 },
        ];
      default:
        return [];
    }
  }

  function renderManeuverChain() {
    const container = $("maneuver-chain-list");
    if (!container || !state.config) return;
    const catalog = state.config.maneuver_catalog || [];

    if (!state.maneuverPlan.length) {
      container.innerHTML = `<div class="live-placeholder">No maneuver steps added yet. Click <strong>+ Add Maneuver Step</strong> or pick a Quick Template above.</div>`;
      return;
    }

    // Group catalog options by group
    const groups = {};
    catalog.forEach((c) => {
      if (!groups[c.group]) groups[c.group] = [];
      groups[c.group].push(c);
    });

    container.innerHTML = state.maneuverPlan
      .map((step, idx) => {
        const catEntry = catalog.find((c) => c.op === step.op) || catalog[0];
        const isComb = step.op === "COMBINED_TRANSFER_PLANE" || step.op === "COMBINED_APSIDAL_PLANE";
        const opOpts = Object.entries(groups)
          .map(
            ([grp, items]) =>
              `<optgroup label="${esc(grp)}">${items
                .map((it) => `<option value="${esc(it.op)}" ${it.op === step.op ? "selected" : ""}>${esc(it.label)}</option>`)
                .join("")}</optgroup>`
          )
          .join("");
        const timeRefs = (catEntry && catEntry.allowed_time_refs) || state.config.time_refs || ["OPTIMAL"];
        const trOpts = timeRefs
          .map((tr) => `<option value="${esc(tr)}" ${tr === (step.time_ref || catEntry.default_time_ref) ? "selected" : ""}>${esc(tr)}</option>`)
          .join("");

        const defs = opFieldDefs(step.op);
        const paramHtml = defs
          .map((f) => {
            const val = step[f.k] !== undefined ? step[f.k] : f.def;
            return `<div class="field-row">
              <label>${esc(f.lbl)}</label>
              <input type="number" class="dark-input step-param" data-idx="${idx}" data-key="${esc(f.k)}" value="${esc(val)}" step="any" />
            </div>`;
          })
          .join("");

        return `<div class="maneuver-row ${isComb ? "is-combined" : ""}" title="${esc(catEntry ? catEntry.description : "")}">
          <span class="maneuver-idx">#${idx + 1}</span>
          <div class="field-row">
            <label>Operation</label>
            <select class="dark-input step-op" data-idx="${idx}">${opOpts}</select>
          </div>
          <div class="field-row">
            <label>Timing / Node (TimeRef)</label>
            <select class="dark-input step-timeref" data-idx="${idx}">${trOpts}</select>
          </div>
          <div class="maneuver-params-inline">${paramHtml}</div>
          <div class="step-actions">
            <button type="button" class="btn-dark-ghost btn-xs step-move-up" data-idx="${idx}" title="Move step up" ${idx === 0 ? "disabled" : ""}>↑</button>
            <button type="button" class="btn-dark-ghost btn-xs step-move-dn" data-idx="${idx}" title="Move step down" ${idx === state.maneuverPlan.length - 1 ? "disabled" : ""}>↓</button>
            <button type="button" class="btn-dark-danger btn-xs step-remove" data-idx="${idx}" title="Remove step">×</button>
          </div>
        </div>`;
      })
      .join("");

    // Bind events inside maneuver chain
    container.querySelectorAll(".step-op").forEach((sel) => {
      sel.addEventListener("change", (e) => {
        const i = Number(e.target.dataset.idx);
        const newOp = e.target.value;
        const catEntry = catalog.find((c) => c.op === newOp);
        const next = { op: newOp, time_ref: catEntry ? catEntry.default_time_ref : "OPTIMAL" };
        opFieldDefs(newOp).forEach((f) => (next[f.k] = f.def));
        state.maneuverPlan[i] = next;
        renderManeuverChain();
      });
    });
    container.querySelectorAll(".step-timeref").forEach((sel) => {
      sel.addEventListener("change", (e) => {
        state.maneuverPlan[Number(e.target.dataset.idx)].time_ref = e.target.value;
      });
    });
    container.querySelectorAll(".step-param").forEach((inp) => {
      inp.addEventListener("input", (e) => {
        const v = Number(e.target.value);
        if (Number.isFinite(v)) {
          state.maneuverPlan[Number(e.target.dataset.idx)][e.target.dataset.key] = v;
        }
      });
    });
    container.querySelectorAll(".step-remove").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        state.maneuverPlan.splice(Number(e.target.dataset.idx), 1);
        renderManeuverChain();
        markTabChanged("mission");
      });
    });
    container.querySelectorAll(".step-move-up").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        const i = Number(e.target.dataset.idx);
        if (i > 0) {
          [state.maneuverPlan[i - 1], state.maneuverPlan[i]] = [state.maneuverPlan[i], state.maneuverPlan[i - 1]];
          renderManeuverChain();
          markTabChanged("mission");
        }
      });
    });
    container.querySelectorAll(".step-move-dn").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        const i = Number(e.target.dataset.idx);
        if (i < state.maneuverPlan.length - 1) {
          [state.maneuverPlan[i + 1], state.maneuverPlan[i]] = [state.maneuverPlan[i], state.maneuverPlan[i + 1]];
          renderManeuverChain();
          markTabChanged("mission");
        }
      });
    });
  }

  function applyPlannerTemplate(key) {
    if (key === "leo_geo_combined") {
      $("pl_hp1_km").value = 400;
      $("pl_ha1_km").value = 400;
      $("pl_inc1_deg").value = 28.5;
      $("pl_raan1_deg").value = 30;
      $("pl_argp1_deg").value = 0;
      $("pl_nu1_deg").value = 0;
      state.maneuverPlan = [
        { op: "COMBINED_TRANSFER_PLANE", time_ref: "OPTIMAL", target_alt_km: 35786, target_inc_deg: 0, target_raan_deg: 0 },
      ];
    } else if (key === "gto_geo_combined") {
      $("pl_hp1_km").value = 250;
      $("pl_ha1_km").value = 35786;
      $("pl_inc1_deg").value = 6.0;
      $("pl_raan1_deg").value = 15;
      $("pl_argp1_deg").value = 180;
      $("pl_nu1_deg").value = 0;
      state.maneuverPlan = [
        { op: "COMBINED_APSIDAL_PLANE", time_ref: "APOAPSIS", target_alt_km: 35786, target_inc_deg: 0, target_raan_deg: 0 },
      ];
    } else if (key === "leo_multistep") {
      $("pl_hp1_km").value = 400;
      $("pl_ha1_km").value = 400;
      $("pl_inc1_deg").value = 51.6;
      $("pl_raan1_deg").value = 20;
      $("pl_argp1_deg").value = 0;
      $("pl_nu1_deg").value = 0;
      state.maneuverPlan = [
        { op: "CHANGE_AP", time_ref: "PERIAPSIS", target_ha_km: 1200 },
        { op: "COMBINED_APSIDAL_PLANE", time_ref: "APOAPSIS", target_alt_km: 1200, target_inc_deg: 45, target_raan_deg: 20 },
        { op: "RESONANT", time_ref: "PERIAPSIS", ratio_num: 3, ratio_den: 2 },
      ];
    }
    renderManeuverChain();
    showToast("Loaded maneuver template. Click Save & Confirm to calculate & plot.");
  }

  // =========================================================================
  // Live Per-Tab Preview Renderers (Zone B on Tabs 1, 2, 3)
  // =========================================================================

  async function runTabPreview(tabName) {
    const full = collectFullPayload();
    if (tabName === "satellite") {
      const resp = await fetch("/api/preview/satellite", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(full),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || "Satellite preview failed");
      renderSatellitePreview(data);
    } else if (tabName === "mission") {
      const resp = await fetch("/api/preview/mission", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...full, theme: "dark" }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || "Mission preview failed");
      renderMissionPreview(data);
    } else if (tabName === "assumptions") {
      const resp = await fetch("/api/preview/assumptions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(full),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || "Assumptions preview failed");
      renderAssumptionsPreview(data);
    }
  }

  function renderSatellitePreview(d) {
    const bb = d.bus_breakdown;
    const atMax = bb.at_max_mass_kg;
    const hiStr = d.mass_bounds_kg[1] !== null ? `${fmt(d.mass_bounds_kg[1], 1)} kg` : "Unlimited";
    const availMaxStr = d.available_prop_wet_at_max_kg !== null ? `${fmt(d.available_prop_wet_at_max_kg, 2)} kg` : "Unbounded (C5)";
    const feasCls = d.feasible_before_prop ? "ok" : "bad";
    const feasTxt = d.feasible_before_prop ? "FEASIBLE ENVELOPE" : "EXCEEDS CLASS MAX";

    $("live-satellite-body").innerHTML = `
      <div class="live-kpi-grid">
        <div class="live-kpi sky">
          <div class="live-kpi-lbl">Spacecraft Class Envelope</div>
          <div class="live-kpi-val">${esc(d.class_code)} (${fmt(d.mass_bounds_kg[0], 1)}–${hiStr})</div>
          <div class="live-kpi-sub">Power ≤ ${d.power_limit_w ? fmt(d.power_limit_w, 0) + " W" : "—"} · Vol ${d.volume_limit_l ? fmt(d.volume_limit_l, 2) + " L" : "No limit"}</div>
        </div>
        <div class="live-kpi">
          <div class="live-kpi-lbl">Payload Battery (Separate)</div>
          <div class="live-kpi-val">${fmt(d.payload_battery.mass_kg, 3)} kg</div>
          <div class="live-kpi-sub">${fmt(d.payload_battery.energy_wh, 1)} Wh usable · ${esc(d.payload_battery.mode.toUpperCase())}</div>
        </div>
        <div class="live-kpi">
          <div class="live-kpi-lbl">Min Closed Mass (Pre-Prop)</div>
          <div class="live-kpi-val">${fmt(d.min_wet_mass_before_prop_kg, 2)} kg</div>
          <div class="live-kpi-sub">Payload ${fmt(d.payload_kg, 2)} + Pay. Batt ${fmt(d.payload_battery.mass_kg, 2)} + Bus ${(d.non_prop_bus_fraction * 100).toFixed(1)}%</div>
        </div>
        <div class="live-kpi ${feasCls}">
          <div class="live-kpi-lbl">Available Wet Prop. Margin</div>
          <div class="live-kpi-val">${availMaxStr}</div>
          <div class="live-kpi-sub">${feasTxt}</div>
        </div>
      </div>
      <table class="dark-table">
        <thead>
          <tr>
            <th>Non-Propulsion Bus Subsystem (Axis 3)</th>
            <th class="num">Fraction (% of M_wet)</th>
            <th class="num">Mass at Ref. ${fmt(atMax.reference_wet_kg, 1)} kg (kg)</th>
          </tr>
        </thead>
        <tbody>
          <tr><td>Structure &amp; Mechanisms</td><td class="num">${fmt(bb.structure_pct, 2)}%</td><td class="num">${fmt(atMax.structure_kg, 3)}</td></tr>
          <tr><td>ADCS &amp; Avionics</td><td class="num">${fmt(bb.adcs_pct, 2)}%</td><td class="num">${fmt(atMax.adcs_kg, 3)}</td></tr>
          <tr><td>Thermal Control</td><td class="num">${fmt(bb.thermal_pct, 2)}%</td><td class="num">${fmt(atMax.thermal_kg, 3)}</td></tr>
          <tr><td>Non-Propulsion Bus Power</td><td class="num">${fmt(bb.power_non_prop_pct, 2)}%</td><td class="num">${fmt(atMax.power_non_prop_kg, 3)}</td></tr>
          <tr><td><strong>Total Non-Propulsion Bus (b)</strong></td><td class="num"><strong>${fmt(bb.total_bus_pct, 2)}%</strong></td><td class="num"><strong>${fmt(atMax.total_bus_kg, 3)}</strong></td></tr>
        </tbody>
      </table>
      <ul class="live-note-list">
        <li>${esc(d.payload_battery.basis_note)}</li>
        <li>Propulsion Battery is NOT included above — it is dynamically calculated per candidate thruster from firing power and placed inside Propulsion Dry Mass.</li>
      </ul>
    `;
  }

  function renderMissionPreview(d) {
    const initK = d.initial_kepler ? d.initial_kepler.summary : "—";
    const finK = d.final_kepler ? d.final_kepler.summary : "Deep Space / Target";
    const planSavings = d.maneuver_plan_result ? d.maneuver_plan_result.total_savings_vs_separate_mps : 0;

    const manRows = (d.maneuvers || [])
      .map((m) => {
        const rtn = m.dv_rtn_mps ? `[${m.dv_rtn_mps.map((x) => fmt(x, 1)).join(", ")}]` : "—";
        const sav = m.savings_vs_separate_mps > 0.5 ? ` <span style="color:#4ade80">(−${fmt(m.savings_vs_separate_mps, 1)} m/s saved)</span>` : "";
        return `<tr>
          <td><strong>${esc(m.code)}</strong></td>
          <td>${esc(m.phase)}: ${esc(m.description)}${sav}</td>
          <td>${esc(m.time_ref || "—")}</td>
          <td class="num"><strong>${fmt(m.dv_mps, 1)}</strong></td>
          <td class="num">${esc(rtn)}</td>
          <td>${esc(m.paid_by)}</td>
          <td>${esc(m.post_orbit_summary || "—")}</td>
        </tr>`;
      })
      .join("");

    const notesHtml = (d.notes || []).length
      ? `<ul class="live-note-list">${d.notes.map((n) => `<li>${esc(n)}</li>`).join("")}</ul>`
      : "";

    $("live-mission-body").innerHTML = `
      <div class="live-kpi-grid">
        <div class="live-kpi sky">
          <div class="live-kpi-lbl">Total Mission Δv</div>
          <div class="live-kpi-val">${fmt(d.total_mission_dv_mps, 1)} m/s</div>
          <div class="live-kpi-sub">3D Plane Dihedral Δθ = ${fmt(d.plane_change_deg, 2)}°</div>
        </div>
        <div class="live-kpi">
          <div class="live-kpi-lbl">LV Contribution Δv</div>
          <div class="live-kpi-val">${fmt(d.lv_contribution_dv_mps, 1)} m/s</div>
          <div class="live-kpi-sub">LV Share: ${fmt(d.lv_share_pct, 1)}% (${esc(d.effective_lv_delivery)})</div>
        </div>
        <div class="live-kpi ok">
          <div class="live-kpi-lbl">Spacecraft On-Board Δv</div>
          <div class="live-kpi-val">${fmt(d.onboard_dv_impulsive_mps, 1)} m/s</div>
          <div class="live-kpi-sub">Design (w/ Margin): ${fmt(d.design_dv_impulsive_mps, 1)} m/s</div>
        </div>
        <div class="live-kpi warn">
          <div class="live-kpi-lbl">Low-Thrust Spiral Δv</div>
          <div class="live-kpi-val">${fmt(d.onboard_dv_spiral_mps, 1)} m/s</div>
          <div class="live-kpi-sub">Impulsive TOF: ${fmt(d.impulsive_tof_days, 2)} d${planSavings > 0.5 ? ` · Saved ${fmt(planSavings, 0)} m/s` : ""}</div>
        </div>
      </div>

      <div class="live-proj-wrap">
        <img class="live-proj-img" src="${d.orbit_projections_3axis_uri}" alt="Live 3-Axis Orthogonal Orbit Projections (Dark Mode)" />
      </div>

      <div class="live-kpi-grid" style="margin-bottom: 12px;">
        <div class="live-kpi">
          <div class="live-kpi-lbl">Initial 6-Element Orbit</div>
          <div class="live-kpi-val" style="font-size:12.5px;">${esc(initK)}</div>
        </div>
        <div class="live-kpi">
          <div class="live-kpi-lbl">Final / Target 6-Element Orbit</div>
          <div class="live-kpi-val" style="font-size:12.5px;">${esc(finK)}</div>
        </div>
      </div>

      <div style="overflow-x:auto;">
        <table class="dark-table">
          <thead>
            <tr>
              <th>Code</th>
              <th>Phase &amp; Maneuver</th>
              <th>Timing / Node</th>
              <th class="num">Δv (m/s)</th>
              <th class="num">RTN [R, T, N] m/s</th>
              <th>Paid By</th>
              <th>Post-Burn State</th>
            </tr>
          </thead>
          <tbody>${manRows || '<tr><td colspan="7">No maneuvers required.</td></tr>'}</tbody>
        </table>
      </div>
      ${notesHtml}
    `;
  }

  function renderAssumptionsPreview(d) {
    const a = d.assumptions;
    const lim = d.effective_limits;
    const p100 = d.power_scaling_per_100w;
    $("live-assumptions-body").innerHTML = `
      <div class="live-kpi-grid">
        <div class="live-kpi sky">
          <div class="live-kpi-lbl">Δv Margin &amp; Duty Cycle</div>
          <div class="live-kpi-val">+${fmt(a.dv_margin_pct, 1)}% · ${fmt(a.duty_pct, 0)}% duty</div>
          <div class="live-kpi-sub">Multiplier ×${fmt(a.dv_multiplier, 2)} · g₀ = ${a.g0} m/s²</div>
        </div>
        <div class="live-kpi">
          <div class="live-kpi-lbl">Solar Array per 100 W Firing</div>
          <div class="live-kpi-val">${fmt(p100.solar_array_kg, 3)} kg · ${fmt(p100.solar_array_m2, 3)} m²</div>
          <div class="live-kpi-sub">@ ${fmt(a.array_w_per_kg, 0)} W/kg and ${fmt(a.array_w_per_m2, 0)} W/m²</div>
        </div>
        <div class="live-kpi">
          <div class="live-kpi-lbl">Prop. Battery per 100 W Firing</div>
          <div class="live-kpi-val">${fmt(p100.prop_battery_kg, 3)} kg</div>
          <div class="live-kpi-sub">${fmt(a.battery_hours, 3)} h @ ${fmt(a.battery_wh_per_kg, 0)} Wh/kg (DoD ${(a.prop_batt_dod * 100).toFixed(0)}%)</div>
        </div>
        <div class="live-kpi ${lim.has_overrides ? "warn" : "ok"}">
          <div class="live-kpi-lbl">Effective ${esc(d.class_code)} Limits</div>
          <div class="live-kpi-val">${fmt(lim.lower_mass_kg, 1)}–${lim.upper_mass_kg !== null ? fmt(lim.upper_mass_kg, 1) : "∞"} kg</div>
          <div class="live-kpi-sub">Power ≤ ${lim.power_limit_w ? fmt(lim.power_limit_w, 0) + " W" : "—"} · ${lim.has_overrides ? "Custom Overrides Active" : "Workbook Defaults"}</div>
        </div>
      </div>
      <ul class="live-note-list">
        <li>Total Propulsion Power Hardware Penalty per 100 W Firing = <strong>${fmt(p100.total_prop_power_kg, 3)} kg</strong> (Solar Array ${fmt(p100.solar_array_kg, 3)} kg + Propulsion Battery ${fmt(p100.prop_battery_kg, 3)} kg).</li>
        <li>Separate Payload Battery currently set to <strong>${fmt(d.payload_battery.mass_kg, 3)} kg</strong> (${esc(d.payload_battery.mode)} mode) — never double-counted inside Propulsion Dry Mass.</li>
      </ul>
    `;
  }

  // =========================================================================
  // Organized JSON Presets (Save / List / Load / Delete)
  // =========================================================================

  function populatePresetDropdowns(presetsMap) {
    if (!presetsMap) return;
    ["satellite", "mission", "assumptions"].forEach((cat) => {
      const sel = $(`preset-select-${cat}`);
      if (!sel) return;
      const list = presetsMap[cat] || [];
      if (!list.length) {
        sel.innerHTML = `<option value="">— No saved presets —</option>`;
      } else {
        sel.innerHTML = list
          .map((p) => `<option value="${esc(p.filename)}">${esc(p.name)}</option>`)
          .join("");
      }
    });
    const fullSel = $("fullcfg-select");
    if (fullSel) {
      const flist = presetsMap.full_config || [];
      fullSel.innerHTML = flist.length
        ? flist.map((p) => `<option value="${esc(p.filename)}">${esc(p.name)}</option>`).join("")
        : `<option value="">— None —</option>`;
    }
  }

  async function refreshPresets() {
    const outDir = ($("output_dir")?.value || "").trim();
    const qs = outDir ? `?output_dir=${encodeURIComponent(outDir)}` : "";
    const resp = await fetch(`/api/presets${qs}`);
    if (resp.ok) {
      const j = await resp.json();
      populatePresetDropdowns(j.presets);
    }
  }

  function openSavePresetModal(category) {
    state.pendingPresetCategory = category;
    $("preset-modal-title").textContent = `Save ${category.replace("_", " ").toUpperCase()} Preset (JSON)`;
    $("preset-name-input").value = "";
    $("preset-desc-input").value = "";
    $("preset-modal-path-hint").textContent = `Saves structured JSON to output/presets/${category}/<name>.json`;
    $("preset-modal").classList.remove("hidden");
    $("preset-name-input").focus();
  }

  async function confirmSavePreset() {
    const cat = state.pendingPresetCategory;
    const name = ($("preset-name-input").value || "").trim();
    const description = ($("preset-desc-input").value || "").trim();
    if (!name) {
      showToast("Please enter a preset name.", true);
      return;
    }
    let data = {};
    if (cat === "satellite") data = collectSatelliteData();
    else if (cat === "mission") data = collectMissionData();
    else if (cat === "assumptions") data = collectAssumptionsData();
    else {
      data = {
        satellite: collectSatelliteData(),
        mission: collectMissionData(),
        assumptions: collectAssumptionsData(),
      };
    }

    const resp = await fetch(`/api/presets/${cat}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        name,
        description,
        data,
        output_dir: ($("output_dir")?.value || "").trim() || undefined,
      }),
    });
    const j = await resp.json();
    if (!resp.ok) {
      showToast(j.error || "Failed to save preset", true);
      return;
    }
    $("preset-modal").classList.add("hidden");
    await refreshPresets();
    showToast(`Saved preset → ${j.saved.relative_path}`);
  }

  async function loadPresetByCategory(category, filename) {
    if (!filename) {
      showToast("No saved preset selected.", true);
      return;
    }
    const outDir = ($("output_dir")?.value || "").trim();
    const qs = outDir ? `?output_dir=${encodeURIComponent(outDir)}` : "";
    const resp = await fetch(`/api/presets/${category}/${encodeURIComponent(filename)}${qs}`);
    const env = await resp.json();
    if (!resp.ok) {
      showToast(env.error || "Failed to load preset", true);
      return;
    }
    if (category === "satellite") {
      applySatelliteData(env.data);
      markTabSaved("satellite", `● Loaded preset "${env.name || filename}" — click Save & Confirm to finalise`);
    } else if (category === "mission") {
      applyMissionData(env.data);
      markTabSaved("mission", `● Loaded preset "${env.name || filename}" — click Save & Confirm to finalise`);
    } else if (category === "assumptions") {
      applyAssumptionsData(env.data);
      markTabSaved("assumptions", `● Loaded preset "${env.name || filename}" — click Save & Confirm to finalise`);
    } else if (category === "full_config") {
      applySatelliteData(env.data.satellite);
      applyMissionData(env.data.mission);
      applyAssumptionsData(env.data.assumptions);
      ["satellite", "mission", "assumptions"].forEach((t) =>
        markTabSaved(t, `● Loaded full config "${env.name || filename}" — confirm to finalise`)
      );
      showToast(`Loaded full workbench config "${env.name || filename}".`);
      return;
    }
    showToast(`Loaded ${category} preset: ${env.name}`);
  }

  async function deletePresetByCategory(category, filename) {
    if (!filename) return;
    const outDir = ($("output_dir")?.value || "").trim();
    const qs = outDir ? `?output_dir=${encodeURIComponent(outDir)}` : "";
    const resp = await fetch(`/api/presets/${category}/${encodeURIComponent(filename)}${qs}`, { method: "DELETE" });
    if (resp.ok) {
      await refreshPresets();
      showToast(`Deleted preset ${filename}`);
    }
  }

  // =========================================================================
  // Tab 4: Full Trade-Study Analysis, Light-Mode Report & Basilisk 3-DOF
  // =========================================================================

  async function runFullAnalysis() {
    const payload = collectFullPayload();
    try {
      const resp = await fetch("/api/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const report = await resp.json();
      if (!resp.ok) {
        showToast(report.error || "Analysis failed", true);
        return;
      }
      state.lastReport = report;
      state.lastBasilisk = null;
      updateTabDot("report", "confirmed");
      renderLightReport(report);
      await fetchReportCharts(payload, null);
    } catch (err) {
      showToast(`Analysis error: ${err.message}`, true);
    }
  }

  async function fetchReportCharts(payload, basiliskResults) {
    try {
      const resp = await fetch("/api/charts", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          ...payload,
          basilisk_results: basiliskResults || undefined,
        }),
      });
      if (!resp.ok) return;
      const j = await resp.json();
      const uris = j.charts || j.data_uris || {};
      const setImg = (id, src) => {
        const el = $(id);
        if (!el) return;
        if (src) {
          el.src = src;
          el.classList.remove("hidden");
        } else {
          el.classList.add("hidden");
        }
      };
      setImg("img-fig-2-1", uris.orbit_projections_3axis || uris.orbit_geometry);
      setImg("img-fig-2-2", uris.dv_breakdown);
      setImg("img-fig-3-1a", uris.mass_distribution_8comp || uris.mass_composition);
      setImg("img-fig-3-1b", uris.top_subsystem_breakdown);
      setImg("img-fig-3-2", uris.pareto_prop_time);
      if (uris.basilisk_altitude) {
        $("fig-wrap-3-3").classList.remove("hidden");
        setImg("img-fig-3-3", uris.basilisk_altitude);
      } else {
        $("fig-wrap-3-3").classList.add("hidden");
      }
    } catch (_) {
      // Non-fatal chart error
    }
  }

  function renderLightReport(rep) {
    const inp = rep.inputs;
    const m = rep.mission;
    const s = rep.screening;
    const lv = rep.lv_requirements;
    const sat = rep.sat_recommendation;

    $("rpt-title").textContent = `${inp.mission_label} — ${inp.class_code} Propulsion Analysis`;
    $("rpt-generated").textContent = rep.generated_utc;
    $("rpt-workbook").textContent = `${rep.workbook.filename} (${rep.workbook.sha256_short})`;
    const prov = $("rpt-provenance");
    prov.textContent = rep.provenance_mode;
    prov.classList.toggle("sim", rep.provenance_mode === "HYBRID_BASILISK");

    // Dual Exec Cards: LV Requirements & Spacecraft Propulsion Recommendation
    $("rpt-lv-summary").innerHTML = `
      <div><strong>Delivery Mode:</strong> ${esc(lv.mode_label)}</div>
      <div><strong>Required LV Orbital Δv:</strong> ${fmt(lv.lv_dv_required_mps, 1)} m/s (${fmt(lv.lv_share_pct, 1)}% of transfer Δv)</div>
      <div><strong>Separation Orbit:</strong> ${esc(lv.separation_orbit_text)}</div>
      <div><strong>Required Throw Mass:</strong> ${esc(lv.required_throw_mass_note)}</div>
      <div style="margin-top:4px;color:#516072;font-size:11.5px;">${esc(lv.staging_requirement)}</div>
    `;

    const top = sat.recommended_thruster;
    if (top) {
      $("rpt-sat-summary").innerHTML = `
        <div><strong>Mission Δv Needed (Spacecraft):</strong> ${fmt(sat.onboard_dv_impulsive_mps, 1)} m/s impulsive · <strong>${fmt(sat.design_dv_mps, 1)} m/s design</strong></div>
        <div><strong>Top Ranked Thruster (#1):</strong> ${esc(top.variant_name)} (${esc(top.propulsion_type)} · ${esc(top.propellant)})</div>
        <div><strong>Performance:</strong> Isp = ${fmt(top.isp_s, 0)} s · Thrust = ${fmtThrust(top.thrust_n)} · Total Impulse = ${fmt((top.delivered_impulse_ns || 0) / 1000, 2)} kN·s</div>
        <div><strong>Mass &amp; T/W:</strong> Wet ${fmt(top.satellite_wet_kg, 2)} kg · Dry ${fmt(top.satellite_dry_kg, 2)} kg · Prop. Dry ${fmt(top.propulsion_dry_kg, 2)} kg · S/C T/W ${fmtSci(top.sc_tw_wet)}</div>
        <div><strong>Surviving Pool:</strong> ${sat.surviving_families} families (${sat.surviving_variants} variants) passed all 8 gates.</div>
      `;
    } else {
      $("rpt-sat-summary").innerHTML = `
        <div><strong>Mission Δv Needed (Spacecraft):</strong> ${fmt(sat.onboard_dv_impulsive_mps, 1)} m/s impulsive (${fmt(sat.design_dv_mps, 1)} m/s design)</div>
        <div style="color:#111111;font-weight:700;">No propulsion variant survived all 8 screening gates under the current payload, class, and time window.</div>
      `;
    }

    // Section 1: Complete Input Specification, Assumptions & Spacecraft Envelope (Tabs 1, 2 & 3)
    const a = inp.assumptions;
    const arrKgPer100W = a.array_w_per_kg > 0 ? 100 / a.array_w_per_kg : 0;
    const arrM2Per100W = (a.array_w_per_m2 || 280) > 0 ? 100 / (a.array_w_per_m2 || 280) : 0;
    const propBattKgPer100W =
      a.battery_wh_per_kg > 0 && (a.prop_batt_dod || 1) > 0
        ? (100 * a.battery_hours) / (a.battery_wh_per_kg * (a.prop_batt_dod || 1))
        : 0;
    const pbMode = (a.payload_battery_mode || "bundled").toUpperCase();
    const pbWh =
      pbMode === "EXPLICIT"
        ? a.payload_battery_direct_wh != null
          ? Number(a.payload_battery_direct_wh)
          : Number(a.payload_eclipse_power_w || 0) * Number(a.payload_eclipse_hours || 0)
        : 0;
    const pbKg =
      pbMode === "EXPLICIT"
        ? a.payload_battery_direct_kg != null
          ? Number(a.payload_battery_direct_kg)
          : a.battery_wh_per_kg > 0 && (a.payload_batt_dod || 0.8) > 0
            ? pbWh / (a.battery_wh_per_kg * (a.payload_batt_dod || 0.8))
            : 0
        : 0;
    const maxWet = inp.mass_range_kg[1];
    const availPropMax =
      maxWet !== null ? maxWet * (1 - inp.non_prop_bus_fraction) - inp.payload_kg - pbKg : null;
    const activeOverrides = [
      a.override_lower_mass_kg != null ? `Min Wet ${a.override_lower_mass_kg} kg` : null,
      a.override_upper_mass_kg != null ? `Max Wet ${a.override_upper_mass_kg} kg` : null,
      a.override_power_limit_w != null ? `Power ${a.override_power_limit_w} W` : null,
      a.override_volume_limit_l != null ? `Vol ${a.override_volume_limit_l} L` : null,
    ].filter(Boolean);

    $("rpt-sec1-content").innerHTML = `
      <div class="rpt-info-card">
        <h3 class="rpt-h3">Tab 1 — Satellite &amp; Separated Battery Audit</h3>
        <div class="rpt-kv"><span>Spacecraft Size Class</span><span>${esc(inp.class_code)} — ${esc(inp.class_description)}</span></div>
        <div class="rpt-kv"><span>Class Wet Mass Envelope</span><span>${fmt(inp.mass_range_kg[0], 1)} – ${maxWet !== null ? fmt(maxWet, 1) + " kg" : "Unlimited"}</span></div>
        <div class="rpt-kv"><span>Class Power / Volume Limits</span><span>${inp.power_limit_w ? fmt(inp.power_limit_w, 0) + " W" : "—"} / ${inp.volume_limit_l ? fmt(inp.volume_limit_l, 2) + " L" : "No limit"}</span></div>
        <div class="rpt-kv"><span>Payload Mass / Drag Area</span><span>${fmt(inp.payload_kg, 3)} kg · ${fmt(inp.drag_area_m2, 3)} m²</span></div>
        <div class="rpt-kv"><span>Non-Propulsion Bus Fraction (b)</span><span>${(inp.non_prop_bus_fraction * 100).toFixed(2)}%</span></div>
        <div class="rpt-kv"><span>Payload / Bus Battery Mode (Separate)</span><span>${esc(pbMode)}${pbMode === "EXPLICIT" ? ` (${fmt(a.payload_eclipse_power_w, 0)} W · ${fmt(a.payload_eclipse_hours, 2)} h · DoD ${((a.payload_batt_dod || 0.8) * 100).toFixed(0)}%)` : ""}</span></div>
        <div class="rpt-kv"><span>Separated Payload Battery Sizing</span><span>${pbMode === "EXPLICIT" ? `${fmt(pbWh, 1)} Wh · ${fmt(pbKg, 3)} kg` : "Bundled in Bus Fraction (0.00 kg add-on)"}</span></div>
        <div class="rpt-kv"><span>Available Propulsion Wet Budget (Upper)</span><span>${availPropMax !== null ? fmt(availPropMax, 2) + " kg" : "Unbounded (C5)"}</span></div>
      </div>
      <div class="rpt-info-card">
        <h3 class="rpt-h3">Tab 3 — Model Assumptions &amp; Subsystem Scaling</h3>
        <div class="rpt-kv"><span>Δv Design Multiplier / Duty Fraction</span><span>×${fmt(a.dv_multiplier, 2)} / ${(a.duty_fraction * 100).toFixed(0)}%</span></div>
        <div class="rpt-kv"><span>Solar Array Specific / Areal Density</span><span>${fmt(a.array_w_per_kg, 0)} W/kg · ${fmt(a.array_w_per_m2 || 280, 0)} W/m²</span></div>
        <div class="rpt-kv"><span>Battery Specific Energy / Standard g₀</span><span>${fmt(a.battery_wh_per_kg, 0)} Wh/kg · ${fmt(a.g0 || 9.80665, 5)} m/s²</span></div>
        <div class="rpt-kv"><span>Propulsion Firing Buffer / Prop DoD</span><span>${fmt(a.battery_hours, 3)} h · ${((a.prop_batt_dod || 1) * 100).toFixed(0)}%</span></div>
        <div class="rpt-kv"><span>Computed Array Mass / Area per 100 W</span><span>${fmt(arrKgPer100W, 3)} kg · ${fmt(arrM2Per100W, 3)} m²</span></div>
        <div class="rpt-kv"><span>Computed Prop. Battery per 100 W</span><span>${fmt(propBattKgPer100W, 3)} kg</span></div>
        <div class="rpt-kv"><span>Active Class Envelope Overrides</span><span>${activeOverrides.length ? esc(activeOverrides.join(" · ")) : "None (Class Defaults)"}</span></div>
      </div>
    `;

    // Tab 2 Explicit 6-Element Orbit & Mission Policy Table
    const k1 = m.initial_kepler || {};
    const k2 = m.final_kepler || {};
    const sec1Orbits = $("rpt-sec1-orbits");
    if (sec1Orbits) {
      sec1Orbits.innerHTML = `
        <h3 class="rpt-h3">Tab 2 — Initial &amp; Target Orbit Definition (All 6 Explicit Keplerian Elements) &amp; Mission Policy</h3>
        <div class="rpt-table-wrap">
          <table class="rpt-table">
            <thead>
              <tr>
                <th>Orbital Element</th>
                <th>Symbol &amp; Unit</th>
                <th class="num">Initial / Parking Orbit</th>
                <th class="num">Target / Operational Orbit</th>
                <th>Mission Policy Parameter</th>
                <th>Configured Value</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>Perigee Altitude</strong></td><td>h_p (km)</td>
                <td class="num">${fmt(k1.hp_km ?? inp.hp1_km, 2)}</td>
                <td class="num">${fmt(k2.hp_km ?? inp.hp2_km, 2)}</td>
                <td>Launch Vehicle Δv Share</td><td><strong>${fmt(lv.lv_share_pct, 1)}% LV</strong> (${esc(lv.mode_label)})</td>
              </tr>
              <tr>
                <td><strong>Apogee Altitude</strong></td><td>h_a (km)</td>
                <td class="num">${fmt(k1.ha_km ?? inp.ha1_km, 2)}</td>
                <td class="num">${fmt(k2.ha_km ?? inp.ha2_km, 2)}</td>
                <td>Station-Keeping Mode</td><td>${esc(inp.sk_mode)}</td>
              </tr>
              <tr>
                <td><strong>Inclination</strong></td><td>i (deg)</td>
                <td class="num">${fmt(k1.inc_deg ?? inp.inc1_deg, 2)}</td>
                <td class="num">${fmt(k2.inc_deg ?? inp.inc2_deg, 2)}</td>
                <td>Operational Duration</td><td>${fmt(inp.mission_years, 1)} yr</td>
              </tr>
              <tr>
                <td><strong>RAAN (Ascending Node)</strong></td><td>Ω (deg)</td>
                <td class="num">${fmt(k1.raan_deg ?? inp.raan1_deg ?? 0, 2)}</td>
                <td class="num">${fmt(k2.raan_deg ?? inp.raan2_deg ?? 0, 2)}</td>
                <td>End-of-Life Disposal</td><td>${esc(inp.disposal)}</td>
              </tr>
              <tr>
                <td><strong>Argument of Perigee</strong></td><td>ω (deg)</td>
                <td class="num">${fmt(k1.argp_deg ?? inp.argp1_deg ?? 0, 2)}</td>
                <td class="num">${fmt(k2.argp_deg ?? inp.argp2_deg ?? 0, 2)}</td>
                <td>Max Transfer Window</td><td>${fmt(inp.mission_window_days, 1)} days</td>
              </tr>
              <tr>
                <td><strong>True Anomaly at Epoch</strong></td><td>ν₀ (deg)</td>
                <td class="num">${fmt(k1.nu_deg ?? inp.nu1_deg ?? 0, 2)}</td>
                <td class="num">${fmt(k2.nu_deg ?? inp.nu2_deg ?? 0, 2)}</td>
                <td>Low-Thrust Spiral Δv Penalty</td><td>${inp.apply_spiral_dv_penalty ? "Enabled (Edelbaum)" : "Disabled"}</td>
              </tr>
            </tbody>
          </table>
        </div>
      `;
    }

    // Section 2: KPIs + Optimal Transfer Strategy & Decision Rationale Box + Maneuvers + Strategies
    $("rpt-sec2-kpis").innerHTML = `
      <div class="rpt-kpi"><div class="rpt-kpi-l">Total Mission Δv</div><div class="rpt-kpi-v">${fmt(m.total_mission_dv_mps, 1)} m/s</div></div>
      <div class="rpt-kpi"><div class="rpt-kpi-l">LV Contribution</div><div class="rpt-kpi-v">${fmt(m.lv_contribution_dv_mps, 1)} m/s</div></div>
      <div class="rpt-kpi"><div class="rpt-kpi-l">On-Board Impulsive</div><div class="rpt-kpi-v">${fmt(m.onboard_dv_impulsive_mps, 1)} m/s</div></div>
      <div class="rpt-kpi"><div class="rpt-kpi-l">On-Board Design Δv</div><div class="rpt-kpi-v">${fmt(m.design_dv_mps, 1)} m/s</div></div>
      <div class="rpt-kpi"><div class="rpt-kpi-l">3D Plane Dihedral</div><div class="rpt-kpi-v">${fmt(m.plane_change_deg, 2)}°</div></div>
      <div class="rpt-kpi"><div class="rpt-kpi-l">Station Keeping / Disposal</div><div class="rpt-kpi-v">${fmt(m.sk_dv_total_mps, 1)} / ${fmt(m.disposal_dv_mps, 1)} m/s</div></div>
    `;

    const ratBox = $("rpt-sec2-rationale");
    if (ratBox) {
      const optStrat = (m.strategies || []).find((st) => st.is_optimal_impulsive) || (m.strategies || [])[0];
      const totalSaved = (m.maneuvers || []).reduce((acc, it) => acc + (Number(it.savings_vs_separate_mps) || 0), 0);
      const spiralDelta = Math.max(0, (Number(m.onboard_dv_spiral_mps) || 0) - (Number(m.onboard_dv_impulsive_mps) || 0));
      ratBox.innerHTML = `
        <div class="rpt-rationale-title">Selected Optimal Transfer Strategy &amp; Decision Rationale</div>
        <div><strong>Selected Strategy:</strong> ${esc(optStrat ? optStrat.name : inp.mission_mode.toUpperCase())} ${optStrat && optStrat.notes ? `— ${esc(optStrat.notes)}` : ""}</div>
        <div><strong>Vector Savings &amp; Nodal Alignment:</strong> 3D plane dihedral Δθ<sub>3D</sub> = <strong>${fmt(m.plane_change_deg, 2)}°</strong>${totalSaved > 0.5 ? ` · Combined-burn vector addition saves <strong>${fmt(totalSaved, 1)} m/s</strong> vs. separate plane/apsidal burns` : " · Coplanar / direct optimal nodal burn schedule"}.${spiralDelta > 1 ? ` Low-thrust electric spiral Δv overhead = <strong>+${fmt(spiralDelta, 1)} m/s</strong>.` : ""}</div>
      `;
      ratBox.classList.remove("hidden");
    }

    const manBody = $("tbl-maneuvers").querySelector("tbody");
    manBody.innerHTML = (m.maneuvers || [])
      .map((it) => {
        const rtn = it.dv_rtn_mps ? `[${it.dv_rtn_mps.map((x) => fmt(x, 1)).join(", ")}]` : "—";
        const sav = it.savings_vs_separate_mps > 0.5 ? ` <span style="color:var(--rpt-accent);font-weight:700;">(−${fmt(it.savings_vs_separate_mps, 1)} m/s saved)</span>` : "";
        return `<tr>
          <td><strong>${esc(it.code)}</strong></td>
          <td>${esc(it.phase)} — ${esc(it.description)}${sav}</td>
          <td>${esc(it.time_ref || "—")}</td>
          <td class="num"><strong>${fmt(it.dv_mps, 1)}</strong></td>
          <td class="num">${esc(rtn)}</td>
          <td>${esc(it.paid_by)}</td>
          <td>${esc(it.post_orbit_summary || it.source)}</td>
        </tr>`;
      })
      .join("");

    const stBody = $("tbl-strategies").querySelector("tbody");
    stBody.innerHTML = (m.strategies || [])
      .map((st) => `<tr>
        <td>${st.is_optimal_impulsive ? "<strong>★ " + esc(st.name) + "</strong>" : esc(st.name)}</td>
        <td class="num">${fmt(st.dv_mps, 1)}</td>
        <td>${esc(st.burns)}</td>
        <td class="num">${st.transfer_tof_days !== null ? fmt(st.transfer_tof_days, 2) : "—"}</td>
        <td class="num">${st.delta_vs_optimal_pct > 0 ? "+" + fmt(st.delta_vs_optimal_pct, 1) + "%" : "Optimal"}</td>
        <td>${esc(st.notes)}</td>
      </tr>`)
      .join("");

    // Section 3: Commentary + Expanded Table 3.1 Shortlist + All 40 Variants
    $("rpt-trade-commentary").innerHTML = `<strong>Trade-Study Synthesis:</strong><ul>${(rep.trade_commentary || [])
      .map((c) => `<li>${esc(c)}</li>`)
      .join("")}</ul>`;

    const slBody = $("tbl-shortlist").querySelector("tbody");
    if (!s.shortlist_top5.length) {
      slBody.innerHTML = `<tr><td colspan="19" style="text-align:center;color:#111111;font-weight:700;padding:12px;">No propulsion family survived all 8 gates.</td></tr>`;
    } else {
      slBody.innerHTML = s.shortlist_top5
        .map((r) => `<tr>
          <td><strong>#${r.rank}</strong></td>
          <td><strong>${esc(r.variant_name)}</strong><br /><span style="color:#4b5563;font-size:10px;">${esc(r.propulsion_type)} · ${esc(r.propellant)}</span></td>
          <td class="num">${fmt(r.isp_s, 0)}</td>
          <td class="num">${fmtThrust(r.thrust_n)}</td>
          <td class="num">${fmt((r.delivered_impulse_ns || 0) / 1000, 2)}</td>
          <td>${esc(r.trajectory.transfer_technique)}</td>
          <td>${esc(r.trajectory.burns_or_revs_display)}</td>
          <td class="num">${fmt(r.propellant_kg, 3)}</td>
          <td class="num">${fmt(r.fixed_prop_dry_kg, 2)}</td>
          <td class="num">${fmt(r.tank_mass_kg, 2)}</td>
          <td class="num">${fmt(r.prop_array_mass_kg, 2)} / ${fmt(r.prop_array_area_m2, 3)}</td>
          <td class="num">${fmt(r.prop_battery_mass_kg, 2)}</td>
          <td class="num">${fmt(r.payload_battery_mass_kg, 2)}</td>
          <td class="num">${fmt(r.propulsion_dry_kg, 2)}</td>
          <td class="num">${fmt(r.satellite_dry_kg, 2)}</td>
          <td class="num"><strong>${fmt(r.satellite_wet_kg, 2)}</strong></td>
          <td class="num">${fmtSci(r.sc_tw_wet)}</td>
          <td class="num">${fmtSci(r.prop_tw_wet)} / ${fmtSci(r.prop_tw_dry)}</td>
          <td class="num">${fmt(r.elapsed_mission_days ?? r.elapsed_burn_days, 2)}</td>
        </tr>`)
        .join("");
    }

    const allBody = $("tbl-all-variants").querySelector("tbody");
    const allRows = [...(s.all_variants || []), ...(s.propellantless || [])];
    allBody.innerHTML = allRows
      .map((r) => {
        const cls = r.status === "CONDITIONAL" ? "st-cond" : r.status === "FAIL" ? "st-fail" : "st-unk";
        const arrCell =
          r.prop_array_mass_kg !== null && r.prop_array_mass_kg !== undefined
            ? `${fmt(r.prop_array_mass_kg, 2)} / ${fmt(r.prop_array_area_m2, 3)}`
            : "—";
        const issues = [...(r.fail_gates || []), ...(r.unknown_gates || [])].join(", ") || "All gates PASS";
        return `<tr>
          <td>${esc(r.variant_name)}</td>
          <td><span class="st-badge ${cls}">${esc(r.status)}</span></td>
          <td class="num">${fmt(r.isp_s, 0)}</td>
          <td class="num">${fmt(r.propellant_kg, 3)}</td>
          <td class="num">${fmt(r.fixed_prop_dry_kg, 3)}</td>
          <td class="num">${fmt(r.tank_mass_kg, 3)}</td>
          <td class="num">${arrCell}</td>
          <td class="num">${fmt(r.prop_battery_mass_kg, 3)}</td>
          <td class="num">${fmt(r.propulsion_dry_kg, 3)}</td>
          <td class="num">${fmt(r.satellite_dry_kg, 2)}</td>
          <td class="num">${fmt(r.satellite_wet_kg, 2)}</td>
          <td>${esc(issues)}</td>
        </tr>`;
      })
      .join("");
  }

  // =========================================================================
  // Basilisk 3-DOF SSE Verification, Bundle Export & Vizard Export
  // =========================================================================

  async function runBasiliskVerification() {
    const payload = collectFullPayload();
    const banner = $("sim-progress-banner");
    banner.classList.remove("hidden");
    $("btn-cancel-basilisk").classList.remove("hidden");
    $("sim-progress-text").textContent = "Starting Stage 2 Basilisk 3-DOF verification…";
    $("sim-progress-pct").textContent = "0%";
    $("sim-bar-fill").style.width = "0%";

    try {
      const resp = await fetch("/api/sim/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const j = await resp.json();
      if (!resp.ok) {
        showToast(j.error || "Failed to start Basilisk simulation", true);
        banner.classList.add("hidden");
        $("btn-cancel-basilisk").classList.add("hidden");
        return;
      }
      state.lastJobId = j.job_id;
      const initRep = j.analytic_report || j.stage1_report;
      if (initRep) {
        state.lastReport = initRep;
        renderLightReport(initRep);
      }

      if (state.activeEventSource) state.activeEventSource.close();
      const es = new EventSource(`/api/sim/stream/${encodeURIComponent(j.job_id)}`);
      state.activeEventSource = es;

      es.addEventListener("progress", (ev) => {
        const p = JSON.parse(ev.data);
        const pct = Math.round(p.overall_pct || 0);
        $("sim-progress-text").textContent = p.message || "Propagating Basilisk 3-DOF…";
        $("sim-progress-pct").textContent = `${pct}%`;
        $("sim-bar-fill").style.width = `${pct}%`;
      });

      es.addEventListener("complete", async (ev) => {
        const res = JSON.parse(ev.data);
        es.close();
        state.activeEventSource = null;
        $("btn-cancel-basilisk").classList.add("hidden");
        $("sim-progress-text").textContent = "Basilisk 3-DOF verification complete!";
        $("sim-progress-pct").textContent = "100%";
        $("sim-bar-fill").style.width = "100%";
        if (res.report) {
          state.lastReport = res.report;
          state.lastBasilisk = res.basilisk_results || null;
          renderLightReport(res.report);
          await fetchReportCharts(payload, state.lastBasilisk);
        }
        showToast("Basilisk 3-DOF verification merged into report.");
      });

      es.addEventListener("cancelled", () => {
        es.close();
        state.activeEventSource = null;
        $("btn-cancel-basilisk").classList.add("hidden");
        banner.classList.add("hidden");
        showToast("Basilisk verification cancelled.");
      });

      es.addEventListener("error", () => {
        es.close();
        state.activeEventSource = null;
        $("btn-cancel-basilisk").classList.add("hidden");
      });
    } catch (err) {
      showToast(`Simulation error: ${err.message}`, true);
    }
  }

  async function cancelBasilisk() {
    if (!state.lastJobId) return;
    await fetch(`/api/sim/cancel/${encodeURIComponent(state.lastJobId)}`, { method: "POST" });
  }

  async function exportBundle() {
    const payload = collectFullPayload();
    const resp = await fetch("/api/export-bundle", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        ...payload,
        job_id: state.lastJobId || undefined,
        basilisk_results: state.lastBasilisk || undefined,
        organize_subfolders: true,
        theme: document.documentElement.getAttribute("data-theme") || "muted-sage",
      }),
    });
    const j = await resp.json();
    if (!resp.ok) {
      showToast(j.error || "Export failed", true);
      return;
    }
    showToast(`Exported report bundle (CSV + HTML + JSON + PNGs) → ${j.folder_path}`);
  }

  async function exportVizard() {
    const payload = collectFullPayload();
    const top = state.lastReport?.screening?.shortlist_top5?.[0];
    if (!top) {
      showToast("Run Trade-Study Analysis first so a surviving candidate can be exported to Vizard.", true);
      return;
    }
    const resp = await fetch("/api/vizard/export", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        ...payload,
        variant_name: top.variant_name,
        organize_subfolders: true,
      }),
    });
    const j = await resp.json();
    if (!resp.ok) {
      showToast(j.error || "Vizard export failed", true);
      return;
    }
    showToast(`Exported Vizard binary → ${j.bin_path || j.saved_path || j.folder_path}`);
  }

  // =========================================================================
  // Local Directory Browser Modal
  // =========================================================================

  async function openDirBrowser(pathStr) {
    const qs = pathStr ? `?path=${encodeURIComponent(pathStr)}` : "";
    const resp = await fetch(`/api/browse-dirs${qs}`);
    const j = await resp.json();
    if (!resp.ok) {
      showToast(j.error || "Cannot browse directory", true);
      return;
    }
    state.dirCurrentPath = j.current_path;
    $("dir-current-path").value = j.current_path;
    $("dir-shortcuts").innerHTML = (j.shortcuts || [])
      .map((s) => `<button type="button" class="btn-dark-ghost btn-xs dir-sc" data-path="${esc(s.path)}">${esc(s.label)}</button>`)
      .join("");
    $("dir-shortcuts").querySelectorAll(".dir-sc").forEach((b) => {
      b.addEventListener("click", () => openDirBrowser(b.dataset.path));
    });
    $("dir-list").innerHTML = (j.directories || []).length
      ? j.directories
          .map((d) => `<div class="dir-item" data-path="${esc(d.path)}"><span>📁 ${esc(d.name)}</span></div>`)
          .join("")
      : `<div class="dir-item" style="color:#64748b;cursor:default;">No subdirectories</div>`;
    $("dir-list").querySelectorAll(".dir-item[data-path]").forEach((el) => {
      el.addEventListener("click", () => openDirBrowser(el.dataset.path));
    });
    $("btn-dir-up").onclick = () => {
      if (j.parent_path) openDirBrowser(j.parent_path);
    };
    $("dir-modal").classList.remove("hidden");
  }

  // =========================================================================
  // Initialization & Event Wiring
  // =========================================================================

  async function init() {
    const resp = await fetch("/api/config");
    const cfg = await resp.json();
    state.config = cfg;

    const bskShort = cfg.basilisk.available ? `BSK v${cfg.basilisk.version}` : "Analytic";
    const envLine = $("wb-env-line");
    const envMeta = $("wb-env-meta");
    if (envLine) envLine.textContent = `v6 (${cfg.workbook.sha256_short.slice(0, 7)}) · ${bskShort}`;
    if (envMeta) {
      envMeta.title = `Workbook: ${cfg.workbook.filename} (SHA-256: ${cfg.workbook.sha256_short}) | Basilisk: ${
        cfg.basilisk.available ? "v" + cfg.basilisk.version + " Ready" : "Analytic fallback"
      }`;
    }
    $("output_dir").value = cfg.default_output_dir;

    // Populate Satellite Classes
    $("class_code").innerHTML = cfg.classes
      .map((c) => `<option value="${esc(c.code)}">${esc(c.code)} — ${esc(c.description)}</option>`)
      .join("");
    updateClassHint();

    // Populate Mission Presets grouped cleanly
    const bskP = cfg.presets.filter((p) => p.group === "basilisk_scenario");
    const ax1P = cfg.presets.filter((p) => p.group !== "basilisk_scenario");
    $("preset_key").innerHTML = `
      <optgroup label="Basilisk 3-DOF Reference Scenarios (S1–S5)">
        ${bskP.map((p) => `<option value="${esc(p.key)}">${esc(p.label)}</option>`).join("")}
      </optgroup>
      <optgroup label="Axis-1 Audited v6 Benchmarks">
        ${ax1P.map((p) => `<option value="${esc(p.key)}" ${p.key === "AXIS1_LEO" ? "selected" : ""}>${esc(p.label)}</option>`).join("")}
      </optgroup>
    `;
    syncPresetDescription();

    // Populate Default Assumptions
    const da = cfg.default_assumptions || {};
    applyAssumptionsData(da);

    // Populate Saved Presets Dropdowns
    populatePresetDropdowns(cfg.saved_presets);
    renderManeuverChain();

    // Sidebar Theme Chooser (default: muted-sage, persisted in localStorage)
    const DEFAULT_THEME = "muted-sage";
    const VALID_THEMES = new Set([
      "muted-sage",
      "molten-steel",
      "nordic-ice",
      "dusk-indigo",
      "deep-forest",
      "smoked-amethyst",
    ]);
    const applyWorkbenchTheme = (themeKey) => {
      const key = VALID_THEMES.has(themeKey) ? themeKey : DEFAULT_THEME;
      if (key === DEFAULT_THEME) {
        document.documentElement.removeAttribute("data-theme");
      } else {
        document.documentElement.setAttribute("data-theme", key);
      }
      const sel = $("wb-theme-select");
      if (sel) sel.value = key;
      try {
        localStorage.setItem("propulsion_workbench_theme", key);
      } catch (_) {}
    };
    try {
      applyWorkbenchTheme(localStorage.getItem("propulsion_workbench_theme") || DEFAULT_THEME);
    } catch (_) {
      applyWorkbenchTheme(DEFAULT_THEME);
    }
    const themeSel = $("wb-theme-select");
    if (themeSel) {
      themeSel.addEventListener("change", (e) => applyWorkbenchTheme(e.target.value));
    }

    // Sidebar Tabs
    qsa(".wb-tab").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });

    // Tab 1 Controls
    $("class_code").addEventListener("change", updateClassHint);
    qsa("#payload-batt-mode-toggle .seg-btn").forEach((b) =>
      b.addEventListener("click", () => {
        setPayloadBattMode(b.dataset.val);
        markTabChanged("satellite");
      })
    );

    // Tab 2 Controls
    qsa("#mission-mode-toggle .seg-btn").forEach((b) =>
      b.addEventListener("click", () => {
        setMissionMode(b.dataset.mode);
        markTabChanged("mission");
      })
    );
    $("preset_key").addEventListener("change", syncPresetDescription);
    qsa("#orbit1-shape-toggle .seg-btn").forEach((b) =>
      b.addEventListener("click", () => {
        setOrbitShape(1, b.dataset.shape);
        markTabChanged("mission");
      })
    );
    qsa("#orbit2-shape-toggle .seg-btn").forEach((b) =>
      b.addEventListener("click", () => {
        setOrbitShape(2, b.dataset.shape);
        markTabChanged("mission");
      })
    );
    // Keep Circular Apogee mirrored to Perigee live while locked
    $("hp1_km").addEventListener("input", () => {
      if (state.orbit1Shape === "circular") $("ha1_km").value = $("hp1_km").value;
    });
    $("hp2_km").addEventListener("input", () => {
      if (state.orbit2Shape === "circular") $("ha2_km").value = $("hp2_km").value;
    });
    qsa("#lv-share-toggle .seg-btn").forEach((b) =>
      b.addEventListener("click", () => {
        setLVDelivery(b.dataset.lv);
        markTabChanged("mission");
      })
    );
    $("lv_dv_pct").addEventListener("input", syncLVSliderLabel);
    $("btn-add-maneuver-step").addEventListener("click", () => {
      state.maneuverPlan.push({ op: "CHANGE_AP", time_ref: "PERIAPSIS", target_ha_km: 1200 });
      renderManeuverChain();
      markTabChanged("mission");
    });
    qsa(".planner-templates button").forEach((b) =>
      b.addEventListener("click", () => {
        applyPlannerTemplate(b.dataset.template);
        markTabChanged("mission");
      })
    );

    // Delegated dirty-tracking on ALL 3 Input Tabs so ANY edit after Save or Save & Confirm
    // immediately transitions the tab light to Yellow (Changed) and flags stale Report
    ["satellite", "mission", "assumptions"].forEach((tabName) => {
      const panel = $(`panel-${tabName}`);
      if (!panel) return;
      const onMutate = (ev) => {
        const tgt = ev.target;
        if (!tgt) return;
        // Ignore preset-loader selector dropdowns (browsing presets does not change active inputs)
        if (tgt.id && tgt.id.startsWith("preset-select-")) return;
        if (tgt.matches("input, select, textarea")) {
          markTabChanged(tabName);
        }
      };
      panel.addEventListener("input", onMutate);
      panel.addEventListener("change", onMutate);
    });

    // 3 Action Buttons on EVERY Input Tab: Save Preset | Save | Save & Confirm
    qsa(".btn-save-preset").forEach((btn) =>
      btn.addEventListener("click", () => openSavePresetModal(btn.dataset.tab))
    );
    qsa(".btn-save-tab").forEach((btn) =>
      btn.addEventListener("click", () => {
        const t = btn.dataset.tab;
        markTabSaved(t);
        showToast(`Saved ${t} inputs to active workbench.`);
      })
    );
    qsa(".btn-confirm-tab").forEach((btn) =>
      btn.addEventListener("click", async () => {
        const t = btn.dataset.tab;
        try {
          await runTabPreview(t);
          markTabConfirmed(t);
          showToast(`Confirmed ${t} — live outputs updated below.`);
        } catch (err) {
          showToast(err.message, true);
        }
      })
    );

    // Per-Tab Preset Load / Delete
    qsa(".btn-load-preset").forEach((btn) =>
      btn.addEventListener("click", () => {
        const cat = btn.dataset.category;
        const sel = $(`preset-select-${cat}`);
        loadPresetByCategory(cat, sel ? sel.value : "");
      })
    );
    qsa(".btn-delete-preset").forEach((btn) =>
      btn.addEventListener("click", () => {
        const cat = btn.dataset.category;
        const sel = $(`preset-select-${cat}`);
        deletePresetByCategory(cat, sel ? sel.value : "");
      })
    );

    // Full-Config Save / Load in Sidebar
    $("btn-save-fullcfg").addEventListener("click", () => openSavePresetModal("full_config"));
    $("btn-load-fullcfg-toggle").addEventListener("click", () =>
      $("fullcfg-loader").classList.toggle("hidden")
    );
    $("btn-apply-fullcfg").addEventListener("click", () =>
      loadPresetByCategory("full_config", $("fullcfg-select").value)
    );

    // Preset Modal
    $("btn-close-preset-modal").addEventListener("click", () => $("preset-modal").classList.add("hidden"));
    $("btn-cancel-preset-modal").addEventListener("click", () => $("preset-modal").classList.add("hidden"));
    $("btn-confirm-save-preset").addEventListener("click", confirmSavePreset);

    // Directory Browser Modal
    $("btn-browse-dir").addEventListener("click", () => openDirBrowser($("output_dir").value));
    $("btn-close-dir-modal").addEventListener("click", () => $("dir-modal").classList.add("hidden"));
    $("btn-cancel-dir-modal").addEventListener("click", () => $("dir-modal").classList.add("hidden"));
    $("btn-choose-dir").addEventListener("click", () => {
      $("output_dir").value = state.dirCurrentPath;
      $("dir-modal").classList.add("hidden");
      markTabChanged("assumptions");
      refreshPresets();
      showToast(`Output directory set to ${state.dirCurrentPath}`);
    });
    $("btn-dir-mkdir").addEventListener("click", async () => {
      const name = ($("dir-new-name").value || "").trim();
      if (!name) return;
      const resp = await fetch("/api/mkdir", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ parent_path: state.dirCurrentPath, folder_name: name }),
      });
      const j = await resp.json();
      if (resp.ok) {
        $("dir-new-name").value = "";
        openDirBrowser(j.created_path);
      } else {
        showToast(j.error || "Could not create folder", true);
      }
    });

    // Tab 4 Report Toolbar
    $("btn-run-analysis").addEventListener("click", runFullAnalysis);
    $("btn-run-basilisk").addEventListener("click", runBasiliskVerification);
    $("btn-cancel-basilisk").addEventListener("click", cancelBasilisk);
    $("btn-export-bundle").addEventListener("click", exportBundle);
    $("btn-export-vizard").addEventListener("click", exportVizard);
    $("btn-print-report").addEventListener("click", () => window.print());
    qsa(".sort-btn").forEach((btn) =>
      btn.addEventListener("click", () => {
        state.sortBy = btn.dataset.sort;
        qsa(".sort-btn").forEach((b) => b.classList.toggle("active", b.dataset.sort === state.sortBy));
        runFullAnalysis();
      })
    );

    // Table 3.1 optional column view pills (All 19 Columns active by default)
    qsa("#tbl-shortlist-colpills .rpt-col-pill").forEach((btn) =>
      btn.addEventListener("click", () => {
        const view = btn.dataset.colview || "all";
        const tbl = $("tbl-shortlist");
        if (tbl) tbl.setAttribute("data-colview", view);
        qsa("#tbl-shortlist-colpills .rpt-col-pill").forEach((b) =>
          b.classList.toggle("active", b.dataset.colview === view)
        );
      })
    );

    // Auto-populate Tab 1 Live Preview on initial load so workbench opens alive!
    try {
      await runTabPreview("satellite");
    } catch (_) {}
  }

  document.addEventListener("DOMContentLoaded", init);
})();
