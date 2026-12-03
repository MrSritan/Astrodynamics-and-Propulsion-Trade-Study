"""
ADPT — Structured JSON Preset Manager & Organized Output Subfolders.

Manages saving, listing, loading, deleting, and validating JSON presets across four
cleanly separated subfolders inside `output/`:

  output/
    presets/
      satellite/     — Tab 1: Satellite Properties (class, payload, drag area, payload battery)
      mission/       — Tab 2: Mission Details & Planning (Keplerian orbit, MechJeb burns, LV share, SK)
      assumptions/   — Tab 3: Model Assumptions (dv margin, duty, solar array W/kg & W/m², battery, overrides)
      full_config/   — Complete combined workbench configuration across all tabs
    reports/         — Timestamped exported HTML / JSON / CSV reports & figures
    vizard/          — Basilisk Vizard binary playback files (.bin)
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

PresetCategory = Literal["satellite", "mission", "assumptions", "full_config"]

PRESET_CATEGORIES: tuple[PresetCategory, ...] = (
    "satellite",
    "mission",
    "assumptions",
    "full_config",
)

PRESET_SCHEMA_VERSION = "2.0"

DEFAULT_OUTPUT_ROOT = Path(__file__).resolve().parent.parent / "output"

_SAFE_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")


def sanitize_preset_slug(name: str) -> str:
    """Convert an arbitrary user-supplied preset name into a safe filesystem stem."""
    cleaned = _SAFE_SLUG_RE.sub("_", (name or "").strip()).strip("._-")
    if not cleaned:
        cleaned = f"preset_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    # Strip trailing .json if user typed it
    if cleaned.lower().endswith(".json"):
        cleaned = cleaned[:-5] or "preset"
    return cleaned[:96]


def ensure_output_tree(output_root: Path | str | None = None) -> dict[str, Path]:
    """Ensure all organized V2 subfolders exist under `output_root` and return their paths."""
    root = Path(output_root) if output_root is not None else DEFAULT_OUTPUT_ROOT
    dirs: dict[str, Path] = {
        "root": root,
        "presets": root / "presets",
        "reports": root / "reports",
        "vizard": root / "vizard",
    }
    for cat in PRESET_CATEGORIES:
        dirs[f"presets_{cat}"] = root / "presets" / cat
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


def _category_dir(category: str, output_root: Path | str | None = None) -> Path:
    if category not in PRESET_CATEGORIES:
        raise ValueError(
            f"Unknown preset category {category!r}. Must be one of {', '.join(PRESET_CATEGORIES)}."
        )
    dirs = ensure_output_tree(output_root)
    return dirs[f"presets_{category}"]


def validate_preset_payload(category: PresetCategory, data: dict[str, Any]) -> list[str]:
    """Validate basic schema/field invariants for a preset payload before saving or applying."""
    errors: list[str] = []
    if not isinstance(data, dict):
        return ["Preset data must be a JSON object."]

    if category == "satellite":
        if "class_code" in data and data["class_code"] not in ("C1", "C2", "C3", "C4", "C5"):
            errors.append(f"Invalid spacecraft class_code: {data['class_code']!r}.")
        if "payload_kg" in data:
            try:
                if float(data["payload_kg"]) <= 0:
                    errors.append("payload_kg must be > 0.")
            except (TypeError, ValueError):
                errors.append("payload_kg must be numeric.")
    elif category == "mission":
        if "mode" in data and data["mode"] not in ("preset", "custom", "planner"):
            errors.append(f"Invalid mission mode: {data['mode']!r}.")
        if "maneuver_plan" in data and not isinstance(data["maneuver_plan"], list):
            errors.append("maneuver_plan must be a list of maneuver step objects.")
    elif category == "assumptions":
        for pos_field in ("dv_multiplier", "array_w_per_kg", "array_w_per_m2", "battery_wh_per_kg"):
            if pos_field in data and data[pos_field] is not None:
                try:
                    if float(data[pos_field]) <= 0:
                        errors.append(f"{pos_field} must be > 0.")
                except (TypeError, ValueError):
                    errors.append(f"{pos_field} must be numeric.")
    elif category == "full_config":
        for sub in ("satellite", "mission", "assumptions"):
            if sub in data and isinstance(data[sub], dict):
                errors.extend(validate_preset_payload(sub, data[sub]))  # type: ignore[arg-type]

    return errors


def save_preset(
    category: PresetCategory,
    name: str,
    data: dict[str, Any],
    description: str = "",
    output_root: Path | str | None = None,
) -> dict[str, Any]:
    """
    Save a structured JSON preset into `output/presets/<category>/<slug>.json`.
    Returns metadata including filename, relative path, timestamp, and envelope.
    """
    errors = validate_preset_payload(category, data)
    if errors:
        raise ValueError("Preset validation failed: " + " ".join(errors))

    cat_dir = _category_dir(category, output_root)
    slug = sanitize_preset_slug(name)
    filename = f"{slug}.json"
    filepath = cat_dir / filename

    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
    envelope = {
        "schema_version": PRESET_SCHEMA_VERSION,
        "category": category,
        "name": name.strip() or slug,
        "slug": slug,
        "description": description.strip(),
        "saved_at_utc": now_iso,
        "data": data,
    }
    filepath.write_text(json.dumps(envelope, indent=2, sort_keys=False) + "\n", encoding="utf-8")

    root = Path(output_root) if output_root is not None else DEFAULT_OUTPUT_ROOT
    try:
        rel_path = str(filepath.relative_to(root))
    except ValueError:
        rel_path = str(filepath)

    return {
        "category": category,
        "name": envelope["name"],
        "slug": slug,
        "filename": filename,
        "path": str(filepath),
        "relative_path": rel_path,
        "saved_at_utc": now_iso,
        "description": envelope["description"],
    }


def list_presets(
    category: PresetCategory | None = None,
    output_root: Path | str | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """
    List all saved JSON presets for one category or all four categories,
    sorted newest-first by saved_at_utc / mtime.
    """
    cats = (category,) if category is not None else PRESET_CATEGORIES
    result: dict[str, list[dict[str, Any]]] = {}
    root = Path(output_root) if output_root is not None else DEFAULT_OUTPUT_ROOT

    for cat in cats:
        cat_dir = _category_dir(cat, output_root)
        items: list[dict[str, Any]] = []
        for p in sorted(cat_dir.glob("*.json"), key=lambda f: f.stat().st_mtime, reverse=True):
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
                items.append(
                    {
                        "category": cat,
                        "name": raw.get("name", p.stem),
                        "slug": raw.get("slug", p.stem),
                        "filename": p.name,
                        "relative_path": str(p.relative_to(root)),
                        "saved_at_utc": raw.get("saved_at_utc", ""),
                        "description": raw.get("description", ""),
                        "schema_version": raw.get("schema_version", "1.0"),
                    }
                )
            except (OSError, json.JSONDecodeError):
                continue
        result[cat] = items
    return result


def _resolve_preset_path(
    category: PresetCategory,
    filename_or_name: str,
    output_root: Path | str | None = None,
) -> Path:
    cat_dir = _category_dir(category, output_root).resolve()
    raw_name = (filename_or_name or "").strip()
    if not raw_name:
        raise ValueError("Preset filename or name is required.")
    # Prevent any directory traversal
    base = Path(raw_name).name
    candidates = [cat_dir / base]
    if not base.lower().endswith(".json"):
        candidates.append(cat_dir / f"{base}.json")
    candidates.append(cat_dir / f"{sanitize_preset_slug(raw_name)}.json")

    for cand in candidates:
        resolved = cand.resolve()
        if resolved.parent == cat_dir and resolved.is_file():
            return resolved
    raise FileNotFoundError(f"Preset {filename_or_name!r} not found in category {category!r}.")


def load_preset(
    category: PresetCategory,
    filename_or_name: str,
    output_root: Path | str | None = None,
) -> dict[str, Any]:
    """Load and parse a saved JSON preset envelope from `output/presets/<category>/`."""
    path = _resolve_preset_path(category, filename_or_name, output_root)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Corrupt preset file {path.name}: expected JSON object.")
    # Support both wrapped envelope (`{"data": ...}`) and bare JSON objects imported by user
    if "data" in raw and isinstance(raw["data"], dict):
        envelope = raw
    else:
        envelope = {
            "schema_version": PRESET_SCHEMA_VERSION,
            "category": category,
            "name": path.stem,
            "slug": path.stem,
            "description": "",
            "saved_at_utc": "",
            "data": raw,
        }
    return envelope


def delete_preset(
    category: PresetCategory,
    filename_or_name: str,
    output_root: Path | str | None = None,
) -> dict[str, str]:
    """Delete a preset JSON file from `output/presets/<category>/`."""
    path = _resolve_preset_path(category, filename_or_name, output_root)
    filename = path.name
    path.unlink()
    return {"category": category, "filename": filename, "status": "deleted"}
