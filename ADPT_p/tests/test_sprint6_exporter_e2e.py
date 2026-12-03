"""
Sprint 6 Test Suite: Local Output Folder Browser, Complete Engineering Export
Bundle (CSV + run_info.txt + report_summary.json + PNG charts), and Full
End-to-End Application Verification.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app import app as flask_app

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


@pytest.fixture(scope="module")
def client():
    flask_app.config["TESTING"] = True
    with flask_app.test_client() as c:
        yield c


def test_browse_dirs_and_mkdir_workflow(client, tmp_path: Path):
    # Default listing
    r0 = client.get("/api/browse-dirs")
    assert r0.status_code == 200
    d0 = r0.get_json()
    assert d0["current_path"]
    assert d0["is_writable"] is True
    assert len(d0["shortcuts"]) >= 1

    # Browse tmp_path
    (tmp_path / "alpha_runs").mkdir()
    r1 = client.get(f"/api/browse-dirs?path={tmp_path}")
    assert r1.status_code == 200
    d1 = r1.get_json()
    assert Path(d1["current_path"]) == tmp_path.resolve()
    assert any(x["name"] == "alpha_runs" for x in d1["directories"])
    assert d1["parent_path"] == str(tmp_path.resolve().parent)

    # Create a new subfolder via /api/mkdir
    mk = client.post(
        "/api/mkdir",
        json={"parent_path": str(tmp_path), "folder_name": "mission_exports_2026"},
    )
    assert mk.status_code == 200
    created = Path(mk.get_json()["created_path"])
    assert created.is_dir()

    # Reject invalid / traversal folder names
    bad = client.post(
        "/api/mkdir",
        json={"parent_path": str(tmp_path), "folder_name": "../escape"},
    )
    assert bad.status_code == 400

    # Nonexistent path falls back gracefully with warning
    miss = client.get(f"/api/browse-dirs?path={tmp_path / 'does_not_exist_xyz'}")
    assert miss.status_code == 200
    assert miss.get_json()["warning"]


def test_full_end_to_end_pipeline_sim_charts_and_complete_bundle(client, tmp_path: Path):
    # 1. Fetch config & create user output directory
    cfg = client.get("/api/config").get_json()
    assert cfg["basilisk"]["available"] is True

    mk = client.post(
        "/api/mkdir",
        json={"parent_path": str(tmp_path), "folder_name": "e2e_output"},
    )
    out_dir = mk.get_json()["created_path"]

    # 2. Run Stage 1 + Stage 2 live Basilisk 3-DOF verification via SSE
    start = client.post(
        "/api/sim/start",
        json={
            "class_code": "C3",
            "payload_kg": 20.0,
            "sort_by": "isp",
            "max_candidates": 2,
            "mission": {"mode": "preset", "preset_key": "S1_LEO_SK"},
        },
    ).get_json()
    job_id = start["job_id"]
    stream = client.get(f"/api/sim/stream/{job_id}")
    assert b"event: complete" in stream.data

    status = client.get(f"/api/sim/status/{job_id}").get_json()
    assert status["status"] == "complete"
    bsk_results = status["verification"]["results"]
    report = status["report"]

    # 3. Export complete bundle (CSV + run_info.txt + JSON + all 5 PNG charts)
    exp = client.post(
        "/api/export-bundle",
        json={
            "output_dir": out_dir,
            "report": report,
            "basilisk_results": bsk_results,
            "include_charts": True,
        },
    )
    assert exp.status_code == 200
    bundle = exp.get_json()

    folder = Path(bundle["folder_path"])
    assert folder.is_dir()
    assert folder.parent == Path(out_dir).resolve()

    # Check complete_analysis.csv contains ALL 4 report sections + Basilisk columns
    csv_path = Path(bundle["saved_path"])
    assert csv_path.is_file()
    csv_text = csv_path.read_text(encoding="utf-8")
    assert "SECTION 1: INPUT SPECIFICATION" in csv_text
    assert "SECTION 2: MISSION REQUIREMENTS" in csv_text
    assert "TABLE 2.1: MISSION MANEUVER BREAKDOWN" in csv_text
    assert "TABLE 2.2: TRANSFER STRATEGY COMPARISON" in csv_text
    assert "SECTION 3: PROPULSION TRADE STUDY" in csv_text
    assert "SHORTLIST_TOP5" in csv_text
    assert "ALL_40_AUDIT" in csv_text
    assert "TABLE 3.2: PROPELLANTLESS CONCEPTS" in csv_text
    assert "SIMULATED (Basilisk)" in csv_text

    # Check run_info.txt provenance record
    run_info = Path(bundle["run_info_path"]).read_text(encoding="utf-8")
    assert "SHA-256" in run_info
    assert "satellite_propulsion_database_v6.xlsx" in run_info
    assert "complete_analysis.csv" in run_info

    # Check report_summary.json parses cleanly
    summary = json.loads(Path(bundle["json_path"]).read_text(encoding="utf-8"))
    assert summary["report"]["inputs"]["class_code"] == "C3"
    assert len(summary["basilisk_results"]) == 2

    # Check all 5 PNG figures (4 core + Basilisk altitude) exist and are valid PNGs
    for key in (
        "orbit_geometry",
        "dv_breakdown",
        "mass_composition",
        "pareto_prop_time",
        "basilisk_altitude",
    ):
        p = Path(bundle["chart_files"][key])
        assert p.is_file()
        assert p.read_bytes().startswith(PNG_MAGIC)

    # 4. Repeat export in same second never overwrites the previous folder
    exp2 = client.post(
        "/api/export-bundle",
        json={
            "output_dir": out_dir,
            "report": report,
            "basilisk_results": bsk_results,
            "include_charts": False,
        },
    )
    assert exp2.status_code == 200
    assert exp2.get_json()["folder_path"] != bundle["folder_path"]
