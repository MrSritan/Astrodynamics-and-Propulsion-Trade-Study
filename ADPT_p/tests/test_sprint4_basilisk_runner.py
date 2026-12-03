"""
Sprint 4 Test Suite: Live Basilisk 3-DOF Runner, 30-Day Segmentation,
SSE Progress Streaming, Cancellation, and Graceful Fallback.
"""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from app import app as flask_app
from engine import sim_runner
from engine.sim_runner import (
    basilisk_info,
    merge_verification_into_report,
    run_basilisk_verification,
)


@pytest.fixture(scope="module")
def client():
    flask_app.config["TESTING"] = True
    with flask_app.test_client() as c:
        yield c


def test_basilisk_is_detected_in_venv():
    info = basilisk_info()
    assert info["available"] is True
    assert info["version"]


def test_leo_sk_basilisk_3dof_verification(client):
    rep = client.post(
        "/api/analyze",
        json={
            "class_code": "C3",
            "payload_kg": 20.0,
            "sort_by": "isp",
            "mission": {"mode": "preset", "preset_key": "S1_LEO_SK"},
        },
    ).get_json()

    events = []
    ver = run_basilisk_verification(rep, max_candidates=2, progress_cb=events.append)
    assert ver["verified_count"] == 2
    assert ver["cancelled"] is False
    assert any(e.get("type") == "candidate_done" for e in events)

    for vr in ver["results"].values():
        assert vr["provenance"] == "SIMULATED (Basilisk)"
        assert vr["sim_mode"] == "leo_station_keeping"
        assert vr["completed_target"] is True
        assert vr["sim_dv_mps"] > 100.0
        assert len(vr["telemetry"]["t_days"]) >= 10


def test_s4_orbit_raise_spiral_30day_segmentation(client):
    rep = client.post(
        "/api/analyze",
        json={
            "class_code": "C3",
            "payload_kg": 30.0,
            "sort_by": "isp",
            "mission": {"mode": "preset", "preset_key": "S4_ORBIT_RAISE"},
        },
    ).get_json()

    ver = run_basilisk_verification(rep, max_candidates=2, max_sim_days=90.0)
    assert ver["verified_count"] == 2

    ion = ver["results"]["10a Gridded ion - Xe"]
    assert ion["provenance"] == "SIMULATED (Basilisk)"
    assert ion["sim_mode"] == "orbit_transfer_spiral"
    assert ion["segments_run"] >= 2  # verifies >30-day multi-segment carry-over
    assert ion["completed_target"] is True
    assert 500 <= ion["sim_revs_count"] <= 700
    assert ion["final_ha_km"] >= 1080.0


def test_custom_impulsive_finite_burn_3dof_transfer(client):
    rep = client.post(
        "/api/analyze",
        json={
            "class_code": "C1",
            "payload_kg": 0.5,
            "sort_by": "time",
            "mission": {
                "mode": "custom",
                "hp1_km": 400.0,
                "ha1_km": 400.0,
                "inc1_deg": 0.0,
                "hp2_km": 600.0,
                "ha2_km": 600.0,
                "inc2_deg": 0.0,
                "lv_delivery": "onboard_full",
                "sk_mode": "none",
                "mission_years": 0.0,
                "disposal": "none",
                "mission_window_days": 30.0,
                "apply_spiral_dv_penalty": True,
            },
        },
    ).get_json()

    ver = run_basilisk_verification(rep, max_candidates=2, max_sim_days=30.0)
    assert ver["verified_count"] == 2
    for vr in ver["results"].values():
        assert vr["sim_mode"] == "orbit_transfer_impulsive"
        assert vr["completed_target"] is True
        assert vr["sim_burns_count"] >= 2
        assert vr["final_ha_km"] >= 595.0


def test_geo_sk_sun_moon_srp_3dof_verification(client):
    rep = client.post(
        "/api/analyze",
        json={
            "class_code": "C4",
            "payload_kg": 150.0,
            "sort_by": "isp",
            "mission": {"mode": "preset", "preset_key": "S5_GEO_SK"},
        },
    ).get_json()

    ver = run_basilisk_verification(rep, max_candidates=1)
    assert ver["verified_count"] == 1
    vr = next(iter(ver["results"].values()))
    assert vr["sim_mode"] == "geo_station_keeping"
    assert vr["provenance"] == "SIMULATED (Basilisk)"
    assert vr["sim_dv_mps"] > 500.0


def test_graceful_fallback_when_basilisk_missing(client, monkeypatch):
    rep = client.post(
        "/api/analyze",
        json={
            "class_code": "C1",
            "payload_kg": 0.5,
            "sort_by": "isp",
            "mission": {"mode": "preset", "preset_key": "AXIS1_LEO"},
        },
    ).get_json()

    monkeypatch.setattr(
        sim_runner,
        "basilisk_info",
        lambda: {"available": False, "version": None, "reason": "mocked missing"},
    )
    ver = run_basilisk_verification(rep, max_candidates=3)
    assert ver["verified_count"] == 0
    assert ver["basilisk"]["available"] is False
    assert len(ver["results"]) == 3
    for vr in ver["results"].values():
        assert vr["provenance"] == "ANALYTIC (Fallback)"


def test_cancellation_stops_verification_cleanly(client):
    rep = client.post(
        "/api/analyze",
        json={
            "class_code": "C3",
            "payload_kg": 20.0,
            "sort_by": "isp",
            "mission": {"mode": "preset", "preset_key": "S1_LEO_SK"},
        },
    ).get_json()

    cancel = threading.Event()
    cancel.set()  # pre-cancelled
    ver = run_basilisk_verification(rep, max_candidates=3, cancel_event=cancel)
    assert ver["cancelled"] is True
    assert ver["verified_count"] == 0


def test_flask_sse_sim_start_stream_and_csv_export(client, tmp_path: Path):
    start = client.post(
        "/api/sim/start",
        json={
            "class_code": "C3",
            "payload_kg": 20.0,
            "sort_by": "isp",
            "max_candidates": 2,
            "mission": {"mode": "preset", "preset_key": "S1_LEO_SK"},
        },
    )
    assert start.status_code == 200
    payload = start.get_json()
    job_id = payload["job_id"]
    assert payload["total_candidates"] == 2
    assert payload["analytic_report"]["screening"]["conditional_family_count"] >= 2

    # Consume SSE stream to completion
    stream = client.get(f"/api/sim/stream/{job_id}")
    assert stream.status_code == 200
    assert "text/event-stream" in stream.content_type
    raw = stream.data.decode("utf-8")
    assert "event: progress" in raw
    assert "event: candidate_done" in raw
    assert "event: complete" in raw

    status = client.get(f"/api/sim/status/{job_id}").get_json()
    assert status["status"] == "complete"
    assert status["verification"]["verified_count"] == 2

    # Export CSV with Basilisk verification columns attached
    exp = client.post(
        "/api/export-csv",
        json={
            "class_code": "C3",
            "payload_kg": 20.0,
            "sort_by": "isp",
            "output_dir": str(tmp_path),
            "basilisk_results": status["verification"]["results"],
            "mission": {"mode": "preset", "preset_key": "S1_LEO_SK"},
        },
    )
    assert exp.status_code == 200
    csv_text = Path(exp.get_json()["saved_path"]).read_text(encoding="utf-8")
    assert "basilisk_dv_mps" in csv_text
    assert "SIMULATED (Basilisk)" in csv_text
