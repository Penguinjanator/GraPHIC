"""Run planner, physical-time telemetry and isolated GPU transports (no paid jobs)."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import Mock

import pytest

from cft_revival.studio import cloud, server
from cft_revival.studio.planning import plan_run

ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize(
    "dt,duration,steps",
    [
        ("8", "15", 1_875_000),
        ("0.1", "0.3", 3_000_000),
        ("7.5", "0.000015", 2),
        ("8", "0.000481", 61),
        ("10", "1e-7", 1),
    ],
)
def test_decimal_schedule(dt, duration, steps):
    info = plan_run({"device": "vertex", "dt_ps": dt, "duration_us": duration}, {})
    assert info["steps"] == steps
    assert float(duration) <= info["actual_us"] < float(duration) + float(dt) * 1e-6
    assert info["estimated_s"] == pytest.approx(steps / info["estimated_steps_per_s"])
    assert plan_run({"dt_s": "8e-12", "duration_us": 15}, {})["cpu_limit_exceeded"]


@pytest.mark.parametrize(
    "patch",
    [
        {"duration_us": "nan"},
        {"dt_ps": 0},
        {"dt_ps": -1},
        {"dt_ps": "inf"},
        {"steps": 10},
        {"dt_s": 1e-12},
        {"device": "other"},
        {"diag_interval": 1.5},
    ],
)
def test_invalid_schedule(patch):
    with pytest.raises(ValueError):
        plan_run({"dt_ps": 8, "duration_us": 1, **patch}, {})


@pytest.fixture
def engine(tmp_path, monkeypatch):
    monkeypatch.setenv("GRAPHIC_STUDIO_DATA", str(tmp_path))
    instance = server.StudioEngine()
    yield instance
    instance.shutdown()


def execute(engine, **kwargs):
    info = engine.start_sim(kwargs)
    job = engine.get_job(info["job_id"])
    job._thread.join(30)
    assert job.status == "completed", job.error
    return [frame for _, frame in job._ring]


@pytest.mark.parametrize(
    "preset,quick", [("cft_hempt", True), ("cft_hempt", False), ("spt100", True)]
)
def test_actual_step_time_and_live_rate(engine, preset, quick):
    payload = {
        "preset": preset,
        "quick": quick,
        "dt_ps": 8,
        "duration_us": "0.000081",
        "diag_interval": 4,
    }
    frames = execute(engine, **payload)
    assert [f["step"] for f in frames] == [4, 8, 11]
    for f in frames:
        assert f["dt_ps"] == pytest.approx(8)
        assert f["t_us"] == pytest.approx(f["step"] * 8e-6)
        assert f["actual_us"] == pytest.approx(11 * 8e-6)
        assert f["steps_per_s"] > 0
        assert f["eta_s"] == pytest.approx((11 - f["step"]) / f["steps_per_s"])
    assert plan_run(payload, engine.rates)["estimate_source"] == "recent run"


def test_cathode_feedback_independent_of_viewer(engine):
    settings = {"preset": "cv2_v3p_05", "steps": 37, "dt_ps": 8}
    first = execute(engine, **settings, diag_interval=7)[-1]
    second = execute(engine, **settings, diag_interval=37)[-1]
    for key in ("fields", "N_p", "I_a", "T_mN", "phi_p85"):
        assert first[key] == second[key]


def test_solver_failure_never_changes_physics(engine, monkeypatch):
    monkeypatch.setattr(
        server, "_build_cft_hempt_studio_sim", Mock(side_effect=ValueError("bad bore"))
    )
    info = engine.start_sim({"preset": "cft_hempt", "steps": 5})
    job = engine.get_job(info["job_id"])
    job._thread.join(5)
    assert job.status == "error" and "bad bore" in job.error and not job._ring


def test_no_cross_site_launch_and_sse_replay():
    with server.create_studio_server(port=0) as srv:
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{srv.server_port}"
        try:
            request = urllib.request.Request(
                base + "/api/sim/start",
                b'{"device":"vertex"}',
                headers={"Origin": "https://other.example", "X-Studio-Cloud": "1"},
            )
            with pytest.raises(urllib.error.HTTPError) as err:
                urllib.request.urlopen(request, timeout=5)
            assert err.value.code == 403
            info = srv.engine.start_sim({"steps": 15, "preset": "cft_hempt", "diag_interval": 5})
            request = urllib.request.Request(
                base + info["stream_url"], headers={"Last-Event-ID": "2"}
            )
            with urllib.request.urlopen(request, timeout=15) as response:
                ids = [line for line in response if line.startswith(b"id:")]
            assert ids == [b"id: 3\n"]
        finally:
            srv.shutdown()
            thread.join(5)


def test_vertex_single_gpu_timeout_snapshot_and_cancel(engine, monkeypatch):
    launcher = cloud._launcher(ROOT)
    calls = []
    remote = "projects/123/locations/us-central1/customJobs/1234"

    def fake_gcloud(args, **kwargs):
        calls.append(args)
        if "create" in args:
            path = next(arg.split("=", 1)[1] for arg in args if arg.startswith("--config="))
            spec = json.loads(Path(path).read_text())
            assert spec["scheduling"] == {
                "timeout": "600s",
                "strategy": "SPOT",
                "disableRetries": True,
            }
            assert spec["workerPoolSpecs"][0]["machineSpec"]["acceleratorCount"] == 1
            return remote
        if "describe" in args:
            return json.dumps({"state": "JOB_STATE_SUCCEEDED"})
        if "cat" in args:
            return json.dumps(
                {
                    "status": "completed",
                    "frame": {
                        "step": 60,
                        "total_steps": 60,
                        "dt_ps": 8,
                        "steps_per_s": 100,
                        "eta_s": 0,
                        "backend": "warp-cuda",
                        "solver_model": "cft_hempt_27d",
                    },
                }
            )
        return ""

    monkeypatch.setattr(launcher, "_run_gcloud", fake_gcloud)
    monkeypatch.setattr(cloud, "_bundle", Mock())
    payload = {
        "device": "vertex",
        "preset": "cft_hempt",
        "timeout_min": 10,
        "dt_ps": 8,
        "steps": 60,
    }
    frame = execute(engine, **payload)[0]
    assert frame["target"] == "vertex"
    assert len([c for c in calls if "create" in c]) == 1
    job = engine.get_job(frame["job_id"])
    assert job.remote_id == remote

    # Simulate Stop arriving just as create returns.
    def cancel_on_create(args, **kwargs):
        if "create" in args:
            job.stop_event.set()
        return fake_gcloud(args, **kwargs)

    monkeypatch.setattr(launcher, "_run_gcloud", cancel_on_create)
    cloud.run_vertex(job, ROOT)
    assert job.status == "stopped"
    assert calls[-1][:4] == ["ai", "custom-jobs", "cancel", remote]


def test_tunnel_sends_cuda_to_loopback_only(engine, monkeypatch):
    engine.gpu_port = 9991
    request = Mock(side_effect=[{"pic_cuda": True}, {"job_id": "test"}])
    monkeypatch.setattr(cloud, "_request", request)
    conn = Mock()
    conn.getresponse.return_value.readline.side_effect = [
        b"event: frame\n",
        b'data: {"step":5,"total_steps":5,"dt_ps":8,"backend":"warp-cuda","solver_model":"spt100","steps_per_s":100}\n',
        b"event: done\n",
        b'data: {"status":"completed","error":null}\n',
    ]
    http = Mock(return_value=conn)
    monkeypatch.setattr(cloud.http.client, "HTTPConnection", http)
    frame = execute(engine, device="tunnel", preset="spt100", dt_ps=8, steps=5)[0]
    assert request.call_args.args[2]["device"] == "cuda"
    assert http.call_args.args == ("127.0.0.1", 9991)
    assert frame["target"] == "tunnel"


def test_cold_wall_estimate_is_separate_from_solver_throughput():
    inputs = {"device": "vertex", "preset": "cft_hempt", "dt_ps": 8, "duration_us": "0.016"}
    cold = plan_run(inputs, {})
    assert cold["estimated_wall_s"] == pytest.approx(
        cold["estimated_s"] + cold["startup_s"] + cold["provisioning_s"]
    )
    assert cold["startup_s"] > plan_run({**inputs, "duration_us": "0.015"}, {})["startup_s"]
    local = plan_run({**inputs, "device": "cpu"}, {})
    assert local["estimated_wall_s"] == local["estimated_s"]
