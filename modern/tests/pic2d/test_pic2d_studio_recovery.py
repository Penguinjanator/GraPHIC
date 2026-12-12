"""Read-only Vertex recovery against a local replica of the Studio objects."""

import io
import json
import tarfile
import threading
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from cft_revival.studio import cloud, recovery, server, validation

JOB = "0123456789ab"


def bundle(path, request, name="request.json"):
    with tarfile.open(path, "w:gz") as archive:
        data = json.dumps(request).encode()
        member = tarfile.TarInfo(name)
        member.size = len(data)
        archive.addfile(member, io.BytesIO(data))


@pytest.fixture
def vertex(tmp_path, monkeypatch):
    monkeypatch.setenv("GRAPHIC_STUDIO_DATA", str(tmp_path))
    engine = server.StudioEngine()
    params = server._normalize_27d_params({"v_anode_v": 409.0})
    request = {
        "job_id": JOB,
        "preset": "cv2_v3p_05",
        "params": params,
        "steps": 125000,
        "diag_interval": 500,
        "device": "cuda",
        "quick": False,
        "dt_ps": 8,
    }
    frame = {
        "job_id": JOB,
        "preset": request["preset"],
        "step": 125000,
        "total_steps": 125000,
        "backend": "warp-cuda",
        "solver_model": "cft_hempt_27d",
        "t_us": 1,
        "dt_ps": 8,
        "T_mN": 0.009,
        "I_a": 0.0019,
        "phi_p85": 17.57,
        "domain": {
            "nr_grid": 49,
            "nz_grid": 65,
            "r_max_mm": 48,
            "z_max_mm": 107.839,
            "z_exit_mm": 57.289,
            "dr_mm": 1,
            "dz_mm": 1.685,
            "v_anode_v": 409.0,
            "wall_material": "Al2O3",
        },
        "fields": {
            "stride": 2,
            "phi": np.ones((25, 33)).tolist(),
            "log10_ne": np.full((25, 33), 11).tolist(),
        },
    }
    prediction = {
        "params": params.copy(),
        "predictions": {"thrust_mn": 7.5},
        "uncertainty": {"thrust_std_mn": 1.0},
        "bundle": "local-test",
        "fields": {
            "plasma_mask": np.ones((97, 129)).tolist(),
            "phi_v": np.full((97, 129), 5).tolist(),
            "log10_ne": np.full((97, 129), 12).tolist(),
        },
    }
    engine.predict = Mock(return_value=prediction)
    launcher = cloud._launcher(engine.repo_root)
    prefix = f"gs://{launcher.GCS_BUCKET}/studio/"

    def fake_gcloud(args, **kwargs):
        if args[:2] == ["storage", "ls"]:
            return "\n".join(
                f"400  2026-12-11T09:32:32Z  {prefix}{obj}"
                for obj in (
                    f"{JOB}/solver.tar.gz",
                    f"{JOB}/latest.json",
                    "111111111111/latest.json",
                    "not-a-job/solver.tar.gz",
                    "not-a-job/latest.json",
                )
            )
        if args[:2] == ["storage", "cp"]:
            assert args[2:4] == [prefix + JOB + "/solver.tar.gz", prefix + JOB + "/latest.json"]
            path = Path(args[4])
            bundle(path / "solver.tar.gz", request)
            (path / "latest.json").write_text(json.dumps({"status": "completed", "frame": frame}))
            return ""
        assert args[:3] == ["ai", "custom-jobs", "list"]
        return json.dumps(
            [
                {
                    "name": "remote",
                    "displayName": f"graphic-studio-{JOB}",
                    "state": "JOB_STATE_SUCCEEDED",
                    "jobSpec": {
                        "scheduling": {"timeout": "3600s"},
                        "workerPoolSpecs": [
                            {"machineSpec": {"acceleratorType": "NVIDIA_H100_80GB"}}
                        ],
                    },
                }
            ]
        )

    monkeypatch.setattr(launcher, "_run_gcloud", Mock(side_effect=fake_gcloud))
    yield engine, request, frame, launcher._run_gcloud
    engine.shutdown()


def test_recover_legacy_snapshot_once(vertex):
    engine, request, _, run = vertex
    assert [r["job_id"] for r in recovery.list_vertex_runs(engine.repo_root)] == [JOB]
    r = recovery.recover_vertex(engine, JOB)
    engine.predict.assert_called_once_with({"params": request["params"], "field_stride": 1})
    assert r["plan"]["gpu"] == "h100" and r["plan"]["timeout_min"] == 60
    assert r["snapshot"] == {"thrust_mn": 0.009, "anode_current_a": 0.0019, "phi_p85_v": 17.57}
    assert r["retrospective"] and not r["episode"] and not r["can_score"]
    assert r["maps"]["phi_v"]["mae"] == 4 and r["maps"]["log10_ne"]["mae"] == 1
    assert r["rows"]["thrust_mn"]["twin"] == 7.5 and r["rows"]["thrust_mn"]["pct"] is None
    assert not engine.history.list()[0]["can_score"]
    run.reset_mock()
    assert recovery.recover_vertex(engine, JOB) == r
    run.assert_not_called()


def test_recovery_preserves_local_prediction(vertex):
    engine, _, _, run = vertex
    frozen = {"job_id": JOB, "status": "running", "twin": {"bundle": "saved"}}
    path = engine.history.root / "runs" / (JOB + ".json")
    validation.atomic(path, json.dumps(frozen).encode())
    for key in (JOB, "../other", "*"):
        with pytest.raises(ValueError):
            recovery.recover_vertex(engine, key)
    assert json.loads(path.read_text()) == frozen
    run.assert_not_called()


@pytest.mark.parametrize(
    "mismatch", [None, "active", "index", "hash", "params", "gpu", "steps", "twin"]
)
def test_frozen_prediction_after_restart(vertex, mismatch):
    engine, request, _, run = vertex
    job = SimpleNamespace(
        job_id=JOB,
        created_at=123.0,
        params=request["params"].copy(),
        preset=request["preset"],
        plan=engine.plan_sim({**request, "device": "vertex", "gpu": "h100", "timeout_min": 60}),
    )
    prediction = engine.predict.return_value
    if mismatch == "params":
        job.params["v_anode_v"] = 410.0
    if mismatch == "twin":
        prediction["params"]["v_anode_v"] = 410.0
    if mismatch == "steps":
        job.plan["steps"] += 1
    if mismatch == "gpu":
        job.plan["gpu"] = "a100"
    engine.history.freeze(job, prediction)
    if mismatch == "active":
        engine.get_job = Mock(return_value=SimpleNamespace(status="running"))
    if mismatch == "index":
        validation.atomic(engine.history.root / "index" / (JOB + ".json"), b"{}")
    if mismatch == "hash":
        job.frozen["design"] = "different"
        validation.atomic(
            engine.history.root / "runs" / (JOB + ".json"), json.dumps(job.frozen).encode()
        )
    if mismatch:
        with pytest.raises(ValueError):
            recovery.recover_vertex(engine, JOB)
        assert engine.history.read(JOB) == validation.display_report(job.frozen)
        if mismatch in ("active", "index"):
            run.assert_not_called()
    else:
        report = recovery.recover_vertex(engine, JOB)
        assert report["twin"] == prediction
        assert not report["retrospective"] and not report["episode"]
        assert report["captured_at"] == job.frozen["captured_at"]
        assert report["created_at"] == job.created_at
        assert report["snapshot"]["thrust_mn"] == 0.009
    engine.predict.assert_not_called()


@pytest.mark.parametrize(
    "failure", ["partial", "id", "time", "params", "domain", "mask", "design", "false_gate"]
)
def test_reject_inconsistent_artifacts(vertex, failure):
    engine, request, frame, _ = vertex
    if failure == "partial":
        frame["step"] -= 1
    elif failure == "id":
        request["job_id"] = "111111111111"
    elif failure == "time":
        frame["t_us"] = 2
    elif failure == "params":
        request["params"].pop("mag_tilt_aux_deg")
    elif failure == "domain":
        frame["domain"]["z_max_mm"] += 1
    elif failure == "mask":
        frame["fields"]["phi"].pop()
    elif failure == "design":
        frame["validation"] = {"design": "unrelated"}
    else:
        frame["validation"] = {
            "design": validation.design_id(request["params"]),
            "gate": {"steady": True},
        }
    with pytest.raises(ValueError):
        recovery.recover_vertex(engine, JOB)
    engine.predict.assert_not_called()
    assert not engine.history.list()


def test_recover_qualified_result_without_archived_training_data(vertex):
    engine, request, frame, _ = vertex
    request["steps"] = frame["step"] = frame["total_steps"] = 1250000
    frame["t_us"] = 10
    points = [
        {
            "t_us": i / 2,
            "dt_us": 0.5,
            "thrust_mn": 7,
            "anode_current_a": 0.5,
            "theta_90_deg": 40,
            "exit_ions": 25,
        }
        for i in range(1, 21)
    ]
    frame["validation"] = {
        "design": validation.design_id(request["params"]),
        "gate": validation.convergence(points),
        "trajectory": points,
        "metrics": {**dict.fromkeys(validation.METRICS, 1), "thrust_mn": 7},
        "episode": "ignored",
    }
    r = recovery.recover_vertex(engine, JOB)
    assert r["can_score"] and r["retrospective"] and r["rows"]["thrust_mn"]["delta"] == 0.5
    assert not r["episode"] and not (engine.history.root / "episodes").exists()


def test_only_first_request_member_is_read(tmp_path):
    path = tmp_path / "bundle.tar.gz"
    bundle(path, {}, "../request.json")
    with pytest.raises(ValueError, match="request.json"):
        recovery._request(path)
    bundle(path, {"excess": "x" * 1000000})
    with pytest.raises(ValueError, match="request.json"):
        recovery._request(path)


def test_recovery_routes_require_same_origin_and_explicit_cloud_header(vertex):
    engine, _, _, run = vertex
    with server.create_studio_server(port=0) as srv:
        srv.engine.predict = engine.predict
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{srv.server_port}/api/validation/"
        try:
            for endpoint in ("vertex", "recover"):
                req = urllib.request.Request(
                    base + endpoint,
                    json.dumps({"job_id": JOB}).encode(),
                    {"Content-Type": "application/json"},
                )
                with pytest.raises(urllib.error.HTTPError) as error:
                    urllib.request.urlopen(req, timeout=5)
                assert error.value.code == 403
                req.add_header("X-Studio-Cloud", "1")
                req.add_header("Origin", "https://other.example")
                with pytest.raises(urllib.error.HTTPError) as error:
                    urllib.request.urlopen(req, timeout=5)
                assert error.value.code == 403
                run.assert_not_called()
                req.remove_header("Origin")
                with urllib.request.urlopen(req, timeout=5) as resp:
                    body = json.load(resp)
                assert (body["runs"][0] if endpoint == "vertex" else body)["job_id"] == JOB
                run.reset_mock()
        finally:
            srv.shutdown()
            thread.join(5)
