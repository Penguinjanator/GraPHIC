"""Local-only tests for public weights, validation gates, transport and training data."""

import base64
import hashlib
import io
import json
import zipfile

import numpy as np
import pytest

from cft_revival.studio import models, paths, retrain, server, validation


def test_studio_storage_paths(tmp_path, monkeypatch):
    monkeypatch.delenv("GRAPHIC_HOME", raising=False)
    monkeypatch.delenv("GRAPHIC_STUDIO_DATA", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    support = tmp_path / "site-packages/cft_revival/_studio_support"
    (support / "MDO").mkdir(parents=True)
    monkeypatch.setattr(paths, "_SUPPORT", support)
    assert paths.repo_root() == support
    assert models.model_root(support) == tmp_path / ".graphic"
    assert validation.data_dir(support) == tmp_path / ".graphic/studio"
    assert paths.output_root(tmp_path) == tmp_path / "out"
    monkeypatch.setenv("GRAPHIC_HOME", str(tmp_path / "custom"))
    assert models.model_root(support) == (tmp_path / "custom").resolve()
    assert validation.data_dir(support) == (tmp_path / "custom/studio").resolve()
    monkeypatch.setenv("GRAPHIC_STUDIO_DATA", str(tmp_path / "runs"))
    assert validation.data_dir(support) == tmp_path / "runs"


def test_download_verify_before_install(tmp_path, monkeypatch):
    monkeypatch.delenv("GRAPHIC_HOME", raising=False)
    loader = tmp_path / "surrogate-models/graphic_foundation_loader.py"
    loader.parent.mkdir()
    loader.touch()
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as z:
        for f in models.FILES:
            z.writestr(f, f.encode())
    content = stream.getvalue()
    monkeypatch.setattr(models.urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(content))
    with pytest.raises(ValueError, match="SHA-256"):
        models.download(tmp_path)
    assert not (tmp_path / "out" / models.TAG).exists()
    monkeypatch.setattr(models, "SHA256", hashlib.sha256(content).hexdigest())
    dest = models.download(tmp_path)
    assert models.model_root(tmp_path) == models.download(tmp_path) == dest
    (dest / models.FILES[0]).write_bytes(b"damaged")
    with pytest.raises(ValueError, match="failed verification"):
        models.download(tmp_path)


def test_gate():
    points = [
        {
            "t_us": i * 0.5,
            "dt_us": 0.5,
            "exit_ions": 21,
            "theta_90_deg": 50,
            "thrust_mn": 4.0,
            "anode_current_a": 0.4,
        }
        for i in range(1, 21)
    ]
    assert not validation.convergence(points[:-1])["steady"]
    assert validation.convergence(points)["steady"]
    points[-1]["exit_ions"] = 0
    assert not validation.convergence(points)["steady"]
    points[-1].update(exit_ions=22, thrust_mn=12)
    assert not validation.convergence(points)["steady"]


def test_error_and_shared_nodes():
    twin = {
        "predictions": {"thrust_mn": 1, "wall_erosion_mm_khr": 0.02},
        "uncertainty": {"thrust_std_mn": 1},
    }
    rows = validation.compare(twin, {"thrust_mn": 2, "wall_erosion_mm_khr": 0})
    assert rows["thrust_mn"]["within"] and rows["thrust_mn"]["pct"] == -50
    assert rows["wall_erosion_mm_khr"]["pct"] is None
    assert rows["theta_90_deg"]["within"] is None
    tw = np.arange(9).reshape(3, 3)
    pic = np.array([[90, 1], [5, 7]])
    maps = validation.aligned_fields(
        {"phi_v": tw, "log10_ne": tw, "plasma_mask": np.ones_like(tw)},
        {"phi_v": pic, "log10_ne": pic, "plasma_mask": [[0, 1], [1, 1]]},
    )
    assert maps["phi_v"]["delta"] == [[0, 1], [1, 1]]
    assert maps["log10_ne"]["rmse"] == 1


def test_custom_design_frozen_before_pic(tmp_path, monkeypatch):
    monkeypatch.setenv("GRAPHIC_STUDIO_DATA", str(tmp_path))
    engine = server.StudioEngine()
    monkeypatch.setattr(engine.surrogate, "checkpoints_present", lambda: True)
    monkeypatch.setattr(
        engine.surrogate,
        "predict",
        lambda params, field_stride: {"params": params, "predictions": {"thrust_mn": 3.5}},
    )
    original = server._run_pic_job_worker

    def check(job):
        assert engine.history.read(job.job_id)["twin"]["params"]["v_anode_v"] == 425.0
        original(job)

    monkeypatch.setattr(server, "_run_pic_job_worker", check)
    job = engine.get_job(
        engine.start_sim(
            {"preset": "cv2_v3p_05", "params": {"v_anode_v": 425.0}, "steps": 5, "quick": True}
        )["job_id"]
    )
    job._thread.join(15)
    assert job.status == "completed", job.error
    r = engine.history.read(job.job_id)
    assert r["rows"]["thrust_mn"]["twin"] == 3.5
    assert r["rows"]["thrust_mn"]["pic"] is None
    assert r["trajectory"] and not r["episode"] and not r["gate"]["steady"]
    frame = job._ring[-1][1]
    assert r["snapshot"]["thrust_mn"] == frame["T_mN"]
    assert r["snapshot"]["anode_current_a"] == frame["I_a"]
    assert r["snapshot"]["phi_p85_v"] == frame["phi_p85"]
    assert r["snapshot_source"]
    assert r["can_score"] is False and engine.history.list()[0]["can_score"] is False
    assert r["design"] == validation.design_id(r["params"])
    assert not (tmp_path / "episodes").exists()
    with pytest.raises(ValueError):
        engine.history.read("../other")
    engine.shutdown()


@pytest.mark.parametrize("campaign", [False, True])
def test_legacy_archive_distinguishes_snapshot_from_campaign(tmp_path, campaign):
    history = validation.History(tmp_path)
    twin = {"predictions": {"thrust_mn": 6.0}, "uncertainty": {"thrust_std_mn": 1.0}}
    metrics = {"thrust_mn": 8.0} if campaign else {}
    summary = {
        "job_id": "123456abcdef",
        "status": "completed",
        "created_at": 1,
        "retrospective": True,
        "gate": {"steady": False},
        "episode": False,
        "t_us": 15.0 if campaign else 1.0,
        "rows": validation.compare(twin, metrics),
    }
    record = dict(summary, twin=twin, metrics=metrics, trajectory=[])
    if not campaign:
        record["original_frame"] = {"T_mN": 0.009, "I_a": 0.0019, "phi_p85": 17.57}
    # Reproduce an existing installation whose index predates can_score.
    for folder, data in (("runs", record), ("index", summary)):
        path = tmp_path / folder / "123456abcdef.json"
        path.parent.mkdir()
        path.write_text(json.dumps(data))

    report = history.read(summary["job_id"])
    assert history.list()[0]["can_score"] is report["can_score"] is campaign
    assert not report["episode"]
    if campaign:
        assert report["rows"]["thrust_mn"]["pct"] == -25
    else:
        assert report["snapshot"]["thrust_mn"] == 0.009
        assert report["snapshot"]["anode_current_a"] == 0.0019
        assert report["snapshot"]["phi_p85_v"] == 17.57
        assert report["snapshot_source"]
        assert not report["metrics"]
        for row in report["rows"].values():
            assert all(row[key] is None for key in ("pic", "delta", "pct", "within"))


def test_snapshot_falls_back_to_trajectory_without_mixing_measurements():
    record = {
        "trajectory": [
            {"t_us": 0.5, "thrust_mn": 0.1, "anode_current_a": 0.01},
            {"t_us": 1.0, "thrust_mn": 0, "anode_current_a": 0.02},
        ],
    }
    report = validation.display_report(record)
    assert report["snapshot"]["thrust_mn"] == 0
    assert report["snapshot"]["anode_current_a"] == 0.02
    assert report["snapshot"].get("phi_p85_v") is None
    assert report["snapshot_source"]
    assert report["can_score"] is False
    record["original_frame"] = {"T_mN": 0.009, "I_a": None, "phi_p85": float("nan")}
    frame = validation.display_report(record)
    assert frame["snapshot"] == {"thrust_mn": 0.009}
    assert frame["snapshot_source"] != report["snapshot_source"]


@pytest.mark.parametrize(
    "status,mismatch,accepted",
    [
        ("completed", False, True),
        ("stopped", False, False),
        ("error", False, False),
        ("completed", True, False),
    ],
)
def test_remote_history_and_training_eligibility(tmp_path, status, mismatch, accepted):
    history = validation.History(tmp_path)
    job = server._SimJob(
        "aaaa00001111", "cft_hempt", "vertex", 60, 10, False, params={"v_anode_v": 400}
    )
    history.freeze(job, {"predictions": {"thrust_mn": 3}})
    design = validation.design_id(job.params)
    buf = io.BytesIO()
    np.savez(buf, design_id=design, fundamental_objectives=np.ones(4))
    packet = {
        "design": "wrong" if mismatch else design,
        "gate": {"steady": True},
        "metrics": {"thrust_mn": 4},
        "episode": base64.b64encode(buf.getvalue()).decode(),
    }
    job.publish_frame({"step": 60, "T_mN": 0.5, "validation": packet})
    history.finish(job, status)
    record = history.read(job.job_id)
    assert record["episode"] == accepted
    assert history.list()[0]["episode"] == accepted
    assert history.list()[0]["can_score"] is record["can_score"] is accepted
    if mismatch:
        assert not record["snapshot"]
    assert (record["rows"]["thrust_mn"]["delta"] == -1) == accepted
    assert (tmp_path / "episodes" / "episode_aaaa00001111.npz").exists() == accepted


def test_split_holds_out_design_repeats(tmp_path):
    for i, key in enumerate(("a", "a", "b", "c", "b", "c")):
        np.savez(tmp_path / f"{i}.npz", design_id=key, fundamental_objectives=np.ones(4))
    train, test = retrain.split(tmp_path)
    assert len(train) == 4 and len(test) == 2

    def keys(paths):
        return {str(np.load(p)["design_id"]) for p in paths}

    assert keys(train).isdisjoint(keys(test))
