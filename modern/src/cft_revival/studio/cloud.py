"""Remote PIC transports for the solver bundle, design parameters and field telemetry."""

from __future__ import annotations

import http.client
import json
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any

from .paths import is_wheel
from .planning import integer

REGION = "us-central1"


def _launcher(root: Path):
    mdo = root / "MDO"
    if not (mdo / "gcp/campaign_launcher.py").is_file():
        raise RuntimeError("Missing the Vertex launcher. Reinstall graphic-pic or use a full checkout.")
    if str(mdo) not in sys.path:
        sys.path.insert(0, str(mdo))
    from gcp import campaign_launcher

    return campaign_launcher


def vertex_settings(root: Path, gpu: str, minutes: Any) -> dict:
    launcher = _launcher(root)
    timeout = integer(minutes, "Timeout (min)")
    if gpu not in ("a100", "h100"):
        raise ValueError("Select a single A100 or H100")
    return {
        "project": launcher.GCP_PROJECT,
        "region": REGION,
        "bucket": launcher.GCS_BUCKET,
        "timeout_min": timeout,
        "gpu": gpu,
    }


def _request(port: int, path: str, body: dict | None = None) -> dict:
    if not port:
        raise ValueError("Set --gpu-port to the local SSH tunnel port")
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        conn.request(
            "GET" if body is None else "POST",
            path,
            None if body is None else json.dumps(body),
            {"Content-Type": "application/json"},
        )
        response = conn.getresponse()
        result = json.loads(response.read())
        if response.status != 200:
            raise RuntimeError(result.get("error", response.reason))
        return result
    finally:
        conn.close()


def check_connection(body: dict, root: Path, port: int | None) -> dict:
    if body["device"].lower() == "tunnel":
        health = _request(port, "/api/health")
        if not health.get("pic_cuda"):
            raise RuntimeError("Remote Studio needs this version of GraPHIC and a Warp CUDA device")
        return {"message": f"CUDA available via localhost:{port}"}
    settings = vertex_settings(root, body.get("gpu", "a100"), body.get("timeout_min", 60))
    launcher = _launcher(root)
    project, bucket = settings["project"], settings["bucket"]
    launcher._run_gcloud(
        [
            "ai",
            "custom-jobs",
            "list",
            f"--region={REGION}",
            f"--project={project}",
            "--limit=1",
            "--format=value(name)",
        ],
        timeout_s=25,
    )
    launcher._run_gcloud(
        [
            "storage",
            "buckets",
            "describe",
            f"gs://{bucket}",
            f"--project={project}",
            "--format=value(name)",
        ],
        timeout_s=25,
    )
    return {**settings, "message": f"Vertex and GCS readable · {project} / {REGION}"}


def _inputs(job) -> dict:
    values = {
        "preset": job.preset,
        "device": "cuda",
        "steps": job.total_steps,
        "diag_interval": job.diag_interval,
        "quick": job.quick,
        "params": job.params,
    }
    if job.dt_ps is not None:
        values["dt_ps"] = job.dt_ps
    return values


def _relay(job, frame: dict) -> None:
    if frame["backend"] != "warp-cuda" or frame["solver_model"] != job.plan["solver_model"]:
        raise RuntimeError("Remote job returned the wrong solver or backend")
    if frame["total_steps"] != job.total_steps or (
        job.dt_ps and abs(frame["dt_ps"] / job.dt_ps - 1) > 1e-10
    ):
        raise RuntimeError("Remote timestep or step count differs from the submitted plan")
    job.publish_frame({**frame, "job_id": job.job_id, "target": job.device})


def run_tunnel(job, port: int) -> None:
    job.phase = "Checking remote CUDA"
    check_connection({"device": "tunnel"}, Path.cwd(), port)
    if job.stop_event.is_set():
        job.mark_finished("stopped")
        return
    info = _request(port, "/api/sim/start", _inputs(job))
    job.remote_id = info["job_id"]
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        conn.request("GET", f"/api/sim/stream?job_id={job.remote_id}")
        stream = conn.getresponse()
        event = ""
        while not job.stop_event.is_set():
            line = stream.readline()
            if not line:
                raise RuntimeError("SSH stream closed before completion")
            if line.startswith(b"event:"):
                event = line[6:].decode().strip()
            if line.startswith(b"data:"):
                data = json.loads(line[5:])
                if event == "phase":
                    job.phase = data["phase"]
                elif event == "frame":
                    _relay(job, data)
                elif event in ("done", "error"):
                    job.mark_finished(data["status"], data["error"])
                    return
    finally:
        conn.close()
        if job.status == "running":
            _request(port, "/api/sim/stop", {"job_id": job.remote_id})
    job.mark_finished("stopped")


def _bundle(root: Path, destination: Path, job) -> None:
    """Exclude model checkpoints, local results, credentials and unrelated scripts."""
    request = destination.parent / "request.json"
    request.write_text(json.dumps({"job_id": job.job_id, **_inputs(job)}, allow_nan=False))
    # The worker always runs a source layout, even when the client is installed
    # from a wheel. Keep the inference helpers off the remote solver host.
    solver = root / "modern/src/cft_revival"
    tables = root / "modern/spec/pic2d"
    if is_wheel(root):
        solver = Path(__file__).resolve().parents[1]
        tables = solver / "pic2d/spec_data"
    sources = {
        "modern/src/cft_revival": solver,
        "modern/spec/pic2d": tables,
        "MDO/core": root / "MDO/core",
        "MDO/problems": root / "MDO/problems",
    }
    with tarfile.open(destination, "w:gz", compresslevel=3) as archive:
        archive.add(request, "request.json")
        for folder, source in sources.items():
            if not source.is_dir():
                raise FileNotFoundError(f"Missing Vertex solver resources: {source}")
            for path in source.rglob("*"):
                relative = path.relative_to(source)
                if "_studio_support" in relative.parts or "spec_data" in relative.parts:
                    continue
                if (
                    path.is_file()
                    and not path.is_symlink()
                    and path.suffix in (".py", ".cu", ".json", ".sha256")
                ):
                    archive.add(path, (Path(folder) / relative).as_posix())


def run_vertex(job, root: Path) -> None:
    launcher = _launcher(root)
    plan = job.plan
    prefix = f"{plan['bucket']}/studio/{job.job_id}"
    gs = f"gs://{prefix}"
    project = f"--project={plan['project']}"
    region = f"--region={REGION}"
    run = launcher._run_gcloud
    job.phase = "Packaging solver"
    script = (
        'set -euo pipefail; export LD_LIBRARY_PATH="/usr/local/nvidia/lib64:/usr/local/nvidia/lib:${LD_LIBRARY_PATH:-}"; '
        "mkdir -p /tmp/studio /tmp/warp_cache; cd /tmp/studio; "
        f"tar -xzf /gcs/{prefix}/solver.tar.gz; "
        f"PYTHONPATH=modern/src:modern:MDO python3 -u -m cft_revival.studio.vertex_worker /gcs/{prefix}"
    )
    spec = launcher._build_vertex_job_spec(
        gpu_info=launcher.GPU_SPECS[plan["gpu"]],
        image_uri=launcher._image_uri_for_region(REGION),
        cmd=["bash", "-lc"],
        cmd_args=[script],
        timeout_s=60 * plan["timeout_min"],
    )
    with tempfile.TemporaryDirectory() as tmp:
        bundle = Path(tmp) / "solver.tar.gz"
        _bundle(root, bundle, job)
        job.phase = "Uploading solver to GCS"
        run(["storage", "cp", str(bundle), gs + "/solver.tar.gz", project], timeout_s=60)
        if job.stop_event.is_set():
            job.mark_finished("stopped")
            return
        config = Path(tmp) / "job.json"
        config.write_text(json.dumps(spec))
        job.phase = "Requesting Spot GPU"
        # Never retry a create on ambiguous network failure (risk of duplicate billing).
        job.remote_id = run(
            [
                "ai",
                "custom-jobs",
                "create",
                project,
                region,
                f"--display-name=graphic-studio-{job.job_id}",
                "--labels=kind=studio",
                f"--config={config}",
                "--format=value(name)",
            ],
            timeout_s=60,
        )
        if not job.remote_id:
            raise RuntimeError(f"Check Vertex for graphic-studio-{job.job_id} before retrying")

    job.phase = "Waiting for GPU"
    print(f"Studio {job.job_id} → {job.remote_id} · {gs}", flush=True)
    last_step = 0
    next_check = 0.0
    misses = 0
    state = ""
    while not job.stop_event.is_set():
        if time.monotonic() >= next_check:
            try:
                meta = json.loads(
                    run(
                        [
                            "ai",
                            "custom-jobs",
                            "describe",
                            job.remote_id,
                            project,
                            region,
                            "--format=json(state,error)",
                        ],
                        timeout_s=15,
                    )
                )
                state = meta["state"].removeprefix("JOB_STATE_")
                misses = 0
                next_check = time.monotonic() + 12
            except (RuntimeError, ValueError):
                misses += 1
                job.phase = "Retrying Vertex status"
                if misses >= 5:
                    break
                job.stop_event.wait(3)
                continue
        if state in ("RUNNING", "SUCCEEDED", "FAILED", "CANCELLED", "EXPIRED"):
            if not last_step:
                job.phase = "Starting CUDA worker"
            try:
                packet = json.loads(
                    run(["storage", "cat", gs + "/latest.json", project], timeout_s=12)
                )
            except (RuntimeError, ValueError) as exc:
                if state == "SUCCEEDED":
                    raise RuntimeError(
                        f"Vertex finished but could not read {gs}/latest.json"
                    ) from exc
                packet = {}
            frame = packet.get("frame")
            if frame and frame["step"] > last_step:
                _relay(job, frame)
                last_step = frame["step"]
                job.phase = "Advancing PIC"
            if packet.get("error"):
                raise RuntimeError(packet["error"])
            if state in ("FAILED", "CANCELLED", "EXPIRED"):
                raise RuntimeError(
                    f"Vertex {state} · {meta.get('error', {}).get('message', job.remote_id)}"
                )
            if packet.get("status") == "completed" or state == "SUCCEEDED":
                if last_step != job.total_steps:
                    raise RuntimeError("Missing final GPU frame")
                job.mark_finished("completed")
                return
        job.stop_event.wait(2)
    job.phase = "Cancelling Vertex job"
    run(["ai", "custom-jobs", "cancel", job.remote_id, project, region], timeout_s=30)
    if misses >= 5:
        raise RuntimeError("Lost contact with Vertex. Cancellation requested")
    job.mark_finished("stopped")
