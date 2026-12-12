"""Read a finished Studio Vertex snapshot without running its archived solver."""

from __future__ import annotations

import gzip
import io
import json
import math
import re
import tarfile
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from . import cloud, validation
from .server import _normalize_27d_params

_IMPORT_LOCK = threading.Lock()


def _epoch(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


def list_vertex_runs(repo_root: Path) -> list[dict]:
    """List paired objects. A snapshot may still be running, so verify it at import."""
    launcher = cloud._launcher(repo_root)
    prefix = f"gs://{launcher.GCS_BUCKET}/studio/"
    try:
        listing = launcher._run_gcloud(
            ["storage", "ls", "--long", prefix + "*/*", f"--project={launcher.GCP_PROJECT}"],
            timeout_s=30,
        )
    except RuntimeError as exc:
        if "matched no objects" in str(exc) or "matched no URLs" in str(exc):
            return []
        raise
    pairs = {}
    for line in listing.splitlines():
        match = re.fullmatch(
            r"\s*(\d+)\s+(\S+)\s+"
            + re.escape(prefix)
            + r"([0-9a-f]{12})/(solver\.tar\.gz|latest\.json)",
            line,
        )
        if match and 0 < int(match[1]) <= 16 * 1024**2:
            key = "created_at" if match[4] == "solver.tar.gz" else "updated_at"
            pairs.setdefault(match[3], {"job_id": match[3]})[key] = _epoch(match[2])
    return sorted(
        (r for r in pairs.values() if "created_at" in r and "updated_at" in r),
        key=lambda r: r["updated_at"],
        reverse=True,
    )


def _request(path):
    # cloud._bundle always writes request.json first. Bound decompression even for
    # malformed archives, ignore the remaining files and never unpack solver code.
    try:
        with gzip.open(path, "rb") as compressed:
            header = compressed.read(65536)
        with tarfile.open(fileobj=io.BytesIO(header), mode="r:") as archive:
            item = archive.next()
            if item and item.name == "request.json" and item.isreg() and 0 < item.size <= 32768:
                return json.load(archive.extractfile(item))
    except (tarfile.TarError, EOFError, gzip.BadGzipFile, ValueError) as exc:
        raise ValueError("Invalid Studio request archive") from exc
    raise ValueError("Missing Studio request.json at the start of the solver bundle")


def _metadata(launcher, job_id, plan):
    """Recover the GPU for reruns when Vertex history is still available."""
    try:
        jobs = json.loads(
            launcher._run_gcloud(
                [
                    "ai",
                    "custom-jobs",
                    "list",
                    f"--region={cloud.REGION}",
                    f"--project={launcher.GCP_PROJECT}",
                    "--limit=100",
                    (
                        "--format=json(name,displayName,state,jobSpec.scheduling.timeout,"
                        "jobSpec.workerPoolSpecs[0].machineSpec.acceleratorType)"
                    ),
                ],
                timeout_s=12,
            )
        )
    except (RuntimeError, ValueError):
        return None  # A GCS reader need not have access to the Vertex API.
    for job in jobs:
        if job.get("displayName") != f"graphic-studio-{job_id}":
            continue
        if job.get("state") != "JOB_STATE_SUCCEEDED":
            raise ValueError("Vertex job has not completed successfully")
        spec = job.get("jobSpec", {})
        for pool in spec.get("workerPoolSpecs", []):
            gpu = pool.get("machineSpec", {}).get("acceleratorType", "").lower()
            for name in ("a100", "h100"):
                if name in gpu:
                    plan["gpu"] = name
        timeout = spec.get("scheduling", {}).get("timeout", "")
        if re.fullmatch(r"[1-9]\d*s", timeout):
            plan["timeout_min"] = math.ceil(int(timeout[:-1]) / 60)
        return job.get("name")


def _plasma_mask(params, domain):
    """Rebuild only the original 48 × 64 cell geometry for the decimated snapshot."""
    from problems.cft_hempt import resolve_cft_hempt_layout

    from cft_revival.pic2d.mesh import build_mesh_masks
    from cft_revival.pic2d.models import ChannelGeometry, DielectricWallConfig, Grid2D

    layout = resolve_cft_hempt_layout(
        dict(params, conformal_magnets=True),
        radial_cells=48,
        channel_axial_cells=34,
        plume_axial_cells=30,
    )
    canonical = resolve_cft_hempt_layout(
        params, radial_cells=96, channel_axial_cells=68, plume_axial_cells=60
    )
    for key in (
        "plume_radius_m",
        "plume_length_m",
        "z_exit_m",
        "wall_profile_rz_m",
        "magnet_rings",
    ):
        if getattr(layout, key) != getattr(canonical, key):
            raise ValueError("Twin and archived solver layouts differ")
    geom = ChannelGeometry(
        bore_radius_m=layout.wall_profile_rz_m[0][1],
        z_min_m=0.0,
        z_max_m=layout.z_exit_m,
        cone_start_z_m=layout.z_c1_m,
        exit_radius_m=layout.wall_profile_rz_m[-1][1],
        plume_radius_m=layout.plume_radius_m,
        plume_length_m=layout.plume_length_m,
        body_dielectric_radius_m=layout.body_dielectric_radius_m,
        wall_profile_rz_m=layout.wall_profile_rz_m,
    )
    grid = Grid2D(geom, radial_cells=layout.radial_cells, axial_cells=layout.axial_cells)
    expected = {
        "nr_grid": 49,
        "nz_grid": 65,
        "r_max_mm": round(grid.r_m[-1] * 1000, 3),
        "z_max_mm": round(grid.z_m[-1] * 1000, 3),
        "z_exit_mm": round(layout.z_exit_m * 1000, 3),
        "dr_mm": round(grid.dr_m * 1000, 4),
        "dz_mm": round(grid.dz_m * 1000, 4),
        "v_anode_v": round(params["v_anode_v"], 2),
        "wall_material": layout.wall_material,
    }
    if any(domain.get(k) != v for k, v in expected.items()):
        raise ValueError("Archived PIC domain does not match the saved design")
    dielectric = DielectricWallConfig(
        enabled=True,
        relative_permittivity=layout.wall_eps_r,
        backing_potential_v=0.0,
        outer_radius_m=layout.diel_outer_radius_m,
    )
    return build_mesh_masks(grid, dielectric=dielectric).plasma_node


def _check_frozen(frozen, request, design):
    plan = frozen["plan"]
    if (
        frozen["job_id"] != request["job_id"]
        or frozen["params"] != request["params"]
        or frozen["design"] != design
        or frozen["preset"] != request["preset"]
        or plan["device"] != "vertex"
        or plan["solver_model"] != "cft_hempt_27d"
        or any(plan[k] != request[k] for k in ("preset", "steps", "quick", "diag_interval"))
        or plan["dt_ps"] != request.get("dt_ps")
    ):
        raise ValueError("Archived Vertex run differs from the frozen design or plan")


def _report(engine, run, request, packet, frozen):
    job_id = run["job_id"]
    frame = packet.get("frame") or {}
    steps = request["steps"]
    if (
        packet.get("status") != "completed"
        or packet.get("error")
        or frame.get("step") != steps
        or frame.get("total_steps") != steps
        or type(steps) is not int
        or steps <= 0
    ):
        raise ValueError("This run has no completed final frame yet")
    if (
        request["job_id"] != job_id
        or frame["job_id"] != job_id
        or frame["preset"] != request["preset"]
        or frame["backend"] != "warp-cuda"
        or request["device"] != "cuda"
        or frame["solver_model"] != "cft_hempt_27d"
    ):
        raise ValueError("Expected matching CFT/HEMPT Vertex run IDs, presets and solver")
    dt = frame["dt_ps"]
    if (
        dt <= 0
        or not math.isclose(dt, request.get("dt_ps", dt))
        or not math.isclose(frame["t_us"], steps * dt * 1e-6, rel_tol=1e-7)
    ):
        raise ValueError("Final PIC time differs from the requested run")
    params = _normalize_27d_params(request["params"])
    if params != request["params"] or not all(math.isfinite(v) for v in params.values()):
        raise ValueError("Recovery needs all 27 finite design inputs")
    design = validation.design_id(params)
    if frozen:
        _check_frozen(frozen, request, design)
    obs = frame.get("validation") or {}
    if obs and obs.get("design") != design:
        raise ValueError("Remote design mismatch")
    mask = _plasma_mask(params, frame["domain"])
    if obs.get("fields"):
        fields = obs["fields"]
        if not np.array_equal(fields["plasma_mask"], mask):
            raise ValueError("Archived plasma mask differs from the saved geometry")
    else:
        preview = frame["fields"]
        if preview["stride"] != 2:
            raise ValueError("Unsupported archived field stride")
        mask = mask[::2, ::2]
        fields = {"plasma_mask": mask, "phi_v": preview["phi"], "log10_ne": preview["log10_ne"]}
    for key in ("phi_v", "log10_ne"):
        values = np.asarray(fields[key], float)
        if values.shape != mask.shape or not np.isfinite(values).all():
            raise ValueError("Invalid archived field grid")

    trajectory = obs.get("trajectory", [])
    gate = obs.get("gate") or {"steady": False, "reason": "Snapshot only · no convergence history"}
    metrics = {}
    if gate["steady"]:
        if (
            request["quick"]
            or not validation.convergence(trajectory)["steady"]
            or not math.isclose(trajectory[-1]["t_us"], frame["t_us"], rel_tol=1e-7)
        ):
            raise ValueError("Archived steady-state diagnostics failed verification")
        metrics = {k: obs["metrics"][k] for k in validation.METRICS}
        if not all(math.isfinite(v) for v in metrics.values()):
            raise ValueError("Invalid archived performance metrics")
    replay = not (frozen and frozen["twin"])
    twin = engine.predict({"params": params, "field_stride": 1}) if replay else frozen["twin"]
    if twin["params"] != params:
        raise ValueError("Twin input differs from the saved design")
    plan = (
        frozen["plan"].copy()
        if frozen
        else {
            "device": "vertex",
            "solver_model": frame["solver_model"],
            "preset": request["preset"],
            "steps": steps,
            "quick": request["quick"],
            "diag_interval": request["diag_interval"],
        }
    )
    plan.update(dt_ps=dt, duration_us=frame["t_us"])
    return {
        "job_id": job_id,
        "created_at": frozen["created_at"] if frozen else run["created_at"],
        "finished_at": run["updated_at"],
        "captured_at": time.time() if replay else frozen["captured_at"],
        "params": params,
        "design": design,
        "preset": request["preset"],
        "retrospective": replay,
        "episode": False,
        "status": "completed",
        "twin": twin,
        "gate": gate,
        "metrics": metrics,
        "rows": validation.compare(twin, metrics),
        "t_us": frame["t_us"],
        "trajectory": trajectory,
        "averaged": obs.get("averaged", False),
        "maps": validation.aligned_fields(twin["fields"], fields),
        "plan": plan,
        "domain": frame["domain"],
        "original_frame": {k: frame[k] for k in validation.FRAME_READOUTS if k in frame},
        "warning": (
            "Twin recomputed locally after the run using all 27 saved inputs."
            if replay
            else "Recovered the Vertex result and matched the original pre-run prediction."
        ),
    }


def _local_record(engine, job_id):
    job = engine.get_job(job_id)
    if job and job.status == "running":
        raise ValueError("Wait for this active Studio job to finish")
    index = engine.history.root / "index" / (job_id + ".json")
    try:
        local = engine.history.read(job_id)
    except FileNotFoundError:
        local = None
    if local and local.get("status") == "completed":
        return local
    if (local and "status" in local) or index.exists():
        raise ValueError("A local record already exists for this run")
    return local


def recover_vertex(engine, job_id: str) -> dict:
    """Import a GCS run once. Never overwrite a local pre-run prediction or train on an import."""
    if not isinstance(job_id, str) or not re.fullmatch("[0-9a-f]{12}", job_id):
        raise ValueError("Invalid Studio job ID")
    with _IMPORT_LOCK:
        existing = _local_record(engine, job_id)
        if existing and existing.get("status") == "completed":
            return existing
        run = next((r for r in list_vertex_runs(engine.repo_root) if r["job_id"] == job_id), None)
        if not run:
            raise ValueError("Cannot find both Studio artifacts for this job")
        launcher = cloud._launcher(engine.repo_root)
        prefix = f"gs://{launcher.GCS_BUCKET}/studio/{job_id}/"
        with tempfile.TemporaryDirectory() as tmp:
            launcher._run_gcloud(
                [
                    "storage",
                    "cp",
                    prefix + "solver.tar.gz",
                    prefix + "latest.json",
                    tmp,
                    f"--project={launcher.GCP_PROJECT}",
                ],
                timeout_s=60,
            )
            request = _request(Path(tmp) / "solver.tar.gz")
            packet = json.loads((Path(tmp) / "latest.json").read_bytes())
        try:
            report = _report(engine, run, request, packet, existing)
        except (KeyError, TypeError, AttributeError, IndexError, OverflowError) as exc:
            raise ValueError("Incomplete or invalid Studio snapshot") from exc
        report["source"] = prefix
        report["remote_id"] = _metadata(launcher, job_id, report["plan"])
        if existing and any(
            report["plan"].get(k) != existing["plan"].get(k) for k in ("gpu", "timeout_min")
        ):
            raise ValueError("Vertex GPU or timeout differs from the frozen plan")
        if _local_record(engine, job_id) != existing:
            raise ValueError("Local run changed during recovery. Reload Validation.")
        engine.history.save(report)
        return engine.history.read(job_id)
