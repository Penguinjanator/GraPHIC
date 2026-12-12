"""Capture native-grid CFT measurements on the solver host and score them locally."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import time
from pathlib import Path

import numpy as np

from .paths import output_root

METRICS = {
    "thrust_mn": "thrust_std_mn",
    "anode_isp_s": "anode_isp_std_s",
    "anode_efficiency_pct": "eta_std_pct",
    "theta_90_deg": "theta_90_std_deg",
    "wall_erosion_mm_khr": "wall_erosion_std_mm_khr",
    "anode_current_a": "anode_current_std_a",
}

FRAME_READOUTS = {"T_mN": "thrust_mn", "I_a": "anode_current_a", "phi_p85": "phi_p85_v"}


def design_id(params):
    return hashlib.sha256(json.dumps(params, sort_keys=True, allow_nan=False).encode()).hexdigest()[
        :16
    ]


def data_dir(repo):
    return Path(os.environ.get("GRAPHIC_STUDIO_DATA", output_root(repo) / "studio"))


def convergence(points):
    """Screen for late drift. This heuristic is not proof of physical convergence."""
    end = points[-1]["t_us"] if points else 0
    result = {"steady": False, "reason": "Requires 10 µs of PIC", "drift": {}, "t_us": end}
    if end < 4 or len(points) < 8:
        return result
    t = np.array([p["t_us"] for p in points])
    start = np.r_[0.0, t[:-1]]
    for key in ("thrust_mn", "anode_current_a"):
        y = np.array([p[key] for p in points])
        averages = []
        for b in (end - 2, end):
            weights = np.maximum(0, np.minimum(t, b) - np.maximum(start, b - 2))
            if (weights > 1e-8).sum() < 3:
                result["reason"] = "Insufficient time samples"
                return result
            averages.append(float(np.average(y, weights=weights)))
        a, b = averages
        if min(a, b) <= 0:
            result["reason"] = "Waiting for outflow and anode current"
            return result
        result["drift"][key] = abs(a - b) / max(a, b)
    if end >= 10 - 1e-8:
        if max(result["drift"].values()) > 0.2:
            result["reason"] = "Thrust or current drift exceeds 20%"
        elif any(
            p["exit_ions"] < 20 or p["theta_90_deg"] is None
            for p in points
            if p["t_us"] > end - 6 + 1e-8 and p["dt_us"] > 0.1
        ):
            result["reason"] = "Insufficient plume samples"
        else:
            result.update(steady=True, reason="Passed late-window checks")
    return result


class Measurements:
    def __init__(self, sim, meta, steps):
        self.sim, self.meta = sim, meta
        self.points = []
        self.prev = {}
        self.interval = max(1, round(0.5e-6 / sim.config.dt_s))
        self.average_from = (
            max(0, steps - round(1.0e-6 / sim.config.dt_s))
            if steps * sim.config.dt_s >= 9.999999e-6
            else None
        )
        self.stable = True

    def sample(self, st):
        # Integrate exit momentum and net collected charge between physical
        # samples, independent of UI decimation, network delays and GCS polling.
        cum = st.cumulative

        def delta(k):
            return float(cum.get(k, 0)) - self.prev.get(k, 0)

        t = float(st.time_s)
        dt = t - self.prev.get("time_s", 0.0)
        ions = st.ions
        mask = (ions.z_m > self.meta["z_exit_m"] + 0.15 * self.meta["plume_length_m"]) & (
            ions.vz_m_per_s > 0
        )
        theta = None
        if np.any(mask):
            weights = ions.vz_m_per_s[mask].astype(float)
            for factor in (ions.weight_mult, ions.charge_state):
                if factor is not None:
                    weights *= factor[mask]
            angles = np.degrees(
                np.arctan2(
                    np.hypot(ions.vr_m_per_s[mask], ions.vt_m_per_s[mask]), ions.vz_m_per_s[mask]
                )
            )
            order = angles.argsort()
            cdf = np.cumsum(weights[order])
            if cdf[-1] > 0:
                theta = float(angles[order[np.searchsorted(cdf, 0.9 * cdf[-1])]])
        va = self.meta["params"]["v_anode_v"]
        self.stable &= bool(
            np.min(st.phi_v) >= -(0.5 * va + 250) and np.max(st.phi_v) <= max(2.2 * va + 400, 1800)
        )
        point = {
            "t_us": t * 1e6,
            "dt_us": dt * 1e6,
            "exit_ions": delta("exit_ions"),
            "thrust_mn": max(0.0, delta("pz_exit_ions") * 1e3 / dt),
            "anode_current_a": max(
                0.0,
                (delta("anode_electrons") - delta("anode_ions"))
                * 1.602176634e-19
                * self.sim.config.macro_weight
                / dt,
            ),
            "theta_90_deg": theta,
        }
        self.points.append(point)
        self.prev = {**cum, "time_s": t}

    def check(self):
        gate = convergence(self.points)
        if not self.stable:
            gate.update(steady=False, reason="Potential outside campaign bounds")
        return gate

    def finish(self, st, quick):
        from problems.cft_hempt import (
            _build_surrogate_episode_cft,
            _extract_cft_2d_diagnostics,
            integrate_steady_trajectory,
        )

        meta, sim = self.meta, self.sim
        gate = self.check()
        erosion = (sim.erosion_summary() or {}).get("peak_erosion_mm_khr")
        end = self.points[-1]["t_us"]
        if quick:
            gate.update(steady=False, reason="Quick run · transient only")
        elif erosion is None or not np.isfinite(erosion):
            gate.update(steady=False, reason="Wall erosion unavailable")
        elif any(p["theta_90_deg"] is None for p in self.points if p["t_us"] > end - 6 + 1e-8):
            gate.update(steady=False, reason="No populated plume in averaging window")
        diag = _extract_cft_2d_diagnostics(
            sim.masks, st, meta["field_map"], meta["psi"], macro_weight=sim.config.macro_weight
        )
        if self.average_from is not None:
            avg = sim.diagnostic_arrays()
            for key, src in (
                ("phi_v", "phi_v"),
                ("n_e_m3", "n_e_per_m3"),
                ("n_i_m3", "n_i_per_m3"),
                ("t_e_ev", "t_e_ev"),
            ):
                if src not in avg or not np.isfinite(avg[src]).all():
                    gate.update(steady=False, reason="Incomplete field averages")
                else:
                    diag[key] = avg[src]
        result = {
            "gate": gate,
            "trajectory": self.points,
            "averaged": self.average_from is not None,
            "fields": {
                "phi_v": np.round(diag["phi_v"], 2).tolist(),
                "log10_ne": np.round(np.log10(np.maximum(diag["n_e_m3"], 1e10)), 3).tolist(),
                "plasma_mask": diag["plasma_mask"].astype(int).tolist(),
            },
            "design": design_id(meta["params"]),
        }
        if gate["steady"]:
            # Earlier empty plume samples are outside the integrator's 6 µs window.
            series = [{**p, "theta_90_deg": p["theta_90_deg"] or 0.0} for p in self.points]
            series[-1]["wall_erosion_mm_khr"] = float(erosion)
            steady = integrate_steady_trajectory(
                series,
                meta["params"],
                z_exit_m=meta["z_exit_m"],
                plume_length_m=meta["plume_length_m"],
            )
            if (
                steady["anode_current_a"] <= 0.05
                or steady["thrust_mn"] < 1.0e-3
                or not 0 < steady["anode_efficiency_pct"] <= 100
            ):
                gate.update(steady=False, reason="Current floor, weak beam or invalid efficiency")
                return result
            episode = _build_surrogate_episode_cft(
                diag,
                meta["layout"],
                meta["params"],
                steady,
                anode_current_a=steady["anode_current_a"],
            )
            if not all(np.isfinite(x).all() for x in episode.values()):
                gate.update(steady=False, reason="Non-finite episode")
                return result
            result["metrics"] = steady
            buf = io.BytesIO()
            np.savez_compressed(
                buf, **episode, design_id=result["design"], params_json=json.dumps(meta["params"])
            )
            result["episode"] = base64.b64encode(buf.getvalue()).decode()
        return result


def compare(twin, metrics):
    rows = {}
    for key, unc in METRICS.items():
        y = twin.get("predictions", {}).get(key)
        sigma = twin.get("uncertainty", {}).get(unc)
        pic = metrics.get(key)
        delta = y - pic if y is not None and pic is not None else None
        rows[key] = {
            "twin": y,
            "pic": pic,
            "sigma": sigma,
            "delta": delta,
            "pct": 100 * delta / abs(pic) if delta is not None and pic else None,
            "within": abs(delta) <= sigma if delta is not None and sigma is not None else None,
        }
    return rows


def _finite(value):
    return type(value) in (int, float) and np.isfinite(value)


def _can_score(r):
    """A saved score needs qualified measurements and an actual prediction pair."""
    if r.get("status") != "completed":
        return False
    if not (r.get("retrospective") or (r.get("gate") or {}).get("steady")):
        return False
    # Older index entries have rows but no metrics. An imported snapshot can
    # be retrospective too, so the archive flag alone never implies a score.
    return any(_finite(row.get("delta")) for row in (r.get("rows") or {}).values())


def display_report(r):
    """Expose startup readings separately from the steady-state comparison rows."""
    # Old versions could retain the remote trajectory even after rejecting its design.
    if (r.get("gate") or {}).get("reason") == "Remote design mismatch":
        return dict(r, trajectory=[], snapshot={}, snapshot_source="", can_score=False)
    frame = r.get("original_frame") or {}
    snapshot = {key: frame[raw] for raw, key in FRAME_READOUTS.items() if _finite(frame.get(raw))}
    source = "Last PIC frame" if snapshot else ""
    if not snapshot and r.get("trajectory"):
        # Older Studio reports preserved only interval diagnostics. They use
        # different accounting, so never fill gaps in a live frame with them.
        point = r["trajectory"][-1]
        snapshot = {k: point[k] for k in FRAME_READOUTS.values() if _finite(point.get(k))}
        if snapshot:
            source = "Last trajectory interval"
    return dict(r, snapshot=snapshot, snapshot_source=source, can_score=_can_score(r))


def aligned_fields(twin, pic):
    src = np.asarray(twin["plasma_mask"], bool)
    dst = np.asarray(pic["plasma_mask"], bool)
    strides = tuple((a - 1) // (b - 1) for a, b in zip(src.shape, dst.shape))
    if any(s < 1 or (b - 1) * s != a - 1 for a, b, s in zip(src.shape, dst.shape, strides)):
        raise ValueError("Non-nested field grids")
    sl = tuple(slice(None, None, s) for s in strides)
    mask = src[sl] & dst
    if not mask.any():
        raise ValueError("No shared plasma nodes")
    out = {"mask": mask.astype(int).tolist()}
    for key in ("phi_v", "log10_ne"):
        x, y = np.asarray(twin[key])[sl], np.asarray(pic[key])
        diff = x - y
        out[key] = {
            k: np.where(mask, z, 0).round(4).tolist()
            for k, z in (("twin", x), ("pic", y), ("delta", diff))
        }
        out[key].update(
            mae=float(np.abs(diff[mask]).mean()), rmse=float(np.sqrt(np.mean(diff[mask] ** 2)))
        )
    return out


def atomic(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(raw)
    tmp.replace(path)


class History:
    def __init__(self, root):
        self.root = root

    def freeze(self, job, twin, warning=None):
        job.frozen = {
            "job_id": job.job_id,
            "created_at": job.created_at,
            "params": job.params,
            "plan": job.plan,
            "preset": job.preset,
            "design": design_id(job.params),
            "twin": twin,
            "warning": warning,
            "captured_at": time.time(),
        }
        atomic(
            self.root / "runs" / (job.job_id + ".json"),
            json.dumps(job.frozen, allow_nan=False).encode(),
        )

    def finish(self, job, status):
        frame = job._ring[-1][1] if job._ring else {}
        obs = frame.get("validation", {})
        mismatch = bool(obs) and obs.get("design") != job.frozen["design"]
        if mismatch:
            frame, obs = {}, {}
        r = dict(
            job.frozen,
            status=status,
            finished_at=time.time(),
            episode=False,
            remote_id=job.remote_id,
            trajectory=obs.get("trajectory", []),
            gate=obs.get(
                "gate",
                {
                    "steady": False,
                    "reason": frame.get("validation_error", "Missing final diagnostics"),
                },
            ),
            averaged=obs.get("averaged", False),
            domain=frame.get("domain"),
            t_us=frame.get("t_us", 0),
            original_frame={k: frame[k] for k in FRAME_READOUTS if _finite(frame.get(k))},
        )
        if mismatch:
            r["gate"] = {"steady": False, "reason": "Remote design mismatch"}
        elif status != "completed" or frame.get("step") != job.total_steps:
            r["gate"] = {"steady": False, "reason": "Incomplete run"}
        r["metrics"] = obs.get("metrics", {}) if r["gate"]["steady"] else {}
        r["rows"] = compare(r["twin"], r["metrics"])
        if r["twin"].get("fields") and obs.get("fields"):
            r["maps"] = aligned_fields(r["twin"]["fields"], obs["fields"])
        if r["metrics"] and obs.get("episode"):
            raw = base64.b64decode(obs["episode"], validate=True)
            with np.load(io.BytesIO(raw), allow_pickle=False) as data:
                if str(data["design_id"]) != r["design"]:
                    raise ValueError("Episode belongs to a different design")
            atomic(self.root / "episodes" / f"episode_{job.job_id}.npz", raw)
            r["episode"] = True
        self.save(r)

    def save(self, r):
        name = r["job_id"] + ".json"
        summary = {
            k: r.get(k)
            for k in (
                "job_id",
                "created_at",
                "preset",
                "design",
                "gate",
                "rows",
                "episode",
                "status",
                "t_us",
                "retrospective",
            )
        }
        summary["model"] = r["twin"].get("bundle")
        summary["can_score"] = _can_score(r)
        atomic(self.root / "runs" / name, json.dumps(r, allow_nan=False).encode())
        atomic(self.root / "index" / name, json.dumps(summary, allow_nan=False).encode())

    def read(self, job_id):
        if not re.fullmatch("[a-f0-9]{12}", job_id):
            raise ValueError("Invalid run ID")
        return display_report(json.loads((self.root / "runs" / (job_id + ".json")).read_text()))

    def list(self):
        runs = []
        for path in (self.root / "index").glob("*.json"):
            try:
                summary = json.loads(path.read_text())
                summary["can_score"] = _can_score(summary)
                runs.append(summary)
            except (ValueError, OSError):
                continue
        return sorted(runs, key=lambda r: r["created_at"], reverse=True)


def compare_campaign(repo, campaign):
    """Backfill paired campaign outputs. No archive sample enters the training pool."""
    from .server import _normalize_27d_params, _SurrogateService

    service = _SurrogateService(repo)
    history = History(data_dir(repo))
    count = 0
    for path in sorted((campaign / "results").glob("*.json")):
        source = json.loads(path.read_text())
        if source.get("problem") != "cft_hempt_27d" or source.get("status") != "ok":
            continue
        name = source["design_id"]
        diag = source["diagnostics"]
        episode = campaign / "episodes" / f"episode_{path.stem}.npz"
        if name != path.stem or not episode.is_file() or diag["time_us"] < 9.99:
            continue
        params = _normalize_27d_params(source["params"])
        twin = service.predict(params, field_stride=1)
        with np.load(episode, allow_pickle=False) as d:
            grid, _, gp = service._build_single_input(params)
            if (
                not np.allclose(gp, d["global_params"])
                or grid.shape != d["grid_inputs"].shape
                or not np.allclose(grid[7:9], d["grid_inputs"][7:9], atol=1e-5)
            ):
                print(f"Skipping {name} · episode geometry mismatch")
                continue
            maps = aligned_fields(
                twin["fields"],
                {
                    "plasma_mask": d["plasma_mask"][0],
                    "phi_v": d["target_fields"][0],
                    "log10_ne": d["target_fields"][1],
                },
            )
        metrics = {
            **source["objectives"],
            **source["constraints"],
            "anode_current_a": diag["anode_current_a"],
        }
        record_id = hashlib.sha256(
            (campaign.name + name + design_id(params) + service.bundle).encode()
        ).hexdigest()[:12]
        history.save(
            {
                "job_id": record_id,
                "created_at": path.stat().st_mtime,
                "params": params,
                "design": design_id(params),
                "preset": name,
                "retrospective": True,
                "episode": False,
                "status": "completed",
                "captured_at": time.time(),
                "twin": twin,
                "gate": {"steady": False, "reason": "Archived campaign metrics", "drift": {}},
                "metrics": metrics,
                "rows": compare(twin, metrics),
                "t_us": diag["time_us"],
                "trajectory": diag.get("trajectory", []),
                "maps": maps,
                "plan": {
                    "device": source["device"],
                    "steps": diag["steps"],
                    "dt_ps": diag["dt_ps"],
                },
            }
        )
        count += 1
    if not count:
        raise ValueError("No matching full-duration CFT result and episode pairs found")
    return count
