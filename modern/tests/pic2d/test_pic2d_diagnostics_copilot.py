"""Automated verification suite for GraPHIC Diagnostics Copilot, Studio HTTP/SSE backend, and CLI.

Runnable via either pytest or stdlib unittest (including Python 3.12 environments without Warp):
    pytest modern/tests/pic2d/test_pic2d_diagnostics_copilot.py -q
    /Library/Frameworks/Python.framework/Versions/3.12/bin/python3 modern/tests/pic2d/test_pic2d_diagnostics_copilot.py
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import threading
import time
import types
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
MODERN_SRC = REPO_ROOT / "modern" / "src"
if str(MODERN_SRC) not in sys.path:
    sys.path.insert(0, str(MODERN_SRC))


def _import_studio_and_copilot() -> tuple[Any, Any]:
    """Import diagnostics_copilot and studio.server cleanly with or without Warp installed."""
    try:
        from cft_revival.pic2d import diagnostics_copilot as dc
        from cft_revival.studio import server as srv

        return dc, srv
    except ImportError:
        # Lightweight namespace stub when optional Warp isn't installed in this Python interpreter
        for pkg_name, rel in (
            ("cft_revival", "cft_revival"),
            ("cft_revival.pic2d", "cft_revival/pic2d"),
            ("cft_revival.orbit_mc", "cft_revival/orbit_mc"),
            ("cft_revival.studio", "cft_revival/studio"),
        ):
            pkg_dir = MODERN_SRC / rel
            if pkg_dir.is_dir() and pkg_name not in sys.modules:
                m = types.ModuleType(pkg_name)
                m.__path__ = [str(pkg_dir)]  # type: ignore[attr-defined]
                m.__package__ = pkg_name
                sys.modules[pkg_name] = m

        from cft_revival.pic2d import diagnostics_copilot as dc
        from cft_revival.studio import server as srv

        return dc, srv


dc, studio_server = _import_studio_and_copilot()

# Real Clean v2 artifact paths on disk
RUN_V3P05 = REPO_ROOT / "out/cft_hempt_cleanv2_v3_prospective_32/results/cv2_v3p_05.json"
RUN_V3P05_V300 = REPO_ROOT / "out/cft_hempt_cleanv2_v3p05_qual/results/cv2_v3p05_v300.json"
RUN_V3P05_V700 = REPO_ROOT / "out/cft_hempt_cleanv2_v3p05_qual/results/cv2_v3p05_v700.json"
EP_V3P05_V400 = REPO_ROOT / "out/cft_hempt_cleanv2_v3p05_qual/episodes/episode_cv2_v3p05_v400.npz"
RUN_S2_130 = REPO_ROOT / "out/cft_hempt_cleanv2_26d_w1_192/results/cv2_26d_s2_130.json"
RUN_S2_084 = REPO_ROOT / "out/cft_hempt_cleanv2_16d_w1_128/results/cv2_16d_s2_084.json"
RUN_S2_084_3D3V = REPO_ROOT / "out/cft_hempt_cleanv2_s3_3d3v_modes/cv2_16d_s2_084_3d3v.json"


class TestDiagnosticsCopilot(unittest.TestCase):
    """Verify autonomous physics diagnostics on real Clean v2 runs and synthetic signals."""

    def test_diagnose_real_cv2_v3p05_champion(self) -> None:
        if not RUN_V3P05.is_file():
            self.skipTest(f"Missing real run artifact: {RUN_V3P05}")
        report = dc.diagnose_run(RUN_V3P05)

        self.assertEqual(report["design_id"], "cv2_v3p_05")
        self.assertEqual(report["verdict"], "HEALTHY")
        self.assertGreaterEqual(report["health_score"], 85)

        grd = report["metrics"]["grounding"]
        self.assertEqual(grd["status"], "GROUNDED")
        self.assertFalse(grd["guard_tripped"])
        self.assertIsNotNone(grd["phi_p85_v"])
        self.assertLess(grd["phi_p85_v"], 160.0)
        self.assertLess(grd["phi_p85_frac_va"], 0.35)

        ero = report["metrics"]["erosion"]
        self.assertEqual(ero["ceramic"], "Al2O3")
        self.assertGreater(ero["wall_lifetime_uncapped_khr"], 80.0)
        self.assertEqual(ero["regime"], "FLIGHT_GRADE_LONG_LIFE")
        self.assertTrue(ero["has_inward_halbach_cant"])

        osc = report["metrics"]["oscillation"]
        self.assertTrue(osc["available"])
        self.assertGreater(osc["tau_plume_us"], 1.0)
        self.assertIsNotNone(osc["corr_ia_texit_zero_lag"])
        self.assertIsNotNone(osc["corr_ia_texit_tof_aligned"])
        # Ballistic TOF alignment should substantially improve correlation on cv2_v3p_05
        self.assertGreater(osc["corr_ia_texit_tof_aligned"], osc["corr_ia_texit_zero_lag"])

        m3d = report["metrics"]["modes_3d3v"]
        if m3d is not None:
            self.assertEqual(m3d["dominant_spoke_mode"], 1)
            self.assertEqual(m3d["ecdi_band_status"], "IN_CLEAN_V2_BAND")

        md = report["markdown_summary"]
        self.assertIn("cv2_v3p_05", md)
        self.assertIn("HEALTHY", md)

    def test_diagnose_real_v3p05_v300_guard_trip(self) -> None:
        if not RUN_V3P05_V300.is_file():
            self.skipTest(f"Missing real run artifact: {RUN_V3P05_V300}")
        report = dc.diagnose_run(RUN_V3P05_V300)

        self.assertEqual(report["design_id"], "cv2_v3p05_v300")
        self.assertEqual(report["verdict"], "CRITICAL")
        self.assertLessEqual(report["health_score"], 40)

        codes = {f["code"] for f in report["severity_flags"]}
        self.assertIn("POTENTIAL_GUARD_EXCURSION", codes)

        grd = report["metrics"]["grounding"]
        self.assertEqual(grd["status"], "GUARD_TRIPPED")
        self.assertTrue(grd["guard_tripped"])
        self.assertAlmostEqual(grd["phi_min_v"], -600.3, places=1)
        self.assertAlmostEqual(grd["phi_max_v"], 1153.6, places=1)
        self.assertAlmostEqual(grd["guard_trip_time_us"], 5.456, places=3)

        self.assertTrue(any("virtual-cathode" in c.lower() for c in report["root_causes"]))
        self.assertTrue(any("p(stable)" in a.lower() for a in report["recommended_actions"]))

    def test_diagnose_real_v3p05_v700_ungrounded_plume(self) -> None:
        if not RUN_V3P05_V700.is_file():
            self.skipTest(f"Missing real run artifact: {RUN_V3P05_V700}")
        report = dc.diagnose_run(RUN_V3P05_V700)

        codes = {f["code"] for f in report["severity_flags"]}
        self.assertIn("UNGROUNDED_PLUME", codes)
        self.assertEqual(report["metrics"]["grounding"]["status"], "UNGROUNDED")
        self.assertGreater(report["metrics"]["grounding"]["phi_p85_v"], 160.0)
        self.assertGreater(report["metrics"]["grounding"]["phi_p85_frac_va"], 0.35)

    def test_diagnose_real_erosion_bn_and_cots_trefoil(self) -> None:
        if RUN_S2_130.is_file():
            rep_bn = dc.diagnose_run(RUN_S2_130)
            self.assertEqual(rep_bn["metrics"]["erosion"]["ceramic"], "BN")
            self.assertEqual(rep_bn["metrics"]["erosion"]["regime"], "CRITICAL_HIGH_EROSION")
            self.assertTrue(any("Al2O3" in a for a in rep_bn["recommended_actions"]))

        if RUN_S2_084.is_file():
            rep_cots = dc.diagnose_run(RUN_S2_084)
            self.assertEqual(rep_cots["metrics"]["erosion"]["ceramic"], "Al2O3")
            self.assertFalse(rep_cots["metrics"]["erosion"]["has_inward_halbach_cant"])
            self.assertTrue(any("Halbach" in a or "theta_M3" in a for a in rep_cots["recommended_actions"]))

        if RUN_S2_084_3D3V.is_file():
            rep_3d = dc.diagnose_run(RUN_S2_084_3D3V)
            m3d = rep_3d["metrics"]["modes_3d3v"]
            self.assertIsNotNone(m3d)
            self.assertEqual(m3d["dominant_spoke_mode"], 3)
            self.assertEqual(m3d["spoke_classification"], "exit_rim_trefoil_spoke")
            self.assertEqual(m3d["ecdi_band_status"], "IN_CLEAN_V2_BAND")

    def test_diagnose_npz_episode_direct(self) -> None:
        if not EP_V3P05_V400.is_file():
            self.skipTest(f"Missing real episode NPZ: {EP_V3P05_V400}")
        report = dc.diagnose_run(EP_V3P05_V400)
        self.assertEqual(report["metrics"]["grounding"]["status"], "GROUNDED")
        self.assertLess(report["metrics"]["grounding"]["phi_p85_v"], 80.0)

    def test_synthetic_breathing_mode_fft_and_tof_alignment(self) -> None:
        # 40 kHz axial breathing oscillation over 50 us with exact 2.0 us ballistic TOF lag
        t_us = np.linspace(0.5, 50.0, 100)
        f_khz = 40.0
        omega = 2.0 * math.pi * (f_khz / 1000.0)  # rad / us
        # Compute matching plume length so tau_plume ~ 2.0 us at V_a = 400 V
        v_beam = math.sqrt(2.0 * dc.ELEMENTARY_CHARGE_C * 400.0 / dc.XENON_MASS_KG)
        l_total_mm = (2.0e-6 * v_beam / (36.0 / 44.0)) * 1.0e3

        ia = 0.8 + 0.35 * np.sin(omega * t_us)
        t_exit = 12.0 + 4.5 * np.sin(omega * (t_us - 2.0))
        phi_p85 = 50.0 + 12.0 * np.sin(omega * t_us)

        traj = [
            {
                "t_us": float(t_us[i]),
                "step": int((i + 1) * 50000),
                "thrust_mn": float(t_exit[i]),
                "thrust_exit_mn": float(t_exit[i]),
                "anode_current_a": float(ia[i]),
                "theta_90_deg": 40.0,
                "wall_erosion_mm_khr": 0.04,
                "phi_p85_v": float(phi_p85[i]),
                "phi_min_v": -20.0,
                "phi_max_v": 440.0,
            }
            for i in range(len(t_us))
        ]
        synth = {
            "design_id": "synth_breathing_40khz",
            "status": "ok",
            "feasible": True,
            "params": {
                "v_anode_v": 400.0,
                "mass_flow_sccm": 4.5,
                "l_stage1_mm": l_total_mm / 3.0,
                "l_stage2_mm": l_total_mm / 3.0,
                "l_stage3_mm": l_total_mm / 3.0,
                "wall_thickness_mm": 3.0,
                "wall_eps_r": 9.8,
                "mag_tilt_m3_deg": -30.0,
            },
            "objectives": {
                "thrust_mn": 12.0,
                "anode_isp_s": 2700.0,
                "theta_90_deg": 40.0,
                "wall_erosion_mm_khr": 0.04,
            },
            "constraints": {"anode_efficiency_pct": 45.0, "wall_lifetime_khr": 75.0},
            "diagnostics": {"trajectory": traj},
        }
        rep = dc.diagnose_run(synth)
        osc = rep["metrics"]["oscillation"]
        self.assertTrue(osc["breathing_mode_detected"])
        self.assertAlmostEqual(osc["dominant_breathing_khz"], 40.0, delta=2.0)
        self.assertAlmostEqual(osc["tau_plume_us"], 2.0, delta=0.1)
        self.assertGreater(osc["corr_ia_texit_tof_aligned"], 0.95)
        self.assertIn("AXIAL_BREATHING_MODE", {f["code"] for f in rep["severity_flags"]})


class TestStudioHTTPAndSSE(unittest.TestCase):
    """Live HTTP + SSE integration tests against StudioServer on an ephemeral port."""

    server: Any
    thread: threading.Thread
    base_url: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.server = studio_server.create_studio_server(host="127.0.0.1", port=0, repo_root=REPO_ROOT)
        host, port = cls.server.server_address[:2]
        cls.base_url = f"http://{host}:{port}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5.0)

    def _get_json(self, path: str) -> tuple[int, dict[str, Any]]:
        with urllib.request.urlopen(f"{self.base_url}{path}", timeout=30.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def _post_json(self, path: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def test_01_root_and_health(self) -> None:
        with urllib.request.urlopen(f"{self.base_url}/", timeout=10.0) as resp:
            self.assertEqual(resp.status, 200)
            body = resp.read().decode("utf-8")
            self.assertIn("GraPHIC Studio", body)

        status, health = self._get_json("/api/health")
        self.assertEqual(status, 200)
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["engine_version"], studio_server.ENGINE_VERSION)
        self.assertIn("cv2_v3p_05", health["champions"])
        self.assertIn("surrogate", health)

    def test_02_presets(self) -> None:
        status, data = self._get_json("/api/presets")
        self.assertEqual(status, 200)
        presets = data["presets"]
        ids = [p["design_id"] for p in presets]
        for expected in studio_server.CHAMPION_PRESET_IDS:
            self.assertIn(expected, ids)
        v3p05 = next(p for p in presets if p["design_id"] == "cv2_v3p_05")
        self.assertGreaterEqual(len(v3p05["params"]), 27)
        self.assertAlmostEqual(v3p05["params"]["v_anode_v"], 401.102, places=2)

    def test_03_predict_cv2_v3p05(self) -> None:
        _, health = self._get_json("/api/health")
        if not health["surrogate"]["available"]:
            self.skipTest("Stage 4A v3 PyTorch checkpoints not available in this environment")

        # First call lazy-loads checkpoints; second call measures warm steady-state latency
        status1, res1 = self._post_json(
            "/api/predict",
            {"preset_id": "cv2_v3p_05", "return_fields": True, "field_stride": 3},
        )
        self.assertEqual(status1, 200)
        status2, res2 = self._post_json(
            "/api/predict",
            {"preset_id": "cv2_v3p_05", "return_fields": True, "field_stride": 3},
        )
        self.assertEqual(status2, 200)

        pred = res2["predictions"]
        unc = res2["uncertainty"]
        fields = res2["fields"]
        diag = res2["diagnostics"]

        self.assertEqual(res2["n_members"], 5)
        self.assertGreater(pred["thrust_mn"], 3.0)
        self.assertGreater(pred["anode_isp_s"], 800.0)
        self.assertGreater(pred["wall_lifetime_uncapped_khr"], 20.0)
        self.assertIsNotNone(pred["p_stable"])
        self.assertGreater(pred["p_stable"], 0.5)
        self.assertLessEqual(pred["p_stable"], 1.0)
        self.assertGreater(unc["thrust_std_mn"], 0.0)
        self.assertGreater(fields["nr"], 10)
        self.assertGreater(fields["nz"], 10)
        self.assertEqual(len(fields["phi_v"]), fields["nr"])
        self.assertEqual(len(fields["log10_ne"]), fields["nr"])
        self.assertIn(diag["verdict"], ("READY_FOR_PIC", "CAUTION", "BLOCK_BEFORE_PIC"))
        print(
            f"\n[VERIFY /api/predict cv2_v3p_05] device={res2['device']} "
            f"warm_latency={res2['latency_ms']:.1f}ms "
            f"T={pred['thrust_mn']:.2f}+/-{unc['thrust_std_mn']:.2f}mN "
            f"Isp={pred['anode_isp_s']:.0f}s th90={pred['theta_90_deg']:.2f}deg "
            f"life={pred['wall_lifetime_uncapped_khr']:.1f}khr P(stable)={pred['p_stable']:.4f} "
            f"fields={fields['nr']}x{fields['nz']}"
        )

    def test_04_diagnose_endpoint(self) -> None:
        if RUN_V3P05_V300.is_file():
            status, rep = self._post_json(
                "/api/diagnose",
                {"path": "out/cft_hempt_cleanv2_v3p05_qual/results/cv2_v3p05_v300.json"},
            )
            self.assertEqual(status, 200)
            self.assertEqual(rep["verdict"], "CRITICAL")
            self.assertTrue(rep["metrics"]["grounding"]["guard_tripped"])

        # Also verify raw dict submission
        status, rep2 = self._post_json(
            "/api/diagnose",
            {
                "design_id": "inline_guard_test",
                "status": "ok",
                "params": {"v_anode_v": 500.0, "wall_thickness_mm": 3.0, "wall_eps_r": 4.5},
                "objectives": {"wall_erosion_mm_khr": 6.0},
                "diagnostics": {"phi_p85_v": 220.0, "phi_max_v": 1950.0, "phi_min_v": -50.0},
            },
        )
        self.assertEqual(status, 200)
        codes = {f["code"] for f in rep2["severity_flags"]}
        self.assertIn("UNGROUNDED_PLUME", codes)
        self.assertIn("POTENTIAL_GUARD_EXCURSION", codes)
        self.assertIn("HIGH_WALL_EROSION", codes)

    def test_05_live_sim_start_sse_stream_and_stop(self) -> None:
        status, start_info = self._post_json(
            "/api/sim/start",
            {"preset": "spt100", "quick": True, "device": "cpu", "steps": 25, "diag_interval": 5},
        )
        self.assertEqual(status, 200)
        job_id = start_info["job_id"]
        self.assertEqual(start_info["status"], "running")

        frames: list[dict[str, Any]] = []
        done_event: dict[str, Any] | None = None
        cur_event: str | None = None

        with urllib.request.urlopen(f"{self.base_url}/api/sim/stream?job_id={job_id}", timeout=30.0) as resp:
            self.assertEqual(resp.status, 200)
            self.assertIn("text/event-stream", resp.headers.get("Content-Type", ""))
            for raw_line in resp:
                line = raw_line.decode("utf-8").strip()
                if not line or line.startswith(":"):
                    continue
                if line.startswith("event:"):
                    cur_event = line.split(":", 1)[1].strip()
                elif line.startswith("data:"):
                    payload = json.loads(line.split(":", 1)[1].strip())
                    if cur_event == "frame":
                        frames.append(payload)
                    elif cur_event in ("done", "error"):
                        done_event = payload
                        break

        self.assertIsNotNone(done_event)
        self.assertEqual(done_event["status"], "completed")
        self.assertEqual(len(frames), 5)
        self.assertEqual([f["step"] for f in frames], [5, 10, 15, 20, 25])
        last = frames[-1]
        self.assertGreater(last["t_us"], 0.0)
        self.assertGreater(last["N_p"], 0)
        self.assertIn("phi_p85", last)
        self.assertIn("T_mN", last)
        self.assertIn("I_a", last)
        self.assertGreater(last["fields"]["nr"], 5)
        self.assertGreater(last["fields"]["nz"], 5)
        print(
            f"\n[VERIFY /api/sim/stream] job={job_id} backend={last['backend']} "
            f"frames={len(frames)} step={last['step']} t_us={last['t_us']:.5f} "
            f"N_p={last['N_p']} phi_p85={last['phi_p85']:.1f}V "
            f"grid={last['fields']['nr']}x{last['fields']['nz']} elapsed={last['elapsed_s']:.2f}s"
        )

        # Verify /api/sim/stop cancels a longer running simulation cleanly
        _, start2 = self._post_json(
            "/api/sim/start",
            {"preset": "spt100", "quick": True, "device": "cpu", "steps": 5000, "diag_interval": 10},
        )
        job2 = start2["job_id"]
        time.sleep(0.05)
        st_stop, stop_res = self._post_json("/api/sim/stop", {"job_id": job2})
        self.assertEqual(st_stop, 200)
        self.assertEqual(stop_res["job_id"], job2)
        self.assertIn(stop_res["status"], ("stopping", "stopped"))

    def test_06_favicon_and_live_27d_cft_hempt_sse(self) -> None:
        with urllib.request.urlopen(f"{self.base_url}/favicon.ico", timeout=10.0) as resp:
            self.assertEqual(resp.status, 204)

        _, pdata = self._get_json("/api/presets")
        v3p05 = next(p for p in pdata["presets"] if p["design_id"] == "cv2_v3p_05")
        custom_params = dict(v3p05["params"])
        custom_params["v_anode_v"] = 550.0

        status, start_info = self._post_json(
            "/api/sim/start",
            {
                "preset": "cv2_v3p_05",
                "quick": True,
                "device": "cpu",
                "steps": 15,
                "diag_interval": 5,
                "params": custom_params,
            },
        )
        self.assertEqual(status, 200)
        self.assertEqual(start_info["solver_model"], "cft_hempt_27d")

        frames: list[dict[str, Any]] = []
        done_event: dict[str, Any] | None = None
        cur_event: str | None = None
        with urllib.request.urlopen(f"{self.base_url}{start_info['stream_url']}", timeout=45.0) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8").strip()
                if not line or line.startswith(":"):
                    continue
                if line.startswith("event:"):
                    cur_event = line.split(":", 1)[1].strip()
                elif line.startswith("data:"):
                    payload = json.loads(line.split(":", 1)[1].strip())
                    if cur_event == "frame":
                        frames.append(payload)
                    elif cur_event in ("done", "error"):
                        done_event = payload
                        break

        self.assertIsNotNone(done_event)
        self.assertEqual(done_event["status"], "completed")
        self.assertEqual(len(frames), 3)
        last = frames[-1]
        self.assertEqual(last["solver_model"], "cft_hempt_27d")
        self.assertGreater(last["phi_max"], 500.0)
        dom = last["domain"]
        expected_z_exit = (
            custom_params["l_stage1_mm"] + custom_params["l_stage2_mm"] + custom_params["l_stage3_mm"]
        )
        self.assertAlmostEqual(dom["z_exit_mm"], expected_z_exit, places=2)
        self.assertAlmostEqual(dom["z_max_mm"], expected_z_exit * (1.0 + 60.0 / 68.0), places=2)
        self.assertAlmostEqual(dom["r_max_mm"], 48.0, places=2)

    def test_07_diagnose_s2_084_populates_3d3v_modes(self) -> None:
        s2_084_path = REPO_ROOT / "out" / "cft_hempt_cleanv2_16d_w1_128" / "results" / "cv2_16d_s2_084.json"
        if not s2_084_path.is_file():
            self.skipTest("cv2_16d_s2_084.json not present on disk")
        status, rep = self._post_json(
            "/api/diagnose",
            {"path": "out/cft_hempt_cleanv2_16d_w1_128/results/cv2_16d_s2_084.json"},
        )
        self.assertEqual(status, 200)
        m3 = rep["metrics"]["modes_3d3v"]
        self.assertIsNotNone(m3)
        self.assertEqual(m3["dominant_spoke_mode"], 3)
        self.assertGreater(len(m3.get("late_w_modes_j", [])), 3)


class TestCLIIntegration(unittest.TestCase):
    """Verify CLI parser exposes diagnose and studio alongside existing commands."""

    def test_direct_package_imports(self) -> None:
        import cft_revival
        import graphic
        from graphic import cli as graphic_cli

        self.assertTrue(hasattr(graphic, "__version__"))
        self.assertTrue(hasattr(cft_revival, "pic2d"))
        self.assertTrue(callable(graphic_cli.build_parser))

    def test_cli_parser_commands(self) -> None:
        cli_path = MODERN_SRC / "graphic" / "cli.py"
        # Load cli module cleanly even if top-level graphic.__init__ needs Warp
        try:
            from graphic import cli as graphic_cli
        except ImportError:
            pkg = types.ModuleType("graphic")
            pkg.__version__ = "1.1.0"  # type: ignore[attr-defined]
            pkg.__path__ = [str(MODERN_SRC / "graphic")]  # type: ignore[attr-defined]
            sys.modules["graphic"] = pkg
            spec = importlib.util.spec_from_file_location("graphic.cli", cli_path)
            assert spec is not None and spec.loader is not None
            graphic_cli = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(graphic_cli)

        parser = graphic_cli.build_parser()
        args_diag = parser.parse_args(["diagnose", "some_run.json", "--json"])
        self.assertEqual(args_diag.command, "diagnose")
        self.assertEqual(args_diag.path, "some_run.json")
        self.assertTrue(args_diag.json)

        args_studio = parser.parse_args(["studio", "--host", "0.0.0.0", "--port", "9001"])
        self.assertEqual(args_studio.command, "studio")
        self.assertEqual(args_studio.host, "0.0.0.0")
        self.assertEqual(args_studio.port, 9001)

        # Ensure existing commands remain intact
        args_list = parser.parse_args(["list", "--json"])
        self.assertEqual(args_list.command, "list")


if __name__ == "__main__":
    unittest.main(verbosity=2)
