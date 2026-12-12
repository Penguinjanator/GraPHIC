"""Check a non-editable GraPHIC install from an empty working directory.

Run with the wheel environment's Python using `python -I modern/scripts/smoke_wheel.py`.
Add `--twin` after installing the Studio extra and running `graphic models download`.
The checks use CPU PIC and loopback HTTP only. No weights are downloaded.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sysconfig
import tempfile
import threading
from importlib.metadata import distribution
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener


def check_cli(version: str, spec_dir: Path) -> None:
    executable = Path(sysconfig.get_path("scripts")) / (
        "graphic.exe" if os.name == "nt" else "graphic"
    )

    def cli(*args: str) -> str:
        return subprocess.check_output([str(executable), *args], text=True, timeout=120)

    info = json.loads(cli("info", "--json"))
    assert info["graphic_version"] == version
    assert info["xenon_xs_verified"] and Path(info["spec_dir"]).samefile(spec_dir)
    assert "tile_smem_2d_kernels.cu" in info["bundled_cuda_sources"]
    assert "git-optics" in json.loads(cli("list", "--json"))
    assert "download" in cli("models", "--help")
    assert "--model-dir" in cli("studio", "--help")
    cli(
        "run",
        "git-optics",
        "--quick",
        "--device",
        "cpu",
        "--steps",
        "8",
        "--output-json",
        "run.json",
    )
    run = json.loads(Path("run.json").read_text(encoding="utf-8"))
    assert run["device"] == "cpu" and run["total_steps"] == 8
    print(f"graphic-pic {version} CLI, bundled resources and CPU ion optics passed")


def check_studio(twin: bool) -> None:
    from cft_revival.studio import create_studio_server

    # Avoid loading a user's models implicitly during a base-package test.
    model_dir = None if twin else Path.cwd() / "no-models"
    server = create_studio_server(port=0, model_dir=model_dir)
    client = build_opener(ProxyHandler({}))

    def get(path: str, payload: dict | None = None) -> bytes:
        url = f"http://127.0.0.1:{server.server_port}{path}"
        data = json.dumps(payload).encode() if payload is not None else None
        request = Request(url, data=data, headers={"Content-Type": "application/json"})
        with client.open(request, timeout=120) as response:
            return response.read()

    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        html = get("/")
        assert b'id="paneValidation"' in html and b'data-mode="compare"' in html
        assert json.loads(get("/api/health"))["status"] == "ok"
        preset = "cv2_v3p_05"
        settings = {
            "preset": preset,
            "device": "cpu",
            "quick": True,
            "params": {"v_anode_v": 409.0},
            "duration_us": 0.00048,
            "dt_ps": 8,
        }
        assert json.loads(get("/api/sim/plan", settings))["steps"] == 60
        job = json.loads(get("/api/sim/start", settings))
        stream = get(job["stream_url"])
        assert b"event: done" in stream, stream[-500:]
        report = json.loads(get("/api/validation?job_id=" + job["job_id"]))
        assert report["status"] == "completed" and report["params"]["v_anode_v"] == 409.0
        assert report["trajectory"] and not report["gate"]["steady"] and not report["episode"]
        assert not report["can_score"] and report["snapshot_source"] == "Last PIC frame"
        assert {"thrust_mn", "anode_current_a", "phi_p85_v"} <= report["snapshot"].keys()
        assert all(row["pct"] is None for row in report["rows"].values())
        print("Studio UI, 60-step CFT/HEMPT CPU run and validation history passed")
        if twin:
            frozen = report["twin"]
            assert frozen.get("n_members") == 5, report["warning"]
            assert frozen["params"] == report["params"]
            assert math.isfinite(frozen["predictions"]["thrust_mn"])
            assert 0 <= frozen["predictions"]["p_stable"] <= 1
            assert {"phi_v", "log10_ne"} <= report["maps"].keys()
            print("Five AI Twin members, stability classifier and field comparisons passed")
    finally:
        server.shutdown()
        server.server_close()
        worker.join()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--twin", action="store_true", help="Require real, preinstalled AI Twin weights."
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O to enable assertions.")
    os.environ.pop("PYTHONPATH", None)
    previous = Path.cwd()
    with tempfile.TemporaryDirectory() as directory:
        os.environ["GRAPHIC_STUDIO_DATA"] = str(Path(directory) / "history")
        os.chdir(directory)
        try:
            import graphic

            package = distribution("graphic-pic")
            installed = package.locate_file("graphic/__init__.py")
            assert installed.is_file() and installed.samefile(graphic.__file__), (
                "Install a wheel in a clean venv."
            )
            assert graphic.__version__ == package.version
            check_cli(package.version, Path(package.locate_file("cft_revival/pic2d/spec_data")))
            check_studio(args.twin)
        finally:
            os.chdir(previous)


if __name__ == "__main__":
    main()
