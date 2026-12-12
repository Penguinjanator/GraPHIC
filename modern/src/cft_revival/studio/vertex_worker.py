"""Run the same Studio PIC worker on Vertex and publish bounded GCS snapshots."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from .server import _run_pic_job_worker, _SimJob


class VertexJob(_SimJob):
    def __init__(self, directory: Path, request: dict):
        super().__init__(
            job_id=request["job_id"],
            preset=request["preset"],
            device="cuda",
            total_steps=request["steps"],
            diag_interval=request["diag_interval"],
            quick=request["quick"],
            params=request["params"],
            ring_capacity=1,
            dt_ps=request.get("dt_ps"),
        )
        self.path = directory / "latest.json"
        self.next_write = 0.0

    def snapshot(self):
        frame = self._ring[-1][1] if self._ring else None
        raw = json.dumps(
            {"status": self.status, "error": self.error, "frame": frame}, allow_nan=False
        )
        for attempt in range(3):
            try:
                self.path.write_text(raw)
                return
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(1)

    def publish_frame(self, frame):
        super().publish_frame(frame)
        if time.monotonic() >= self.next_write:
            self.snapshot()
            self.next_write = time.monotonic() + 2


if __name__ == "__main__":
    job = VertexJob(Path(sys.argv[1]), json.loads(Path("request.json").read_text()))
    _run_pic_job_worker(job)
    job.snapshot()
    if job.error:
        raise SystemExit(job.error)
