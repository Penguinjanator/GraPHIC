"""PIC scheduling in physical units, shared by preview and dispatch."""

from __future__ import annotations

from collections.abc import Mapping
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from math import ceil
from typing import Any


def _number(value: Any, name: str) -> Fraction:
    try:
        x = Decimal(str(value))
    except InvalidOperation:
        raise ValueError(f"{name} must be numeric") from None
    if not x.is_finite() or x <= 0 or not -18 <= x.adjusted() <= 18:
        raise ValueError(f"{name} must be finite, positive and in range")
    return Fraction(x)


def integer(value: Any, name: str) -> int:
    x = _number(value, name)
    if x.denominator != 1:
        raise ValueError(f"{name} must be a whole number")
    return int(x)


def rate_key(plan: Mapping[str, Any]) -> tuple:
    device = plan["device"]
    return (plan["solver_model"], device, plan["gpu"] if device == "vertex" else "", plan["quick"])


def plan_run(payload: Mapping[str, Any], rates: dict) -> dict[str, Any]:
    preset = str(payload.get("preset") or ("cft_hempt" if payload.get("params") else "spt100"))
    solver = "spt100" if preset.lower() == "spt100" else "cft_hempt_27d"
    device = str(payload.get("device", "cpu")).lower()
    if device not in ("cpu", "cuda", "vertex", "tunnel"):
        raise ValueError("Unknown PIC device")
    gpu = str(payload.get("gpu", "a100"))
    if gpu not in ("a100", "h100"):
        raise ValueError("Select an A100 or H100")
    quick = bool(payload.get("quick", True))
    if device != "cpu" and solver == "cft_hempt_27d":
        quick = False  # CUDA uses the 48 × 64 grid and spatial neutrals.
    if "dt_s" in payload and "dt_ps" in payload:
        raise ValueError("Specify only one timestep unit")
    dt = (
        _number(payload["dt_s"], "Δt (s)") * 10**12
        if "dt_s" in payload
        else _number(payload["dt_ps"], "Δt (ps)")
        if "dt_ps" in payload
        else None
    )
    if "duration_us" in payload:
        if dt is None or "steps" in payload:
            raise ValueError("Duration requires Δt and replaces steps")
        duration = _number(payload["duration_us"], "Duration (µs)")
        # Exact decimal arithmetic avoids adding a phantom step at integer boundaries.
        steps = ceil(duration * 10**6 / dt)
    else:
        steps = integer(payload.get("steps", 60 if quick else 400), "Steps")
        duration = steps * dt / 10**6 if dt else None
    if steps > 2**31 - 1:
        raise ValueError("Step count exceeds the 32-bit solver counter")
    interval = min(
        steps,
        integer(payload.get("diag_interval", max(5, min(500, steps // 10))), "Frame interval"),
    )
    plan = {"preset": preset, "solver_model": solver, "device": device, "gpu": gpu, "quick": quick}
    measured = rates.get(rate_key(plan))
    # First-run planning only. Short Studio CPU runs and the warm portion of a 2k-step
    # CFT A100 smoke (8 ps, 100 steps/frame) are starting points, not hardware guarantees.
    cpu_rate = (144 if quick else 120) if solver == "spt100" else (408 if quick else 152)
    reference = cpu_rate if device == "cpu" else 135
    rate = measured or reference
    # One cold CFT Spot run took ~150 s to provision, ~160 s to compile, and
    # ~66 s to compile the resampling kernels at the first 2,000-step boundary.
    # Keep these allowances separate from measured solver throughput.
    cold_cft = device == "vertex" and solver == "cft_hempt_27d" and gpu == "a100"
    startup_s = (160 + (66 if steps >= 2000 else 0)) if cold_cft else 0
    provisioning_s = 150 if cold_cft else 0
    return dict(
        **plan,
        startup_s=startup_s,
        provisioning_s=provisioning_s,
        estimated_wall_s=steps / rate + startup_s + provisioning_s,
        steps=steps,
        diag_interval=interval,
        dt_ps=float(dt) if dt else None,
        duration_us=float(duration) if duration else None,
        actual_us=float(steps * dt / 10**6) if dt else None,
        estimated_s=steps / rate,
        estimated_steps_per_s=rate,
        estimate_source="recent run" if measured else "rough reference",
        cpu_limit_exceeded=device == "cpu" and steps > 10000,
    )
