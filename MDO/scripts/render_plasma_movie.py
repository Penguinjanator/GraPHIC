"""Render cinema-grade HD MP4 + looping GIF + interactive black-theme HTML viewer
from a GraPHIC 2D-rz kinetic plasma timelapse cube (.npz).

Usage:
    PYTHONPATH=modern/src:modern:MDO uv run --with matplotlib --with scipy \
        python MDO/scripts/render_plasma_movie.py \
        --npz out/movies/w00_d6219_movie.npz \
        --out-dir out/movies/renders \
        --fps 16
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from mpl_toolkits.axes_grid1 import make_axes_locatable
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT / "MDO", REPO_ROOT / "modern" / "src", REPO_ROOT / "modern"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from problems.cft_hempt import build_cft_hempt_magnetic_field, resolve_cft_hempt_layout  # noqa: E402
sys.path.insert(0, str(REPO_ROOT / "MDO" / "paper"))
from cleanv2_plot_helpers import draw_bfield_streamlines, draw_magnets_and_walls  # noqa: E402


def _mirror_rz(arr_2d: np.ndarray) -> np.ndarray:
    """Mirror an axisymmetric (Nr, Nz) field across r=0 to (-R..+R, Z) for full cross-section rendering."""
    return np.concatenate([arr_2d[::-1, :], arr_2d[1:, :]], axis=0)


def render_movie(npz_path: Path, out_dir: Path, *, fps: int = 16, dpi: int = 130) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    data = np.load(npz_path, allow_pickle=False)
    design_id = str(data["design_id"])
    params = json.loads(str(data["params_json"]))
    scalars: list[dict[str, Any]] = json.loads(str(data["scalars_json"]))
    layout = resolve_cft_hempt_layout(params)

    r_mm = np.asarray(data["r_m"], dtype=np.float64) * 1.0e3
    z_mm = np.asarray(data["z_m"], dtype=np.float64) * 1.0e3
    z_exit_mm = float(data["z_exit_m"]) * 1.0e3
    r_full = np.concatenate([-r_mm[::-1], r_mm[1:]])
    Z_g, R_g = np.meshgrid(z_mm, r_full)

    psi_full = _mirror_rz(np.asarray(data["psi"], dtype=np.float64))
    diel_full = _mirror_rz(np.asarray(data["dielectric_mask"], dtype=np.float64))
    phi_all = np.asarray(data["phi_v"], dtype=np.float32)
    ne_all = np.asarray(data["log10_ne"], dtype=np.float32)
    viz_all = np.asarray(data["v_iz_kms"], dtype=np.float32)

    n_frames = phi_all.shape[0]
    t_arr = np.array([s["t_us"] for s in scalars], dtype=np.float64)
    T_arr = np.array([s["thrust_mn"] for s in scalars], dtype=np.float64)
    Isp_arr = np.array([s["anode_isp_s"] for s in scalars], dtype=np.float64)
    Ib_arr = np.array([s["beam_current_a"] for s in scalars], dtype=np.float64)

    v_anode = float(params["v_anode_v"])
    mdot = float(params["mass_flow_sccm"])
    L_mm = float(params["l_stage1_mm"] + params["l_stage2_mm"] + params["l_stage3_mm"])
    mat_lbl = "Al2O3" if float(params["wall_eps_r"]) > 7.0 else "BN"

    phi_vmax = max(v_anode * 1.25, float(np.percentile(phi_all, 99.5)))
    phi_vmin = min(0.0, float(np.percentile(phi_all, 0.5)))
    ne_vmin, ne_vmax = 13.5, max(17.5, float(np.percentile(ne_all, 99.7)))
    viz_vmax = max(18.0, float(np.percentile(viz_all, 99.5)))

    # Magnetic flux contour levels (avoid 0)
    psi_pos = psi_full[psi_full > 0]
    psi_levels = np.geomspace(max(float(np.percentile(psi_pos, 15)), 1e-8), float(np.percentile(psi_pos, 96)), 9) if psi_pos.size > 0 else None

    wall_z = np.array([p[0] * 1e3 for p in layout.wall_profile_rz_m])
    wall_r = np.array([p[1] * 1e3 for p in layout.wall_profile_rz_m])

    frames_dir = out_dir / f"{design_id}_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    plt.style.use("dark_background")
    # 16:9 HD cinema canvas with 3 side-by-side 1:1 physical-scale (z, r) cross-sections
    # above a full-width live oscilloscope strip — ZERO aspect-ratio distortion.
    fig = plt.figure(figsize=(16.0, 8.8), facecolor="#000000")
    gs = GridSpec(
        2, 3,
        height_ratios=[2.15, 0.72],
        wspace=0.14,
        hspace=0.34,
        left=0.048,
        right=0.952,
        top=0.895,
        bottom=0.068,
    )
    ax_phi = fig.add_subplot(gs[0, 0])
    ax_ne = fig.add_subplot(gs[0, 1])
    ax_viz = fig.add_subplot(gs[0, 2])
    ax_osc = fig.add_subplot(gs[1, :])

    extent = [float(z_mm[0]), float(z_mm[-1]), float(r_full[0]), float(r_full[-1])]
    r_lim = min(34.0, float(r_mm[-1]))

    # Strict 1:1 physical mm-per-mm aspect ratio (aspect="equal") on EVERY spatial panel
    im_phi = ax_phi.imshow(_mirror_rz(phi_all[0]), origin="lower", extent=extent, aspect="equal", cmap="inferno", vmin=phi_vmin, vmax=phi_vmax, interpolation="bilinear")
    im_ne = ax_ne.imshow(_mirror_rz(ne_all[0]), origin="lower", extent=extent, aspect="equal", cmap="turbo", vmin=ne_vmin, vmax=ne_vmax, interpolation="bilinear")
    im_viz = ax_viz.imshow(_mirror_rz(viz_all[0]), origin="lower", extent=extent, aspect="equal", cmap="viridis", vmin=0.0, vmax=viz_vmax, interpolation="bilinear")

    panel_specs = [
        (ax_phi, im_phi, r"Potential $\phi$ [V]", r"(a) Potential $\phi(r,z,t)$", True),
        (ax_ne, im_ne, r"$\log_{10} n_e$ [$\mathrm{m}^{-3}$]", r"(b) Electron Density $\log_{10} n_e(r,z,t)$", False),
        (ax_viz, im_viz, r"Axial Ion Exhaust $v_{i,z}$ [km/s]", r"(c) Axial Ion Exhaust $v_{i,z}(r,z,t)$", False),
    ]
    for ax, im, cb_lbl, panel_lbl, show_ylabel in panel_specs:
        ax.set_facecolor("#000000")
        ax.set_xlim(float(z_mm[0]), float(z_mm[-1]))
        ax.set_ylim(-r_lim, r_lim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(panel_lbl, fontsize=10.0, fontweight="bold", color="#f8fafc", pad=7)
        ax.set_xlabel("Axial z [mm]", fontsize=8.8, color="#cbd5e1")
        if show_ylabel:
            ax.set_ylabel("Radial r [mm] (1:1 scale)", fontsize=8.8, color="#cbd5e1")
        else:
            ax.set_yticklabels([])
        _, br_mv, bz_mv = build_cft_hempt_magnetic_field(r_mm * 1.0e-3, z_mm * 1.0e-3, layout)
        draw_bfield_streamlines(ax, z_mm, r_mm, br_mv, bz_mv, color="#e2e8f0", density=0.72, linewidth=0.48, arrowsize=0.55, alpha=0.45, zorder=3)
        draw_bfield_streamlines(ax, z_mm, -r_mm[::-1], -br_mv[::-1, :], bz_mv[::-1, :], color="#e2e8f0", density=0.72, linewidth=0.48, arrowsize=0.55, alpha=0.45, zorder=3)
        draw_magnets_and_walls(ax, layout, params, dark_bg=True, mirror=True, zorder_base=5)
        ax.axvline(z_exit_mm, color="#38bdf8", ls="--", lw=0.85, alpha=0.70, zorder=4)
        ax.tick_params(labelsize=8.0, colors="#cbd5e1")
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("bottom", size="4.2%", pad=0.42)
        cb = fig.colorbar(im, cax=cax, orientation="horizontal")
        cb.set_label(cb_lbl, fontsize=8.3, color="#e2e8f0", labelpad=2)
        cb.ax.tick_params(labelsize=7.5, colors="#cbd5e1")

    # Oscilloscope panel
    ax_osc.set_facecolor("#06080d")
    ax_osc.plot(t_arr, T_arr, color="#22c55e", lw=1.6, alpha=0.35)
    line_T, = ax_osc.plot([], [], color="#4ade80", lw=2.2, label="Thrust T(t) [mN]")
    cursor = ax_osc.axvline(0.0, color="#facc15", lw=1.4, ls="-")
    ax_osc.set_xlim(0.0, float(t_arr[-1]))
    ax_osc.set_ylim(0.0, max(1.0, float(np.max(T_arr)) * 1.15))
    ax_osc.set_xlabel(r"Physical Time $t$ [$\mu$s]", fontsize=9, color="#cbd5e1")
    ax_osc.set_ylabel("Thrust [mN]", fontsize=9, color="#4ade80")
    ax_osc.tick_params(labelsize=8, colors="#cbd5e1")
    ax_osc.grid(True, color="#1e293b", lw=0.5, alpha=0.6)

    ax_osc2 = ax_osc.twinx()
    ax_osc2.plot(t_arr, Ib_arr * 1e3, color="#38bdf8", lw=1.2, alpha=0.30)
    line_Ib, = ax_osc2.plot([], [], color="#38bdf8", lw=1.7, label="Beam I_b(t) [mA]")
    ax_osc2.set_ylim(0.0, max(20.0, float(np.max(Ib_arr)) * 1e3 * 1.15))
    ax_osc2.set_ylabel("Beam Current [mA]", fontsize=9, color="#38bdf8")
    ax_osc2.tick_params(labelsize=8, colors="#38bdf8")

    title_txt = fig.suptitle("", fontsize=12.8, fontweight="bold", color="#ffffff", y=0.972)
    sub_txt = fig.text(0.5, 0.930, "", ha="center", va="center", fontsize=9.6, family="monospace", color="#93c5fd")

    print(f"[render] Rendering {n_frames} HD frames for {design_id}...", flush=True)
    for fi in range(n_frames):
        im_phi.set_data(_mirror_rz(phi_all[fi]))
        im_ne.set_data(_mirror_rz(ne_all[fi]))
        im_viz.set_data(_mirror_rz(viz_all[fi]))
        line_T.set_data(t_arr[: fi + 1], T_arr[: fi + 1])
        line_Ib.set_data(t_arr[: fi + 1], Ib_arr[: fi + 1] * 1e3)
        cursor.set_xdata([t_arr[fi], t_arr[fi]])
        sc = scalars[fi]
        title_txt.set_text(
            f"GraPHIC Unscaled 2D-rz Kinetic PIC-MCC/DSMC — {design_id} "
            f"(L={L_mm:.1f} mm, {mat_lbl}, {v_anode:.0f} V, {mdot:.1f} sccm Xe)"
        )
        sub_txt.set_text(
            f"t = {sc['t_us']:5.2f} us  |  T = {sc['thrust_mn']:5.2f} mN  |  "
            f"Isp = {sc['anode_isp_s']:6.1f} s  |  Ib = {sc['beam_current_a']*1e3:5.1f} mA  |  "
            f"phi = [{sc['phi_min_v']:.0f}, {sc['phi_max_v']:.0f}] V  |  N_e = {sc['ne_count']:,}"
        )
        fig.savefig(frames_dir / f"frame_{fi:04d}.png", dpi=dpi, facecolor="#000000")

    plt.close(fig)

    mp4_path = out_dir / f"{design_id}_hd.mp4"
    gif_path = out_dir / f"{design_id}_preview.gif"
    keyframe_path = out_dir / f"{design_id}_keyframe.png"

    # Copy peak-thrust frame as standalone preview PNG
    pk_i = int(np.argmax(T_arr))
    keyframe_path.write_bytes((frames_dir / f"frame_{pk_i:04d}.png").read_bytes())

    # Encode H.264 MP4 (even width/height for universal QuickTime/Chrome/Slack playback)
    subprocess.run(
        [
            "ffmpeg", "-y", "-framerate", str(fps),
            "-i", str(frames_dir / "frame_%04d.png"),
            "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart",
            str(mp4_path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    # Encode crisp palettegen GIF (960px wide, 12 fps)
    palette = frames_dir / "palette.png"
    subprocess.run(
        [
            "ffmpeg", "-y", "-framerate", str(fps),
            "-i", str(frames_dir / "frame_%04d.png"),
            "-vf", "fps=12,scale=960:-1:flags=lanczos,palettegen=stats_mode=diff",
            str(palette),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-framerate", str(fps),
            "-i", str(frames_dir / "frame_%04d.png"),
            "-i", str(palette),
            "-lavfi", "fps=12,scale=960:-1:flags=lanczos[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=3",
            str(gif_path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    # Clean up temporary PNG frames to save disk
    for f in frames_dir.glob("*.png"):
        f.unlink()
    frames_dir.rmdir()

    # Build pure-black interactive HTML viewer wrapper
    html_path = out_dir / f"{design_id}_viewer.html"
    html_content = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"/>
<title>GraPHIC 2D Kinetic Plasma Timelapse — {design_id}</title>
<style>
  html,body{{margin:0;padding:24px;background:#000000;color:#f1f5f9;font-family:-apple-system,BlinkMacSystemFont,sans-serif;}}
  .wrap{{max-width:1280px;margin:0 auto;}}
  h1{{font-size:18px;margin:0 0 8px;}}
  .meta{{font-family:ui-monospace,monospace;font-size:12px;color:#93c5fd;margin-bottom:14px;}}
  video{{width:100%;border-radius:10px;border:1px solid #1e293b;background:#000;}}
  .bar{{display:flex;gap:12px;align-items:center;margin-top:12px;font-family:ui-monospace,monospace;font-size:12px;color:#cbd5e1;}}
  button{{background:#1e293b;color:#fff;border:1px solid #334155;border-radius:6px;padding:6px 12px;cursor:pointer;}}
  button:hover{{background:#334155;}}
</style></head><body><div class="wrap">
  <h1>GraPHIC 2D-rz Unscaled Kinetic PIC-MCC/DSMC Timelapse — {design_id}</h1>
  <div class="meta">L = {L_mm:.1f} mm · {mat_lbl} · V_a = {v_anode:.0f} V · mdot = {mdot:.1f} sccm Xe · {n_frames} frames (0 -> {t_arr[-1]:.2f} us) · Peak T = {float(np.max(T_arr)):.2f} mN</div>
  <video id="vid" src="{mp4_path.name}" controls loop autoplay muted playsinline></video>
  <div class="bar">
    <button onclick="vid.playbackRate=0.25">0.25x</button>
    <button onclick="vid.playbackRate=0.5">0.5x</button>
    <button onclick="vid.playbackRate=1.0">1.0x</button>
    <button onclick="vid.playbackRate=2.0">2.0x</button>
    <span id="spd">Speed: 1.0x</span>
  </div>
</div><script>
  const vid = document.getElementById('vid');
  vid.onratechange = () => document.getElementById('spd').textContent = 'Speed: ' + vid.playbackRate + 'x';
</script></body></html>"""
    html_path.write_text(html_content, encoding="utf-8")

    print(
        f"[render] DONE {design_id}: MP4={mp4_path.stat().st_size/1e6:.2f} MB, "
        f"GIF={gif_path.stat().st_size/1e6:.2f} MB, HTML={html_path.name}",
        flush=True,
    )
    return {
        "mp4": str(mp4_path),
        "gif": str(gif_path),
        "keyframe": str(keyframe_path),
        "html": str(html_path),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True, help="Path to *_movie.npz cube")
    ap.add_argument("--out-dir", default="out/movies/renders")
    ap.add_argument("--fps", type=int, default=16)
    ap.add_argument("--dpi", type=int, default=130)
    args = ap.parse_args()
    render_movie(Path(args.npz), Path(args.out_dir), fps=args.fps, dpi=args.dpi)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
