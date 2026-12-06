"""Shared strict-1:1 magnet frustum, magnetization vector, and B-field streamline helpers for Clean v2 figures."""
from __future__ import annotations

import numpy as np
from matplotlib.patches import Polygon


def draw_magnets_and_walls(
    ax,
    lay,
    params: dict,
    *,
    dark_bg: bool = False,
    mirror: bool = False,
    show_labels: bool = False,
    zorder_base: int = 5,
) -> None:
    """Overlay exact ceramic liner, anode, beveled/Halbach magnet frustums & magnetization arrows."""
    wp_z = [z * 1e3 for z, _ in lay.wall_profile_rz_m]
    wp_r = [r * 1e3 for _, r in lay.wall_profile_rz_m]
    tw = float(params["wall_thickness_mm"])
    is_al2o3 = float(params["wall_eps_r"]) >= 7.0
    signs = (-1.0, 1.0) if mirror else (1.0,)

    for s_m in signs:
        # Ceramic liner
        poly_pts = [(z, s_m * r) for z, r in zip(wp_z, wp_r)] + [
            (z, s_m * (r + tw)) for z, r in reversed(list(zip(wp_z, wp_r)))
        ]
        if dark_bg:
            fc = "#64748b" if not is_al2o3 else "#a16207"
            ec = "#f1f5f9"
            alpha_w = 0.85
        else:
            fc = "#e2e8f0" if not is_al2o3 else "#fef08a"
            ec = "#1e293b"
            alpha_w = 0.95
        ax.add_patch(Polygon(poly_pts, closed=True, facecolor=fc, edgecolor=ec, lw=0.85, alpha=alpha_w, zorder=zorder_base))
        ax.plot(wp_z, [s_m * r for r in wp_r], color="#f8fafc" if dark_bg else "#0f172a", lw=1.25, zorder=zorder_base + 1)

        # Anode at z = 0
        ax.plot([0.0, 0.0], [0.0, s_m * wp_r[0]], color="#ef4444", lw=2.6, solid_capstyle="butt", zorder=zorder_base + 2)

        # Magnet rings / beveled Halbach frustums + magnetization direction arrows
        for idx, ring in enumerate(lay.magnet_rings):
            z0, z1 = ring["z_a_m"] * 1e3, ring["z_b_m"] * 1e3
            ria = ring.get("r_in_a_m", ring["r_in_m"]) * 1e3
            rib = ring.get("r_in_b_m", ring["r_in_m"]) * 1e3
            roa = ring.get("r_out_a_m", ring["r_out_m"]) * 1e3
            rob = ring.get("r_out_b_m", ring["r_out_m"]) * 1e3
            b_rem = float(ring["b_rem_t"])
            is_pos = b_rem >= 0.0
            is_aux = idx >= 3
            if is_aux and abs(b_rem) < 0.05:
                continue

            if dark_bg:
                col = "#f97316" if is_aux else ("#ef4444" if is_pos else "#3b82f6")
                alpha_m = 0.32
                ec_m = "#fdba74" if is_aux else ("#fca5a5" if is_pos else "#93c5fd")
                lw_m = 0.95
                arrow_col = "#ffffff"
            else:
                col = "#f97316" if is_aux else ("#ef4444" if is_pos else "#3b82f6")
                alpha_m = 0.86
                ec_m = "#0f172a"
                lw_m = 0.85
                arrow_col = "#ffffff"

            pts = [(z0, s_m * ria), (z1, s_m * rib), (z1, s_m * rob), (z0, s_m * roa)]
            ax.add_patch(Polygon(pts, closed=True, facecolor=col, alpha=alpha_m, edgecolor=ec_m, lw=lw_m, zorder=zorder_base + 1))

            # Magnetization direction arrow inside frustum
            zc = 0.5 * (z0 + z1)
            rc = 0.25 * (ria + rib + roa + rob)
            tilt_deg = float(ring.get("tilt_deg", 0.0))
            tilt_rad = np.radians(tilt_deg)
            sgn = 1.0 if is_pos else -1.0
            w_ax = z1 - z0
            h_rad = 0.5 * ((roa - ria) + (rob - rib))
            half_len = 0.30 * (min(w_ax, h_rad) if abs(tilt_deg) > 1e-3 else w_ax)
            half_len = max(min(half_len, 0.42 * max(w_ax, h_rad)), 1.2)
            dz_a = sgn * np.cos(tilt_rad) * half_len
            dr_a = s_m * sgn * np.sin(tilt_rad) * half_len
            if w_ax > 1.8:
                ax.annotate(
                    "",
                    xy=(zc + dz_a, s_m * rc + dr_a),
                    xytext=(zc - dz_a, s_m * rc - dr_a),
                    arrowprops=dict(
                        arrowstyle="-|>",
                        color=arrow_col,
                        lw=1.1,
                        mutation_scale=7.5,
                        shrinkA=0,
                        shrinkB=0,
                    ),
                    zorder=zorder_base + 3,
                )
            if show_labels and s_m > 0 and w_ax > 3.5:
                lbl = "Aux" if is_aux else f"M{idx + 1}"
                ax.text(
                    zc, roa + 1.0 if not is_aux else rob + 0.9,
                    lbl, ha="center", va="bottom", fontsize=6.4, fontweight="bold",
                    color="#e2e8f0" if dark_bg else "#0f172a", zorder=zorder_base + 4,
                )


def draw_bfield_streamlines(
    ax,
    z_mm: np.ndarray,
    r_mm: np.ndarray,
    br: np.ndarray,
    bz: np.ndarray,
    *,
    color: str = "#0369a1",
    density: float = 1.05,
    linewidth: float = 0.72,
    arrowsize: float = 0.72,
    alpha: float = 0.82,
    zorder: int = 3,
) -> None:
    """Draw directional magnetic field lines with explicit arrowheads showing B = (B_z, B_r) direction."""
    # Ensure uniformly spaced coordinates for matplotlib streamplot (tolerates FP32/non-uniform z/r grids)
    z_arr = np.asarray(z_mm, dtype=np.float64)
    r_arr = np.asarray(r_mm, dtype=np.float64)
    z_u = np.linspace(z_arr[0], z_arr[-1], len(z_arr))
    r_u = np.linspace(r_arr[0], r_arr[-1], len(r_arr))
    if (
        np.max(np.abs(z_arr - z_u)) > 1e-6 * max(1.0, abs(z_arr[-1] - z_arr[0]))
        or np.max(np.abs(r_arr - r_u)) > 1e-6 * max(1.0, abs(r_arr[-1] - r_arr[0]))
    ):
        from scipy.interpolate import RegularGridInterpolator
        RR, ZZ = np.meshgrid(r_u, z_u, indexing="ij")
        pts = np.stack([RR.ravel(), ZZ.ravel()], axis=-1)
        bz_u = RegularGridInterpolator((r_arr, z_arr), np.asarray(bz, dtype=np.float64), bounds_error=False, fill_value=0.0)(pts).reshape(RR.shape)
        br_u = RegularGridInterpolator((r_arr, z_arr), np.asarray(br, dtype=np.float64), bounds_error=False, fill_value=0.0)(pts).reshape(RR.shape)
    else:
        bz_u, br_u = bz, br
    ax.streamplot(
        z_u,
        r_u,
        bz_u,
        br_u,
        color=color,
        density=density,
        linewidth=linewidth,
        arrowsize=arrowsize,
        arrowstyle="-|>",
        minlength=0.08,
        zorder=zorder,
    )
    # Set alpha on the just-added streamplot collections/patches
    for coll in ax.collections[-1:]:
        coll.set_alpha(alpha)
