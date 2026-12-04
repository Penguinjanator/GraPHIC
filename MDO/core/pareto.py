"""Constrained Pareto dominance, NSGA-II non-dominated sorting, crowding distance, and hypervolume."""

from __future__ import annotations

import numpy as np


def _dominates_constrained(
    obj_a: np.ndarray,
    cv_a: float,
    obj_b: np.ndarray,
    cv_b: float,
) -> bool:
    """Deb's feasibility-first constrained dominance (minimization convention)."""
    if cv_a <= 0.0 and cv_b > 0.0:
        return True
    if cv_a > 0.0 and cv_b <= 0.0:
        return False
    if cv_a > 0.0 and cv_b > 0.0:
        return cv_a < cv_b
    return bool(np.all(obj_a <= obj_b) and np.any(obj_a < obj_b))


def fast_non_dominated_sort(
    objectives_min: np.ndarray,
    constraint_violations: np.ndarray | None = None,
) -> list[list[int]]:
    """Return Pareto fronts ``[F_0, F_1, ...]`` (indices into rows of ``objectives_min``).

    Vectorized NumPy implementation of Deb's feasibility-first constrained
    non-dominated sort (exact equivalence to pairwise ``_dominates_constrained``).
    """
    obj = np.asarray(objectives_min, dtype=np.float64)
    n = int(obj.shape[0])
    if n == 0:
        return []
    cvs = (
        np.zeros(n, dtype=np.float64)
        if constraint_violations is None
        else np.asarray(constraint_violations, dtype=np.float64)
    )

    feas_idx = np.flatnonzero(cvs <= 0.0)
    infeas_idx = np.flatnonzero(cvs > 0.0)

    fronts: list[list[int]] = []

    # 1) Feasible points strictly dominate all infeasible points; sort them first.
    nf = int(feas_idx.size)
    if nf == 1:
        fronts.append([int(feas_idx[0])])
    elif nf > 1:
        f_obj = obj[feas_idx]
        # Compute domination counts and dominated lists in vectorized row chunks
        # to bound peak memory even for large N (e.g., 2,560–20,000 designs).
        chunk = 256
        dom_counts = np.zeros(nf, dtype=np.int64)
        dominated_rows: list[np.ndarray] = [np.empty(0, dtype=np.int32)] * nf

        for start in range(0, nf, chunk):
            end = min(start + chunk, nf)
            blk = f_obj[start:end]  # (B, M)
            # blk[i] dominates f_obj[j] iff all(blk[i] <= f_obj[j]) and any(blk[i] < f_obj[j])
            le = np.all(blk[:, None, :] <= f_obj[None, :, :], axis=2)
            lt = np.any(blk[:, None, :] < f_obj[None, :, :], axis=2)
            dom = le & lt  # (B, nf)
            dom_counts += dom.sum(axis=0, dtype=np.int64)
            for bi in range(end - start):
                dominated_rows[start + bi] = np.flatnonzero(dom[bi]).astype(np.int32, copy=False)

        cur = np.flatnonzero(dom_counts == 0)
        while cur.size > 0:
            fronts.append([int(feas_idx[i]) for i in cur.tolist()])
            next_list: list[int] = []
            for p in cur.tolist():
                qs = dominated_rows[p]
                if qs.size == 0:
                    continue
                dom_counts[qs] -= 1
                zero_mask = dom_counts[qs] == 0
                if np.any(zero_mask):
                    next_list.extend(qs[zero_mask].tolist())
            cur = np.asarray(sorted(next_list), dtype=np.int64) if next_list else np.empty(0, dtype=np.int64)

    # 2) Infeasible points are strictly weak-ordered by ascending constraint violation.
    if infeas_idx.size > 0:
        infeas_cvs = cvs[infeas_idx]
        order = np.argsort(infeas_cvs, kind="mergesort")
        sorted_idx = infeas_idx[order]
        sorted_cvs = infeas_cvs[order]
        # Group exact-tie CV values into the same front
        splits = np.flatnonzero(sorted_cvs[1:] != sorted_cvs[:-1]) + 1
        groups = np.split(sorted_idx, splits)
        for grp in groups:
            fronts.append([int(i) for i in grp.tolist()])

    return fronts


def pareto_front_indices(
    objectives_min: np.ndarray,
    constraint_violations: np.ndarray | None = None,
) -> list[int]:
    """Return indices of the rank-0 constrained non-dominated Pareto front."""
    fronts = fast_non_dominated_sort(objectives_min, constraint_violations)
    return fronts[0] if fronts else []


def crowding_distance(objectives_min: np.ndarray, front: list[int]) -> np.ndarray:
    """Compute NSGA-II crowding distance for one Pareto front."""
    k = len(front)
    if k == 0:
        return np.zeros(0, dtype=np.float64)
    if k <= 2:
        return np.full(k, np.inf, dtype=np.float64)

    sub = objectives_min[front]
    m = sub.shape[1]
    dist = np.zeros(k, dtype=np.float64)
    for obj_idx in range(m):
        order = np.argsort(sub[:, obj_idx])
        dist[order[0]] = np.inf
        dist[order[-1]] = np.inf
        span = float(sub[order[-1], obj_idx] - sub[order[0], obj_idx])
        if span <= 1.0e-12:
            continue
        for pos in range(1, k - 1):
            dist[order[pos]] += (sub[order[pos + 1], obj_idx] - sub[order[pos - 1], obj_idx]) / span
    return dist


def hypervolume_mc(
    objectives_min: np.ndarray,
    ref_point_min: np.ndarray,
    *,
    constraint_violations: np.ndarray | None = None,
    n_samples: int = 20000,
    seed: int = 42,
) -> float:
    """Estimate dominated hypervolume (minimization convention) via Monte Carlo sampling.

    Filters to feasible points strictly dominating ``ref_point_min`` in every objective.
    """
    pts = np.asarray(objectives_min, dtype=np.float64)
    ref = np.asarray(ref_point_min, dtype=np.float64)
    if pts.size == 0:
        return 0.0
    if constraint_violations is not None:
        feas = np.asarray(constraint_violations, dtype=np.float64) <= 0.0
        pts = pts[feas]
    if pts.shape[0] == 0:
        return 0.0

    valid = np.all(pts < ref[None, :], axis=1)
    pts = pts[valid]
    if pts.shape[0] == 0:
        return 0.0

    ideal = np.min(pts, axis=0)
    box_vol = float(np.prod(np.maximum(ref - ideal, 0.0)))
    if box_vol <= 0.0:
        return 0.0

    # Keep only non-dominated points for fast membership check
    nd = pareto_front_indices(pts)
    nd_pts = pts[nd]

    rng = np.random.default_rng(seed)
    samples = rng.uniform(ideal, ref, size=(n_samples, ref.shape[0]))
    # Sample s is dominated if exists p in nd_pts with all(p <= s)
    chunk = 2048
    dominated = 0
    for start in range(0, n_samples, chunk):
        s_blk = samples[start : start + chunk]  # (C, M)
        dom = np.any(np.all(nd_pts[None, :, :] <= s_blk[:, None, :], axis=-1), axis=1)
        dominated += int(np.sum(dom))
    return float(box_vol * (dominated / float(n_samples)))
