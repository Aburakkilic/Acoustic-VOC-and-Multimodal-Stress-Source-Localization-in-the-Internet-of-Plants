"""Agent-plant placement baselines for the greedy-QR comparison.

Is the greedy QR placement actually better than something naive? This module
generates baseline placements under *identical* constraints, and a sigma sweep
for the kernel width the QR method depends on.

Strategies
----------
``qr``              The proposed method: column-pivoted QR on the Gaussian
                    sensitivity matrix. Included here so every strategy is
                    produced by one code path with one set of constraints.
``random``          Uniformly random ordering of valid candidates. Run over
                    many seeds so the comparison is against a distribution,
                    not one lucky or unlucky draw.
``uniform``         Uniform-grid subsampling: a lattice spanning the field,
                    each lattice point snapped to its nearest available valid
                    candidate.
``farthest_first``  Greedy max-min (farthest-point) traversal. The strongest
                    purely geometric competitor, and the fairest test of
                    whether the sensitivity-matrix machinery earns its keep.

Fairness
--------
Every strategy uses the same candidate set, the same source-exclusion radius,
and the same minimum-separation constraint as the QR selection. Any
difference in the results is therefore attributable to the ranking criterion
alone. All strategies are also hierarchical (the top-N selection is a prefix of
the full ordering), matching the QR method's stated property, so a single
ordering serves every N.

Output matches the schema of `agent_plant_selection.json`, so the evaluation
code can load these without modification.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
DATASET_DIR = SCRIPT_DIR.parent / "dataset"
def _resolve_figures_dir(script_dir):
    """Locate the figures directory.

    In this repository `figures/` is a sibling of `code/` and holds
    `agent_plant_selection.json`. One level higher is also accepted, for
    checkouts nested inside a larger project. Prefer whichever candidate
    actually holds the agent selection; fall back to the first that exists.
    """
    from pathlib import Path
    candidates = [Path(script_dir).parent / "figures",
                  Path(script_dir).parent.parent / "figures"]
    for c in candidates:
        if (c / "agent_plant_selection.json").exists():
            return c
    for c in candidates:
        if c.exists():
            return c
    return candidates[0]


FIGURES_DIR = _resolve_figures_dir(SCRIPT_DIR)

NS = [1, 2, 5, 10, 20, 50]
DEFAULT_SIGMAS = [0.5, 1.0, 2.0, 4.0, 8.0]
DEFAULT_N_RANDOM_SEEDS = 20


def wind_conditions_from_metadata(csv_path):
    """Unique wind vectors in the scenario matrix, for the VOC sensitivity."""
    import pandas as pd
    md = pd.read_csv(csv_path)
    w = md[["wind_dir_x", "wind_dir_y", "wind_speed"]].to_numpy(dtype=float)
    vecs = np.unique(np.round(w[:, :2] * w[:, 2:3], 9), axis=0)
    return [v for v in vecs if np.linalg.norm(v) > 1e-3]


def load_qr_module():
    """Import `2-QR Factorization.py` (not a valid module identifier)."""
    path = SCRIPT_DIR / "2-QR Factorization.py"
    spec = importlib.util.spec_from_file_location("qr_selection", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["qr_selection"] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Orderings. Each returns local indices into `cand`, in selection order,
# already respecting `min_sep`.
# ---------------------------------------------------------------------------

def _walk_with_min_separation(order, cand, min_sep, max_select):
    """Accept candidates in `order`, skipping any within `min_sep` of a pick."""
    selected, sel_pos = [], np.empty((0, 2))
    for idx in order:
        if len(selected) >= max_select:
            break
        p = cand[idx]
        if len(sel_pos) and np.any(np.linalg.norm(sel_pos - p, axis=1) < min_sep):
            continue
        selected.append(int(idx))
        sel_pos = np.vstack([sel_pos, p])
    return selected


def order_random(cand, min_sep, max_select, seed):
    rng = np.random.default_rng(seed)
    return _walk_with_min_separation(rng.permutation(len(cand)), cand,
                                     min_sep, max_select)


def order_farthest_first(cand, min_sep, max_select, seed=0):
    """Greedy max-min: repeatedly take the candidate farthest from all picks.

    Seeded only through the choice of first pick, which is taken as the
    candidate nearest the centroid so the ordering is deterministic by default.
    The min-separation constraint is redundant here (max-min already spreads
    points) but is applied anyway so every strategy is constrained identically.
    """
    n = len(cand)
    if n == 0:
        return []
    start = int(np.argmin(np.linalg.norm(cand - cand.mean(axis=0), axis=1))) \
        if seed == 0 else int(np.random.default_rng(seed).integers(n))

    selected = [start]
    # d[i] = distance from candidate i to the nearest selected point.
    d = np.linalg.norm(cand - cand[start], axis=1)
    while len(selected) < min(max_select, n):
        d_masked = d.copy()
        d_masked[selected] = -np.inf
        if min_sep > 0:
            d_masked[d < min_sep] = -np.inf     # violates separation
        nxt = int(np.argmax(d_masked))
        if not np.isfinite(d_masked[nxt]) or d_masked[nxt] <= 0:
            break                                # nothing admissible left
        selected.append(nxt)
        d = np.minimum(d, np.linalg.norm(cand - cand[nxt], axis=1))
    return selected


def _lattice(n_target, x_range, y_range):
    """Lattice of at least `n_target` points, aspect-matched to the box."""
    x0, x1 = x_range
    y0, y1 = y_range
    w, h = max(x1 - x0, 1e-9), max(y1 - y0, 1e-9)
    n_x = max(1, int(np.ceil(np.sqrt(n_target * w / h))))
    n_y = max(1, int(np.ceil(n_target / n_x)))
    xs = np.linspace(x0, x1, n_x) if n_x > 1 else np.array([(x0 + x1) / 2])
    ys = np.linspace(y0, y1, n_y) if n_y > 1 else np.array([(y0 + y1) / 2])
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    return np.column_stack([xx.ravel(), yy.ravel()])


def order_uniform(cand, min_sep, max_select):
    """Uniform-grid subsampling, snapped to the nearest valid candidate.

    The lattice is traversed in farthest-first order rather than raster order.
    Raster order would make the top-N prefix a band across one edge of the
    field rather than a spread-out subset, which would be an unfairly weak
    baseline; this keeps every prefix uniformly distributed.
    """
    if len(cand) == 0:
        return []
    x_range = (cand[:, 0].min(), cand[:, 0].max())
    y_range = (cand[:, 1].min(), cand[:, 1].max())
    lat = _lattice(max_select, x_range, y_range)

    # Farthest-first traversal of the lattice itself.
    lat_order = [int(np.argmin(np.linalg.norm(lat - lat.mean(axis=0), axis=1)))]
    dl = np.linalg.norm(lat - lat[lat_order[0]], axis=1)
    while len(lat_order) < len(lat):
        dm = dl.copy()
        dm[lat_order] = -np.inf
        nxt = int(np.argmax(dm))
        lat_order.append(nxt)
        dl = np.minimum(dl, np.linalg.norm(lat - lat[nxt], axis=1))

    selected, sel_pos, used = [], np.empty((0, 2)), set()
    for li in lat_order:
        if len(selected) >= max_select:
            break
        d = np.linalg.norm(cand - lat[li], axis=1)
        for ci in np.argsort(d):                 # nearest admissible candidate
            ci = int(ci)
            if ci in used:
                continue
            p = cand[ci]
            if len(sel_pos) and np.any(
                    np.linalg.norm(sel_pos - p, axis=1) < min_sep):
                continue
            selected.append(ci)
            used.add(ci)
            sel_pos = np.vstack([sel_pos, p])
            break
    return selected


def order_qr(qr_mod, cand, min_sep, max_select, sigma, resolution,
             all_candidates):
    """The greedy-QR ordering, at a given kernel width."""
    grid = qr_mod.build_source_grid(all_candidates, resolution)
    S = qr_mod.build_sensitivity_matrix(cand, grid, sigma)
    piv = qr_mod.greedy_qr_pivots(S)
    return _walk_with_min_separation(piv, cand, min_sep, max_select)


# ---------------------------------------------------------------------------
# Channel-informed placement
# ---------------------------------------------------------------------------
# The proposed method deliberately uses a generic Gaussian kernel so placement
# depends only on field geometry, avoiding any data dependency between
# placement and evaluation. The variants here test placement informed by
# acoustic/VOC channel structure.
#
# The variants below replace the Gaussian kernel with the actual propagation
# physics, while keeping everything else identical. Note they use the forward
# *models* (the SPL decay law, the advection-diffusion Green's function), not
# measurements from the evaluation scenarios, so the no-data-dependency
# property is preserved: this is prior physical knowledge, not test-set
# information.

SPL_REF, SPL_REF_DIST, SPL_ATTEN = 65.0, 0.1, 1.6
PLANT_R = 0.05


def _segment_circle_blocked(A, B, centers, radius=PLANT_R, chunk=4_000):
    """Vectorized 2D segment-vs-circle occlusion test.

    Both source and receiver sit at the plant apex (z = 1.0 m), which is
    exactly the cylinder top, so the 3D ray-cylinder test in the simulator
    collapses to a 2D segment-circle intersection. That makes the full
    candidate x source occlusion matrix tractable.

    A, B : (M, 2) segment endpoints. Returns (M,) bool.

    Chunked over segments: the intermediate (chunk, n_cylinders, 2) array is
    the memory bottleneck, so the chunk size is kept small deliberately.
    """
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    C = np.asarray(centers, dtype=np.float64)
    M = len(A)
    out = np.zeros(M, dtype=bool)

    for lo in range(0, M, chunk):
        hi = min(lo + chunk, M)
        a0, b0 = A[lo:hi], B[lo:hi]
        d = b0 - a0                                    # (m, 2)
        f = a0[:, None, :] - C[None, :, :]             # (m, K, 2)
        aa = (d * d).sum(1)[:, None]                   # (m, 1)
        bb = 2.0 * (f * d[:, None, :]).sum(-1)         # (m, K)
        cc = (f * f).sum(-1) - radius ** 2             # (m, K)
        disc = bb * bb - 4.0 * aa * cc
        hit = disc > 0
        if not hit.any():
            continue
        sq = np.sqrt(np.where(hit, disc, 0.0))
        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = (-bb - sq) / (2.0 * aa)
            t2 = (-bb + sq) / (2.0 * aa)
        t_lo = np.maximum(0.0, np.minimum(t1, t2))
        t_hi = np.minimum(1.0, np.maximum(t1, t2))
        # Ignore the cylinders at the two endpoints themselves.
        near_a = (f * f).sum(-1) <= (radius * 3) ** 2
        fb = b0[:, None, :] - C[None, :, :]
        near_b = (fb * fb).sum(-1) <= (radius * 3) ** 2
        blocked = hit & (t_lo < t_hi) & ~near_a & ~near_b
        out[lo:hi] = blocked.any(axis=1)
    return out


def sensitivity_acoustic(cand, grid, plants, use_blocking=True):
    """S[i, j] = acoustic pressure amplitude at candidate i from source j.

    Amplitude rather than dB, so the matrix is linear in the physical quantity
    that QR's rank-revealing pivoting reasons about. Occluded paths are set to
    zero, which is what actually distinguishes this from a distance kernel:
    the line-of-sight structure imposed by the canopy.
    """
    d = np.linalg.norm(cand[:, None, :] - grid[None, :, :], axis=2)
    d = np.maximum(d, SPL_REF_DIST)
    spl = SPL_REF - 20.0 * np.log10(d / SPL_REF_DIST) - SPL_ATTEN * (d - SPL_REF_DIST)
    S = 10.0 ** (spl / 20.0)

    if use_blocking:
        n_c, n_g = len(cand), len(grid)
        A = np.repeat(cand, n_g, axis=0)
        B = np.tile(grid, (n_c, 1))
        blocked = _segment_circle_blocked(A, B, plants).reshape(n_c, n_g)
        S = np.where(blocked, 0.0, S)
    return S


def sensitivity_voc(cand, grid, winds, D=0.1, r_floor=0.05):
    """S[i, j] = VOC concentration at candidate i from source j.

    Steady-state 2D advection-diffusion Green's function, averaged over the
    wind conditions in the scenario matrix so no single wind direction is
    privileged. This encodes the narrow, directional plume structure that a
    Gaussian kernel cannot represent.
    """
    from scipy.special import kv
    diff = cand[:, None, :] - grid[None, :, :]
    r = np.sqrt((diff ** 2).sum(-1) + r_floor ** 2)
    acc = np.zeros_like(r)
    n = 0
    for w in winds:
        u = np.asarray(w, dtype=np.float64).ravel()[:2]
        mag = float(np.linalg.norm(u))
        if mag < 1e-3:
            continue
        a = mag / (2.0 * D)
        d_par = (diff * (u / mag)[None, None, :]).sum(-1)
        log_c = a * d_par + np.log(kv(0, a * r) + 1e-300)
        log_c -= log_c.max()
        acc += np.exp(log_c)
        n += 1
    return acc / max(n, 1)


def order_channel(qr_mod, cand, min_sep, max_select, S):
    """QR pivoting on a channel-derived sensitivity matrix."""
    piv = qr_mod.greedy_qr_pivots(S)
    return _walk_with_min_separation(piv, cand, min_sep, max_select)


# ---------------------------------------------------------------------------

def selections_payload(local_order, valid_global_idx, all_candidates, meta):
    """Build the agent_plant_selection.json-compatible record."""
    sel = {}
    for N in NS:
        local = local_order[:N]
        gidx = (valid_global_idx[np.asarray(local, dtype=int)]
                if len(local) else np.array([], dtype=int))
        pos = all_candidates[gidx] if len(gidx) else np.zeros((0, 2))
        sel[str(N)] = {
            "indices": [int(i) for i in gidx],
            "positions": [[float(x), float(y)] for x, y in pos],
            "truncated": bool(len(local) < N),
        }
    return {**meta, "selections": sel}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--h5", default=DATASET_DIR / "dataset.h5", type=Path)
    p.add_argument("--csv", default=DATASET_DIR / "metadata.csv", type=Path)
    p.add_argument("--out-dir", default=SCRIPT_DIR.parent / "results" / "placements",
                   type=Path,
                   help="output directory; figures/placements holds the "
                        "placements used in the paper")
    p.add_argument("--resolution", type=float, default=0.5)
    p.add_argument("--exclusion-tol", type=float, default=0.5)
    p.add_argument("--min-separation", type=float, default=1.5)
    p.add_argument("--sigmas", type=float, nargs="+", default=DEFAULT_SIGMAS)
    p.add_argument("--n-random-seeds", type=int, default=DEFAULT_N_RANDOM_SEEDS)
    p.add_argument("--no-channel", action="store_true",
                   help="skip the channel-informed variants")
    p.add_argument("--no-blocking", action="store_true",
                   help="skip line-of-sight occlusion in the acoustic "
                        "sensitivity matrix (much faster, less realistic)")
    args = p.parse_args()

    qr_mod = load_qr_module()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    candidates, sources, _ = qr_mod.load_inputs(args.h5, args.csv)
    keep, excluded = qr_mod.exclude_source_neighbors(
        candidates, sources, args.exclusion_tol)
    valid_global_idx = np.where(keep)[0]
    cand = candidates[keep]
    max_N = max(NS)

    print(f"candidates          : {len(candidates)}")
    print(f"excluded near source: {len(excluded)} (tol {args.exclusion_tol} m)")
    print(f"valid candidates    : {len(cand)}")
    print(f"min separation      : {args.min_separation} m\n")

    common = {
        "min_separation_m": float(args.min_separation),
        "exclusion_tol_m": float(args.exclusion_tol),
        "source_grid_resolution": float(args.resolution),
    }
    manifest = []

    def emit(name, order, meta):
        payload = selections_payload(order, valid_global_idx, candidates,
                                     {**common, **meta})
        path = args.out_dir / f"agent_plant_selection_{name}.json"
        path.write_text(json.dumps(payload, indent=2))
        n50 = len(payload["selections"]["50"]["indices"])
        manifest.append({"variant": name, "file": path.name, **meta,
                         "n_at_50": n50})
        print(f"  {name:28s} N=50 -> {n50:2d} agents")
        return payload

    print("QR at several kernel widths:")
    for sigma in args.sigmas:
        emit(f"qr_sigma{sigma:g}",
             order_qr(qr_mod, cand, args.min_separation, max_N, sigma,
                      args.resolution, candidates),
             {"strategy": "qr", "sigma": float(sigma)})

    print("\nGeometric baselines:")
    emit("uniform", order_uniform(cand, args.min_separation, max_N),
         {"strategy": "uniform"})
    emit("farthest_first",
         order_farthest_first(cand, args.min_separation, max_N),
         {"strategy": "farthest_first"})

    if not args.no_channel:
        print("\nChannel-informed placement:")
        # Source grid = the plant grid itself, since only plants can be sources.
        src_grid = candidates
        t0 = time.time()
        S_ac = sensitivity_acoustic(cand, src_grid, candidates,
                                    use_blocking=not args.no_blocking)
        print(f"  acoustic sensitivity matrix {S_ac.shape} "
              f"({time.time()-t0:.0f}s)")
        emit("channel_acoustic",
             order_channel(qr_mod, cand, args.min_separation, max_N, S_ac),
             {"strategy": "channel_acoustic",
              "blocking": bool(not args.no_blocking)})

        winds = wind_conditions_from_metadata(args.csv)
        S_voc = sensitivity_voc(cand, src_grid, winds)
        emit("channel_voc",
             order_channel(qr_mod, cand, args.min_separation, max_N, S_voc),
             {"strategy": "channel_voc", "n_winds": len(winds)})

        # Joint: each channel normalized to unit Frobenius norm first, so
        # neither dominates purely through its physical units.
        def _nrm(M):
            f = np.linalg.norm(M)
            return M / f if f > 0 else M
        emit("channel_joint",
             order_channel(qr_mod, cand, args.min_separation, max_N,
                           np.hstack([_nrm(S_ac), _nrm(S_voc)])),
             {"strategy": "channel_joint"})

    print(f"\nRandom placement over {args.n_random_seeds} seeds:")
    n_ok = 0
    for s in range(args.n_random_seeds):
        payload = selections_payload(
            order_random(cand, args.min_separation, max_N, s),
            valid_global_idx, candidates,
            {**common, "strategy": "random", "seed": int(s)})
        path = args.out_dir / f"agent_plant_selection_random_s{s:02d}.json"
        path.write_text(json.dumps(payload, indent=2))
        n50 = len(payload["selections"]["50"]["indices"])
        n_ok += (n50 == 50)
        manifest.append({"variant": f"random_s{s:02d}", "file": path.name,
                         "strategy": "random", "seed": int(s), "n_at_50": n50})
    print(f"  {n_ok}/{args.n_random_seeds} seeds reached the full 50 agents")

    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\nWrote {len(manifest)} placement files to {args.out_dir}")


if __name__ == "__main__":
    main()
