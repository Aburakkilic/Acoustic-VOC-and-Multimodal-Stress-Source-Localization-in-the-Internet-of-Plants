"""Adapted prior-art localization baselines.

The IoP setting uses fixed, passively-sensing agent plants, but differences
in sensor *deployment* do not stop established localization *algorithms* from
running at fixed positions. This module implements four such adaptations so
they can be scored against the pipeline on identical inputs.

Acoustic baselines
------------------
``acoustic_grid_ml``   Exhaustive maximum-likelihood grid search on the TDOA
                       residual. This is the standard nonlinear formulation
                       that the manuscript's closed-form linearized solver
                       approximates, so it tests whether the linearization
                       costs accuracy.
``acoustic_rss``       Received-signal-strength ranging: invert the SPL decay
                       law per agent to get a range, then trilaterate. This is
                       classical energy-based acoustic localization and is a
                       genuinely different observable -- note the dataset's SPL
                       field is currently unused by the pipeline, which only
                       consumes ToA.

VOC baselines
-------------
``voc_grid_ml``        Model-based gas source localization by exhaustive grid
                       search over the same advection-diffusion Green's
                       function, in the spirit of Wiedemann et al. Non-
                       differentiable, so it cannot be trapped in a local
                       optimum -- an upper bound on what the Stage-2 forward
                       model can deliver, independent of the optimizer.
``voc_max_concentration``  Put the source at the agent reading the highest
                       concentration. The naive floor every plume-localization
                       method should beat.

Fairness
--------
Every function takes the same agent positions and the same per-trial noisy
observations as the pipeline, and clamps to the same planting-area bounds. The
noise replication helper below reproduces `stage1_tdoa`'s RNG sequence exactly
so the baselines see bit-identical measurements, which is what makes the
comparison paired rather than merely similar.
"""
from __future__ import annotations

import numpy as np

# Planting-area bounds, matching 3-Analyses.py.
ROOM_X_MIN, ROOM_X_MAX = 0.75, 14.25
ROOM_Y_MIN, ROOM_Y_MAX = 0.75, 19.50

C_SOUND = 343.0
TOA_FLOOR = -998.0
SPL_FLOOR = -998.0
MIN_TDOA_SENSORS = 3

# SPL decay law from Khait et al., as used by the simulator:
#   SPL(r) = 65 - 20 log10(r / 0.1) - 1.6 (r - 0.1)
SPL_REF = 65.0
SPL_REF_DIST = 0.1
SPL_ATTEN = 1.6

# Khait et al.'s STAR Methods propagation equation carries one further term
# that the manuscript's Eq. (2) drops:
#
#     cSPL - 20 log10(R/R1) - a(R - R1) + log 2.7 = HT
#
# The paper does not say which logarithm, so both readings are offered. The
# term is a *constant* in R, so it translates the whole curve without changing
# its shape -- which is exactly why the diagnostic in 10-RSSDiagnostic.py can
# show that adopting it changes no localization number as long as the forward
# and inverse models agree on it. See figures/khait_validation.md.
LOG27 = {
    "none": 0.0,
    "log10": float(np.log10(2.7)),      # 0.4314 dB
    "ln": float(np.log(2.7)),           # 0.9933 dB
}


def spl_pred(r, log27="none"):
    """Predicted SPL at range `r` under the decay law, optionally with the
    `+ log 2.7` term restored."""
    r = np.maximum(np.asarray(r, dtype=np.float64), SPL_REF_DIST)
    return (SPL_REF - 20.0 * np.log10(r / SPL_REF_DIST)
            - SPL_ATTEN * (r - SPL_REF_DIST) + LOG27[log27])


def clamp_to_room(xy):
    return np.clip(xy, [ROOM_X_MIN, ROOM_Y_MIN], [ROOM_X_MAX, ROOM_Y_MAX])


def default_grid(step=0.25):
    """Search grid over the planting area."""
    xs = np.arange(ROOM_X_MIN, ROOM_X_MAX + 1e-9, step)
    ys = np.arange(ROOM_Y_MIN, ROOM_Y_MAX + 1e-9, step)
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    return np.column_stack([xx.ravel(), yy.ravel()])


# ---------------------------------------------------------------------------
# Noise replication
# ---------------------------------------------------------------------------

def noisy_toa_trials(agent_toa, n_trials, seed, noise_std, bias_std=0.0):
    """Reproduce `stage1_tdoa`'s noisy ToA draws exactly.

    stage1_tdoa draws, per trial and in this order, an optional half-normal
    bias then a Gaussian jitter, both of length n_valid, from a single
    default_rng(seed). Matching that sequence exactly is what lets the
    baselines be compared against the pipeline on identical measurements.

    Returns (noisy (n_trials, n_valid), valid_idx).
    """
    agent_toa = np.asarray(agent_toa, dtype=np.float64)
    valid_idx = np.where(agent_toa > TOA_FLOOR)[0]
    n_valid = len(valid_idx)
    out = np.zeros((n_trials, n_valid))
    if n_valid == 0:
        return out, valid_idx

    rng = np.random.default_rng(seed)
    toa_v = agent_toa[valid_idx]
    for t in range(n_trials):
        bias = np.abs(rng.normal(0.0, bias_std, size=n_valid)) if bias_std > 0 else 0.0
        out[t] = toa_v + rng.normal(0.0, noise_std, size=n_valid) + bias
    return out, valid_idx


# ---------------------------------------------------------------------------
# Acoustic baselines
# ---------------------------------------------------------------------------

def acoustic_grid_ml(agent_pos, noisy_toa, grid=None, c=C_SOUND):
    """Maximum-likelihood TDOA grid search.

    For each candidate x, the predicted range differences relative to the
    earliest-arriving agent are compared with the measured ones; the candidate
    minimizing the sum of squared residuals wins. Unlike the linearized
    closed-form solver this makes no small-residual approximation.

    `noisy_toa` is (n_valid,) for one trial. Returns (2,).
    """
    if grid is None:
        grid = default_grid()
    P = np.asarray(agent_pos, dtype=np.float64)
    t = np.asarray(noisy_toa, dtype=np.float64)
    if len(t) < MIN_TDOA_SENSORS:
        return clamp_to_room(P[int(np.argmin(t))]) if len(t) else \
            np.array([(ROOM_X_MIN + ROOM_X_MAX) / 2, (ROOM_Y_MIN + ROOM_Y_MAX) / 2])

    ref = int(np.argmin(t))
    d_meas = (t - t[ref]) * c                       # measured range differences
    # Predicted range differences for every grid point: (G, n_valid)
    R = np.linalg.norm(grid[:, None, :] - P[None, :, :], axis=2)
    d_pred = R - R[:, [ref]]
    resid = ((d_pred - d_meas[None, :]) ** 2).sum(axis=1)
    return grid[int(np.argmin(resid))]


def acoustic_grid_ml_batch(agent_pos, noisy_toa_batch, grid=None, c=C_SOUND):
    """Vectorized `acoustic_grid_ml` over trials.

    The candidate-to-agent distance matrix depends only on geometry, so it is
    computed once and reused across every trial. Only the measured range
    differences change per trial. Identical results to calling the per-trial
    function in a loop, just far cheaper.

    `noisy_toa_batch` is (n_trials, n_valid). Returns (n_trials, 2).
    """
    if grid is None:
        grid = default_grid()
    P = np.asarray(agent_pos, dtype=np.float64)
    T = np.asarray(noisy_toa_batch, dtype=np.float64)
    n_trials, n_valid = T.shape

    if n_valid == 0:
        return np.tile([(ROOM_X_MIN + ROOM_X_MAX) / 2,
                        (ROOM_Y_MIN + ROOM_Y_MAX) / 2], (n_trials, 1))
    if n_valid < MIN_TDOA_SENSORS:
        return clamp_to_room(P[np.argmin(T, axis=1)])

    R = np.linalg.norm(grid[:, None, :] - P[None, :, :], axis=2)   # (G, n_valid)
    out = np.zeros((n_trials, 2))
    for t in range(n_trials):
        ref = int(np.argmin(T[t]))
        d_meas = (T[t] - T[t][ref]) * c
        d_pred = R - R[:, [ref]]
        out[t] = grid[int(np.argmin(((d_pred - d_meas[None, :]) ** 2).sum(axis=1)))]
    return out


def _spl_to_range(spl, r_grid=None, log27="none"):
    """Invert the monotone SPL decay law numerically.

    `log27` selects whether the inverse model carries Khait's `+ log 2.7`
    constant. Note that the dataset was generated *without* it, so anything
    other than "none" here deliberately introduces a forward/inverse
    mismatch -- that is the point of the diagnostic, not a bug.
    """
    if r_grid is None:
        r_grid = np.arange(0.05, 40.0, 0.01)
    pred = spl_pred(r_grid, log27=log27)
    spl = np.atleast_1d(np.asarray(spl, dtype=np.float64))
    # pred is decreasing in r, so searchsorted needs it reversed.
    idx = np.searchsorted(-pred, -spl)
    idx = np.clip(idx, 0, len(r_grid) - 1)
    return r_grid[idx]


def acoustic_rss(agent_pos, spl, grid=None, spl_noise=0.0, rng=None,
                 log27="none", spl_offset=0.0, keep=None, top_k=None,
                 max_range=None, weight="uniform", return_info=False):
    """Energy-based (RSS) acoustic localization.

    Each agent's SPL is inverted through the decay law to a range estimate;
    the source is then the grid point best matching those ranges in a least-
    squares sense. Uses the dataset's SPL field, which the manuscript's
    pipeline never touches.

    Diagnostic options
    ------------------
    All default to the plain estimator.

    ``log27``      inverse-model variant, see `_spl_to_range`.
    ``spl_offset`` dB added to the *measurements* before inversion. Setting it
                   to `LOG27[mode]` alongside `log27=mode` emulates a pipeline
                   in which generator and inverter agree on the constant, and
                   must therefore return exactly the ``log27="none"`` answer.
    ``keep``       boolean mask over agents, applied before anything else.
                   Used to drop partially-occluded agents.
    ``top_k``      keep only the k loudest agents, so that many faint,
                   range-inflated agents cannot outvote the few informative
                   ones in unweighted least squares.
    ``max_range``  drop agents whose inverted range exceeds this, in metres.
    ``weight``     "uniform" (default) or "inv_range", which weights each
                   residual by 1/r_hat^2 because the absolute range error of
                   the inversion grows with range.

    With `return_info=True` also returns the per-agent ranges actually used,
    which is what makes the bias decomposition possible.
    """
    if grid is None:
        grid = default_grid()
    P = np.asarray(agent_pos, dtype=np.float64)
    s = np.asarray(spl, dtype=np.float64).ravel()
    valid = s > SPL_FLOOR
    if keep is not None:
        valid = valid & np.asarray(keep, dtype=bool).ravel()

    def _center(info=None):
        c = np.array([(ROOM_X_MIN + ROOM_X_MAX) / 2,
                      (ROOM_Y_MIN + ROOM_Y_MAX) / 2])
        return (c, info or {"n_used": 0, "r_hat": np.empty(0),
                            "idx": np.empty(0, dtype=int)}) if return_info else c

    if valid.sum() == 0:
        return _center()

    idx_used = np.where(valid)[0]
    s = s[valid]
    P = P[valid]
    if spl_noise > 0:
        rng = rng or np.random.default_rng(0)
        s = s + rng.normal(0.0, spl_noise, size=s.shape)
    s = s + float(spl_offset)

    r_hat = _spl_to_range(s, log27=log27)

    # Agent subsetting. Applied after inversion so top_k/max_range can be
    # expressed in the quantities a deployed receiver would actually have.
    sel = np.ones(len(s), dtype=bool)
    if max_range is not None:
        sel &= r_hat <= float(max_range)
    if top_k is not None and int(top_k) < int(sel.sum()):
        order = np.argsort(-s)
        pick = np.zeros(len(s), dtype=bool)
        pick[order[:int(top_k)]] = True
        sel &= pick
    if sel.sum() == 0:
        return _center()
    P, r_hat, idx_used = P[sel], r_hat[sel], idx_used[sel]

    R = np.linalg.norm(grid[:, None, :] - P[None, :, :], axis=2)
    if weight == "inv_range":
        w = 1.0 / np.maximum(r_hat, SPL_REF_DIST) ** 2
    elif weight == "uniform":
        w = np.ones_like(r_hat)
    else:
        raise ValueError(f"unknown weight {weight!r}")
    resid = (w[None, :] * (R - r_hat[None, :]) ** 2).sum(axis=1)
    x = grid[int(np.argmin(resid))]
    if return_info:
        return x, {"n_used": int(len(r_hat)), "r_hat": r_hat, "idx": idx_used}
    return x


# ---------------------------------------------------------------------------
# Geometry: partial occlusion of the receiver perimeter
# ---------------------------------------------------------------------------
# 1-Simulation.py does not store an occlusion flag, but it does store every
# plant position, and its acoustic model is deterministic given geometry. So
# the perimeter-blocking pattern behind each stored SPL can be recomputed
# exactly. This matters because `run_acoustic` averages the pressure over
# N_PERIM = 8 points on the receiver's own perimeter and sets blocked points to
# zero: an agent with 3 of 8 points blocked is not flagged undetected, it just
# reports a quieter SPL -- which the decay law then reads as "further away".
# That is the suspected mechanism behind RSS degrading as N grows.

PLANT_R = 0.05          # plant cylinder radius [m], matches 1-Simulation.py
PLANT_H = 1.0           # plant cylinder height [m]
ACOUSTIC_Z = 1.0        # receiver microphone height [m]
IMG_Z = -1.0            # ground-reflection image source z [m]
N_PERIM = 8
PERIM_ANGLES = np.linspace(0, 2 * np.pi, N_PERIM, endpoint=False)


def ray_blocked_by_cylinder(p0, p1, cx, cy, z_top=PLANT_H, z_bot=0.0):
    """True if segment p0->p1 intersects an upright cylinder at (cx, cy).

    Transcribed from `1-Simulation.py` so the diagnostic reproduces the
    simulator's own occlusion test rather than approximating it.
    """
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    d = p1 - p0
    fx, fy = p0[0] - cx, p0[1] - cy
    a = d[0] * d[0] + d[1] * d[1]
    if a < 1e-12:
        if fx * fx + fy * fy <= PLANT_R ** 2:
            zlo, zhi = sorted((p0[2], p1[2]))
            return zhi >= z_bot and zlo <= z_top
        return False
    b = 2 * (fx * d[0] + fy * d[1])
    c = fx * fx + fy * fy - PLANT_R ** 2
    disc = b * b - 4 * a * c
    if disc <= 0:
        return False
    sq = np.sqrt(disc)
    t1, t2 = (-b - sq) / (2 * a), (-b + sq) / (2 * a)
    t_lo = max(0.0, min(t1, t2))
    t_hi = min(1.0, max(t1, t2))
    if t_lo >= t_hi:
        return False
    za, zb = p0[2] + t_lo * d[2], p0[2] + t_hi * d[2]
    return max(za, zb) >= z_bot and min(za, zb) <= z_top


def blocked_perimeter_fraction(src_xy, rec_xy, cylinders_xy):
    """Fraction of a receiver's 8 perimeter points with *both* the direct and
    the ground-reflected path blocked -- i.e. the fraction of the pressure
    average that `run_acoustic` zeroed out.

    Returns a float in [0, 1]. 1.0 means the receiver was flagged undetected
    (SPL sentinel); anything strictly between 0 and 1 is partial occlusion,
    which biases the SPL low without any flag.
    """
    src = np.asarray(src_xy, dtype=np.float64).ravel()[:2]
    rx, ry = np.asarray(rec_xy, dtype=np.float64).ravel()[:2]
    cyl = np.asarray(cylinders_xy, dtype=np.float64)[:, :2]
    # The receiver's own stem is excluded, exactly as `any_blocked` does.
    own = (np.abs(cyl[:, 0] - rx) < 1e-6) & (np.abs(cyl[:, 1] - ry) < 1e-6)
    cyl = cyl[~own]
    # Only cylinders near the source-receiver corridor can block it.
    seg = np.array([rx, ry]) - src
    L = float(np.linalg.norm(seg))
    if L > 1e-9:
        t = np.clip(((cyl - src) @ seg) / (L * L), 0.0, 1.0)
        perp = np.linalg.norm(cyl - (src + t[:, None] * seg), axis=1)
        cyl = cyl[perp <= PLANT_R + 0.5]

    p_direct = np.array([src[0], src[1], PLANT_H])
    p_image = np.array([src[0], src[1], IMG_Z])
    n_blocked = 0
    for ang in PERIM_ANGLES:
        p_rec = np.array([rx + PLANT_R * np.cos(ang),
                          ry + PLANT_R * np.sin(ang), ACOUSTIC_Z])
        bd = any(ray_blocked_by_cylinder(p_direct, p_rec, cx, cy) for cx, cy in cyl)
        br = any(ray_blocked_by_cylinder(p_image, p_rec, cx, cy) for cx, cy in cyl)
        n_blocked += bool(bd and br)
    return n_blocked / float(N_PERIM)


# ---------------------------------------------------------------------------
# VOC baselines
# ---------------------------------------------------------------------------

def voc_max_concentration(agent_pos, obs):
    """Naive plume baseline: the agent with the strongest reading."""
    P = np.asarray(agent_pos, dtype=np.float64)
    c = np.asarray(obs, dtype=np.float64)
    while c.ndim > 1:
        c = c.mean(axis=-1)
    if not np.isfinite(c).any() or c.max() <= 0:
        return np.array([(ROOM_X_MIN + ROOM_X_MAX) / 2,
                         (ROOM_Y_MIN + ROOM_Y_MAX) / 2])
    return P[int(np.argmax(c))]


def voc_grid_ml(agent_pos, obs, wind, D, grid=None, ops=None,
                model="steady2d", window_centers=None):
    """Model-based gas source localization by exhaustive grid search.

    Evaluates the same forward model Stage 2 optimizes, but over a dense grid
    rather than by gradient descent. Because it cannot get stuck, its error is
    an upper bound on what that forward model can achieve -- which separates
    "the model is wrong" from "the optimizer failed".
    """
    import voc_forward
    if grid is None:
        grid = default_grid()
    if ops is None:
        ops = voc_forward.numpy_ops()
    if window_centers is None:
        window_centers = voc_forward.WINDOW_CENTERS

    P = np.asarray(agent_pos, dtype=np.float64)
    o = np.asarray(obs, dtype=np.float64)           # (N, H, W)
    if o.ndim == 2:
        o = o[:, None, :]
    if float(np.abs(o).sum()) < 1e-20:
        return np.array([(ROOM_X_MIN + ROOM_X_MAX) / 2,
                         (ROOM_Y_MIN + ROOM_Y_MAX) / 2])

    heights = tuple(np.linspace(0.75, 1.25, o.shape[1])) if o.shape[1] > 1 else (1.0,)
    log_pred = voc_forward.log_predict(ops, grid, P, heights,
                                       np.asarray(wind, dtype=np.float64), D,
                                       model=model,
                                       window_centers=window_centers)
    loss = voc_forward.loss(ops, log_pred, o, "avg")
    return grid[int(np.argmin(loss))]
