"""VOC forward models for the Stage-2 inverse solver.

Why this module exists
----------------------
Two related limitations of the default Stage 2:

  - The VOC observations are averaged across time windows and sensing
    heights, which discards transient and vertical plume information.
  - The data come from a 3D transient finite-volume solver, but the default
    inverse model is a 2D steady-state free-field Green's function.

Both point at the same place: the forward model. This module makes
the forward model a choice rather than a hard-coded assumption, so the paper
can report what each level of fidelity actually buys.

Models
------
``steady2d``     The default model. 2D steady-state advection-diffusion
                 Green's function, C ~ exp(u.d_par/2D) K_0(|u| r / 2D).
                 No height or time dependence, so height- and time-resolved
                 observations carry no extra information under it. This is the
                 control, and reproducing it exactly is a regression test.

``steady3d``     3D steady-state Green's function with a ground image source,
                 C ~ exp(u.d_par/2D) exp(-|u| r / 2D) / r, summed over the
                 real source at z = z_s and its image at z = -z_s (no-flux at
                 the ground). Depends on sensing height, so height-resolved
                 observations become informative.

``transient3d``  3D transient solution for a continuous release started at
                 t = 0, evaluated at each observation window centre:

                     C(r,t) ~ exp(u.d_par/2D) / r
                              * [ exp(-|u|r/2D) erfc((r - |u|t) / 2 sqrt(D t))
                                + exp(+|u|r/2D) erfc((r + |u|t) / 2 sqrt(D t)) ]

                 The plume front reaches an agent at roughly t ~ r / |u|, so
                 the early/mid/late windows carry range information: this
                 is the only model under which time-resolved processing can
                 help, and it is the one genuine chance for VOC to contribute.

Observation modes
-----------------
``avg``          Average over heights and windows (default).
``height``       Keep the three sensing heights separate.
``time``         Keep the three temporal windows separate.
``time_height``  Keep both.

Backend
-------
Functions take an ``ops`` adapter so the same code runs under torch (with
gradients, in production) and under numpy/scipy (for testing and for the
non-differentiable grid searches). Use `numpy_ops()` or `torch_ops()`.
"""
from __future__ import annotations

import math

MODELS = ("steady2d", "steady3d", "transient3d")
OBS_MODES = ("avg", "height", "time", "time_height")

# Observation window centres in seconds, matching get_voc_obs() in
# 3-Analyses.py: early t=1-20, mid t=41-80, late t=101-120.
WINDOW_CENTERS = (10.5, 60.5, 110.5)

SRC_HEIGHT = 1.0        # m, source at the plant apex (matches the simulator)
R_FLOOR = 0.05          # m, soft floor regularizing the singularity at r -> 0
WIND_U_FLOOR = 1e-3     # m/s, below this the wind-free limit is used
PLUME_T = 120.0         # s, fallback diffusion time in the quiescent limit
PLUME_SIGMA_FLOOR = 0.5  # m, sub-grid mixing floor in the quiescent limit

# log(erfc(x)) switches to its asymptotic expansion above this argument, where
# erfc(x) < 1.6e-8 and the direct evaluation starts losing precision.
_ERFC_ASYMPTOTIC_X = 4.0


# ---------------------------------------------------------------------------
# Backend adapters
# ---------------------------------------------------------------------------

class _Ops:
    """Minimal array-namespace adapter (numpy or torch)."""

    def __init__(self, xp, exp, log, sqrt, where, k0, erfc, maximum, stack,
                 amax, sum_, mean):
        self.xp = xp
        self.exp, self.log, self.sqrt = exp, log, sqrt
        self.where, self.maximum = where, maximum
        self.k0, self.erfc = k0, erfc
        self.stack, self.amax, self.sum, self.mean = stack, amax, sum_, mean

    # -- derived helpers ---------------------------------------------------
    def log_erfc(self, x):
        """Numerically safe log(erfc(x)) for x of either sign.

        Both branches are always evaluated on sanitized inputs and selected
        with `where`, so no NaN can leak into a gradient.
        """
        big = x > _ERFC_ASYMPTOTIC_X
        x_small = self.where(big, self.xp.zeros_like(x) + 1.0, x)
        x_big = self.where(big, x, self.xp.zeros_like(x) + _ERFC_ASYMPTOTIC_X)

        direct = self.log(self.erfc(x_small) + 1e-300)
        # erfc(x) ~ exp(-x^2) / (x sqrt(pi)) * (1 - 1/(2x^2) + 3/(4x^4))
        inv2 = 1.0 / (x_big * x_big)
        series = 1.0 - 0.5 * inv2 + 0.75 * inv2 * inv2
        asymptotic = (-x_big * x_big
                      - self.log(x_big * math.sqrt(math.pi))
                      + self.log(self.maximum(series, series * 0 + 1e-12)))
        return self.where(big, asymptotic, direct)

    def logaddexp2(self, a, b):
        """log(exp(a) + exp(b)), stable."""
        m = self.maximum(a, b)
        return m + self.log(self.exp(a - m) + self.exp(b - m))


def numpy_ops():
    import numpy as np
    from scipy.special import kv, erfc

    return _Ops(
        xp=np, exp=np.exp, log=np.log, sqrt=np.sqrt, where=np.where,
        k0=lambda z: kv(0, z), erfc=erfc, maximum=np.maximum,
        stack=lambda xs, axis=0: np.stack(xs, axis=axis),
        amax=lambda a, axis, keepdims=False: a.max(axis=axis, keepdims=keepdims),
        sum_=lambda a, axis, keepdims=False: a.sum(axis=axis, keepdims=keepdims),
        mean=lambda a, axis: a.mean(axis=axis),
    )


def torch_ops(bessel_k0=None):
    """Torch adapter.

    `bessel_k0` should be the differentiable K_0 wrapper from 3-Analyses.py
    (torch ships K_0 forward-only). If omitted we fall back to the forward-only
    kernel, which is fine for evaluation but not for gradients.
    """
    import torch

    k0 = bessel_k0 or torch.special.modified_bessel_k0
    return _Ops(
        xp=torch, exp=torch.exp, log=torch.log, sqrt=torch.sqrt,
        where=torch.where, k0=k0, erfc=torch.erfc, maximum=torch.maximum,
        stack=lambda xs, axis=0: torch.stack(xs, dim=axis),
        amax=lambda a, axis, keepdims=False: a.amax(dim=axis, keepdim=keepdims),
        sum_=lambda a, axis, keepdims=False: a.sum(dim=axis, keepdim=keepdims),
        mean=lambda a, axis: a.mean(dim=axis),
    )


# ---------------------------------------------------------------------------
# Forward models
# ---------------------------------------------------------------------------

def log_predict(ops, xs, agent_xy, heights, wind, D, model="steady2d",
                window_centers=WINDOW_CENTERS, src_height=SRC_HEIGHT):
    """Log of the predicted (unnormalized) concentration field.

    Parameters
    ----------
    xs       : (T, 2) candidate source positions, one per trial.
    agent_xy : (N, 2) agent positions.
    heights  : sequence of H sensing heights [m].
    wind     : (2,) mean horizontal wind vector [m/s].
    D        : effective diffusivity [m^2/s].
    model    : one of MODELS.

    Returns
    -------
    (T, N, H, W) log-concentrations, W = len(window_centers).
    """
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}; expected one of {MODELS}")
    xp = ops.xp

    # -- geometry ---------------------------------------------------------
    # delta: (T, N, 2) displacement from candidate source to each agent.
    delta = agent_xy[None, :, :] - xs[:, None, :]
    sq = delta * delta
    r2_xy = sq[..., 0] + sq[..., 1]                          # (T, N)

    u = wind
    u_mag = float((float(u[0]) ** 2 + float(u[1]) ** 2) ** 0.5)
    advective = u_mag > WIND_U_FLOOR

    if advective:
        d_par = (delta[..., 0] * float(u[0]) + delta[..., 1] * float(u[1])) / u_mag
    else:
        d_par = delta[..., 0] * 0.0
    a = u_mag / (2.0 * D)                                    # 1 / length scale

    # Vertical offsets: (H,) real source and ground image.
    dz = [float(h) - float(src_height) for h in heights]
    dz_img = [float(h) + float(src_height) for h in heights]
    H = len(heights)
    W = len(window_centers)

    def _expand(arr):
        """(T, N) -> (T, N, 1, 1) for broadcasting over heights and windows."""
        return arr[..., None, None]

    # -- steady 2D (default model) -----------------------------------------
    if model == "steady2d":
        r = ops.sqrt(r2_xy + R_FLOOR ** 2)
        if advective:
            log_c = a * d_par + ops.log(ops.k0(a * r) + 1e-300)
        else:
            sigma2 = 2.0 * D * PLUME_T + PLUME_SIGMA_FLOOR ** 2
            log_c = -r2_xy / (2.0 * sigma2)
        out = _expand(log_c)                                 # (T, N, 1, 1)
        return out + _zeros_like_shape(ops, out, H, W)

    # -- 3D models ---------------------------------------------------------
    # Stack heights: r3d has shape (T, N, H) for the real source and image.
    r_real = ops.stack([ops.sqrt(r2_xy + d * d + R_FLOOR ** 2) for d in dz],
                       axis=-1)
    r_img = ops.stack([ops.sqrt(r2_xy + d * d + R_FLOOR ** 2) for d in dz_img],
                      axis=-1)
    d_par_h = d_par[..., None]                               # (T, N, 1)

    if model == "steady3d":
        if advective:
            lg_real = a * d_par_h - a * r_real - ops.log(r_real)
            lg_img = a * d_par_h - a * r_img - ops.log(r_img)
        else:
            # Quiescent limit: diffusion from a continuous source over PLUME_T.
            s = 2.0 * (D * PLUME_T) ** 0.5
            lg_real = -ops.log(r_real) + ops.log_erfc(r_real / s)
            lg_img = -ops.log(r_img) + ops.log_erfc(r_img / s)
        log_c = ops.logaddexp2(lg_real, lg_img)              # (T, N, H)
        out = log_c[..., None]                               # (T, N, H, 1)
        return out + _zeros_like_shape(ops, out, H, W, have_h=True)

    # -- transient 3D ------------------------------------------------------
    per_window = []
    for t_c in window_centers:
        t_c = float(t_c)
        s = 2.0 * (D * t_c) ** 0.5                           # sqrt(4 D t)
        parts = []
        for r in (r_real, r_img):
            if advective:
                arg1 = (r - u_mag * t_c) / s
                arg2 = (r + u_mag * t_c) / s
                t1 = -a * r + ops.log_erfc(arg1)
                t2 = a * r + ops.log_erfc(arg2)
                lg = a * d_par_h - ops.log(r) + ops.logaddexp2(t1, t2)
            else:
                lg = -ops.log(r) + ops.log_erfc(r / s)
            parts.append(lg)
        per_window.append(ops.logaddexp2(parts[0], parts[1]))  # (T, N, H)
    return ops.stack(per_window, axis=-1)                      # (T, N, H, W)


def _zeros_like_shape(ops, out, H, W, have_h=False):
    """Broadcast helper: expand a degenerate axis to H (and/or W)."""
    xp = ops.xp
    shape = list(out.shape)
    if have_h:
        shape[-1] = W
    else:
        shape[-2], shape[-1] = H, W
    try:                                    # torch
        return xp.zeros(shape, dtype=out.dtype, device=out.device)
    except TypeError:                       # numpy
        return xp.zeros(shape, dtype=out.dtype)


# ---------------------------------------------------------------------------
# Observation reduction and loss
# ---------------------------------------------------------------------------

def reduce_obs(ops, obs, mode):
    """Reduce observations (N, H, W) according to `mode`.

    Returns an array whose leading axis is agents and whose trailing axes are
    whatever the mode keeps: `avg` -> (N,), `height` -> (N, H),
    `time` -> (N, W), `time_height` -> (N, H, W).
    """
    if mode not in OBS_MODES:
        raise ValueError(f"unknown obs mode {mode!r}; expected one of {OBS_MODES}")
    if mode == "avg":
        return ops.mean(ops.mean(obs, axis=-1), axis=-1)
    if mode == "height":
        return ops.mean(obs, axis=-1)
    if mode == "time":
        return ops.mean(obs, axis=-2)
    return obs


def reduce_pred(ops, log_pred, mode):
    """Reduce (T, N, H, W) log-predictions to match `reduce_obs` layout."""
    # Reduction happens in linear space, after a stability max-subtraction.
    m = ops.amax(log_pred, axis=1, keepdims=True)
    pred = ops.exp(log_pred - m)
    if mode == "avg":
        return ops.mean(ops.mean(pred, axis=-1), axis=-1)
    if mode == "height":
        return ops.mean(pred, axis=-1)
    if mode == "time":
        return ops.mean(pred, axis=-2)
    return pred


def normalize(ops, arr, agent_axis):
    """Shape-normalize across agents so the fit is invariant to emission rate."""
    s = ops.sum(arr, axis=agent_axis, keepdims=True)
    return arr / (s + 1e-12)


def loss(ops, log_pred, obs, mode):
    """Mean squared residual between shape-normalized prediction and obs.

    Returns a per-trial loss vector of length T.
    """
    pred = normalize(ops, reduce_pred(ops, log_pred, mode), agent_axis=1)
    target = normalize(ops, reduce_obs(ops, obs, mode), agent_axis=0)
    diff = pred - target[None, ...]
    sq = diff * diff
    # Mean over every axis except the trial axis.
    while len(sq.shape) > 1:
        sq = ops.mean(sq, axis=-1)
    return sq
