"""Onset-time (chemical time-of-arrival) VOC localization.

Motivation
----------
A concentration-magnitude Stage 2 fits the *magnitude* of the time-averaged
concentration field. On this dataset magnitude is the weaker of the two
signals available: plume onset time tracks r / |u| almost exactly, while the
concentration profile is flat and poorly conditioned. Time-averaging windows
such as 1-20, 41-80 and 101-120 s average the onset away entirely, since every
onset in the dataset falls between 1 and 10 s.

This module treats plume arrival as a chemical analogue of the acoustic ToA
that Stage 1 already exploits.

The geometry, and why it only buys one dimension
------------------------------------------------
Advection carries the plume front downwind at speed |u|. The front reaches
agent k when the *along-wind* displacement has been covered:

    tau_k ~ d_par,k / |u|,     d_par,k = (p_k - x_s) . u_hat

Rearranged, each agent gives

    x_s . u_hat = p_k . u_hat - |u| tau_k

which is **linear in x_s**, and identical for every agent. So onset times from
any number of agents determine exactly one quantity: the along-wind coordinate
of the source. They say nothing about the cross-wind coordinate -- a source
displaced perpendicular to the wind produces the same arrival times.

That is a useful negative result. It decomposes VOC localization cleanly:

  * along-wind  -- from onset times; well conditioned, needs only one agent
                   in the plume, and is accurate because arrival is sharp.
  * cross-wind  -- only from concentration magnitudes across agents; requires
                   several agents spanning the plume, which the dataset shows
                   is rare (~19% of receivers see any signal at all).

So this method is expected to fix the easy half of VOC localization and leave
the hard half untouched, which is precisely why VOC cannot overtake TDOA.

Modes
-----
``alongwind``  Return only the along-wind coordinate estimate (plus the prior's
               cross-wind coordinate, if one is supplied).
``range``      Treat r_k = |u| tau_k as a range and trilaterate. Needs >= 3
               agents with detected onset; included mainly to show it is
               almost never applicable at realistic densities.
``hybrid``     Along-wind from onset, cross-wind from the concentration-weighted
               centroid of the detecting agents. This is the practical variant.
"""
from __future__ import annotations

import numpy as np

ONSET_MODES = ("alongwind", "range", "hybrid")

# Default onset criterion: first time the agent's own signal reaches this
# fraction of its own maximum. Relative rather than absolute so it is
# independent of the (unknown) emission rate, matching the shape-normalized
# treatment used elsewhere in the pipeline.
ONSET_FRAC = 0.05
# An agent is considered to have detected the plume only if its peak exceeds
# this fraction of the strongest agent's peak. Guards against integrating pure
# numerical noise in cells the plume never reached.
DETECT_REL_FLOOR = 1e-3
WIND_U_FLOOR = 1e-3          # m/s, below this onset carries no range info
DT_STORE = 1.0               # s per stored frame; frame i is t = i + 1


def estimate_onset(voc_series, frac=ONSET_FRAC, detect_floor=DETECT_REL_FLOOR,
                   dt=DT_STORE, abs_thresh=None):
    """Estimate per-agent plume onset time.

    Parameters
    ----------
    voc_series : (N, T) or (N, H, T) concentration time series. Height axis,
                 if present, is averaged out.
    frac       : onset threshold as a fraction of each agent's own peak. Used
                 only when `abs_thresh` is None.
    abs_thresh : absolute concentration threshold. **Strongly preferred.**

    Choosing the threshold
    ----------------------
    A relative threshold (fraction of each agent's own peak) is scale-free and
    therefore attractive, but it is fragile under measurement noise: in a cell
    the plume never reaches, noise alone sets the "peak", and a fixed fraction
    of that noise peak is crossed almost immediately. The result is a spurious
    onset near t = 0 at exactly the agents that saw nothing, which drags the
    estimate badly.

    An absolute threshold, i.e. a sensor limit of detection, removes this
    failure mode entirely: an agent that never rises above the LoD simply does
    not report. Measured on this dataset, a threshold at roughly 10x the noise
    standard deviation restores noiseless-level accuracy even at 5% relative
    concentration noise, whereas a threshold near the noise level is *worse*
    than none at all, because it admits a sparse tail of false early onsets.

    Returns
    -------
    tau      : (N,) onset time in seconds; NaN where no detection.
    detected : (N,) bool mask.
    """
    v = np.asarray(voc_series, dtype=np.float64)
    if v.ndim == 3:
        v = v.mean(axis=1)
    n, T = v.shape

    peak = v.max(axis=1)
    ref = peak.max()
    if abs_thresh is not None:
        detected = peak >= float(abs_thresh)
    else:
        detected = (peak > 0) & (peak >= detect_floor * max(ref, 1e-300))

    tau = np.full(n, np.nan)
    for k in np.where(detected)[0]:
        trace = v[k]
        thr = float(abs_thresh) if abs_thresh is not None else frac * peak[k]
        idx = int(np.argmax(trace >= thr))
        if idx == 0:
            # Already above threshold in the first stored frame.
            tau[k] = dt
            continue
        # Linear interpolation between the bracketing frames for sub-frame
        # resolution: the stored cadence (1 s) is coarse next to onsets of
        # 1-10 s, so this materially reduces quantization error.
        c0, c1 = trace[idx - 1], trace[idx]
        f = 0.0 if c1 == c0 else (thr - c0) / (c1 - c0)
        tau[k] = (idx + f) * dt
    return tau, detected


def alongwind_coordinate(agent_pos, tau, wind, detected=None):
    """Least-squares along-wind coordinate of the source, s = x_s . u_hat.

    Each detecting agent contributes  s_k = p_k . u_hat - |u| tau_k.
    Returns (s, n_used); s is NaN when no usable agent exists.
    """
    u = np.asarray(wind, dtype=np.float64).ravel()[:2]
    u_mag = float(np.linalg.norm(u))
    if u_mag < WIND_U_FLOOR:
        return np.nan, 0

    tau = np.asarray(tau, dtype=np.float64)
    mask = np.isfinite(tau) if detected is None else (detected & np.isfinite(tau))
    if not mask.any():
        return np.nan, 0

    u_hat = u / u_mag
    p_par = np.asarray(agent_pos, dtype=np.float64)[mask] @ u_hat
    s_k = p_par - u_mag * tau[mask]
    # Median rather than mean: onset detection occasionally misfires on an
    # agent at the plume edge, and the median is insensitive to that.
    return float(np.median(s_k)), int(mask.sum())


def onset_localize(agent_pos, voc_series, wind, mode="hybrid", prior=None,
                   frac=ONSET_FRAC, bbox=None, abs_thresh=None):
    """Localize the source from VOC onset times.

    Parameters
    ----------
    agent_pos  : (N, 2) agent positions.
    voc_series : (N, T) or (N, H, T) concentration time series.
    wind       : (2,) mean wind vector.
    mode       : one of ONSET_MODES.
    prior      : (2,) fallback position supplying the cross-wind coordinate in
                 `alongwind` mode, and the fallback when onset is unusable.
    bbox       : optional ((xmin, ymin), (xmax, ymax)) clamp.

    Returns
    -------
    x_hat : (2,) estimate.
    info  : dict with the onset diagnostics (n_detected, n_used, s_alongwind).
    """
    if mode not in ONSET_MODES:
        raise ValueError(f"unknown mode {mode!r}; expected one of {ONSET_MODES}")

    agent_pos = np.asarray(agent_pos, dtype=np.float64)
    u = np.asarray(wind, dtype=np.float64).ravel()[:2]
    u_mag = float(np.linalg.norm(u))
    prior = None if prior is None else np.asarray(prior, dtype=np.float64).ravel()[:2]

    tau, detected = estimate_onset(voc_series, frac=frac,
                                   abs_thresh=abs_thresh)
    info = {"n_detected": int(detected.sum()), "n_used": 0,
            "s_alongwind": np.nan, "mode": mode, "fallback": False}

    def _finish(x):
        if bbox is not None:
            x = np.clip(x, np.asarray(bbox[0]), np.asarray(bbox[1]))
        return x, info

    if u_mag < WIND_U_FLOOR or not detected.any():
        info["fallback"] = True
        return _finish(prior if prior is not None else agent_pos.mean(axis=0))

    u_hat = u / u_mag

    if mode == "range":
        # r_k = |u| tau_k as a range observation -> nonlinear least squares.
        mask = detected & np.isfinite(tau)
        if mask.sum() < 3:
            info["fallback"] = True
            return _finish(prior if prior is not None else agent_pos[mask].mean(axis=0)
                           if mask.any() else agent_pos.mean(axis=0))
        P = agent_pos[mask]
        r = u_mag * tau[mask]
        info["n_used"] = int(mask.sum())
        # Linearize against the first anchor (standard ranging formulation).
        P0, r0 = P[0], r[0]
        A = 2.0 * (P[1:] - P0)
        b = (r0 ** 2 - r[1:] ** 2
             + (P[1:] ** 2).sum(axis=1) - (P0 ** 2).sum())
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
        return _finish(sol)

    s, n_used = alongwind_coordinate(agent_pos, tau, u, detected)
    info["n_used"] = n_used
    info["s_alongwind"] = s
    if not np.isfinite(s):
        info["fallback"] = True
        return _finish(prior if prior is not None else agent_pos.mean(axis=0))

    # Cross-wind unit vector (2D perpendicular).
    v_hat = np.array([-u_hat[1], u_hat[0]])

    if mode == "alongwind":
        # Keep the prior's cross-wind coordinate; onset cannot inform it.
        base = prior if prior is not None else agent_pos.mean(axis=0)
        c = float(base @ v_hat)
    else:  # hybrid: concentration-weighted centroid of detecting agents
        v = np.asarray(voc_series, dtype=np.float64)
        if v.ndim == 3:
            v = v.mean(axis=1)
        w = v.max(axis=1)[detected]
        w = w / w.sum() if w.sum() > 0 else np.full(len(w), 1.0 / len(w))
        c = float((agent_pos[detected] @ v_hat) @ w)

    return _finish(s * u_hat + c * v_hat)
