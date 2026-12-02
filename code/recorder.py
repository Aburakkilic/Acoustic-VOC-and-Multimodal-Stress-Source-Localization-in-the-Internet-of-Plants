"""Per-trial result recorder for the localization pipeline.

Purpose
-------
`3-Analyses.py` computes a great deal of per-trial internal state and then
discards all but the aggregate MAE. Several analyses need that state:

  - win counts of fusion against both single-modality baselines
            -> needs per-scenario, per-trial fused / TDOA / VOC estimates
  - CIs of the *paired* perturbation overhead
            -> needs paired per-trial baseline and perturbed errors
  - when VOC actually helps
            -> needs w_voc, CoV, gate state, wind, and source group per run
  - paired significance tests instead of 95% CI overlap
            -> needs the per-trial errors that share a noise realization

This module provides an opt-in sink for that state. It is deliberately
*inert by default*: when no recorder is active, `is_active()` is False, every
`log()` call is a no-op returning immediately, and not a single numerical
operation in the pipeline changes. The published numbers are therefore
reproducible byte-for-byte with recording switched off, which is the
regression check for this instrumentation.

Usage
-----
    import recorder

    recorder.activate(run_id="core-sweep")           # opt in
    with recorder.arm(arm="ablation", N=10):         # push labels
        ...                                          # pipeline calls log()
    recorder.write(Path("results_per_trial.parquet"))

Labels pushed by `arm()` are merged into every row logged inside the block;
inner blocks override outer ones on key collision.
"""
from __future__ import annotations

import contextlib
import threading
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------------------
# Source-group labelling
# ---------------------------------------------------------------------------
# The four nominal source positions of the 52-scenario dataset. Actual
# scenario sources are snapped to the nearest plant grid position, so we label
# by nearest nominal position rather than exact equality.
SOURCE_GROUPS = {
    "Center": (7.5, 9.75),
    "Left":   (3.0, 9.75),
    "Right":  (12.0, 9.75),
    "Corner": (1.5, 1.5),
}


def source_group(xy) -> str:
    """Label a source position as Center / Left / Right / Corner."""
    p = np.asarray(xy, dtype=np.float64).ravel()[:2]
    best, best_d = None, np.inf
    for name, ref in SOURCE_GROUPS.items():
        d = float(np.linalg.norm(p - np.asarray(ref)))
        if d < best_d:
            best, best_d = name, d
    return best


# ---------------------------------------------------------------------------
# Recorder state
# ---------------------------------------------------------------------------

class _State(threading.local):
    def __init__(self):
        self.rows = None        # None => inactive
        self.labels = {}
        self.run_id = None


_STATE = _State()


def activate(run_id: str = "default") -> None:
    """Turn recording on. Safe to call more than once (resets the buffer)."""
    _STATE.rows = []
    _STATE.labels = {}
    _STATE.run_id = run_id


def deactivate() -> None:
    """Turn recording off and drop any buffered rows."""
    _STATE.rows = None
    _STATE.labels = {}
    _STATE.run_id = None


def is_active() -> bool:
    return _STATE.rows is not None


def n_rows() -> int:
    return 0 if _STATE.rows is None else len(_STATE.rows)


@contextlib.contextmanager
def arm(**labels):
    """Push label key/values onto every row logged inside this block."""
    if _STATE.rows is None:
        yield
        return
    prev = _STATE.labels
    _STATE.labels = {**prev, **labels}
    try:
        yield
    finally:
        _STATE.labels = prev


def log(**fields) -> None:
    """Append one row. No-op when inactive."""
    if _STATE.rows is None:
        return
    row = {"run_id": _STATE.run_id}
    row.update(_STATE.labels)
    row.update(fields)
    _STATE.rows.append(row)


def log_trials(*,
               x_hat: np.ndarray,
               x_true,
               x_tdoa: np.ndarray = None,
               x_voc: np.ndarray = None,
               **scalars) -> None:
    """Log one row per trial for a (scenario, N, method) run.

    `x_hat` is (n_trials, 2). `x_tdoa` / `x_voc` are the per-stage estimates
    when available; either may be None (e.g. TDOA-only has no VOC stage) or a
    single (2,) point that applies to every trial. All keyword `scalars` are
    copied verbatim onto every row of this run -- that is what makes gate
    state, CoV, w_voc, and the variance estimates joinable to each trial.
    """
    if _STATE.rows is None:
        return

    x_hat = np.atleast_2d(np.asarray(x_hat, dtype=np.float64))
    truth = np.asarray(x_true, dtype=np.float64).ravel()[:2]
    n_trials = x_hat.shape[0]

    def _per_trial(arr):
        if arr is None:
            return None
        a = np.atleast_2d(np.asarray(arr, dtype=np.float64))
        if a.shape[0] == 1 and n_trials > 1:
            a = np.broadcast_to(a, (n_trials, 2))
        return a

    td = _per_trial(x_tdoa)
    vc = _per_trial(x_voc)

    err = np.linalg.norm(x_hat - truth[None, :], axis=1)
    err_tdoa = np.linalg.norm(td - truth[None, :], axis=1) if td is not None else None
    err_voc = np.linalg.norm(vc - truth[None, :], axis=1) if vc is not None else None

    for t in range(n_trials):
        row = {
            "trial": t,
            "x_true": truth[0], "y_true": truth[1],
            "x_hat": x_hat[t, 0], "y_hat": x_hat[t, 1],
            "err": err[t],
            "err_x": x_hat[t, 0] - truth[0],
            "err_y": x_hat[t, 1] - truth[1],
            "x_tdoa": td[t, 0] if td is not None else np.nan,
            "y_tdoa": td[t, 1] if td is not None else np.nan,
            "err_tdoa": err_tdoa[t] if err_tdoa is not None else np.nan,
            "x_voc": vc[t, 0] if vc is not None else np.nan,
            "y_voc": vc[t, 1] if vc is not None else np.nan,
            "err_voc": err_voc[t] if err_voc is not None else np.nan,
        }
        row.update(scalars)
        log(**row)


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def to_frame():
    """Return the buffered rows as a pandas DataFrame."""
    import pandas as pd
    if _STATE.rows is None:
        raise RuntimeError("recorder is not active; call activate() first")
    return pd.DataFrame(_STATE.rows)


def write(path: Path):
    """Write buffered rows to Parquet, falling back to gzipped CSV.

    Returns the path actually written.
    """
    path = Path(path)
    df = to_frame()
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        df.to_parquet(path, index=False)
        return path
    except Exception:
        alt = path.with_suffix(".csv.gz")
        df.to_csv(alt, index=False, compression="gzip")
        return alt
