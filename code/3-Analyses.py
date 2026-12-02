"""Coarse-fine localization pipeline evaluation.

Two evaluations driven from `dataset.h5`, `metadata.csv`, and the agent
selections in `agent_plant_selection.json`:

  1. Robustness to parameter uncertainty (N = 10 agents fixed; 40% Gaussian
     scaling on D, Qv, ux, uy independently across TRIALS=50 trials per scenario).
  2. Effect of agent availability (N in {1, 2, 5, 10, 20}; TRIALS=50 trials per
     scenario where the PINN is initialized at randomized positions inside
     the coarse-stage bounding region).

Stage 1 (acoustic, closed form): TDOA localization. Form range-difference
equations from per-agent times of arrival (reference = earliest arrival) and
solve by linear least squares for N >= 3 valid arrivals; fall back to a
proximity estimate (earliest-arrival agent position) below that. Additive
Gaussian timing noise (--toa-noise-std) is applied per trial.

Stage 2 (VOC, PINN): Two-stage routine. (a) Minimize MSE between the 2D
steady-state advection-diffusion Green's function (continuous point source,
anchored at xs) and the time-averaged receiver VOC observations, with the
source coordinate xs as the only learnable parameter, clamped to a box around
the Stage 1 (TDOA) estimate. 500 Adam epochs, vectorized across trials.
(b) When a TDOA anchor is supplied, combine the per-trial VOC estimate
x_voc and the per-trial anchor x_tdoa analytically by inverse-variance
weighting, with sigma^2_voc estimated from the per-trial scatter of the VOC
fit (multi-start robustness as confidence) and sigma^2_tdoa from the per-trial
anchor scatter (timing-noise and GDOP as uncertainty). Both variances are in
m^2, so the precision weights are unit-correct and the fused estimate is a
convex combination of the two single-modality estimates.

Outputs:
  results_perturbation.json
  results_agent_availability.json
  results_modality_ablation.json
  results_per_source_mae.json
  results_sensor_thresholds.json
  results_tdoa_thresholds.json
  results_bounding_radius.json
  results_toa_noise.json
  results_toa_bias.json
  results_voc_gate.json
  fig_perturbation.png
  fig_agent_availability.png
  fig_modality_ablation.png
  fig_per_source_mae.png
  fig_sensor_thresholds.png
  fig_tdoa_thresholds.png
  fig_bounding_radius.png
  fig_toa_noise.png
  fig_toa_bias.png
  fig_voc_gate.png
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

# Opt-in per-trial recorder. Inert unless
# recorder.activate() has been called, so default behaviour and every
# published number are unchanged.
import recorder
import voc_forward
import voc_onset


# ---------------------------------------------------------------------------
# Project layout: dataset/ holds the inputs (dataset.h5, metadata.csv) and
# figures/ holds both the agent-selection JSON and all outputs of this script.
# Both are siblings of the folder containing this file.
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SEED = 42

# Acoustic (Stage 1)
SPL_REF = 65.0          # dBSPL at 0.1 m  (Khait et al. 2023 reference level)
SPL_REF_DIST = 0.1      # m
SPL_FLOOR = -998.0      # only the -999 sentinel is excluded
TOA_FLOOR = -998.0      # ToA sentinel (-999) marks fully-obstructed receivers

# TDOA localization (Stage 1)
C_SOUND = 343.0         # m/s, speed of sound (matches simulate.py)
MIN_TDOA_SENSORS = 3    # 2D TDOA is well-posed only with >= 3 valid arrivals;
                        # below this we fall back to a proximity estimate.

# ToA measurement noise: additive white Gaussian noise (AWGN) on each agent's
# arrival time, i.i.d. zero-mean with std TOA_NOISE_STD seconds. Drawn fresh
# per trial so the multi-start trial loop also Monte-Carlos the timing noise.
# At TOA_NOISE_STD = 0 the Stage 1 estimate is identical across trials and the
# pipeline reduces exactly to its noiseless behaviour. Override via --toa-noise-std.
TOA_NOISE_STD = 5e-4    # s (0.5 ms) default timing jitter
# Sweep used by the dedicated noise evaluation (Evaluation 7). The default
# TOA_NOISE_STD is included so the canonical fusion baseline lands on a sweep
# point and can be made byte-identical to the availability/ablation runs.
TOA_NOISE_SWEEP = [0.0, 1e-4, 3e-4, 5e-4, 1e-3, 3e-3, 1e-2]   # s

# Reverberant multipath ToA bias sweep (Evaluation 7b). Models a systematic,
# half-normal positive bias added to each sensor's ToA on top of the AWGN term
# above, representing the extra path length of dominant early reflections in a
# dense canopy. bias_std=0 reproduces the AWGN-only model exactly; the upper
# end (3 ms) corresponds to an additional ~1 m of acoustic path length.
TOA_BIAS_SWEEP = [0.0, 5e-4, 1e-3, 2e-3, 3e-3]   # s
# The bias is a fixed signed per-agent Gaussian clock offset (std = level);
# see stage1_tdoa.

# Forward plume model (Stage 2)
# Steady-state 2D advection-diffusion Green's function for a continuous point source:
#   C(p) = (Qv / 2 pi D) * exp(u . dx_parallel / 2D) * K_0(|u| r / 2D),
# where dx = p - xs, dx_parallel is the along-wind component (signed), and
# r = |dx|. D is an effective turbulent diffusivity (not the molecular value);
# it sets the filament width via the K_0 decay length 2D / |u|. The model is
# anchored at xs, not advected, which matches a continuous (non-pulse) release.
D_DEFAULT = 0.1         # m^2/s, effective turbulent diffusivity for the Green's function
                        # (filament half-width 2D/|u| ~ 0.4 m at u = 0.5 m/s)
QV_DEFAULT = 1.0        # arbitrary (loss is shape-normalized over receivers)
PLUME_T = 120.0         # s, fallback diffusion time for the quiescent (u -> 0) limit
PLUME_SIGMA_FLOOR = 0.5 # m, sub-grid mixing floor in the quiescent limit
WIND_U_FLOOR = 1e-3     # m/s, below this we use the pure-diffusion Gaussian limit
R_FLOOR = 0.05          # m, soft floor on radial distance to regularize K_0 at the source

# VOC sensing heights, matching SAMPLE_HEIGHTS in 1-Simulation.py. Only the
# 3D forward models use these; the default 2D model averages over them.
SAMPLE_HEIGHTS = (0.75, 1.0, 1.25)
# Forward-model / observation-reduction defaults for the concentration-
# magnitude stage; the voc_processing study sweeps them.
VOC_MODEL_DEFAULT = "steady2d"
VOC_OBS_MODE_DEFAULT = "avg"

# Temporal observation windows, as (frame_slices, window_centres_in_seconds).
# Frame i of the stored VOC field corresponds to t = i + 1 s.
#
# "standard" is the early/mid/late split. At the wind speeds simulated here
# the plume reaches steady state within roughly 20-40 s, so the mid and late
# windows observe an essentially identical field. All of the range information
# carried by the plume front (arrival time ~ r / |u|) falls inside, or just
# after, the early window.
#
# "front" re-cuts the windows to straddle the front passage instead, which is
# the only way time-resolved processing can contribute under a transient
# forward model.
VOC_WINDOW_SETS = {
    "standard":  (((0, 20), (40, 80), (100, 120)), (10.5, 60.5, 110.5)),
    "front":     (((0, 5),  (5, 15),  (15, 40)),   (3.0,  10.5, 28.0)),
}
VOC_WINDOW_SET_DEFAULT = "standard"

# Stage-2 VOC method.
#   "greens" -- concentration magnitude: fit the magnitude of the time-averaged
#               concentration field with a Green's-function forward model.
#   "onset"  -- chemical time-of-arrival: estimate plume onset per agent and
#               solve for the along-wind source coordinate, taking the
#               cross-wind coordinate from the concentration-weighted centroid.
#               See voc_onset.py.
VOC_METHOD_DEFAULT = "greens"
VOC_METHODS = ("greens", "onset")
# Stage-2 method used by every call site that does not pass `voc_method`
# explicitly. Set from --voc-method in main(). Call sites that compare the two
# formulations on purpose (evaluate_voc_method, evaluate_onset_sensitivity,
# the greens-only forward-model sweep) pass their method explicitly and are
# therefore unaffected by this setting.
MAIN_VOC_METHOD = VOC_METHOD_DEFAULT


def _resolve_voc_method(voc_method):
    """Resolve a call-site `voc_method` (None = use MAIN_VOC_METHOD)."""
    m = MAIN_VOC_METHOD if voc_method is None else voc_method
    if m not in VOC_METHODS:
        raise ValueError(f"unknown voc_method {m!r}; expected one of {VOC_METHODS}")
    return m


# Identifier of the Stage-2 estimator that actually executed, written into the
# per-trial record. Unlike `voc_method` (the request), this is set at the
# dispatch point inside stage2_pinn, so a gated bypass or a no-signal early
# return is recorded as "none" rather than as the requested method.
STAGE2_ESTIMATOR_IDS = {
    "greens": "greens_magnitude_fit",
    "onset": "onset_arrival_time",
}

# Concentration measurement noise used to generate per-trial variation for the
# onset method. The Green's-function path gets its across-trial scatter from
# multi-start initialization; onset localization is not an optimization, so its
# scatter must come from the sensor noise instead. This is the more defensible
# of the two, because it is an uncertainty a deployed system could actually
# estimate from its sensor noise specification rather than from repeated trials.
VOC_NOISE_REL = 0.05          # relative concentration noise std
# Onset detection threshold, as a multiple of the concentration noise std.
# Measured on this dataset: >= 10 restores noiseless accuracy even at 25%
# noise, while 3 is worse than no threshold at all.
VOC_ONSET_THRESH_MULT = 10.0
# Onset geometry mode: "hybrid" takes the along-wind coordinate from onset
# times and the cross-wind coordinate from the concentration-weighted centroid.
VOC_ONSET_MODE_DEFAULT = "hybrid"

# Onset sensitivity sweep (evaluate_onset_sensitivity). The onset stage is what
# reverses the headline fusion result, so each of its three free choices needs a
# recorded sweep rather than the ad-hoc measurement that motivated the defaults.
ONSET_THRESH_MULT_SWEEP = [0.0, 1.0, 3.0, 5.0, 10.0, 20.0, 50.0]
ONSET_NOISE_REL_SWEEP = [0.0, 0.01, 0.05, 0.10, 0.25]
ONSET_MODE_SWEEP = ["alongwind", "hybrid", "range"]

# PINN
PINN_EPOCHS = 500
PINN_LR = 0.05
# Precision-weighting safety floors for inverse-variance fusion (Stage 2).
# Both sigma^2_voc and sigma^2_tdoa are estimated as POSITION variances in m^2
# (sigma^2_voc from per-trial scatter of the VOC fit, sigma^2_tdoa from the
# per-trial scatter of the noisy anchors). Comparable units, so the analytical
# weighted combination of x_voc and x_tdoa is unit-correct.
SIGMA2_VOC_FLOOR     = 1.0    # m^2 (~1 m), floor on VOC position variance.
                              # A consistently-converging multi-start VOC fit
                              # cannot honestly claim cm-level precision given
                              # the Green's-function model misspecification and
                              # the discrete agent geometry; this floor keeps
                              # 1/sigma^2_voc from blowing up and over-dominating
                              # an otherwise-clean TDOA estimate.
SIGMA2_TDOA_FLOOR    = 1e-6   # m^2, floor on TDOA position variance
SIGMA2_TDOA_FALLBACK = 25.0   # m^2 ~ (5 m)^2, used when TDOA falls back to proximity

# VOC informativeness gate (Stage 2).
# A spatially-flat VOC field carries no localization information regardless of
# how confident the fit looks. We measure spatial contrast via the coefficient
# of variation (std / mean) of the receiver-mean VOC signal across agents:
#   CoV = 0           => uniform obs, no signal => bypass _voc_fit
#   CoV >> 0          => one or a few peaks => VOC is informative
# When the CoV falls below VOC_GATE_COV and a TDOA anchor is available, Stage 2
# returns the anchor with w_voc = 0 instead of running the VOC fit. This
# guarantees fusion = TDOA in the regime where VOC genuinely cannot help.
VOC_GATE_COV   = 0.5
# Sweep used by the dedicated VOC-gate evaluation; brackets the default.
VOC_GATE_SWEEP = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0]

# Evaluation knobs
TRIALS = 50
NS = [1, 2, 5, 10, 20, 50]
ABLATION_NS = [5, 10, 20]   # N values for per-modality ablation
PERTURB_STD = 0.4       # 40% Gaussian on D, Qv, ux, uy

VOC_THRESHOLDS = {
    "Ideal":   0.0,
    "P25":     None,  # filled at runtime from data
    "P50":     None,
    "P75":     None,
    "P95":     None,
}

SPL_THRESHOLDS = {
    "Ideal":   -998.0,   # only sentinel excluded (existing behaviour)
    "P25":     None,     # filled at runtime from data
    "P50":     None,
    "P75":     None,
    "P95":     None,
}

# Bounding radius sweep
RADIUS_SWEEP = [2.0, 3.5, 5.5, 7.5, 10.0, 15.0]

# Canonical seed scheme
# ----------------------
# Seeds for the canonical fusion / VOC-only runs are a pure function of
# (scenario_index, N, role_tag) and DO NOT include an evaluation namespace, so
# the same (scenario, N) fusion run is byte-identical in:
#   - availability (Eval 2),
#   - modality ablation (Eval 3),
#   - perturbation baseline (Eval 1),
#   - radius sweep at r == COARSE_RADIUS (Eval 6),
#   - noise sweep at sigma_t == TOA_NOISE_STD (Eval 7).
# Independent draws (perturbation factor sampling, off-default radius / noise
# variants, non-Ideal sensor-threshold tiers) get extra suffixes so they are
# both reproducible and uncorrelated with the canonical baseline.
ROLE_FUSION    = 0   # canonical run_pipeline (Stage 1 + Stage 2)
ROLE_VOC_ONLY  = 1   # run_voc_only

# Side-channel evaluation IDs — only used for genuinely independent draws.
EVAL_PERTURB    = 1   # perturbation factor RNG and off-default perturbed runs
EVAL_VOC_THRESH = 4   # non-Ideal VOC threshold tiers
EVAL_RADIUS     = 6   # off-default radius variants
EVAL_TOA_NOISE  = 7   # off-default noise variants
EVAL_VOC_GATE   = 8   # off-default VOC informativeness-gate variants
EVAL_TOA_BIAS   = 9   # reverberant multipath ToA bias variants


def _sweep_index(value, canonical, start=0):
    """Seed index of a sweep level = its position in the canonical sweep list.

    Off-default sweep seeds include the level's index. Taking that index from
    the canonical list (not from the caller's list) makes a run over a subset
    of levels -- e.g. a smoke test -- reproduce exactly the rows the full
    sweep would give for those levels.
    """
    for i, c in enumerate(canonical):
        if abs(float(c) - float(value)) < 1e-15:
            return i + start
    raise ValueError(f"sweep level {value!r} is not in the canonical sweep "
                     f"{list(canonical)}; seeds for it would be undefined")


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def make_seed(*args: int) -> int:
    """Derive a fully deterministic, collision-resistant seed from SEED and
    a tuple of integer identifiers (eval_id, scenario_index, N, ...).

    Uses multiplicative hashing so that seeds for different argument tuples
    are highly unlikely to collide, and adding or reordering scenarios in any
    evaluation does not affect seeds for other scenarios or other evaluations.
    """
    h = SEED
    for a in args:
        h = (h * 1_000_003 + int(a)) & 0xFFFF_FFFF
    return h


# ---------------------------------------------------------------------------
# Statistical helpers
# ---------------------------------------------------------------------------

def ci95(std: float, n: int) -> float:
    """Two-sided 95% CI half-width (normal approximation)."""
    if n <= 1:
        return float("nan")
    return 1.96 * std / np.sqrt(n)


SUCCESS_THRESHOLDS = (0.75, 1.0)  # meters; agricultural decision-relevant radii


def trials_stats(errs: list) -> dict:
    """Compute mean, std, ci95, median, p90, threshold success rates, and raw
    trials from a list of per-trial errors.

    The threshold success rates report the fraction of trials whose
    localization error falls within SUCCESS_THRESHOLDS (in meters), giving an
    agricultural decision-relevant complement to the mean-error statistics
    (e.g. "is the estimate close enough to flag the correct plant/row?").
    """
    arr = np.asarray(errs, dtype=float)
    m = float(arr.mean())
    s = float(arr.std())
    out = {
        "mean":   m,
        "std":    s,
        "ci95":   ci95(s, len(arr)),
        "median": float(np.median(arr)),
        "p90":    float(np.percentile(arr, 90)),
        "trials": errs,
    }
    for thr in SUCCESS_THRESHOLDS:
        key = f"success_rate_{thr:.2f}m".replace(".", "_")
        out[key] = float(np.mean(arr <= thr))
    return out


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

def load_dataset(h5_path):
    """Load scenarios from one HDF5 file, or several.

    `h5_path` may be a single path or an iterable of paths, so the turbulent
    batch (written to its own file by 1-Simulation.py, indexed 52..63) can be
    evaluated alongside the laminar 52 without either file being modified.
    Scenario names are unique across the two files by construction.
    """
    if not isinstance(h5_path, (str, Path)):
        out = []
        for one in h5_path:
            out.extend(load_dataset(one))
        return out
    scenarios = []
    with h5py.File(h5_path, "r") as h5:
        for key in sorted(h5.keys()):
            if not key.startswith("scenario_"):
                continue
            grp = h5[key]
            scenarios.append({
                "name": key,
                "index": int(key.split("_")[1]),
                "receiver_positions": np.asarray(grp["receiver_positions"][:], dtype=np.float64),
                "voc": np.asarray(grp["voc"][:], dtype=np.float64),
                "acoustic": np.asarray(grp["acoustic"][:], dtype=np.float64),
                "acoustic_toa": np.asarray(grp["acoustic_toa"][:], dtype=np.float64),
                "source_location": np.asarray(grp["source_location"][:], dtype=np.float64),
                "wind_vector": np.asarray(grp["wind_vector"][:], dtype=np.float64),
                "turbulent": bool(grp.attrs.get("turbulent", False)),
                "turb_intensity": float(grp.attrs.get("turb_intensity", 0.0)),
                "dataset": Path(h5_path).name,
            })
    return scenarios


def load_agents(json_path: Path):
    data = json.loads(json_path.read_text())
    out = {}
    for k, v in data["selections"].items():
        out[int(k)] = {
            "indices_scenario_00": list(v["indices"]),
            "positions": np.asarray(v["positions"], dtype=np.float64),
        }
    return out


def map_positions_to_scenario(scenario_positions: np.ndarray,
                              agent_positions: np.ndarray) -> np.ndarray:
    """Find the closest receiver index in this scenario for each agent
    position. Robust to scenarios that differ in receiver count."""
    indices = []
    for ap in agent_positions:
        d = np.linalg.norm(scenario_positions - ap, axis=1)
        indices.append(int(np.argmin(d)))
    return np.asarray(indices, dtype=int)


# ---------------------------------------------------------------------------
# Stage 1: TDOA-based coarse estimate
# ---------------------------------------------------------------------------

ROOM_X_MIN, ROOM_X_MAX = 0.75, 14.25
ROOM_Y_MIN, ROOM_Y_MAX = 0.75, 19.50
COARSE_RADIUS = 5.5


def _clamp_to_room(xy: np.ndarray) -> np.ndarray:
    """Clamp a 2D point (or batch of points) to the planting-area bounds."""
    lo = np.array([ROOM_X_MIN, ROOM_Y_MIN])
    hi = np.array([ROOM_X_MAX, ROOM_Y_MAX])
    return np.clip(xy, lo, hi)


def solve_tdoa_ls(positions: np.ndarray, toa: np.ndarray,
                  c: float = C_SOUND) -> np.ndarray:
    """Closed-form linear least-squares TDOA (range-difference) solver.

    Reference sensor = earliest arrival. Range differences d_i = c*(t_i - t_ref)
    linearize the hyperbolic equations into A [x, y, r_ref]^T = b, solved by
    least squares. Requires >= 3 sensors for a well-posed 2D solution.

    positions: (M, 2), toa: (M,). Returns the (x, y) estimate (unclamped).
    """
    ref = int(np.argmin(toa))
    xr, yr = positions[ref]
    Kr = xr * xr + yr * yr
    d = (toa - toa[ref]) * c                      # range differences

    rows, rhs = [], []
    for i in range(len(toa)):
        if i == ref:
            continue
        xi, yi = positions[i]
        Ki = xi * xi + yi * yi
        rows.append([2.0 * (xi - xr), 2.0 * (yi - yr), 2.0 * d[i]])
        rhs.append(Ki - Kr - d[i] ** 2)
    A = np.asarray(rows, dtype=np.float64)
    b = np.asarray(rhs, dtype=np.float64)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    return sol[:2]


def stage1_tdoa(agent_pos: np.ndarray,
                agent_toa: np.ndarray,
                n_trials: int,
                seed: int,
                radius: float = COARSE_RADIUS,
                noise_std: float = TOA_NOISE_STD,
                bias_std: float = 0.0,
                bias_seed: int = None):
    """Per-trial TDOA coarse stage.

    For each of `n_trials` trials, draw an independent AWGN realization on the
    valid agent ToAs (std `noise_std` seconds), solve TDOA by least squares, and
    clamp the estimate to the room. Each trial therefore corresponds to one
    independent noisy measurement realization.

    `bias_std` (seconds) models a fixed per-agent clock offset: a signed
    Gaussian offset b_k = bias_std * z_k is added to agent k's ToA, with
    z ~ N(0, 1) drawn once per agent from `bias_seed` and held fixed across
    all trials. Callers derive `bias_seed` from (scenario, N) only, so the same
    offset vector is scaled across bias levels, and the jitter draws (from
    `seed`) are untouched by it: they are paired across bias levels too.
    bias_std=0 (default) adds nothing and reproduces the AWGN-only model, and
    the canonical results, exactly.

    Jitter is drawn as rng.normal(0, noise_std), i.e. noise_std times the same
    standard-normal draws for a given seed, so jitter levels sharing a seed
    are scaled versions of one draw.

    Degeneracy fallback: if fewer than MIN_TDOA_SENSORS agents have a valid
    (non-sentinel) ToA, use the proximity estimate (position of the earliest
    valid arrival). If no agent has a valid ToA, default to the domain center.

    Returns four (n_trials, 2) arrays: inits, anchors, bbox_min, bbox_max.
      - anchors[t]   : the Stage 1 point estimate for trial t (acoustic anchor).
      - bbox_min/max : half-width-`radius` box around anchors[t], room-clamped.
      - inits[t]     : trial 0 starts at its anchor; trials 1..n-1 are drawn
                       uniformly inside that trial's bounding box.

    At noise_std = 0 every trial yields the identical anchor, so the box and
    trial-0 init match the noiseless estimate exactly, and trials 1..n-1 reduce
    to uniform draws in a single shared box.
    """
    rng = np.random.default_rng(seed)
    valid = agent_toa > TOA_FLOOR
    valid_idx = np.where(valid)[0]
    n_valid = len(valid_idx)

    anchors = np.zeros((n_trials, 2))

    if bias_std > 0:
        if bias_seed is None:
            raise ValueError("bias_std > 0 requires bias_seed (derive it from "
                             "the scenario and N so the offsets are fixed)")
        z_agent = np.random.default_rng(bias_seed).standard_normal(len(agent_toa))
        offset = float(bias_std) * z_agent[valid_idx]      # (n_valid,) seconds
    else:
        offset = None

    if n_valid == 0:
        anchors[:] = np.array([7.5, 10.0])
    elif n_valid < MIN_TDOA_SENSORS:
        # Proximity fallback: earliest valid arrival (closest audible agent).
        # Re-evaluated per trial under noise; for 1-2 agents this is stable.
        for t in range(n_trials):
            noisy = agent_toa[valid_idx] + rng.normal(0.0, noise_std, size=n_valid)
            if offset is not None:
                noisy = noisy + offset
            ref_local = int(np.argmin(noisy))
            anchors[t] = agent_pos[valid_idx[ref_local]]
    else:
        pos_v = agent_pos[valid_idx]
        toa_v = agent_toa[valid_idx]
        for t in range(n_trials):
            noisy = toa_v + rng.normal(0.0, noise_std, size=n_valid)
            if offset is not None:
                noisy = noisy + offset
            anchors[t] = _clamp_to_room(solve_tdoa_ls(pos_v, noisy))

    bbox_min = _clamp_to_room(anchors - radius)
    bbox_max = _clamp_to_room(anchors + radius)
    # Guard against a degenerate (zero-width) box after clamping.
    bbox_max = np.maximum(bbox_max, bbox_min + 1e-6)

    inits = np.zeros((n_trials, 2))
    inits[0] = anchors[0]
    for t in range(1, n_trials):
        inits[t] = rng.uniform(bbox_min[t], bbox_max[t])

    return inits, anchors, bbox_min, bbox_max


# ---------------------------------------------------------------------------
# Stage 2: PINN forward model + Adam loop (vectorized over trials)
# ---------------------------------------------------------------------------

class _BesselK0(torch.autograd.Function):
    """Differentiable wrapper around torch.special.modified_bessel_k0.

    PyTorch ships K_0 as a forward-only kernel, so we provide the gradient
    explicitly via the identity K_0'(z) = -K_1(z). This is what lets Stage 2's
    log-domain Green's function backpropagate to xs.
    """

    @staticmethod
    def forward(ctx, z):
        ctx.save_for_backward(z)
        return torch.special.modified_bessel_k0(z)

    @staticmethod
    def backward(ctx, grad_out):
        (z,) = ctx.saved_tensors
        return -grad_out * torch.special.modified_bessel_k1(z)


def _bessel_k0(z: torch.Tensor) -> torch.Tensor:
    return _BesselK0.apply(z)


def _voc_cov(agent_voc: np.ndarray) -> float:
    """Coefficient of variation (std / mean) of the receiver-mean VOC signal
    across agents — a scale-free measure of spatial contrast.

    For each agent we collapse the (species, time-stage) axes into a single
    receiver-mean concentration, then compute std/mean of that 1D vector. A
    near-flat field (all agents see ~the same value) returns ~0; a peaked
    field (one or a few agents dominate) returns a large value bounded above
    by ~sqrt(n_agents - 1).

    Returns 0.0 when the signal is essentially absent (mean <= 1e-20), which
    is treated the same as 'uninformative' by the gate.
    """
    arr = np.asarray(agent_voc, dtype=np.float64)
    obs_per_agent = arr.reshape(arr.shape[0], -1).mean(axis=1)   # (n_agents,)
    m = float(obs_per_agent.mean())
    if m <= 1e-20:
        return 0.0
    return float(obs_per_agent.std() / m)


def _voc_fit_general(agent_pos, agent_voc, wind, init_xs_batch,
                     bbox_min, bbox_max, D, epochs, lr,
                     model, obs_mode, window_set=None):
    """VOC fit under a selectable forward model and observation reduction.

    Used for the model-fidelity and time/height-resolution study. The default
    configuration (`steady2d` + `avg`) is handled directly in `_voc_fit`.
    """
    ops = voc_forward.torch_ops(_bessel_k0)
    _, centers = VOC_WINDOW_SETS[window_set or VOC_WINDOW_SET_DEFAULT]

    pos_t = torch.tensor(agent_pos, dtype=torch.float64)
    obs_t = torch.tensor(agent_voc, dtype=torch.float64)   # (N, H, W)
    bmin_t = torch.tensor(bbox_min, dtype=torch.float64)
    bmax_t = torch.tensor(bbox_max, dtype=torch.float64)

    if obs_t.abs().sum().item() < 1e-20:
        return np.clip(init_xs_batch, bbox_min, bbox_max)

    xs = torch.nn.Parameter(torch.tensor(init_xs_batch, dtype=torch.float64))
    optimizer = torch.optim.Adam([xs], lr=lr)

    for _ in range(epochs):
        optimizer.zero_grad()
        log_pred = voc_forward.log_predict(
            ops, xs, pos_t, SAMPLE_HEIGHTS, np.asarray(wind, dtype=np.float64),
            D, model=model, window_centers=centers)
        voc_loss = voc_forward.loss(ops, log_pred, obs_t, obs_mode).sum()
        voc_loss.backward()
        optimizer.step()
        with torch.no_grad():
            xs.data.copy_(torch.maximum(torch.minimum(xs.data, bmax_t), bmin_t))

    return xs.detach().cpu().numpy()


def _voc_fit(agent_pos: np.ndarray,
             agent_voc: np.ndarray,
             wind: np.ndarray,
             init_xs_batch: np.ndarray,
             bbox_min: np.ndarray,
             bbox_max: np.ndarray,
             D: float,
             Qv: float,
             epochs: int,
             lr: float,
             model: str = "steady2d",
             obs_mode: str = "avg",
             window_set: str = None) -> np.ndarray:
    """VOC-only Adam fit. Returns (n_trials, 2) of per-trial converged xs.

    Forward model is the 2D steady-state advection-diffusion Green's function
    for a continuous point source anchored at xs:

        C(p; xs) = (Qv / 2 pi D) * exp(u . (p-xs)_par / 2D)
                   * K_0(|u| |p-xs| / 2D)                          (|u| > 0)

    For |u| < WIND_U_FLOOR the field reduces to a pure-diffusion Gaussian of
    variance 2 D PLUME_T. The loss is the per-trial mean-squared residual of
    the shape-normalized prediction against the receiver-mean obs (averaged
    across species and the three temporal stages — the steady field is time-
    independent). Computed in log-domain with per-trial max-subtraction for
    numerical stability across the wide K_0 dynamic range.
    """
    if init_xs_batch.ndim == 1:
        init_xs_batch = init_xs_batch[None, :]

    # Non-default forward model or observation reduction: delegate. The
    # default configuration is handled below.
    if model != "steady2d" or obs_mode != "avg":
        return _voc_fit_general(agent_pos, agent_voc, wind, init_xs_batch,
                                bbox_min, bbox_max, D, epochs, lr,
                                model, obs_mode, window_set)

    pos_t = torch.tensor(agent_pos, dtype=torch.float64)
    obs_stack = torch.tensor(agent_voc, dtype=torch.float64)
    wind_t = torch.tensor(wind, dtype=torch.float64)
    bmin_t = torch.tensor(bbox_min, dtype=torch.float64)
    bmax_t = torch.tensor(bbox_max, dtype=torch.float64)

    if obs_stack.abs().sum().item() < 1e-20:
        return np.clip(init_xs_batch, bbox_min, bbox_max)

    obs_target = obs_stack.mean(dim=1).mean(dim=-1)           # (n_agents,)
    obs_target = obs_target / (obs_target.sum() + 1e-12)

    u_mag = float(torch.linalg.norm(wind_t).item())
    advective = u_mag > WIND_U_FLOOR
    if advective:
        u_hat = (wind_t / u_mag).detach()
        inv_2D = 1.0 / (2.0 * D)
    else:
        sigma2_diff = 2.0 * D * PLUME_T + PLUME_SIGMA_FLOOR ** 2

    xs = torch.nn.Parameter(torch.tensor(init_xs_batch, dtype=torch.float64))
    optimizer = torch.optim.Adam([xs], lr=lr)

    for _ in range(epochs):
        optimizer.zero_grad()
        delta = pos_t[None, :, :] - xs[:, None, :]
        if advective:
            d_along = (delta * u_hat[None, None, :]).sum(dim=-1)
            r = torch.sqrt((delta ** 2).sum(dim=-1) + R_FLOOR ** 2)
            z = u_mag * r * inv_2D
            log_K0 = torch.log(_bessel_k0(z) + 1e-300)
            log_pred = u_mag * d_along * inv_2D + log_K0
        else:
            log_pred = -(delta ** 2).sum(dim=-1) / (2.0 * sigma2_diff)
        log_pred = log_pred - log_pred.max(dim=-1, keepdim=True).values
        pred = torch.exp(log_pred)
        pred_norm = pred / (pred.sum(dim=-1, keepdim=True) + 1e-12)

        voc_loss = ((pred_norm - obs_target[None, :]) ** 2).mean(dim=-1).sum()
        voc_loss.backward()
        optimizer.step()
        with torch.no_grad():
            xs.data.copy_(torch.maximum(torch.minimum(xs.data, bmax_t), bmin_t))

    return xs.detach().cpu().numpy()


def _voc_fit_onset(agent_pos, voc_series, wind, n_trials, seed,
                   bbox_min, bbox_max, prior=None,
                   noise_rel=None, thresh_mult=None, mode="hybrid"):
    """Per-trial onset-time VOC localization.

    Unlike the Green's-function fit, onset localization is not an optimization,
    so multi-start initialization cannot generate across-trial scatter. Instead
    each trial draws an independent concentration-noise realization, detects
    onset under it, and localizes. The spread across trials is then a genuine
    sensor-noise uncertainty rather than a solver-conditioning proxy -- which
    is both more meaningful and, unlike the multi-start spread, something a
    deployed system could estimate from a single stress event given its sensor
    noise specification.

    Returns (x_voc (n_trials, 2), info) where info carries the mean number of
    detecting agents and the fallback rate.
    """
    noise_rel = VOC_NOISE_REL if noise_rel is None else noise_rel
    thresh_mult = VOC_ONSET_THRESH_MULT if thresh_mult is None else thresh_mult

    v0 = np.asarray(voc_series, dtype=np.float64)
    if v0.ndim == 3:
        v0 = v0.mean(axis=1)                       # average sensing heights
    ref = float(v0.max()) if v0.size else 0.0
    noise_sd = noise_rel * ref * 1e-2
    # thresh_mult <= 0 means "no absolute limit of detection", which falls back
    # to the relative (fraction-of-own-peak) criterion. That is a real operating
    # point, not a degenerate one: it is the variant the module docstring
    # records as *worse* than a well-set absolute threshold, and the sensitivity
    # sweep needs it as the lower anchor.
    thresh = (thresh_mult * noise_sd
              if (noise_sd > 0 and thresh_mult > 0) else None)

    # The prior must be per-trial. Using a single anchor (e.g. trial 0's) for
    # every trial makes the fused estimate shrink all trials toward that one
    # point, which lowers MAE through variance reduction alone -- an artefact
    # that looks like a VOC contribution even in scenarios where VOC carries no
    # information at all (zero wind). Broadcast a per-trial prior instead.
    prior_arr = None
    if prior is not None:
        prior_arr = np.asarray(prior, dtype=np.float64).reshape(-1, 2)
        if prior_arr.shape[0] == 1:
            prior_arr = np.broadcast_to(prior_arr, (n_trials, 2))

    # Same argument applies to the bounding box: Stage 1 produces one box per
    # trial, and collapsing them to trial 0's box would clamp every trial into
    # a region centred on a different trial's anchor.
    bmin = np.asarray(bbox_min, dtype=np.float64).reshape(-1, 2)
    bmax = np.asarray(bbox_max, dtype=np.float64).reshape(-1, 2)
    if bmin.shape[0] == 1:
        bmin = np.broadcast_to(bmin, (n_trials, 2))
    if bmax.shape[0] == 1:
        bmax = np.broadcast_to(bmax, (n_trials, 2))

    rng = np.random.default_rng(seed)
    out = np.zeros((n_trials, 2))
    n_det, n_fb = [], 0
    for t in range(n_trials):
        if noise_rel > 0 and ref > 0:
            v = v0 * (1.0 + rng.normal(0.0, noise_rel, v0.shape)) \
                + rng.normal(0.0, noise_sd, v0.shape)
            v = np.maximum(v, 0.0)
        else:
            v = v0
        x, info = voc_onset.onset_localize(
            agent_pos, v, wind, mode=mode,
            prior=None if prior_arr is None else prior_arr[t],
            bbox=(bmin[t], bmax[t]), abs_thresh=thresh)
        out[t] = x
        n_det.append(info["n_detected"])
        n_fb += bool(info["fallback"])

    return out, {"onset_n_detected": float(np.mean(n_det)) if n_det else 0.0,
                 "onset_fallback_rate": n_fb / max(n_trials, 1),
                 "onset_thresh": float(thresh) if thresh else np.nan}


def _estimate_voc_variance(x_voc: np.ndarray) -> float:
    """Estimate sigma^2_voc (m^2) from per-trial scatter of the VOC fit.

    The scatter of multi-start converged xs is a natural proxy for VOC
    localization uncertainty: a unimodal, well-conditioned VOC loss surface
    pulls every multi-start init to the same point (low scatter, confident
    VOC); a flat or multimodal surface leaves trials at very different optima
    (high scatter, uncertain VOC). Floored by SIGMA2_VOC_FLOOR so a perfectly
    consistent fit doesn't collapse to zero and over-dominate TDOA.
    """
    if x_voc.shape[0] < 2:
        return SIGMA2_VOC_FLOOR
    var_xy = x_voc.var(axis=0, ddof=1)              # (2,)
    return float(max(var_xy.sum(), SIGMA2_VOC_FLOOR))


def stage2_pinn(agent_pos: np.ndarray,
                agent_voc: np.ndarray,
                wind: np.ndarray,
                init_xs_batch: np.ndarray,
                bbox_min: np.ndarray,
                bbox_max: np.ndarray,
                D: float,
                Qv: float,
                acoustic_center: np.ndarray = None,
                acoustic_var: float = None,
                voc_gate_cov: float = None,
                epochs: int = PINN_EPOCHS,
                lr: float = PINN_LR,
                diag: dict = None,
                model: str = VOC_MODEL_DEFAULT,
                obs_mode: str = VOC_OBS_MODE_DEFAULT,
                window_set: str = VOC_WINDOW_SET_DEFAULT,
                voc_method: str = None,
                voc_series: np.ndarray = None,
                onset_seed: int = 0,
                onset_noise_rel: float = None,
                onset_thresh_mult: float = None,
                onset_mode: str = VOC_ONSET_MODE_DEFAULT):
    """Stage 2: VOC informativeness gate + VOC Adam fit + analytical
    inverse-variance fusion with the TDOA anchor (when provided).

    Three-step structure
    --------------------
    0. VOC informativeness gate. Compute CoV = std/mean of the receiver-mean
       VOC across agents (via _voc_cov). If CoV < voc_gate_cov AND a TDOA
       anchor is available AND that anchor is reliable (acoustic_var <
       SIGMA2_TDOA_FALLBACK), bypass the VOC fit entirely and return the
       anchor with w_voc = 0. Rationale: a near-flat VOC field carries no
       localization information regardless of how confident the fit appears,
       so trusting it can only inject noise into the fused estimate. But when
       TDOA itself is in proximity fallback (sigma^2_tdoa = SIGMA2_TDOA_FALLBACK),
       the anchor is unreliable and must not be allowed to suppress VOC: in
       that regime VOC is the only modality left, and we let the fit proceed.
       With no anchor (VOC-only ablation), the gate is not applied — the fit
       still runs and reports whatever it finds.

    1. _voc_fit runs an Adam optimization of the Green's-function residual on
       xs, returning per-trial converged x_voc.

    2. If acoustic_center is given, combine x_voc and the per-trial anchor
       x_tdoa = acoustic_center analytically:

           sigma^2_voc  = trace(Cov(x_voc across trials))   [m^2, floor SIGMA2_VOC_FLOOR]
           sigma^2_tdoa = acoustic_var                       [m^2, floor SIGMA2_TDOA_FLOOR]
           w_voc        = (1/sigma^2_voc) / (1/sigma^2_voc + 1/sigma^2_tdoa)
           x_fused[t]   = w_voc * x_voc[t] + (1 - w_voc) * x_tdoa[t].

       Both variances are in m^2, so the precision weights are unit-correct.
       The result is a convex combination of the two single-modality estimates
       per trial, which guarantees fusion error <= max(VOC error, TDOA error)
       per trial in the worst case.

    Returns
    -------
    xs_pred    : (n_trials, 2) np.ndarray of source estimates
    voc_weight : float, w_voc used in the fusion (1.0 when no fusion;
                 0.0 when the informativeness gate triggers)
    """
    if init_xs_batch.ndim == 1:
        init_xs_batch = init_xs_batch[None, :]
    n_trials = init_xs_batch.shape[0]
    if voc_gate_cov is None:
        voc_gate_cov = VOC_GATE_COV
    voc_method = _resolve_voc_method(voc_method)

    # Optional diagnostics sink. `diag` is a caller-supplied dict that we fill
    # with the internal state this function would otherwise discard (gate
    # decision, CoV, both variance estimates, the raw VOC fit). Purely
    # write-only: nothing read back, so behaviour is identical when diag=None.
    def _d(**kw):
        if diag is not None:
            diag.update(kw)

    _d(voc_gate_cov=float(voc_gate_cov), stage2_path=None,
       cov=np.nan, gate_open=True, w_voc=np.nan,
       sigma2_voc=np.nan, sigma2_tdoa=np.nan, x_voc=None,
       voc_method=voc_method, stage2_estimator="none")

    # Edge case: zero observation signal. Fall back to TDOA anchor if present.
    if float(np.asarray(agent_voc).__abs__().sum()) < 1e-20:
        if acoustic_center is not None:
            xs_pred = np.broadcast_to(np.asarray(acoustic_center, dtype=np.float64),
                                      (n_trials, 2)).copy()
            _d(stage2_path="no_signal_anchor", gate_open=False, w_voc=0.0)
            return np.clip(xs_pred, bbox_min, bbox_max), 0.0
        _d(stage2_path="no_signal_noanchor", gate_open=False, w_voc=1.0)
        return np.clip(init_xs_batch, bbox_min, bbox_max), 1.0

    # Step 0: informativeness gate. Only meaningful when a fallback anchor
    # exists; for VOC-only ablation we let the fit proceed unconditionally.
    # Also skip the gate when TDOA itself is in proximity fallback
    # (acoustic_var >= SIGMA2_TDOA_FALLBACK): an unreliable anchor should not
    # be allowed to suppress VOC regardless of the spatial-contrast level.
    tdoa_reliable = (acoustic_var is None
                     or float(acoustic_var) < SIGMA2_TDOA_FALLBACK)
    _d(tdoa_reliable=bool(tdoa_reliable))
    if (acoustic_center is not None
            and voc_gate_cov > 0.0
            and tdoa_reliable):
        cov = _voc_cov(agent_voc)
        _d(cov=float(cov))
        if cov < voc_gate_cov:
            xs_pred = np.broadcast_to(np.asarray(acoustic_center, dtype=np.float64),
                                      (n_trials, 2)).copy()
            _d(stage2_path="gated_bypass", gate_open=False, w_voc=0.0)
            return np.clip(xs_pred, bbox_min, bbox_max), 0.0
    elif diag is not None:
        # Gate not applied on this path (VOC-only ablation, or unreliable
        # anchor). Still report the contrast measure for stratification.
        _d(cov=float(_voc_cov(agent_voc)))

    # Step 1: VOC fit -- Green's-function magnitude fit, or onset-time.
    if voc_method == "onset":
        if voc_series is None:
            raise ValueError("voc_method='onset' requires voc_series "
                             "(the full per-agent concentration time series)")
        # Full per-trial anchor array, not just the first one.
        prior = (np.asarray(acoustic_center, dtype=np.float64).reshape(-1, 2)
                 if acoustic_center is not None else None)
        x_voc, onset_info = _voc_fit_onset(
            agent_pos, voc_series, wind, n_trials, onset_seed,
            bbox_min, bbox_max, prior=prior,
            noise_rel=onset_noise_rel, thresh_mult=onset_thresh_mult,
            mode=onset_mode)
        _d(**onset_info, stage2_estimator=STAGE2_ESTIMATOR_IDS["onset"])
    else:
        x_voc = _voc_fit(agent_pos, agent_voc, wind, init_xs_batch,
                         bbox_min, bbox_max, D, Qv, epochs, lr,
                         model=model, obs_mode=obs_mode, window_set=window_set)
        _d(stage2_estimator=STAGE2_ESTIMATOR_IDS["greens"])
    _d(x_voc=x_voc, voc_model=model, voc_obs_mode=obs_mode,
       voc_window_set=window_set, voc_method=voc_method)

    if acoustic_center is None:
        _d(stage2_path="voc_only", w_voc=1.0)
        return x_voc, 1.0

    # Stage B: analytical inverse-variance fusion (unit-correct, m^2 vs m^2).
    sigma2_voc = _estimate_voc_variance(x_voc)
    sigma2_tdoa = max(float(acoustic_var), SIGMA2_TDOA_FLOOR)
    inv_voc, inv_tdoa = 1.0 / sigma2_voc, 1.0 / sigma2_tdoa
    w_voc = inv_voc / (inv_voc + inv_tdoa)

    anchors_arr = np.broadcast_to(np.asarray(acoustic_center, dtype=np.float64),
                                  (n_trials, 2))
    x_fused = w_voc * x_voc + (1.0 - w_voc) * anchors_arr
    x_fused = np.maximum(np.minimum(x_fused, bbox_max), bbox_min)
    _d(stage2_path="fused", w_voc=float(w_voc),
       sigma2_voc=float(sigma2_voc), sigma2_tdoa=float(sigma2_tdoa))
    return x_fused, float(w_voc)


# ---------------------------------------------------------------------------
# Combined pipeline
# ---------------------------------------------------------------------------

def get_voc_obs(voc_data: np.ndarray,
                window_set: str = VOC_WINDOW_SET_DEFAULT) -> np.ndarray:
    """voc (n_recv, n_heights, 120) -> (n_recv, n_heights, 3) window means.

    `window_set` selects which temporal windows are averaged; see
    VOC_WINDOW_SETS. The default is the early/mid/late split.
    """
    slices, _ = VOC_WINDOW_SETS[window_set]
    return np.stack([voc_data[:, :, a:b].mean(axis=2) for a, b in slices],
                    axis=2)                       # (n_recv, n_heights, 3)


def _estimate_tdoa_variance(anchors: np.ndarray, agent_toa: np.ndarray,
                            noise_std: float) -> float:
    """Estimate sigma^2_tdoa (m^2) used for precision-weighted fusion.

    Strategy
    --------
    - Strongly noisy or well-posed TDOA: use the empirical trace of the
      per-trial anchor covariance, which self-calibrates with both the timing-
      noise level and the geometry/GDOP of the valid agents.
    - Noiseless or single-trial case: anchors are identical, so empirical
      variance is 0 - bound it from below by SIGMA2_TDOA_FLOOR so the precision
      weight stays finite (very high but not infinite).
    - Proximity fallback (n_valid < MIN_TDOA_SENSORS): anchors are pinned to
      a discrete agent position with no continuous spread. The TDOA estimate
      is unreliable; return SIGMA2_TDOA_FALLBACK so VOC dominates fusion.
    """
    valid = agent_toa > TOA_FLOOR
    n_valid = int(valid.sum())
    if n_valid < MIN_TDOA_SENSORS:
        return SIGMA2_TDOA_FALLBACK
    if anchors.shape[0] < 2 or noise_std <= 0.0:
        # Noiseless case: TDOA is exact up to least-squares conditioning. Use a
        # tiny floor so w_tdoa is large (TDOA trusted) but loss stays finite.
        return SIGMA2_TDOA_FLOOR
    var_xy = anchors.var(axis=0, ddof=1)         # (2,)
    return float(var_xy.sum() + SIGMA2_TDOA_FLOOR)


def run_pipeline(scenario: dict,
                 agent_positions: np.ndarray,
                 D: float,
                 Qv: float,
                 wind: np.ndarray,
                 n_trials: int,
                 init_seed: int,
                 radius: float = COARSE_RADIUS,
                 noise_std: float = None,
                 voc_gate_cov: float = None,
                 bias_std: float = 0.0,
                 bias_seed: int = None,
                 model: str = VOC_MODEL_DEFAULT,
                 obs_mode: str = VOC_OBS_MODE_DEFAULT,
                 window_set: str = VOC_WINDOW_SET_DEFAULT,
                 voc_method: str = None,
                 onset_noise_rel: float = None,
                 onset_thresh_mult: float = None,
                 onset_mode: str = VOC_ONSET_MODE_DEFAULT) -> np.ndarray:
    """Returns (predictions (n_trials, 2), mean final voc_weight).

    `voc_method=None` uses MAIN_VOC_METHOD (set by --voc-method).
    The three `onset_*` arguments are ignored unless `voc_method="onset"`.
    Left at None they use the module defaults, so every existing call site is
    unchanged.
    """
    if noise_std is None:
        noise_std = TOA_NOISE_STD
    voc_method = _resolve_voc_method(voc_method)
    pos = scenario["receiver_positions"]
    voc = scenario["voc"]
    toa = scenario["acoustic_toa"][:, 0]

    agent_idx = map_positions_to_scenario(pos, agent_positions)
    agent_pos = pos[agent_idx]
    agent_toa = toa[agent_idx]
    voc_obs_all = get_voc_obs(voc, window_set)
    agent_voc = voc_obs_all[agent_idx]

    # Stage 1 (TDOA): per-trial noisy anchor + bounding box. Trial 0 starts at
    # its anchor; trials 1.. are uniform within their box.
    inits, anchors, bbox_min, bbox_max = stage1_tdoa(
        agent_pos, agent_toa, n_trials, seed=init_seed,
        radius=radius, noise_std=noise_std, bias_std=bias_std,
        bias_seed=bias_seed,
    )

    # Empirical TDOA position variance for inverse-variance fusion (m^2).
    sigma2_tdoa = _estimate_tdoa_variance(anchors, agent_toa, noise_std)

    diag = {} if recorder.is_active() else None
    result, voc_weight = stage2_pinn(
        agent_pos, agent_voc, wind, inits,
        bbox_min, bbox_max, D, Qv,
        acoustic_center=anchors,
        acoustic_var=sigma2_tdoa,
        voc_gate_cov=voc_gate_cov,
        diag=diag,
        model=model, obs_mode=obs_mode, window_set=window_set,
        voc_method=voc_method, voc_series=voc[agent_idx],
        onset_seed=int(init_seed) + 7919,
        onset_noise_rel=onset_noise_rel,
        onset_thresh_mult=onset_thresh_mult,
        onset_mode=onset_mode,
    )

    if diag is not None:
        n_valid = int((agent_toa > TOA_FLOOR).sum())
        recorder.log_trials(
            method="fusion",
            x_hat=result,
            x_true=scenario["source_location"],
            x_tdoa=anchors,
            x_voc=diag.get("x_voc"),
            scenario=scenario["name"],
            scenario_index=scenario["index"],
            n_agents=int(len(agent_pos)),
            n_valid=n_valid,
            fallback=bool(n_valid < MIN_TDOA_SENSORS),
            source_group=recorder.source_group(scenario["source_location"]),
            wind_u=float(np.asarray(wind).ravel()[0]),
            wind_v=float(np.asarray(wind).ravel()[1]),
            wind_speed=float(np.linalg.norm(np.asarray(wind).ravel()[:2])),
            # wind_u/wind_v/wind_speed above are the wind SUPPLIED to Stage 2;
            # the generating (true) wind is kept separately so a wind-error
            # run stays joinable to its reference.
            wind_true_u=float(np.asarray(scenario["wind_vector"]).ravel()[0]),
            wind_true_v=float(np.asarray(scenario["wind_vector"]).ravel()[1]),
            cov=diag.get("cov"),
            gate_open=diag.get("gate_open"),
            stage2_path=diag.get("stage2_path"),
            w_voc=float(voc_weight),
            sigma2_voc=diag.get("sigma2_voc"),
            sigma2_tdoa=float(sigma2_tdoa),
            D=float(D), Qv=float(Qv),
            voc_model=model, voc_obs_mode=obs_mode,
            voc_window_set=window_set, voc_method=voc_method,
            stage2_estimator=diag.get("stage2_estimator", "none"),
            voc_gate_cov=diag.get("voc_gate_cov", np.nan),
            dataset=scenario.get("dataset"),
            onset_seed=int(init_seed) + 7919,
            onset_n_detected=diag.get("onset_n_detected", np.nan),
            onset_fallback_rate=diag.get("onset_fallback_rate", np.nan),
            onset_mode=onset_mode,
            onset_thresh_mult=float(VOC_ONSET_THRESH_MULT
                                    if onset_thresh_mult is None
                                    else onset_thresh_mult),
            onset_noise_rel=float(VOC_NOISE_REL if onset_noise_rel is None
                                  else onset_noise_rel),
            radius=float(radius),
            toa_noise_std=float(noise_std),
            toa_bias_std=float(bias_std),
            bias_seed=(-1 if bias_seed is None else int(bias_seed)),
            seed=int(init_seed),
        )

    return result, float(voc_weight)


# ---------------------------------------------------------------------------
# Evaluation 1: parameter perturbation
# ---------------------------------------------------------------------------

def evaluate_perturbation(scenarios, agents_per_n, ns=ABLATION_NS):
    """Evaluate one-at-a-time 40% Gaussian perturbation for each N in ns.

    Output JSON structure:
        scenario_XX -> str(N) -> {baseline, perturbed_D, perturbed_Qv,
                                   perturbed_ux, perturbed_uy}
    """
    results = {}
    for sc in scenarios:
        truth = sc["source_location"]
        sc_results = {"index": sc["index"],
                      "truth_xy": [float(truth[0]), float(truth[1])]}

        for N in ns:
            agent_positions = agents_per_n[N]["positions"]

            # Baseline: full multi-start pipeline. Uses the canonical fusion
            # seed so this run is byte-identical to the availability, ablation-
            # fusion, default-radius, and default-noise points.
            xs_base, _ = run_pipeline(
                sc, agent_positions,
                D=D_DEFAULT, Qv=QV_DEFAULT, wind=sc["wind_vector"],
                n_trials=TRIALS,
                init_seed=make_seed(sc["index"], N, ROLE_FUSION),
            )
            errs_base = [float(np.linalg.norm(xs_base[t] - truth))
                         for t in range(TRIALS)]
            base_stats = trials_stats(errs_base)

            # One-at-a-time perturbation: for each parameter, draw TRIALS
            # scale factors and run the full multi-start pipeline under each.
            # All TRIALS × TRIALS predictions are pooled into one error list so
            # the aggregation mirrors the baseline exactly.
            param_results = {}
            for param_idx, param in enumerate(("D", "Qv", "ux", "uy"), start=1):
                perturb_rng = np.random.default_rng(
                    make_seed(EVAL_PERTURB, sc["index"], N, param_idx)
                )
                factors = perturb_rng.normal(1.0, PERTURB_STD, size=TRIALS)
                errs = []
                for trial_idx, f in enumerate(factors):
                    D_p = D_DEFAULT
                    Qv_p = QV_DEFAULT
                    wind_scale = np.array([1.0, 1.0])
                    if param == "D":
                        D_p = max(D_DEFAULT * float(f), 1e-9)
                    elif param == "Qv":
                        Qv_p = max(QV_DEFAULT * float(f), 1e-9)
                    elif param == "ux":
                        wind_scale[0] = float(f)
                    elif param == "uy":
                        wind_scale[1] = float(f)
                    wind_p = sc["wind_vector"] * wind_scale
                    xs_p, _ = run_pipeline(
                        sc, agent_positions,
                        D=D_p, Qv=Qv_p, wind=wind_p,
                        n_trials=TRIALS,
                        init_seed=make_seed(EVAL_PERTURB, sc["index"], N,
                                            param_idx, trial_idx),
                    )
                    errs.extend(
                        float(np.linalg.norm(xs_p[t] - truth))
                        for t in range(TRIALS)
                    )
                param_results[f"perturbed_{param}"] = trials_stats(errs)

            sc_results[str(N)] = {
                "baseline": base_stats,
                **param_results,
            }

        results[sc["name"]] = sc_results
        compact = "  ".join(
            f"N={N} base={sc_results[str(N)]['baseline']['mean']:5.2f}m"
            for N in ns
        )
        print(f"  {sc['name']}: {compact}", flush=True)
    return results


# ---------------------------------------------------------------------------
# Evaluation 2: agent availability
# ---------------------------------------------------------------------------

def evaluate_availability(scenarios, agents_per_n):
    results = {}
    for sc in scenarios:
        truth = sc["source_location"]
        sc_results = {"index": sc["index"],
                      "truth_xy": [float(truth[0]), float(truth[1])]}
        for N in NS:
            agent_positions = agents_per_n[N]["positions"]
            xs_pred, voc_weight = run_pipeline(
                sc, agent_positions,
                D=D_DEFAULT, Qv=QV_DEFAULT, wind=sc["wind_vector"],
                n_trials=TRIALS,
                init_seed=make_seed(sc["index"], N, ROLE_FUSION),
            )
            errs = [float(np.linalg.norm(xs_pred[t] - truth)) for t in range(TRIALS)]
            sc_results[str(N)] = {
                **trials_stats(errs),
                "voc_weight": float(voc_weight),
            }
        results[sc["name"]] = sc_results
        compact = "  ".join(
            f"N={N}:{sc_results[str(N)]['mean']:5.2f}m" for N in NS
        )
        print(f"  {sc['name']}: {compact}", flush=True)
    return results


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_perturbation(results, fig_path, ns=ABLATION_NS):
    names = sorted(results.keys(), key=lambda k: results[k]["index"])
    params = ("D", "Qv", "ux", "uy")
    colors = {
        "baseline": "tab:blue",
        "D": "tab:orange",
        "Qv": "tab:green",
        "ux": "tab:red",
        "uy": "tab:purple",
    }
    x = np.arange(len(names))
    n_bars = 1 + len(params)
    width = 0.85 / n_bars

    fig, axes = plt.subplots(len(ns), 1,
                             figsize=(max(14, 0.5 * len(names) + 4),
                                      4.5 * len(ns)),
                             sharex=True)
    if len(ns) == 1:
        axes = [axes]

    for ax, N in zip(axes, ns):
        base_mean = np.array([results[n][str(N)]["baseline"]["mean"] for n in names])
        base_ci   = np.array([results[n][str(N)]["baseline"]["ci95"] for n in names])
        pmean = {p: np.array([results[n][str(N)][f"perturbed_{p}"]["mean"]
                               for n in names]) for p in params}
        pci   = {p: np.array([results[n][str(N)][f"perturbed_{p}"]["ci95"]
                               for n in names]) for p in params}
        offsets = (np.arange(n_bars) - (n_bars - 1) / 2.0) * width
        ax.bar(x + offsets[0], base_mean, width, yerr=base_ci,
               label="Baseline", color=colors["baseline"],
               capsize=2, ecolor="black")
        for i, p in enumerate(params, start=1):
            ax.bar(x + offsets[i], pmean[p], width, yerr=pci[p],
                   label=f"Perturbed {p}", color=colors[p],
                   capsize=2, ecolor="black", alpha=0.9)
        ax.set_ylabel("Localization MAE (m)")
        ax.set_title(
            f"Robustness: one-at-a-time 40% Gaussian perturbation  (N = {N})"
            "  |  error bars = 95% CI"
        )
        ax.legend(ncol=5, loc="upper right", fontsize=9)
        ax.grid(alpha=0.3, axis="y")

    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels([str(results[n]["index"]) for n in names],
                              rotation=0)
    axes[-1].set_xlabel("Scenario index")
    fig.tight_layout()
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)


def plot_availability(results, fig_path):
    names = sorted(results.keys(), key=lambda k: results[k]["index"])
    means = np.array([[results[n][str(N)]["mean"] for N in NS] for n in names])

    # Identify the unique source coordinates and assign each a distinct colour.
    truth_per_scenario = [tuple(np.round(results[n]["truth_xy"], 4)) for n in names]
    unique_sources = []
    for t in truth_per_scenario:
        if t not in unique_sources:
            unique_sources.append(t)
    palette = ["tab:blue", "tab:orange", "tab:green", "tab:red",
               "tab:purple", "tab:brown"]
    source_color = {src: palette[i % len(palette)]
                    for i, src in enumerate(unique_sources)}

    fig, ax = plt.subplots(figsize=(10, 6))
    for i, n in enumerate(names):
        col = source_color[truth_per_scenario[i]]
        ax.plot(NS, means[i], color=col, alpha=0.6, linewidth=1.2)

    overall = means.mean(axis=0)
    ax.plot(NS, overall, color="black", linewidth=2.6, marker="o",
            label="Overall mean")

    # Source legend handles: one entry per unique source coordinate.
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], color=source_color[src], linewidth=2.0,
               label=f"source ({src[0]:.2f}, {src[1]:.2f})")
        for src in unique_sources
    ]
    handles.append(
        Line2D([0], [0], color="black", linewidth=2.6, marker="o",
               label="Overall mean")
    )

    ax.set_xticks(NS)
    ax.set_xlabel("Number of agent plants (N)")
    ax.set_ylabel("Localization MAE (m)")
    ax.set_title("Effect of agent plant availability on localization MAE")
    ax.grid(alpha=0.3)

    # Twin axis: mean VOC weight per N (continuous in [0, 1)).
    voc_weight_per_N = np.array([
        np.mean([results[n][str(N)]["voc_weight"] for n in names])
        for N in NS
    ])
    ax2 = ax.twinx()
    line_voc, = ax2.plot(NS, voc_weight_per_N, color="tab:red", linewidth=2.0,
                          linestyle="--", marker="s",
                          label="Mean VOC weight")
    ax2.set_ylabel("Mean VOC weight (dashed)", color="tab:red")
    ax2.set_ylim(-0.02, 1.02)
    ax2.tick_params(axis="y", labelcolor="tab:red")

    handles.append(line_voc)
    ax.legend(handles=handles, loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Evaluation 3: signal modality ablation — over multiple N values
# ---------------------------------------------------------------------------

def _record_single(scenario, agent_pos, result, method, wind,
                   agent_toa=None, diag=None, **extra):
    """Log a single-modality run to the recorder. No-op when inactive.

    Shared by run_voc_only / run_voc_only_tdoa_init / run_tdoa_only so all
    three emit the same schema as run_pipeline's fusion rows, which is what
    makes the paired per-trial comparison a simple join.
    """
    if not recorder.is_active():
        return
    diag = diag or {}
    if agent_toa is not None:
        n_valid = int((np.asarray(agent_toa) > TOA_FLOOR).sum())
        fallback = bool(n_valid < MIN_TDOA_SENSORS)
    else:
        n_valid, fallback = -1, False
    w = np.asarray(wind).ravel()
    # Provenance: which Stage-2 estimator actually ran ("none" for TDOA-only,
    # for VOC-unavailable early returns, and for gated bypasses) and which
    # dataset file the scenario came from. Explicit `extra` wins.
    extra.setdefault("stage2_estimator", diag.get("stage2_estimator", "none"))
    extra.setdefault("dataset", scenario.get("dataset"))
    # Onset diagnostics (did the arrival-time estimate fall back to the prior
    # or the agent centroid?), so VOC-only rows can be audited like fusion.
    extra.setdefault("onset_n_detected", diag.get("onset_n_detected", np.nan))
    extra.setdefault("onset_fallback_rate", diag.get("onset_fallback_rate", np.nan))
    recorder.log_trials(
        method=method,
        x_hat=result,
        x_true=scenario["source_location"],
        x_tdoa=result if method == "tdoa_only" else None,
        x_voc=diag.get("x_voc") if method != "tdoa_only" else None,
        scenario=scenario["name"],
        scenario_index=scenario["index"],
        n_agents=int(len(agent_pos)),
        n_valid=n_valid,
        fallback=fallback,
        source_group=recorder.source_group(scenario["source_location"]),
        wind_u=float(w[0]), wind_v=float(w[1]),
        wind_speed=float(np.linalg.norm(w[:2])),
        wind_true_u=float(np.asarray(scenario["wind_vector"]).ravel()[0]),
        wind_true_v=float(np.asarray(scenario["wind_vector"]).ravel()[1]),
        cov=diag.get("cov", np.nan),
        gate_open=diag.get("gate_open", np.nan),
        stage2_path=diag.get("stage2_path"),
        w_voc=diag.get("w_voc", np.nan),
        sigma2_voc=diag.get("sigma2_voc", np.nan),
        sigma2_tdoa=diag.get("sigma2_tdoa", np.nan),
        **extra,
    )


def run_voc_only(scenario, agent_positions, D, Qv, wind, n_trials, init_seed,
                 model=VOC_MODEL_DEFAULT, obs_mode=VOC_OBS_MODE_DEFAULT,
                 window_set=VOC_WINDOW_SET_DEFAULT,
                 voc_method=None,
                 onset_noise_rel=None, onset_thresh_mult=None,
                 onset_mode=VOC_ONSET_MODE_DEFAULT):
    """Skip Stage 1; init xs uniformly across the full room and run Stage 2.
    `voc_method=None` uses MAIN_VOC_METHOD (set by --voc-method).
    Returns (predictions (n_trials, 2), voc_available)."""
    voc_method = _resolve_voc_method(voc_method)
    pos = scenario["receiver_positions"]
    voc = scenario["voc"]

    agent_idx = map_positions_to_scenario(pos, agent_positions)
    agent_pos = pos[agent_idx]
    voc_obs_all = get_voc_obs(voc, window_set)
    agent_voc = voc_obs_all[agent_idx]

    bbox_min = np.array([ROOM_X_MIN, ROOM_Y_MIN])
    bbox_max = np.array([ROOM_X_MAX, ROOM_Y_MAX])

    VOC_MIN_SIGNAL = 1e-6
    voc_available = agent_voc.sum() >= VOC_MIN_SIGNAL
    if not voc_available:
        center = np.array([(ROOM_X_MIN + ROOM_X_MAX) / 2.0,
                           (ROOM_Y_MIN + ROOM_Y_MAX) / 2.0])
        result = np.tile(center, (n_trials, 1))
        _record_single(scenario, agent_pos, result, "voc_only", wind,
                       D=D, Qv=Qv, seed=init_seed, voc_available=False,
                       voc_method=voc_method)
        return result, False

    rng = np.random.default_rng(init_seed)
    inits = rng.uniform(bbox_min, bbox_max, size=(n_trials, 2))
    # Pure VOC-only ablation: no acoustic stage and no anchor at all, so the
    # fit is entirely driven by the Green's-function residual.
    diag = {} if recorder.is_active() else None
    result, _ = stage2_pinn(agent_pos, agent_voc, wind, inits,
                            bbox_min, bbox_max, D, Qv,
                            acoustic_center=None, acoustic_var=None,
                            diag=diag, model=model, obs_mode=obs_mode,
                            window_set=window_set, voc_method=voc_method,
                            voc_series=voc[agent_idx],
                            onset_seed=int(init_seed) + 7919,
                            onset_noise_rel=onset_noise_rel,
                            onset_thresh_mult=onset_thresh_mult,
                            onset_mode=onset_mode)
    _record_single(scenario, agent_pos, result, "voc_only", wind,
                   D=D, Qv=Qv, seed=init_seed, voc_available=True, diag=diag,
                   voc_model=model, voc_obs_mode=obs_mode,
                   voc_window_set=window_set, voc_method=voc_method,
                   onset_seed=int(init_seed) + 7919,
                   onset_mode=onset_mode,
                   onset_thresh_mult=float(VOC_ONSET_THRESH_MULT
                                           if onset_thresh_mult is None
                                           else onset_thresh_mult),
                   onset_noise_rel=float(VOC_NOISE_REL
                                         if onset_noise_rel is None
                                         else onset_noise_rel))
    return result, True


def run_voc_only_tdoa_init(scenario, agent_positions, D, Qv, wind, n_trials,
                            init_seed, noise_std=None,
                            model=VOC_MODEL_DEFAULT,
                            obs_mode=VOC_OBS_MODE_DEFAULT,
                            window_set=VOC_WINDOW_SET_DEFAULT,
                            voc_method=None):
    """VOC-only fit (no fusion weighting, acoustic_center=None), but with
    Stage-1 TDOA-derived multi-start initialization instead of the uniform
    full-room init used by run_voc_only.

    This isolates the contribution of TDOA-informed initialization alone
    (MR-6): comparing this against run_voc_only (random init) shows how much
    of the fusion pipeline's accuracy gain over plain VOC-only is attributable
    to a better starting point for the Adam fit, versus the inverse-variance
    fusion weighting itself (the gap between this and full fusion).
    Under voc_method="onset" the multi-start init is unused (onset is not an
    optimization), so this arm differs from run_voc_only only by the clamp
    box; see the redesign note in main().
    Returns (predictions (n_trials, 2), voc_available)."""
    voc_method = _resolve_voc_method(voc_method)
    pos = scenario["receiver_positions"]
    voc = scenario["voc"]
    toa = scenario["acoustic_toa"][:, 0]

    agent_idx = map_positions_to_scenario(pos, agent_positions)
    agent_pos = pos[agent_idx]
    agent_toa = toa[agent_idx]
    voc_obs_all = get_voc_obs(voc, window_set)
    agent_voc = voc_obs_all[agent_idx]

    VOC_MIN_SIGNAL = 1e-6
    voc_available = agent_voc.sum() >= VOC_MIN_SIGNAL
    if not voc_available:
        center = np.array([(ROOM_X_MIN + ROOM_X_MAX) / 2.0,
                           (ROOM_Y_MIN + ROOM_Y_MAX) / 2.0])
        result = np.tile(center, (n_trials, 1))
        _record_single(scenario, agent_pos, result, "voc_only_tdoa_init", wind,
                       agent_toa=agent_toa, D=D, Qv=Qv, seed=init_seed,
                       voc_available=False, voc_method=voc_method)
        return result, False

    inits, _, bbox_min_t, bbox_max_t = stage1_tdoa(
        agent_pos, agent_toa, n_trials, seed=init_seed,
        noise_std=TOA_NOISE_STD if noise_std is None else noise_std,
    )
    # Use the per-trial-0 bounding box (shared across trials at noise_std=0,
    # and a reasonable common envelope under noise) as the clip region.
    bbox_min = bbox_min_t[0]
    bbox_max = bbox_max_t[0]

    diag = {} if recorder.is_active() else None
    result, _ = stage2_pinn(agent_pos, agent_voc, wind, inits,
                            bbox_min, bbox_max, D, Qv,
                            acoustic_center=None, acoustic_var=None,
                            diag=diag, model=model, obs_mode=obs_mode,
                            window_set=window_set, voc_method=voc_method,
                            voc_series=voc[agent_idx],
                            onset_seed=int(init_seed) + 7919)
    _record_single(scenario, agent_pos, result, "voc_only_tdoa_init", wind,
                   agent_toa=agent_toa, D=D, Qv=Qv, seed=init_seed,
                   voc_available=True, diag=diag, voc_model=model,
                   voc_obs_mode=obs_mode, voc_window_set=window_set,
                   voc_method=voc_method, onset_seed=int(init_seed) + 7919)
    return result, True


def run_tdoa_only(scenario, agent_positions, n_trials, noise_std=None,
                  bias_std=0.0, seed=None, bias_seed=None):
    """Stage 1 only — return the per-trial TDOA estimate (n_trials, 2).

    Each trial is an independent noisy-ToA realization, so the spread across
    trials reflects timing-noise variance. At noise_std = 0 all trials are
    identical (the exact TDOA estimate, tiled)."""
    if noise_std is None:
        noise_std = TOA_NOISE_STD
    pos = scenario["receiver_positions"]
    toa = scenario["acoustic_toa"][:, 0]
    agent_idx = map_positions_to_scenario(pos, agent_positions)
    agent_pos = pos[agent_idx]
    agent_toa = toa[agent_idx]
    # Seed policy. Callers pass `seed` explicitly -- normally the fusion run's
    # seed, make_seed(scenario_index, N, ROLE_FUSION) -- so TDOA-only shares
    # the fusion run's noise realizations and every comparison is paired.
    # Without it, the seed is derived from the agent positions and noise
    # level.
    if seed is None:
        seed = make_seed(int(round(agent_pos.sum() * 1e3)),
                         int(round(noise_std * 1e9)),
                         int(round(bias_std * 1e9)))
    _, anchors, _, _ = stage1_tdoa(agent_pos, agent_toa, n_trials, seed=seed,
                                   noise_std=noise_std, bias_std=bias_std,
                                   bias_seed=bias_seed)
    _record_single(scenario, agent_pos, anchors, "tdoa_only",
                   scenario["wind_vector"], agent_toa=agent_toa,
                   seed=int(seed), toa_noise_std=float(noise_std),
                   toa_bias_std=float(bias_std),
                   bias_seed=(-1 if bias_seed is None else int(bias_seed)))
    return anchors


def evaluate_modality_ablation(scenarios, agents_per_n, ns=ABLATION_NS,
                               include_tdoa_init=True):
    """Evaluate VOC-only, acoustic-only, and fusion for each N in ns.

    `include_tdoa_init=False` drops the voc_only_tdoa_init arm, which tests
    multi-start initialization of the magnitude fit and has no counterpart
    in the arrival-time estimator. The other three arms are unchanged (same
    seeds), so their rows are identical with or without it.

    Output JSON structure:
        scenario_XX -> str(N) -> {voc_only, tdoa_only, fusion}
    """
    results = {}
    for sc in scenarios:
        truth = sc["source_location"]
        sc_results = {"index": sc["index"],
                      "truth_xy": [float(truth[0]), float(truth[1])]}

        for N in ns:
            agent_positions = agents_per_n[N]["positions"]

            # VOC only (random init)
            xs_voc, _ = run_voc_only(
                sc, agent_positions,
                D=D_DEFAULT, Qv=QV_DEFAULT, wind=sc["wind_vector"],
                n_trials=TRIALS,
                init_seed=make_seed(sc["index"], N, ROLE_VOC_ONLY),
            )
            errs_voc = [float(np.linalg.norm(xs_voc[t] - truth))
                        for t in range(TRIALS)]

            # VOC only, TDOA-init (MR-6): isolates the contribution of
            # TDOA-informed initialization alone, without fusion weighting.
            if include_tdoa_init:
                xs_voc_tdoa_init, _ = run_voc_only_tdoa_init(
                    sc, agent_positions,
                    D=D_DEFAULT, Qv=QV_DEFAULT, wind=sc["wind_vector"],
                    n_trials=TRIALS,
                    init_seed=make_seed(sc["index"], N, ROLE_VOC_ONLY),
                )
                errs_voc_tdoa_init = [float(np.linalg.norm(xs_voc_tdoa_init[t] - truth))
                                      for t in range(TRIALS)]

            # TDOA only. Paired with the fusion run below: same seed means
            # the same 50 ToA noise realizations underlie both, which is what
            # a paired significance test requires.
            xs_ac = run_tdoa_only(sc, agent_positions, TRIALS,
                                  seed=make_seed(sc["index"], N, ROLE_FUSION))
            errs_ac = [float(np.linalg.norm(xs_ac[t] - truth))
                       for t in range(TRIALS)]

            # Fusion
            xs_fus, voc_weight_fus = run_pipeline(
                sc, agent_positions,
                D=D_DEFAULT, Qv=QV_DEFAULT, wind=sc["wind_vector"],
                n_trials=TRIALS,
                init_seed=make_seed(sc["index"], N, ROLE_FUSION),
            )
            errs_fus = [float(np.linalg.norm(xs_fus[t] - truth))
                        for t in range(TRIALS)]

            # Key order kept as before so the JSON stays byte-identical.
            cell = {"voc_only": trials_stats(errs_voc)}
            if include_tdoa_init:
                cell["voc_only_tdoa_init"] = trials_stats(errs_voc_tdoa_init)
            cell["tdoa_only"] = trials_stats(errs_ac)
            cell["fusion"] = {**trials_stats(errs_fus),
                              "voc_weight": float(voc_weight_fus)}
            sc_results[str(N)] = cell

        results[sc["name"]] = sc_results
        compact = "  ".join(
            f"N={N}  voc={sc_results[str(N)]['voc_only']['mean']:5.2f}m"
            + (f"  voc_ti={sc_results[str(N)]['voc_only_tdoa_init']['mean']:5.2f}m"
               if include_tdoa_init else "") +
            f"  tdoa={sc_results[str(N)]['tdoa_only']['mean']:5.2f}m"
            f"  fus={sc_results[str(N)]['fusion']['mean']:5.2f}m"
            for N in ns
        )
        print(f"  {sc['name']}: {compact}", flush=True)
    return results


def plot_modality_ablation(results, fig_path, ns=ABLATION_NS):
    names = sorted(results.keys(), key=lambda k: results[k]["index"])
    x = np.arange(len(names))
    width = 0.18
    colors = {"voc_only": "tab:green", "voc_only_tdoa_init": "tab:olive",
              "tdoa_only": "tab:orange", "fusion": "tab:blue"}

    fig, axes = plt.subplots(len(ns), 1,
                             figsize=(max(14, 0.5 * len(names) + 4),
                                      4.5 * len(ns)),
                             sharex=True)
    if len(ns) == 1:
        axes = [axes]

    mods = [("voc_only", "VOC only (random init)"),
            ("voc_only_tdoa_init", "VOC only (TDOA init)"),
            ("tdoa_only", "TDOA only"),
            ("fusion", "Fusion")]
    offsets = np.linspace(-(len(mods) - 1) / 2, (len(mods) - 1) / 2, len(mods))

    for ax, N in zip(axes, ns):
        for off, (mod, label) in zip(offsets, mods):
            means = np.array([results[n][str(N)][mod]["mean"] for n in names])
            cis   = np.array([results[n][str(N)][mod]["ci95"] for n in names])
            ax.bar(x + off * width, means, width, yerr=cis,
                   label=label, color=colors[mod], capsize=2, ecolor="black")
        ax.set_xticks(x)
        ax.set_xticklabels([str(results[n]["index"]) for n in names])
        ax.set_ylabel("Localization MAE (m)")
        ax.set_title(f"Signal modality ablation  (N = {N} agents)"
                     "  |  error bars = 95% CI")
        ax.legend(loc="upper right")
        ax.grid(alpha=0.3, axis="y")

    axes[-1].set_xlabel("Scenario index")
    fig.tight_layout()
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Evaluation 3b: per-source-position fusion MAE across the full N sweep (MoR-3)
# ---------------------------------------------------------------------------

def evaluate_voc_processing(scenarios, agents_per_n, ns=ABLATION_NS):
    """Sweep the Stage-2 forward model, observation reduction and time windows.

    Two axes:

      - observation reduction: averaging across time windows and sensing
        heights may discard transient and vertical plume information
        -> the obs_mode axis (avg / height / time / time_height).
      - forward-model fidelity: the data are 3D transient, the default
        inverse model is 2D steady-state
        -> the model axis (steady2d / steady3d / transient3d).

    Both steady models are time-independent by construction, so `time` mode
    under them is a null control: any gain there would indicate a bug, and any
    gain under transient3d is attributable to the physics rather than to the
    extra fitted quantities.

    The window axis contrasts the standard windows against front-capturing
    ones; measured onsets in this dataset fall between 1 and 10 s, entirely
    inside the standard early window.

    Every axis here parameterizes the concentration-magnitude fit, so this
    sweep always runs voc_method="greens", independent of --voc-method.
    """
    combos = [
        ("steady2d",    "avg",         "standard"),    # default configuration
        ("steady2d",    "height",      "standard"),
        ("steady2d",    "time",        "standard"),   # null control
        ("steady3d",    "avg",         "standard"),
        ("steady3d",    "height",      "standard"),
        ("transient3d", "avg",         "standard"),
        ("transient3d", "time",        "standard"),
        ("transient3d", "time_height", "standard"),
        ("transient3d", "time",        "front"),
        ("transient3d", "time_height", "front"),
    ]
    results = {str(N): {} for N in ns}
    for N in ns:
        agent_positions = agents_per_n[N]["positions"]
        print(f"  N={N}", flush=True)
        for model, obs_mode, window_set in combos:
            tag = f"{model}|{obs_mode}|{window_set}"
            voc_errs, fus_errs = [], []
            for sc in scenarios:
                truth = sc["source_location"]
                with recorder.arm(voc_combo=tag, N=N):
                    xs_voc, _ = run_voc_only(
                        sc, agent_positions, D_DEFAULT, QV_DEFAULT,
                        sc["wind_vector"], TRIALS,
                        make_seed(sc["index"], N, ROLE_VOC_ONLY),
                        model=model, obs_mode=obs_mode, window_set=window_set,
                        voc_method="greens")
                    xs_fus, _ = run_pipeline(
                        sc, agent_positions, D_DEFAULT, QV_DEFAULT,
                        sc["wind_vector"], TRIALS,
                        make_seed(sc["index"], N, ROLE_FUSION),
                        model=model, obs_mode=obs_mode, window_set=window_set,
                        voc_method="greens")
                voc_errs.extend(float(np.linalg.norm(xs_voc[t] - truth))
                                for t in range(TRIALS))
                fus_errs.extend(float(np.linalg.norm(xs_fus[t] - truth))
                                for t in range(TRIALS))
            results[str(N)][tag] = {"voc_only": trials_stats(voc_errs),
                                    "fusion": trials_stats(fus_errs)}
            print(f"    {tag:38s} voc={results[str(N)][tag]['voc_only']['mean']:7.3f} m"
                  f"  fusion={results[str(N)][tag]['fusion']['mean']:6.3f} m",
                  flush=True)
    return results


def evaluate_voc_method(scenarios, agents_per_n, ns=NS):
    """Compare the concentration-magnitude (Green's-function) VOC stage against onset-time.

    TDOA-only is included at the same seeds so every comparison in the
    output is paired.
    """
    results = {str(N): {} for N in ns}
    for N in ns:
        agent_positions = agents_per_n[N]["positions"]
        for method in ("greens", "onset"):
            voc_errs, fus_errs, tdoa_errs, weights = [], [], [], []
            for sc in scenarios:
                truth = sc["source_location"]
                seed_f = make_seed(sc["index"], N, ROLE_FUSION)
                seed_v = make_seed(sc["index"], N, ROLE_VOC_ONLY)
                with recorder.arm(voc_method_arm=method, N=N):
                    xs_voc, _ = run_voc_only(
                        sc, agent_positions, D_DEFAULT, QV_DEFAULT,
                        sc["wind_vector"], TRIALS, seed_v, voc_method=method)
                    xs_fus, w = run_pipeline(
                        sc, agent_positions, D_DEFAULT, QV_DEFAULT,
                        sc["wind_vector"], TRIALS, seed_f, voc_method=method)
                    xs_td = run_tdoa_only(sc, agent_positions, TRIALS,
                                          seed=seed_f)
                voc_errs.extend(float(np.linalg.norm(xs_voc[t] - truth))
                                for t in range(TRIALS))
                fus_errs.extend(float(np.linalg.norm(xs_fus[t] - truth))
                                for t in range(TRIALS))
                tdoa_errs.extend(float(np.linalg.norm(xs_td[t] - truth))
                                 for t in range(TRIALS))
                weights.append(float(w))
            results[str(N)][method] = {
                "voc_only": trials_stats(voc_errs),
                "fusion": trials_stats(fus_errs),
                "tdoa_only": trials_stats(tdoa_errs),
                "w_voc_mean": float(np.mean(weights)),
            }
            r = results[str(N)][method]
            print(f"  N={N:2d} {method:7s} voc={r['voc_only']['mean']:7.3f} "
                  f"fusion={r['fusion']['mean']:6.3f} "
                  f"tdoa={r['tdoa_only']['mean']:6.3f} "
                  f"w_voc={r['w_voc_mean']:.3f}", flush=True)
    return results


def evaluate_onset_sensitivity(scenarios, agents_per_n, ns=ABLATION_NS,
                               sweeps=None):
    """Sensitivity of the onset VOC stage to its three free choices.

    `sweeps` optionally restricts the knobs and values, as a list of
    (knob, values) pairs; e.g. [("thresh_mult", [0, 10, 50])] for the
    detector-threshold panel of Fig. 7. Every value uses the canonical seeds,
    so a restricted run reproduces the corresponding rows of the full sweep.

    This tests whether the fusion gain of the arrival-time stage survives the
    choices made inside it.

    The three knobs, each swept with the other two at their defaults:

    ``thresh_mult``  absolute limit of detection, in multiples of the
                     concentration-noise std. 0 means no absolute threshold at
                     all, falling back to the fraction-of-own-peak criterion.
                     This is the knob most likely to be challenged, because a
                     poorly set threshold is documented to be *worse* than
                     none: it admits a sparse tail of false early onsets at
                     agents that saw nothing.
    ``noise_rel``    relative concentration-noise std. Sets how much sensor
                     noise the method has to survive.
    ``mode``         along-wind only, hybrid, or range-trilateration. The
                     geometric argument in voc_onset.py predicts `range` almost
                     never applies at these densities; this measures it.

    TDOA-only is evaluated at the same seeds inside every configuration, so the
    fusion-versus-TDOA comparison stays paired within each cell and the
    reversal can be checked configuration by configuration rather than only on
    average.
    """
    if sweeps is None:
        sweeps = [("thresh_mult", ONSET_THRESH_MULT_SWEEP),
                  ("noise_rel", ONSET_NOISE_REL_SWEEP),
                  ("mode", ONSET_MODE_SWEEP)]
    results = {str(N): {} for N in ns}
    for N in ns:
        agent_positions = agents_per_n[N]["positions"]
        for knob, values in sweeps:
            for val in values:
                kw = {"onset_thresh_mult": None, "onset_noise_rel": None,
                      "onset_mode": VOC_ONSET_MODE_DEFAULT}
                kw[f"onset_{knob}"] = val
                tag = f"{knob}={val}"
                # Label rows with voc_combo so 8-Analysis.py --sub-arm can
                # select one configuration without any change to that script.
                voc_errs, fus_errs, tdoa_errs, weights = [], [], [], []
                for sc in scenarios:
                    truth = sc["source_location"]
                    seed_f = make_seed(sc["index"], N, ROLE_FUSION)
                    seed_v = make_seed(sc["index"], N, ROLE_VOC_ONLY)
                    with recorder.arm(voc_combo=tag, onset_knob=knob, N=N):
                        xs_voc, _ = run_voc_only(
                            sc, agent_positions, D_DEFAULT, QV_DEFAULT,
                            sc["wind_vector"], TRIALS, seed_v,
                            voc_method="onset", **kw)
                        xs_fus, w = run_pipeline(
                            sc, agent_positions, D_DEFAULT, QV_DEFAULT,
                            sc["wind_vector"], TRIALS, seed_f,
                            voc_method="onset", **kw)
                        xs_td = run_tdoa_only(sc, agent_positions, TRIALS,
                                              seed=seed_f)
                    voc_errs.extend(float(np.linalg.norm(xs_voc[t] - truth))
                                    for t in range(TRIALS))
                    fus_errs.extend(float(np.linalg.norm(xs_fus[t] - truth))
                                    for t in range(TRIALS))
                    tdoa_errs.extend(float(np.linalg.norm(xs_td[t] - truth))
                                     for t in range(TRIALS))
                    weights.append(float(w))
                results[str(N)][tag] = {
                    "knob": knob, "value": val,
                    "voc_only": trials_stats(voc_errs),
                    "fusion": trials_stats(fus_errs),
                    "tdoa_only": trials_stats(tdoa_errs),
                    "w_voc_mean": float(np.mean(weights)),
                }
                r = results[str(N)][tag]
                flag = ("  <-- default" if (
                    (knob == "thresh_mult" and val == VOC_ONSET_THRESH_MULT)
                    or (knob == "noise_rel" and val == VOC_NOISE_REL)
                    or (knob == "mode" and val == VOC_ONSET_MODE_DEFAULT))
                    else "")
                beats = ("fusion<tdoa"
                         if r["fusion"]["mean"] < r["tdoa_only"]["mean"]
                         else "fusion>=tdoa")
                print(f"  N={N:2d} {tag:22s} voc={r['voc_only']['mean']:7.3f} "
                      f"fusion={r['fusion']['mean']:6.3f} "
                      f"tdoa={r['tdoa_only']['mean']:6.3f} "
                      f"w_voc={r['w_voc_mean']:.3f}  {beats}{flag}",
                      flush=True)
    return results


# Wind-input error sweep for the arrival-time Stage 2 (Fig. 6, Table V(a)).
# One factor at a time around a shared zero-error reference. Speed errors are
# relative to the true speed; direction errors rotate the supplied wind
# counter-clockwise by the given angle in degrees. +-50 % and +-45 deg are
# stress settings (45 deg is a full step between adjacent simulated wind
# directions); the others are sensitivity settings.
WIND_SPEED_ERR_SWEEP = [-0.50, -0.25, -0.10, 0.10, 0.25, 0.50]
WIND_DIR_ERR_SWEEP_DEG = [-45.0, -20.0, -10.0, 10.0, 20.0, 45.0]


def perturb_wind(wind, speed_err=0.0, dir_err_deg=0.0):
    """Supplied wind u' = (1 + speed_err) * R(dir_err_deg) * u (2D).

    A zero wind stays exactly zero, so calm scenarios receive the same input
    under every condition.
    """
    u = np.asarray(wind, dtype=np.float64).ravel()[:2]
    if not np.any(u):
        return np.zeros(2)
    if speed_err == 0.0 and dir_err_deg == 0.0:
        return u.copy()                      # reference: bitwise the true wind
    th = np.deg2rad(float(dir_err_deg))
    c, s_ = np.cos(th), np.sin(th)
    rot = np.array([c * u[0] - s_ * u[1], s_ * u[0] + c * u[1]])
    return (1.0 + float(speed_err)) * rot


def wind_conditions(speed_errs=None, dir_errs_deg=None):
    """Reference plus one-at-a-time conditions: [(tag, speed_err, dir_err)]."""
    speed_errs = WIND_SPEED_ERR_SWEEP if speed_errs is None else speed_errs
    dir_errs_deg = WIND_DIR_ERR_SWEEP_DEG if dir_errs_deg is None else dir_errs_deg
    conds = [("reference", 0.0, 0.0)]
    conds += [(f"speed{e:+.2f}", float(e), 0.0) for e in speed_errs]
    conds += [(f"dir{d:+.0f}deg", 0.0, float(d)) for d in dir_errs_deg]
    return conds


def evaluate_wind_error(scenarios, agents_per_n, ns=ABLATION_NS,
                        speed_errs=None, dir_errs_deg=None):
    """Sensitivity of Stage 2 to errors in the wind vector it is given.

    The generating wind, the saved observations and the trial seeds are the
    same in every condition: each condition reuses the canonical fusion and
    VOC-only seeds, so its 50 ToA-noise and 50 concentration-noise draws per
    scenario are those of the reference, and the reference is the canonical
    run itself. Only the wind passed to Stage 2 differs. TDOA-only does not
    use the wind and is evaluated once per (scenario, N) at the fusion seed.

    Output JSON: str(N) -> {"tdoa_only": stats, tag: {"speed_err",
    "dir_err_deg", "voc_only": stats, "fusion": stats, "w_voc_mean"}}.
    Stats pool all scenarios given; the paper summaries (windy cases,
    paired per-scenario differences) are computed from the per-trial record.
    """
    conds = wind_conditions(speed_errs, dir_errs_deg)
    results = {str(N): {} for N in ns}
    for N in ns:
        agent_positions = agents_per_n[N]["positions"]
        td_errs = []
        for sc in scenarios:
            truth = sc["source_location"]
            with recorder.arm(wind_condition="reference", wind_speed_err=0.0,
                              wind_dir_err_deg=0.0, N=N):
                xs_td = run_tdoa_only(sc, agent_positions, TRIALS,
                                      seed=make_seed(sc["index"], N, ROLE_FUSION))
            td_errs.extend(float(np.linalg.norm(xs_td[t] - truth))
                           for t in range(TRIALS))
        results[str(N)]["tdoa_only"] = trials_stats(td_errs)
        for tag, se, de in conds:
            voc_errs, fus_errs, weights = [], [], []
            for sc in scenarios:
                truth = sc["source_location"]
                w_sup = perturb_wind(sc["wind_vector"], se, de)
                with recorder.arm(wind_condition=tag, wind_speed_err=se,
                                  wind_dir_err_deg=de, N=N):
                    xs_voc, _ = run_voc_only(
                        sc, agent_positions, D_DEFAULT, QV_DEFAULT, w_sup,
                        TRIALS, make_seed(sc["index"], N, ROLE_VOC_ONLY))
                    xs_fus, w = run_pipeline(
                        sc, agent_positions, D_DEFAULT, QV_DEFAULT, w_sup,
                        TRIALS, make_seed(sc["index"], N, ROLE_FUSION))
                voc_errs.extend(float(np.linalg.norm(xs_voc[t] - truth))
                                for t in range(TRIALS))
                fus_errs.extend(float(np.linalg.norm(xs_fus[t] - truth))
                                for t in range(TRIALS))
                weights.append(float(w))
            results[str(N)][tag] = {
                "speed_err": se, "dir_err_deg": de,
                "voc_only": trials_stats(voc_errs),
                "fusion": trials_stats(fus_errs),
                "w_voc_mean": float(np.mean(weights)),
            }
            r = results[str(N)][tag]
            print(f"  N={N:2d} {tag:12s} voc={r['voc_only']['mean']:7.3f} "
                  f"fusion={r['fusion']['mean']:6.3f} "
                  f"tdoa={results[str(N)]['tdoa_only']['mean']:6.3f} "
                  f"w_voc={r['w_voc_mean']:.3f}", flush=True)
    return results


def evaluate_per_source_mae_full(scenarios, agents_per_n, ns: list = NS):
    """Fusion MAE for every (scenario, N) pair across the full N sweep `ns`
    (default NS = [1, 2, 5, 10, 20, 50]), extending the per-source-position
    breakdown in Evaluation 3 (which only covers ABLATION_NS=[5,10,20]).

    Reuses the canonical fusion seed (ROLE_FUSION), so values at N in
    ABLATION_NS are byte-identical to results_modality_ablation.json.

    Output JSON structure:
        scenario_XX -> {"index", "truth_xy", str(N): {mean, std, ci95,
                        median, p90, success_rate_*, trials}}
    """
    results = {}
    for sc in scenarios:
        truth = sc["source_location"]
        sc_results = {"index": sc["index"],
                      "truth_xy": [float(truth[0]), float(truth[1])]}

        for N in ns:
            agent_positions = agents_per_n[N]["positions"]
            xs_fus, _ = run_pipeline(
                sc, agent_positions,
                D=D_DEFAULT, Qv=QV_DEFAULT, wind=sc["wind_vector"],
                n_trials=TRIALS,
                init_seed=make_seed(sc["index"], N, ROLE_FUSION),
            )
            errs_fus = [float(np.linalg.norm(xs_fus[t] - truth))
                        for t in range(TRIALS)]
            sc_results[str(N)] = trials_stats(errs_fus)

        results[sc["name"]] = sc_results
        compact = "  ".join(f"N={N}={sc_results[str(N)]['mean']:5.2f}m"
                            for N in ns)
        print(f"  {sc['name']}: {compact}", flush=True)
    return results


def plot_per_source_mae_full(results, fig_path, ns: list = NS):
    """Heatmap of fusion MAE: rows = scenarios (source positions),
    columns = N (number of agent plants)."""
    names = sorted(results.keys(), key=lambda k: results[k]["index"])
    mae = np.array([[results[n][str(N)]["mean"] for N in ns] for n in names])

    fig_h = max(4.0, 0.35 * len(names) + 1.5)
    fig, ax = plt.subplots(figsize=(2.0 * len(ns) + 2, fig_h))
    im = ax.imshow(mae, aspect="auto", cmap="viridis_r")
    ax.set_xticks(range(len(ns)))
    ax.set_xticklabels([str(N) for N in ns])
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([str(results[n]["index"]) for n in names])
    ax.set_xlabel("Number of agent plants (N)")
    ax.set_ylabel("Scenario index (source position)")
    ax.set_title("Fusion MAE by source position and N (m)")

    for i in range(mae.shape[0]):
        for j in range(mae.shape[1]):
            ax.text(j, i, f"{mae[i, j]:.2f}", ha="center", va="center",
                   color="white" if mae[i, j] > mae.max() * 0.5 else "black",
                   fontsize=8)

    fig.colorbar(im, ax=ax, label="MAE (m)")
    fig.tight_layout()
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Evaluation 4: VOC sensor threshold tiers
# ---------------------------------------------------------------------------

def compute_voc_thresholds(scenarios):
    """Compute the 25/50/75/95 percentiles of all non-zero VOC readings across
    every scenario and every receiver. Fills the runtime entries in the
    module-level VOC_THRESHOLDS dict and returns it."""
    parts = []
    for sc in scenarios:
        v = sc["voc"].ravel()
        parts.append(v[v > 0])
    all_vocs = np.concatenate(parts) if parts else np.array([0.0])
    p25 = float(np.percentile(all_vocs, 25))
    p50 = float(np.percentile(all_vocs, 50))
    p75 = float(np.percentile(all_vocs, 75))
    p95 = float(np.percentile(all_vocs, 95))
    VOC_THRESHOLDS["P25"] = p25
    VOC_THRESHOLDS["P50"] = p50
    VOC_THRESHOLDS["P75"] = p75
    VOC_THRESHOLDS["P95"] = p95
    print(
        "  VOC thresholds  "
        f"P25={p25:.3e}  P50={p50:.3e}  P75={p75:.3e}  P95={p95:.3e}",
        flush=True,
    )
    return dict(VOC_THRESHOLDS)


def _run_voc_only_with_clip(scenario, agent_positions, D, Qv, wind,
                            n_trials, init_seed, voc_threshold):
    """Run VOC-only pipeline with raw-VOC readings below `voc_threshold`
    zeroed out before Stage 2."""
    if voc_threshold and voc_threshold > 0.0:
        sc_clipped = dict(scenario)
        sc_clipped["voc"] = np.where(
            scenario["voc"] >= voc_threshold, scenario["voc"], 0.0
        )
        return run_voc_only(sc_clipped, agent_positions, D, Qv, wind,
                            n_trials, init_seed)
    return run_voc_only(scenario, agent_positions, D, Qv, wind,
                        n_trials, init_seed)


def evaluate_sensor_thresholds(scenarios, agent_positions_n10):
    """Evaluate VOC-only pipeline across VOC detection threshold tiers.

    The Ideal tier (threshold = 0) reuses the canonical VOC-only seed so its
    runs are byte-identical to the modality-ablation VOC-only baseline at
    N = 10. Non-Ideal tiers are independently seeded.
    """
    results = {}
    for tier_idx, (tier, threshold) in enumerate(VOC_THRESHOLDS.items()):
        if threshold is None:
            continue
        tier_results = {}
        for sc in scenarios:
            truth = sc["source_location"]
            if threshold <= 0.0:
                seed = make_seed(sc["index"], 10, ROLE_VOC_ONLY)
            else:
                seed = make_seed(EVAL_VOC_THRESH, sc["index"], tier_idx)
            xs_pred, _ = _run_voc_only_with_clip(
                sc, agent_positions_n10,
                D=D_DEFAULT, Qv=QV_DEFAULT, wind=sc["wind_vector"],
                n_trials=TRIALS,
                init_seed=seed,
                voc_threshold=threshold,
            )
            errs = [float(np.linalg.norm(xs_pred[t] - truth)) for t in range(TRIALS)]
            tier_results[sc["name"]] = {
                "index": sc["index"],
                **trials_stats(errs),
            }
        results[tier] = tier_results
        means = np.array([tier_results[s["name"]]["mean"] for s in scenarios])
        cis   = np.array([tier_results[s["name"]]["ci95"] for s in scenarios])
        print(
            f"  {tier:5s} thr={threshold:.3e}  "
            f"mean MAE={means.mean():5.2f} m  ±CI={cis.mean():.3f} m",
            flush=True,
        )
    return results


def plot_sensor_thresholds(results, fig_path):
    """One MAE line per VOC threshold tier with 95% CI shading (VOC-only pipeline)."""
    if not results:
        return
    tiers = list(results.keys())
    first_tier = results[tiers[0]]
    names = sorted(first_tier.keys(), key=lambda k: first_tier[k]["index"])
    indices = [first_tier[n]["index"] for n in names]

    palette = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple"]

    fig, ax = plt.subplots(figsize=(max(12, 0.4 * len(names) + 4), 5.8))
    for ti, tier in enumerate(tiers):
        means = np.array([results[tier][n]["mean"] for n in names])
        cis   = np.array([results[tier][n]["ci95"] for n in names])
        xs = np.arange(len(names))
        color = palette[ti % len(palette)]
        ax.plot(xs, means, marker="o", color=color, linewidth=1.8, label=tier)
        ax.fill_between(xs, means - cis, means + cis, color=color, alpha=0.15)

    ax.set_xticks(np.arange(len(names)))
    ax.set_xticklabels([str(i) for i in indices], rotation=0)
    ax.set_xlabel("Scenario index")
    ax.set_ylabel("Localization MAE (m)")
    ax.set_title("VOC-only sensor threshold tiers  (N = 10 agents)"
                 "  |  shading = 95% CI")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=9, title="Tier")
    fig.tight_layout()
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Evaluation 5: acoustic sensor threshold tiers
# ---------------------------------------------------------------------------

def compute_spl_thresholds(scenarios, agent_positions):
    """Compute the 25/50/75/95 percentiles of all valid (non-sentinel) SPL
    readings across every scenario at the given agent positions. Fills the
    runtime entries in the module-level SPL_THRESHOLDS dict and returns it."""
    all_spl = []
    for sc in scenarios:
        pos = sc["receiver_positions"]
        acoustic = sc["acoustic"][:, 0]
        agent_idx = map_positions_to_scenario(pos, agent_positions)
        agent_spl = acoustic[agent_idx]
        valid = agent_spl[agent_spl > SPL_FLOOR]
        all_spl.extend(valid.tolist())
    all_spl = np.array(all_spl)
    p25 = float(np.percentile(all_spl, 25))
    p50 = float(np.percentile(all_spl, 50))
    p75 = float(np.percentile(all_spl, 75))
    p95 = float(np.percentile(all_spl, 95))
    SPL_THRESHOLDS["P25"] = p25
    SPL_THRESHOLDS["P50"] = p50
    SPL_THRESHOLDS["P75"] = p75
    SPL_THRESHOLDS["P95"] = p95
    print(
        "  SPL thresholds  "
        f"P25={p25:.2f}  P50={p50:.2f}  P75={p75:.2f}  P95={p95:.2f}  dBSPL",
        flush=True,
    )
    return dict(SPL_THRESHOLDS)


def _run_tdoa_only_with_spl_clip(scenario, agent_positions, n_trials,
                                 spl_threshold, seed=None):
    """Gate agents by an SPL detection floor and run the TDOA-only pipeline.

    An agent whose SPL falls below `spl_threshold` is undetected, so BOTH its
    SPL and its ToA are set to the sentinel — you cannot time-stamp an arrival
    you cannot hear. TDOA then runs only on agents that clear the floor, and
    high thresholds eventually starve it below MIN_TDOA_SENSORS, triggering the
    proximity fallback."""
    if spl_threshold > SPL_FLOOR:
        sc_clipped = dict(scenario)
        below = ((scenario["acoustic"][:, 0] < spl_threshold)
                 & (scenario["acoustic"][:, 0] > SPL_FLOOR))
        ac = scenario["acoustic"].copy()
        toa = scenario["acoustic_toa"].copy()
        ac[below, 0] = -999.0
        toa[below, 0] = -999.0
        sc_clipped["acoustic"] = ac
        sc_clipped["acoustic_toa"] = toa
        return run_tdoa_only(sc_clipped, agent_positions, n_trials, seed=seed)
    return run_tdoa_only(scenario, agent_positions, n_trials, seed=seed)


def evaluate_tdoa_thresholds(scenarios, agent_positions_n10):
    """Evaluate TDOA-only pipeline across SPL detection threshold tiers
    (an agent below the SPL floor loses both its SPL and its ToA)."""
    results = {}
    for tier, threshold in SPL_THRESHOLDS.items():
        if threshold is None:
            continue
        tier_results = {}
        for sc in scenarios:
            truth = sc["source_location"]
            with recorder.arm(spl_tier=tier, spl_threshold=float(threshold),
                              N=10):
                xs_pred = _run_tdoa_only_with_spl_clip(
                    sc, agent_positions_n10,
                    n_trials=TRIALS, spl_threshold=threshold,
                    seed=make_seed(sc["index"], 10, ROLE_FUSION),
                )
            errs = [float(np.linalg.norm(xs_pred[t] - truth)) for t in range(TRIALS)]
            tier_results[sc["name"]] = {
                "index": sc["index"],
                **trials_stats(errs),
            }
        results[tier] = tier_results
        means = np.array([tier_results[s["name"]]["mean"] for s in scenarios])
        cis   = np.array([tier_results[s["name"]]["ci95"] for s in scenarios])
        print(
            f"  {tier:5s} thr={threshold:7.2f} dBSPL  "
            f"mean MAE={means.mean():5.2f} m  ±CI={cis.mean():.3f} m",
            flush=True,
        )
    return results


def plot_tdoa_thresholds(results, fig_path):
    """One MAE line per SPL threshold tier with 95% CI shading (TDOA-only)."""
    if not results:
        return
    tiers = list(results.keys())
    first_tier = results[tiers[0]]
    names = sorted(first_tier.keys(), key=lambda k: first_tier[k]["index"])
    indices = [first_tier[n]["index"] for n in names]

    palette = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple"]

    fig, ax = plt.subplots(figsize=(max(12, 0.4 * len(names) + 4), 5.8))
    for ti, tier in enumerate(tiers):
        means = np.array([results[tier][n]["mean"] for n in names])
        cis   = np.array([results[tier][n]["ci95"] for n in names])
        thr = SPL_THRESHOLDS[tier]
        label = f"{tier}" if tier == "Ideal" else f"{tier} ({thr:.1f} dBSPL)"
        xs = np.arange(len(names))
        color = palette[ti % len(palette)]
        ax.plot(xs, means, marker="o", color=color, linewidth=1.8, label=label)
        ax.fill_between(xs, means - cis, means + cis, color=color, alpha=0.15)

    ax.set_xticks(np.arange(len(names)))
    ax.set_xticklabels([str(i) for i in indices], rotation=0)
    ax.set_xlabel("Scenario index")
    ax.set_ylabel("Localization MAE (m)")
    ax.set_title("TDOA-only sensor threshold tiers  (N = 10 agents)"
                 "  |  shading = 95% CI")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=9, title="Tier")
    fig.tight_layout()
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Evaluation 6: bounding radius sensitivity sweep
# ---------------------------------------------------------------------------

def evaluate_bounding_radius(scenarios, agents_per_n,
                             radii: list = RADIUS_SWEEP,
                             ns: list = ABLATION_NS):
    """Sweep COARSE_RADIUS over `radii` and measure fusion and TDOA-only
    MAE at each N in `ns`.

    TDOA-only MAE does not depend on radius (Stage 1 returns the same estimate
    regardless; radius only sets the Stage 2 search box); it is included per N
    as a flat reference baseline.

    Output JSON structure:
        str(N) -> {
            "tdoa_ref": {"mean", "std", "ci95", "trials"},
            str(radius): {
                "fusion": {"mean", "std", "ci95", "trials"},
            },
            ...
        }
    """
    results = {str(N): {} for N in ns}

    for N in ns:
        agent_positions = agents_per_n[N]["positions"]
        print(f"  N={N}", end="", flush=True)

        # TDOA-only reference (radius-independent).
        ac_errs_all = []
        for sc in scenarios:
            truth = sc["source_location"]
            xs_ac = run_tdoa_only(sc, agent_positions, TRIALS,
                                  seed=make_seed(sc["index"], N, ROLE_FUSION))
            errs = [float(np.linalg.norm(xs_ac[t] - truth))
                    for t in range(TRIALS)]
            ac_errs_all.extend(errs)
        results[str(N)]["tdoa_ref"] = trials_stats(ac_errs_all)

        for radius in radii:
            _sweep_index(radius, RADIUS_SWEEP)          # validate level
            fus_errs_all = []
            for sc in scenarios:
                truth = sc["source_location"]
                # Paired sweep: every level reuses the canonical seed, so all levels
                # share the same ToA-jitter and concentration-noise draws and differ
                # only in the swept setting. The default level is the canonical run.
                seed = make_seed(sc["index"], N, ROLE_FUSION)
                xs_fus, _ = run_pipeline(
                    sc, agent_positions,
                    D=D_DEFAULT, Qv=QV_DEFAULT, wind=sc["wind_vector"],
                    n_trials=TRIALS,
                    init_seed=seed,
                    radius=radius,
                )
                errs = [float(np.linalg.norm(xs_fus[t] - truth))
                        for t in range(TRIALS)]
                fus_errs_all.extend(errs)

            results[str(N)][str(radius)] = {
                "fusion": trials_stats(fus_errs_all),
            }
            print(f"  r={radius:.1f}→{results[str(N)][str(radius)]['fusion']['mean']:.2f}m",
                  end="", flush=True)
        print(flush=True)

    return results


def plot_bounding_radius(results, fig_path, radii=RADIUS_SWEEP, ns=ABLATION_NS):
    """One subplot per N.  Each subplot shows fusion MAE ± 95% CI across radii,
    with a horizontal dashed line for the acoustic-only reference."""
    fig, axes = plt.subplots(len(ns), 1,
                             figsize=(8, 4.0 * len(ns)),
                             sharex=True)
    if len(ns) == 1:
        axes = [axes]

    palette = ["tab:blue", "tab:orange", "tab:green"]

    for ax, N, color in zip(axes, ns, palette):
        N_str = str(N)
        fus_means = np.array([results[N_str][str(r)]["fusion"]["mean"]
                               for r in radii])
        fus_cis   = np.array([results[N_str][str(r)]["fusion"]["ci95"]
                               for r in radii])
        ac_ref = results[N_str]["tdoa_ref"]["mean"]

        ax.plot(radii, fus_means, marker="o", color=color,
                linewidth=2.0, label="Fusion (mean MAE)")
        ax.fill_between(radii, fus_means - fus_cis, fus_means + fus_cis,
                        color=color, alpha=0.20, label="95% CI")
        ax.axhline(ac_ref, color="black", linewidth=1.4, linestyle="--",
                   label=f"TDOA-only ref ({ac_ref:.2f} m)")
        # Mark the default radius.
        ax.axvline(COARSE_RADIUS, color="gray", linewidth=1.0,
                   linestyle=":", label=f"Default radius ({COARSE_RADIUS} m)")

        ax.set_ylabel("Localization MAE (m)")
        ax.set_title(f"Bounding radius sensitivity  (N = {N} agents)")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)

    axes[-1].set_xlabel("Bounding radius (m)")
    axes[-1].set_xticks(radii)
    fig.tight_layout()
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)



# ---------------------------------------------------------------------------
# Evaluation 7: ToA timing-noise sensitivity sweep
# ---------------------------------------------------------------------------

def evaluate_toa_noise(scenarios, agents_per_n,
                       noise_levels: list = TOA_NOISE_SWEEP,
                       ns: list = ABLATION_NS):
    """Sweep the ToA AWGN std and measure TDOA-only, VOC-only, and fusion MAE
    (pooled over all scenarios and trials) at each N in `ns`.

    VOC-only does not depend on ToA noise, so it is a flat reference — the
    crossover where TDOA-only MAE rises above the VOC-only line marks the
    timing-noise level beyond which VOC becomes the more reliable modality.

    Output JSON structure:
        str(N) -> {
            "voc_ref": {"mean", "std", "ci95", "trials"},
            str(noise_std): {
                "tdoa_only": {...},
                "fusion":    {...},
            },
            ...
        }
    """
    results = {str(N): {} for N in ns}

    for N in ns:
        agent_positions = agents_per_n[N]["positions"]
        print(f"  N={N}", flush=True)

        # VOC-only reference (noise-independent). Uses the canonical VOC-only
        # seed so it matches the ablation VOC-only baseline at the same N.
        voc_errs_all = []
        for sc in scenarios:
            truth = sc["source_location"]
            xs_voc, _ = run_voc_only(
                sc, agent_positions,
                D=D_DEFAULT, Qv=QV_DEFAULT, wind=sc["wind_vector"],
                n_trials=TRIALS,
                init_seed=make_seed(sc["index"], N, ROLE_VOC_ONLY),
            )
            voc_errs_all.extend(float(np.linalg.norm(xs_voc[t] - truth))
                                for t in range(TRIALS))
        results[str(N)]["voc_ref"] = trials_stats(voc_errs_all)

        for nz in noise_levels:
            _sweep_index(nz, TOA_NOISE_SWEEP)           # validate level
            tdoa_errs_all, fus_errs_all = [], []
            for sc in scenarios:
                truth = sc["source_location"]

                # Paired sweep: every level reuses the canonical seed, so all levels
                # share the same standard-normal jitter and concentration-noise draws and differ
                # only in the jitter scale sigma_t. The default level is the canonical run.
                _pair_seed = make_seed(sc["index"], N, ROLE_FUSION)
                xs_tdoa = run_tdoa_only(sc, agent_positions, TRIALS,
                                        noise_std=nz, seed=_pair_seed)
                tdoa_errs_all.extend(float(np.linalg.norm(xs_tdoa[t] - truth))
                                     for t in range(TRIALS))

                fus_seed = _pair_seed      # TDOA-only and fusion: same draws
                xs_fus, _ = run_pipeline(
                    sc, agent_positions,
                    D=D_DEFAULT, Qv=QV_DEFAULT, wind=sc["wind_vector"],
                    n_trials=TRIALS,
                    init_seed=fus_seed,
                    noise_std=nz,
                )
                fus_errs_all.extend(float(np.linalg.norm(xs_fus[t] - truth))
                                    for t in range(TRIALS))

            results[str(N)][str(nz)] = {
                "tdoa_only": trials_stats(tdoa_errs_all),
                "fusion":    trials_stats(fus_errs_all),
            }
            print(f"    sigma_t={nz*1e3:6.2f} ms  "
                  f"tdoa={results[str(N)][str(nz)]['tdoa_only']['mean']:6.3f} m  "
                  f"fusion={results[str(N)][str(nz)]['fusion']['mean']:6.3f} m  "
                  f"(voc_ref={results[str(N)]['voc_ref']['mean']:.3f} m)",
                  flush=True)

    return results


def plot_toa_noise(results, fig_path, noise_levels=TOA_NOISE_SWEEP,
                   ns=ABLATION_NS):
    """One subplot per N: TDOA-only and fusion MAE vs ToA noise std, with the
    flat VOC-only reference. x-axis in milliseconds (log scale, 0 shown as the
    left tick)."""
    fig, axes = plt.subplots(len(ns), 1, figsize=(8, 4.0 * len(ns)),
                             sharex=True)
    if len(ns) == 1:
        axes = [axes]

    # Represent 0 ms on a log axis by a small positive floor for plotting only.
    ms = np.array(noise_levels) * 1e3
    x_plot = np.where(ms <= 0, 1e-3, ms)

    for ax, N in zip(axes, ns):
        N_str = str(N)
        tdoa_means = np.array([results[N_str][str(nz)]["tdoa_only"]["mean"]
                               for nz in noise_levels])
        tdoa_cis   = np.array([results[N_str][str(nz)]["tdoa_only"]["ci95"]
                               for nz in noise_levels])
        fus_means  = np.array([results[N_str][str(nz)]["fusion"]["mean"]
                               for nz in noise_levels])
        voc_ref = results[N_str]["voc_ref"]["mean"]

        ax.plot(x_plot, tdoa_means, marker="o", color="tab:orange",
                linewidth=2.0, label="TDOA only")
        ax.fill_between(x_plot, tdoa_means - tdoa_cis, tdoa_means + tdoa_cis,
                        color="tab:orange", alpha=0.20)
        ax.plot(x_plot, fus_means, marker="s", color="tab:blue",
                linewidth=2.0, label="Fusion")
        ax.axhline(voc_ref, color="tab:green", linewidth=1.6, linestyle="--",
                   label=f"VOC-only ref ({voc_ref:.2f} m)")

        ax.set_xscale("log")
        ax.set_ylabel("Localization MAE (m)")
        ax.set_title(f"ToA timing-noise sensitivity  (N = {N} agents)")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3, which="both")

    axes[-1].set_xlabel("ToA noise std (ms, log scale; leftmost = 0)")
    fig.tight_layout()
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)



# ---------------------------------------------------------------------------
# Evaluation 7b: Reverberant multipath ToA bias sensitivity sweep (CC-2)
# ---------------------------------------------------------------------------

def evaluate_toa_bias(scenarios, agents_per_n,
                      bias_levels: list = TOA_BIAS_SWEEP,
                      ns: list = ABLATION_NS):
    """Sweep a fixed per-agent clock offset on top of the default jitter
    (TOA_NOISE_STD) and measure TDOA-only, VOC-only, and fusion MAE.

    Bias model: one signed Gaussian offset per agent, drawn once per
    (scenario, N) from make_seed(EVAL_TOA_BIAS, scenario, N), held fixed
    across the 50 trials, and scaled by bias_std across levels. The jitter
    draws come from the canonical fusion seed at every level, so levels are
    paired, and TDOA-only and fusion receive identical acoustic inputs.
    bias_std=0 reproduces the canonical baseline exactly. VOC-only is
    bias-independent and reused as a flat reference.

    Output JSON structure:
        str(N) -> {
            "voc_ref": {"mean", "std", "ci95", "trials", ...},
            str(bias_std): {
                "tdoa_only": {...},
                "fusion":    {...},
            },
            ...
        }
    """
    results = {str(N): {} for N in ns}

    for N in ns:
        agent_positions = agents_per_n[N]["positions"]
        print(f"  N={N}", flush=True)

        voc_errs_all = []
        for sc in scenarios:
            truth = sc["source_location"]
            xs_voc, _ = run_voc_only(
                sc, agent_positions,
                D=D_DEFAULT, Qv=QV_DEFAULT, wind=sc["wind_vector"],
                n_trials=TRIALS,
                init_seed=make_seed(sc["index"], N, ROLE_VOC_ONLY),
            )
            voc_errs_all.extend(float(np.linalg.norm(xs_voc[t] - truth))
                                for t in range(TRIALS))
        results[str(N)]["voc_ref"] = trials_stats(voc_errs_all)

        for bias_std in bias_levels:
            _sweep_index(bias_std, TOA_BIAS_SWEEP)      # validate level
            tdoa_errs_all, fus_errs_all = [], []
            for sc in scenarios:
                truth = sc["source_location"]

                # Paired sweep: every level reuses the canonical seed, so all levels
                # share the same ToA-jitter and concentration-noise draws and differ
                # only in the scale of one fixed per-agent offset vector. The default level is the canonical run.
                _pair_seed = make_seed(sc["index"], N, ROLE_FUSION)
                # One signed offset vector per (scenario, N), scaled by bias_std.
                _bias_seed = make_seed(EVAL_TOA_BIAS, sc["index"], N)
                xs_tdoa = run_tdoa_only(sc, agent_positions, TRIALS,
                                        noise_std=TOA_NOISE_STD,
                                        bias_std=bias_std, seed=_pair_seed,
                                        bias_seed=_bias_seed)
                tdoa_errs_all.extend(float(np.linalg.norm(xs_tdoa[t] - truth))
                                     for t in range(TRIALS))

                fus_seed = _pair_seed      # TDOA-only and fusion: same inputs
                xs_fus, _ = run_pipeline(
                    sc, agent_positions,
                    D=D_DEFAULT, Qv=QV_DEFAULT, wind=sc["wind_vector"],
                    n_trials=TRIALS,
                    init_seed=fus_seed,
                    noise_std=TOA_NOISE_STD,
                    bias_std=bias_std,
                    bias_seed=_bias_seed,
                )
                fus_errs_all.extend(float(np.linalg.norm(xs_fus[t] - truth))
                                    for t in range(TRIALS))

            results[str(N)][str(bias_std)] = {
                "tdoa_only": trials_stats(tdoa_errs_all),
                "fusion":    trials_stats(fus_errs_all),
            }
            print(f"    bias_std={bias_std*1e3:6.2f} ms  "
                  f"tdoa={results[str(N)][str(bias_std)]['tdoa_only']['mean']:6.3f} m  "
                  f"fusion={results[str(N)][str(bias_std)]['fusion']['mean']:6.3f} m  "
                  f"(voc_ref={results[str(N)]['voc_ref']['mean']:.3f} m)",
                  flush=True)

    return results


def plot_toa_bias(results, fig_path, bias_levels=TOA_BIAS_SWEEP,
                  ns=ABLATION_NS):
    """One subplot per N: TDOA-only and fusion MAE vs reverberant ToA bias
    std, with the flat VOC-only reference. x-axis in milliseconds."""
    fig, axes = plt.subplots(len(ns), 1, figsize=(8, 4.0 * len(ns)),
                             sharex=True)
    if len(ns) == 1:
        axes = [axes]

    ms = np.array(bias_levels) * 1e3

    for ax, N in zip(axes, ns):
        N_str = str(N)
        tdoa_means = np.array([results[N_str][str(b)]["tdoa_only"]["mean"]
                               for b in bias_levels])
        tdoa_cis   = np.array([results[N_str][str(b)]["tdoa_only"]["ci95"]
                               for b in bias_levels])
        fus_means  = np.array([results[N_str][str(b)]["fusion"]["mean"]
                               for b in bias_levels])
        voc_ref = results[N_str]["voc_ref"]["mean"]

        ax.plot(ms, tdoa_means, marker="o", color="tab:orange",
                linewidth=2.0, label="TDOA only")
        ax.fill_between(ms, tdoa_means - tdoa_cis, tdoa_means + tdoa_cis,
                        color="tab:orange", alpha=0.20)
        ax.plot(ms, fus_means, marker="s", color="tab:blue",
                linewidth=2.0, label="Fusion")
        ax.axhline(voc_ref, color="tab:green", linewidth=1.6, linestyle="--",
                   label=f"VOC-only ref ({voc_ref:.2f} m)")

        ax.set_ylabel("Localization MAE (m)")
        ax.set_title(f"Reverberant ToA bias sensitivity  (N = {N} agents)")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)

    axes[-1].set_xlabel("Multipath ToA bias std (ms)")
    fig.tight_layout()
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)



# ---------------------------------------------------------------------------
# Evaluation 8: VOC informativeness-gate sensitivity sweep
# ---------------------------------------------------------------------------

def evaluate_voc_gate(scenarios, agents_per_n,
                      thresholds: list = VOC_GATE_SWEEP,
                      ns: list = ABLATION_NS):
    """Sweep the VOC informativeness-gate CoV threshold and measure fusion MAE
    at each N in `ns`. The sweep also records the gate trigger rate per
    threshold (fraction of scenarios with receiver-mean CoV below threshold)
    so the reader can see when the gate is firing.

    The TDOA-only reference is gate-independent and included per N as a flat
    baseline. The point at threshold == VOC_GATE_COV uses the canonical fusion
    seed so it is byte-identical to the availability / ablation runs.

    Output JSON structure:
        str(N) -> {
            "tdoa_ref":      {"mean", "std", "ci95", "trials"},
            "voc_covs":      {scenario_name: float},  # measured CoV per scenario
            str(threshold):  {
                "fusion":     {"mean", "std", "ci95", "trials"},
                "gate_rate":  float,                  # frac. scenarios gated
            },
            ...
        }
    """
    # Pre-compute per-scenario receiver-mean CoV using each N's agent selection.
    # The CoV does depend on which agents you ask (different sampling of the
    # field), so we recompute per N.
    results = {str(N): {} for N in ns}

    for N in ns:
        agent_positions = agents_per_n[N]["positions"]
        print(f"  N={N}", flush=True)

        # Per-scenario CoV (gate-independent, depends only on the agent set).
        covs = {}
        for sc in scenarios:
            pos = sc["receiver_positions"]
            agent_idx = map_positions_to_scenario(pos, agent_positions)
            agent_voc = get_voc_obs(sc["voc"])[agent_idx]
            covs[sc["name"]] = float(_voc_cov(agent_voc))
        results[str(N)]["voc_covs"] = covs

        # TDOA reference.
        ac_errs_all = []
        for sc in scenarios:
            truth = sc["source_location"]
            xs_td = run_tdoa_only(sc, agent_positions, TRIALS,
                                  seed=make_seed(sc["index"], N, ROLE_FUSION))
            ac_errs_all.extend(float(np.linalg.norm(xs_td[t] - truth))
                               for t in range(TRIALS))
        results[str(N)]["tdoa_ref"] = trials_stats(ac_errs_all)

        for th in thresholds:
            _sweep_index(th, VOC_GATE_SWEEP)            # validate level
            fus_errs_all = []
            gated = 0
            for sc in scenarios:
                truth = sc["source_location"]
                # Paired sweep: every level reuses the canonical seed, so all levels
                # share the same ToA-jitter and concentration-noise draws and differ
                # only in the swept setting. The default level is the canonical run.
                seed = make_seed(sc["index"], N, ROLE_FUSION)
                xs_fus, w_voc = run_pipeline(
                    sc, agent_positions,
                    D=D_DEFAULT, Qv=QV_DEFAULT, wind=sc["wind_vector"],
                    n_trials=TRIALS,
                    init_seed=seed,
                    voc_gate_cov=th,
                )
                fus_errs_all.extend(float(np.linalg.norm(xs_fus[t] - truth))
                                    for t in range(TRIALS))
                if covs[sc["name"]] < th:
                    gated += 1

            n_sc = len(scenarios)
            results[str(N)][str(th)] = {
                "fusion":    trials_stats(fus_errs_all),
                "gate_rate": float(gated) / n_sc if n_sc else 0.0,
            }
            print(f"    cov_thr={th:5.2f}  "
                  f"fusion={results[str(N)][str(th)]['fusion']['mean']:6.3f} m  "
                  f"gate_rate={results[str(N)][str(th)]['gate_rate']:.2f}  "
                  f"(tdoa_ref={results[str(N)]['tdoa_ref']['mean']:.3f} m)",
                  flush=True)

    return results


def plot_voc_gate(results, fig_path, thresholds=VOC_GATE_SWEEP, ns=ABLATION_NS):
    """One subplot per N: fusion MAE vs CoV gate threshold, with TDOA-only
    reference (dashed) and gate-trigger-rate on a twin axis."""
    fig, axes = plt.subplots(len(ns), 1, figsize=(8, 4.0 * len(ns)), sharex=True)
    if len(ns) == 1:
        axes = [axes]

    palette = ["tab:blue", "tab:orange", "tab:green"]

    for ax, N, color in zip(axes, ns, palette):
        N_str = str(N)
        fus_means = np.array([results[N_str][str(th)]["fusion"]["mean"]
                               for th in thresholds])
        fus_cis   = np.array([results[N_str][str(th)]["fusion"]["ci95"]
                               for th in thresholds])
        gate_rate = np.array([results[N_str][str(th)]["gate_rate"]
                               for th in thresholds])
        td_ref = results[N_str]["tdoa_ref"]["mean"]

        ax.plot(thresholds, fus_means, marker="o", color=color,
                linewidth=2.0, label="Fusion (mean MAE)")
        ax.fill_between(thresholds, fus_means - fus_cis, fus_means + fus_cis,
                        color=color, alpha=0.20, label="95% CI")
        ax.axhline(td_ref, color="black", linewidth=1.4, linestyle="--",
                   label=f"TDOA-only ref ({td_ref:.2f} m)")
        ax.axvline(VOC_GATE_COV, color="gray", linewidth=1.0, linestyle=":",
                   label=f"Default CoV gate ({VOC_GATE_COV})")

        ax.set_ylabel("Localization MAE (m)")
        ax.set_title(f"VOC informativeness-gate sensitivity  (N = {N} agents)")
        ax.grid(alpha=0.3)

        ax2 = ax.twinx()
        ax2.plot(thresholds, gate_rate, color="tab:red", linewidth=1.6,
                 linestyle="--", marker="s", label="Gate trigger rate")
        ax2.set_ylabel("Gate trigger rate (dashed)", color="tab:red")
        ax2.set_ylim(-0.02, 1.02)
        ax2.tick_params(axis="y", labelcolor="tab:red")

        # Merge legends from both axes.
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=9, loc="upper left")

    axes[-1].set_xlabel("VOC CoV gate threshold")
    axes[-1].set_xticks(thresholds)
    fig.tight_layout()
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)



# Evaluations whose design is tied to the concentration-magnitude (Green's
# function) Stage 2. Under --voc-method onset they still execute, but the
# quantity they vary is either unused by the onset estimator or means
# something different, so their output must not be read as an onset result
# until redesigned. Written into run_manifest.json and printed at start-up.
ONSET_REDESIGN_NOTES = {
    "perturbation": "D and Qv are Green's-function parameters that the onset "
                    "estimator never reads; perturbed_D / perturbed_Qv under "
                    "onset measure only reseeded concentration noise. ux/uy "
                    "perturbations remain meaningful.",
    "voc_threshold_sweep": "tiers are percentiles of window-mean concentration "
                           "magnitudes and zero sub-threshold samples before "
                           "the onset noise model is applied (whose noise "
                           "scale is set from the clipped peak); an onset "
                           "limit-of-detection sweep is "
                           "evaluate_onset_sensitivity(thresh_mult).",
    "voc_gate_sweep": "INTERPRETATION: the CoV gate is computed from "
                      "window-mean concentration contrast, not from onset "
                      "detectability, under either Stage 2.",
    "radius_sweep": "INTERPRETATION: for greens the radius sets the "
                    "multi-start box; for onset it only clamps the estimate.",
    "ablation": "voc_only_tdoa_init isolates multi-start initialization, "
                "which onset does not use; under onset it differs from "
                "voc_only only by its clamp box.",
    "voc_processing": "forward-model / observation / window sweep of the "
                      "magnitude fit; always runs greens.",
}


def _sha256(path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _build_manifest(args, h5_paths, scenarios, evals_requested):
    """Run provenance: inputs (with hashes), settings, seeds, code, env."""
    import platform
    import sys
    pkgs = {}
    for name in ("numpy", "scipy", "pandas", "h5py", "torch", "pyarrow"):
        try:
            pkgs[name] = __import__(name).__version__
        except Exception:
            pkgs[name] = None
    code = {f: _sha256(SCRIPT_DIR / f)
            for f in ("3-Analyses.py", "voc_onset.py", "voc_forward.py",
                      "recorder.py") if (SCRIPT_DIR / f).exists()}
    n_turb = sum(1 for s_ in scenarios if s_.get("turbulent"))
    return {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "argv": sys.argv,
        "main_voc_method": MAIN_VOC_METHOD,
        "main_stage2_estimator": STAGE2_ESTIMATOR_IDS[MAIN_VOC_METHOD],
        "explicit_method_evaluations": {
            "voc_method": "runs greens AND onset (dedicated comparison)",
            "onset_sensitivity": "always onset",
            "voc_processing": "always greens",
        },
        "evaluations_requested": evals_requested,
        "record": str(args.record) if args.record else None,
        "record_id": args.record_id,
        "inputs": {
            "h5": [{"path": str(Path(p).resolve()), "sha256": _sha256(p)}
                   for p in h5_paths],
            "csv": {"path": str(Path(args.csv).resolve()),
                    "sha256": _sha256(args.csv)},
            "agents": {"path": str(Path(args.agents).resolve()),
                       "sha256": _sha256(args.agents)},
        },
        "scenario_set": {
            "n_scenarios": len(scenarios),
            "n_laminar": len(scenarios) - n_turb,
            "n_turbulent": n_turb,
            "indices": [int(s_["index"]) for s_ in scenarios],
        },
        "settings": {
            "TRIALS": TRIALS, "NS": NS, "ABLATION_NS": ABLATION_NS,
            "TOA_NOISE_STD_s": TOA_NOISE_STD,
            "COARSE_RADIUS_m": COARSE_RADIUS,
            "VOC_GATE_COV": VOC_GATE_COV,
            "VOC_NOISE_REL": VOC_NOISE_REL,
            "VOC_ONSET_THRESH_MULT": VOC_ONSET_THRESH_MULT,
            "VOC_ONSET_MODE_DEFAULT": VOC_ONSET_MODE_DEFAULT,
            "VOC_MODEL_DEFAULT": VOC_MODEL_DEFAULT,
            "VOC_OBS_MODE_DEFAULT": VOC_OBS_MODE_DEFAULT,
            "VOC_WINDOW_SET_DEFAULT": VOC_WINDOW_SET_DEFAULT,
            "D_DEFAULT": D_DEFAULT, "QV_DEFAULT": QV_DEFAULT,
            "PINN_EPOCHS": PINN_EPOCHS, "PINN_LR": PINN_LR,
            "SIGMA2_VOC_FLOOR": SIGMA2_VOC_FLOOR,
            "SIGMA2_TDOA_FLOOR": SIGMA2_TDOA_FLOOR,
            "SIGMA2_TDOA_FALLBACK": SIGMA2_TDOA_FALLBACK,
            "MIN_TDOA_SENSORS": MIN_TDOA_SENSORS, "C_SOUND": C_SOUND,
        },
        "seeds": {
            "SEED": SEED,
            "scheme": "make_seed(*ids): h=SEED; h=(h*1000003+id) & 0xFFFFFFFF",
            "fusion": "make_seed(scenario_index, N, 0)",
            "voc_only": "make_seed(scenario_index, N, 1)",
            "tdoa_only_paired": "fusion seed (same ToA noise draws)",
            "onset_noise": "init_seed + 7919",
            "sweeps": "radius, toa_noise, toa_bias, voc_gate, wind_error and "
                      "onset thresh_mult: the canonical seeds at every level "
                      "(paired; jitter = sigma_t * the same standard normals)",
            "toa_bias_offsets": "z ~ N(0,1) per agent from make_seed(9, "
                                "scenario_index, N); offset_k = sigma_b * z_k, "
                                "fixed across trials and scaled across levels",
        },
        "onset_redesign_notes": (
            {k: v for k, v in ONSET_REDESIGN_NOTES.items()
             if k in evals_requested and k != "voc_processing"}
            if MAIN_VOC_METHOD == "onset" else {}),
        "code_sha256": code,
        "python": sys.version,
        "platform": platform.platform(),
        "packages": pkgs,
        "torch_threads": torch.get_num_threads(),
    }


def main():
    global TOA_NOISE_STD, MAIN_VOC_METHOD
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--h5", default=DATASET_DIR / "dataset.h5", type=Path,
                   help="path to dataset.h5 (default: ../dataset/dataset.h5)")
    p.add_argument("--csv", default=DATASET_DIR / "metadata.csv", type=Path,
                   help="path to metadata.csv (default: ../dataset/metadata.csv)")
    p.add_argument("--agents", default=FIGURES_DIR / "agent_plant_selection.json",
                   type=Path,
                   help="agent selection JSON (default: ../figures/agent_plant_selection.json)")
    p.add_argument("--out-dir", default=FIGURES_DIR, type=Path,
                   help="output directory for result JSONs and figures "
                        "(default: ../figures)")
    p.add_argument("--toa-noise-std", type=float, default=None,
                   help="ToA AWGN std in seconds applied in Stage 1 TDOA "
                        f"(default: module TOA_NOISE_STD = {TOA_NOISE_STD}). "
                        "Set 0 for the noiseless/exact case.")
    p.add_argument("--record", nargs="?", const="results_per_trial.parquet",
                   default=None,
                   help="write a per-trial result table (one row per "
                        "scenario/N/method/trial) alongside the usual JSON "
                        "aggregates. Needed for the paired significance "
                        "tests, the fusion win-count recount, and the "
                        "VOC-benefit stratification. Off by default; "
                        "recording does not change any result.")
    p.add_argument("--record-id", default="default",
                   help="run_id label written into every recorded row.")
    p.add_argument("--h5-extra", type=Path, nargs="*", default=None,
                   help="additional HDF5 dataset files to evaluate alongside "
                        "--h5, e.g. dataset_turbulent.h5. Scenario indices do "
                        "not collide by construction.")
    p.add_argument("--voc-method", choices=VOC_METHODS,
                   default=VOC_METHOD_DEFAULT,
                   help="Stage-2 VOC method used by the main evaluations "
                        f"(default {VOC_METHOD_DEFAULT}). The greens/onset "
                        "comparison (voc_method) runs both regardless, "
                        "onset_sensitivity is always onset, and "
                        "voc_processing is always greens.")
    p.add_argument("--skip", nargs="*", default=[],
                   help="names of evaluations to skip, e.g. "
                        "--skip perturbation radius")
    p.add_argument("--only", nargs="*", default=None,
                   help="run only these evaluations.")
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Every evaluation is optional (--only / --skip), so results start as None
    # and the summary prints only what actually ran. Paths written are
    # collected as they go rather than assumed to exist.
    res_pert = res_avail = res_ablation = res_per_source = None
    res_thresh = res_ac_thresh = res_radius = None
    res_toa_noise = res_toa_bias = res_voc_gate = None
    res_onset_sens = None
    written_paths = []

    _skip = set(args.skip or [])
    _only = set(args.only) if args.only else None

    def _want(name):
        """Whether evaluation `name` should run, per --only / --skip."""
        if _only is not None:
            return name in _only
        return name not in _skip

    # Forward --voc-method to every call site that does not choose a method
    # explicitly.
    MAIN_VOC_METHOD = args.voc_method
    print(f"  Stage-2 method  : {MAIN_VOC_METHOD} "
          f"({STAGE2_ESTIMATOR_IDS[MAIN_VOC_METHOD]}) for main evaluations")

    if args.record is not None:
        recorder.activate(run_id=args.record_id)
        print(f"  per-trial record: ON (run_id={args.record_id!r})")

    # Apply the CLI noise override to the module global so every default-arg
    # call path (run_pipeline, run_tdoa_only) picks it up consistently.
    if args.toa_noise_std is not None:
        TOA_NOISE_STD = float(args.toa_noise_std)
    print(f"  ToA noise std   : {TOA_NOISE_STD:.3e} s "
          f"({TOA_NOISE_STD * 1e3:.3f} ms) for main evaluations")


    print("Loading inputs ...", flush=True)
    h5_paths = [args.h5] + list(args.h5_extra or [])
    scenarios = load_dataset(h5_paths if len(h5_paths) > 1 else args.h5)
    if len(h5_paths) > 1:
        n_turb = sum(1 for s_ in scenarios if s_.get("turbulent"))
        print(f"  loaded {len(h5_paths)} dataset files "
              f"({n_turb} turbulent scenarios)")
    md = pd.read_csv(args.csv)
    agents_per_n = load_agents(args.agents)
    print(f"  scenarios       : {len(scenarios)}")
    print(f"  metadata rows   : {len(md)}")
    print(f"  agents N values : {sorted(agents_per_n.keys())}")

    missing_N = [N for N in NS if N not in agents_per_n]
    if missing_N:
        raise ValueError(f"agent_plant_selection.json missing N values: {missing_N}")

    missing_ablation_N = [N for N in ABLATION_NS if N not in agents_per_n]
    if missing_ablation_N:
        raise ValueError(
            f"agent_plant_selection.json missing ablation N values: {missing_ablation_N}"
        )

    # Provenance. Written before any evaluation so an interrupted run still
    # says what it was running; rewritten at the end with timings and outputs.
    _all_evals = ["perturbation", "availability", "ablation", "per_source",
                  "voc_threshold_sweep", "tdoa_threshold_sweep", "radius_sweep",
                  "toa_noise_sweep", "toa_bias_sweep", "voc_gate_sweep",
                  "voc_processing", "voc_method", "onset_sensitivity"]
    evals_requested = [e for e in _all_evals if _want(e)]
    manifest = _build_manifest(args, h5_paths, scenarios, evals_requested)
    manifest_path = args.out_dir / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"  manifest        : {manifest_path}")
    for _e, _note in manifest["onset_redesign_notes"].items():
        print(f"  WARNING [{_e}] concentration-magnitude design under onset: "
              f"{_note}")

    # Label every recorded row with the CLI-selected method, so a record file
    # is self-describing even where a row's own voc_method is explicit.
    import contextlib
    _labels = contextlib.ExitStack()
    _labels.enter_context(recorder.arm(cli_voc_method=MAIN_VOC_METHOD))
    _t_start = time.time()
    eval_seconds = {}

    if _want("perturbation"):
        print(f"\nEvaluation 1: perturbation (N in {ABLATION_NS}, "
              f"sigma = {PERTURB_STD:.2f} on D, Qv, ux, uy)")
        t0 = time.time()
        with recorder.arm(arm="perturbation"):
            res_pert = evaluate_perturbation(scenarios, agents_per_n)
        eval_seconds["perturbation"] = round(time.time() - t0, 1)
        print(f"  done in {time.time() - t0:.1f}s")

        pert_path = args.out_dir / "results_perturbation.json"
        written_paths.append(pert_path)
        pert_path.write_text(json.dumps(res_pert, indent=2))
        plot_perturbation(res_pert, args.out_dir / "fig_perturbation.png")

    if _want("availability"):
        print(f"\nEvaluation 2: agent availability (N in {NS}, {TRIALS} trials/each)")
        t0 = time.time()
        with recorder.arm(arm="availability"):
            res_avail = evaluate_availability(scenarios, agents_per_n)
        eval_seconds["availability"] = round(time.time() - t0, 1)
        print(f"  done in {time.time() - t0:.1f}s")

        avail_path = args.out_dir / "results_agent_availability.json"
        written_paths.append(avail_path)
        avail_path.write_text(json.dumps(res_avail, indent=2))
        plot_availability(res_avail, args.out_dir / "fig_agent_availability.png")

        voc_thresholds = compute_voc_thresholds(scenarios)
        spl_thresholds = compute_spl_thresholds(scenarios, agents_per_n[10]["positions"])

    if _want("ablation"):
        print(f"\nEvaluation 3: modality ablation (N in {ABLATION_NS})")
        t0 = time.time()
        with recorder.arm(arm="ablation"):
            res_ablation = evaluate_modality_ablation(scenarios, agents_per_n)
        eval_seconds["ablation"] = round(time.time() - t0, 1)
        print(f"  done in {time.time() - t0:.1f}s")

        ablation_path = args.out_dir / "results_modality_ablation.json"
        written_paths.append(ablation_path)
        ablation_path.write_text(json.dumps(res_ablation, indent=2))
        plot_modality_ablation(res_ablation, args.out_dir / "fig_modality_ablation.png")

    if _want("per_source"):
        print(f"\nEvaluation 3b: per-source-position fusion MAE (N in {NS})")
        t0 = time.time()
        with recorder.arm(arm="per_source"):
            res_per_source = evaluate_per_source_mae_full(scenarios, agents_per_n)
        eval_seconds["per_source"] = round(time.time() - t0, 1)
        print(f"  done in {time.time() - t0:.1f}s")

        per_source_path = args.out_dir / "results_per_source_mae.json"
        written_paths.append(per_source_path)
        per_source_path.write_text(json.dumps(res_per_source, indent=2))
        plot_per_source_mae_full(res_per_source, args.out_dir / "fig_per_source_mae.png")

    if _want("voc_threshold_sweep"):
        # Tier values are filled by compute_voc_thresholds; compute them here
        # if no earlier block has.
        if VOC_THRESHOLDS["P25"] is None:
            compute_voc_thresholds(scenarios)
        print("\nEvaluation 4: sensor thresholds (N = 10)")
        t0 = time.time()
        with recorder.arm(arm="voc_threshold_sweep"):
            res_thresh = evaluate_sensor_thresholds(
                scenarios, agents_per_n[10]["positions"]
            )
        eval_seconds["voc_threshold_sweep"] = round(time.time() - t0, 1)
        print(f"  done in {time.time() - t0:.1f}s")
        thresh_path = args.out_dir / "results_sensor_thresholds.json"
        thresh_payload = {
            "thresholds": {tier: float(v) if v is not None else None
                           for tier, v in VOC_THRESHOLDS.items()},
            "results": res_thresh,
        }
        written_paths.append(thresh_path)
        thresh_path.write_text(json.dumps(thresh_payload, indent=2))
        plot_sensor_thresholds(
            res_thresh, args.out_dir / "fig_sensor_thresholds.png"
        )

    if _want("tdoa_threshold_sweep"):
        if SPL_THRESHOLDS["P25"] is None:
            compute_spl_thresholds(scenarios, agents_per_n[10]["positions"])
        print("\nEvaluation 5: TDOA sensor thresholds (N = 10)")
        t0 = time.time()
        with recorder.arm(arm="tdoa_threshold_sweep"):
            res_ac_thresh = evaluate_tdoa_thresholds(
                scenarios, agents_per_n[10]["positions"]
            )
        eval_seconds["tdoa_threshold_sweep"] = round(time.time() - t0, 1)
        print(f"  done in {time.time() - t0:.1f}s")
        ac_thresh_path = args.out_dir / "results_tdoa_thresholds.json"
        ac_thresh_payload = {
            "thresholds": {tier: float(v) if v is not None else None
                           for tier, v in SPL_THRESHOLDS.items()},
            "results": res_ac_thresh,
        }
        written_paths.append(ac_thresh_path)
        ac_thresh_path.write_text(json.dumps(ac_thresh_payload, indent=2))
        plot_tdoa_thresholds(
            res_ac_thresh, args.out_dir / "fig_tdoa_thresholds.png"
        )

    if _want("radius_sweep"):
        print("\nEvaluation 6: bounding radius sensitivity "
              f"(radii={RADIUS_SWEEP}, N in {ABLATION_NS})")
        t0 = time.time()
        with recorder.arm(arm="radius_sweep"):
            res_radius = evaluate_bounding_radius(scenarios, agents_per_n)
        eval_seconds["radius_sweep"] = round(time.time() - t0, 1)
        print(f"  done in {time.time() - t0:.1f}s")
        radius_path = args.out_dir / "results_bounding_radius.json"
        written_paths.append(radius_path)
        radius_path.write_text(json.dumps(res_radius, indent=2))
        plot_bounding_radius(res_radius, args.out_dir / "fig_bounding_radius.png")

    if _want("toa_noise_sweep"):
        print("\nEvaluation 7: ToA timing-noise sensitivity "
              f"(sigma_t={TOA_NOISE_SWEEP} s, N in {ABLATION_NS})")
        t0 = time.time()
        with recorder.arm(arm="toa_noise_sweep"):
            res_toa_noise = evaluate_toa_noise(scenarios, agents_per_n)
        eval_seconds["toa_noise_sweep"] = round(time.time() - t0, 1)
        print(f"  done in {time.time() - t0:.1f}s")
        toa_noise_path = args.out_dir / "results_toa_noise.json"
        written_paths.append(toa_noise_path)
        toa_noise_path.write_text(json.dumps(res_toa_noise, indent=2))
        plot_toa_noise(res_toa_noise, args.out_dir / "fig_toa_noise.png")

    if _want("toa_bias_sweep"):
        print("\nEvaluation 7b: Reverberant multipath ToA bias sensitivity "
              f"(bias_std={TOA_BIAS_SWEEP} s, N in {ABLATION_NS})")
        t0 = time.time()
        with recorder.arm(arm="toa_bias_sweep"):
            res_toa_bias = evaluate_toa_bias(scenarios, agents_per_n)
        eval_seconds["toa_bias_sweep"] = round(time.time() - t0, 1)
        print(f"  done in {time.time() - t0:.1f}s")
        toa_bias_path = args.out_dir / "results_toa_bias.json"
        written_paths.append(toa_bias_path)
        toa_bias_path.write_text(json.dumps(res_toa_bias, indent=2))
        plot_toa_bias(res_toa_bias, args.out_dir / "fig_toa_bias.png")

    if _want("voc_gate_sweep"):
        print("\nEvaluation 8: VOC informativeness-gate sensitivity "
              f"(CoV thresholds={VOC_GATE_SWEEP}, N in {ABLATION_NS})")
        t0 = time.time()
        with recorder.arm(arm="voc_gate_sweep"):
            res_voc_gate = evaluate_voc_gate(scenarios, agents_per_n)
        eval_seconds["voc_gate_sweep"] = round(time.time() - t0, 1)
        print(f"  done in {time.time() - t0:.1f}s")
        voc_gate_path = args.out_dir / "results_voc_gate.json"
        written_paths.append(voc_gate_path)
        voc_gate_path.write_text(json.dumps(res_voc_gate, indent=2))
        plot_voc_gate(res_voc_gate, args.out_dir / "fig_voc_gate.png")

    if _want("voc_processing"):
        print("\nEvaluation 9: VOC forward-model / observation-mode sweep "
              f"(N in {ABLATION_NS})")
        t0 = time.time()
        with recorder.arm(arm="voc_processing"):
            res_voc_proc = evaluate_voc_processing(scenarios, agents_per_n)
        eval_seconds["voc_processing"] = round(time.time() - t0, 1)
        print(f"  done in {time.time() - t0:.1f}s")
        vp_path = args.out_dir / "results_voc_processing.json"
        written_paths.append(vp_path)
        vp_path.write_text(json.dumps(res_voc_proc, indent=2))
        print(f"Wrote {vp_path}")

    if _want("voc_method"):
        print("\nEvaluation 10: Green's-function vs onset-time VOC stage "
              f"(N in {NS})")
        t0 = time.time()
        with recorder.arm(arm="voc_method"):
            res_voc_method = evaluate_voc_method(scenarios, agents_per_n)
        eval_seconds["voc_method"] = round(time.time() - t0, 1)
        print(f"  done in {time.time() - t0:.1f}s")
        vm_path = args.out_dir / "results_voc_method.json"
        written_paths.append(vm_path)
        vm_path.write_text(json.dumps(res_voc_method, indent=2))
        print(f"Wrote {vm_path}")

    if _want("onset_sensitivity"):
        print("\nEvaluation 11: onset-stage sensitivity "
              f"(N in {ABLATION_NS}; thresh_mult, noise_rel, mode)")
        t0 = time.time()
        with recorder.arm(arm="onset_sensitivity"):
            res_onset_sens = evaluate_onset_sensitivity(scenarios, agents_per_n)
        eval_seconds["onset_sensitivity"] = round(time.time() - t0, 1)
        print(f"  done in {time.time() - t0:.1f}s")
        os_path = args.out_dir / "results_onset_sensitivity.json"
        written_paths.append(os_path)
        os_path.write_text(json.dumps(res_onset_sens, indent=2))
        print(f"Wrote {os_path}")

    print("\n=== Summary ===")
    if res_pert is not None:
        print(f"\nPerturbation mean MAE (one-at-a-time, 40% Gaussian):")
        for N in ABLATION_NS:
            base_mean = np.mean([r[str(N)]["baseline"]["mean"] for r in res_pert.values()])
            base_ci   = np.mean([r[str(N)]["baseline"]["ci95"]  for r in res_pert.values()])
            print(f"  N={N:2d}  baseline={base_mean:.3f} m  ±{base_ci:.3f} m (95% CI)")
            for param in ("D", "Qv", "ux", "uy"):
                means = np.array([r[str(N)][f"perturbed_{param}"]["mean"]
                                  for r in res_pert.values()])
                cis   = np.array([r[str(N)][f"perturbed_{param}"]["ci95"]
                                  for r in res_pert.values()])
                print(f"        perturbed {param:<3}: mean={means.mean():.3f} m  "
                      f"±{cis.mean():.3f} m  overhead={means.mean() - base_mean:+.3f} m")

    if res_avail is not None:
        print(f"\nAvailability mean MAE per N (across all scenarios):")
        for N in NS:
            per_sc  = np.array([r[str(N)]["mean"] for r in res_avail.values()])
            ci_vals = np.array([r[str(N)]["ci95"] for r in res_avail.values()])
            voc_w   = np.mean([res_avail[s][str(N)]["voc_weight"] for s in res_avail])
            print(f"  N = {N:2d}: {per_sc.mean():.3f} m  "
                  f"±{ci_vals.mean():.3f} m  mean VOC weight = {voc_w:.3f}")

    if res_ablation is not None:
        print(f"\nModality ablation mean MAE:")
        for N in ABLATION_NS:
            for modality in ("voc_only", "tdoa_only", "fusion"):
                per_sc  = np.array([r[str(N)][modality]["mean"]
                                    for r in res_ablation.values()])
                ci_vals = np.array([r[str(N)][modality]["ci95"]
                                    for r in res_ablation.values()])
                print(f"  N={N:2d}  {modality:14s}: {per_sc.mean():.3f} m  "
                      f"±{ci_vals.mean():.3f} m  median = {np.median(per_sc):.3f} m")

    if res_thresh is not None:
        print(f"\nVOC-only sensor threshold tiers mean MAE (N = 10):")
        for tier in res_thresh.keys():
            per_sc  = np.array([res_thresh[tier][s["name"]]["mean"] for s in scenarios])
            ci_vals = np.array([res_thresh[tier][s["name"]]["ci95"] for s in scenarios])
            thr = VOC_THRESHOLDS[tier]
            print(f"  {tier:5s} thr={thr:.3e}  {per_sc.mean():.3f} m  ±{ci_vals.mean():.3f} m")

    if res_ac_thresh is not None:
        print(f"\nTDOA-only threshold tiers mean MAE (N = 10):")
        for tier in res_ac_thresh.keys():
            per_sc  = np.array([res_ac_thresh[tier][s["name"]]["mean"] for s in scenarios])
            ci_vals = np.array([res_ac_thresh[tier][s["name"]]["ci95"] for s in scenarios])
            thr = SPL_THRESHOLDS[tier]
            print(f"  {tier:5s} thr={thr:7.2f} dBSPL  {per_sc.mean():.3f} m  ±{ci_vals.mean():.3f} m")

    if res_radius is not None:
        print(f"\nBounding radius sensitivity (fusion mean MAE):")
        for N in ABLATION_NS:
            ac_ref = res_radius[str(N)]["tdoa_ref"]["mean"]
            print(f"  N={N:2d}  tdoa_ref={ac_ref:.3f} m")
            for r in RADIUS_SWEEP:
                m  = res_radius[str(N)][str(r)]["fusion"]["mean"]
                c  = res_radius[str(N)][str(r)]["fusion"]["ci95"]
                print(f"         r={r:5.1f} m  fusion={m:.3f} m  ±{c:.3f} m")

    if res_toa_noise is not None:
        print(f"\nToA timing-noise sensitivity (mean MAE; VOC-only is flat ref):")
        for N in ABLATION_NS:
            voc_ref = res_toa_noise[str(N)]["voc_ref"]["mean"]
            print(f"  N={N:2d}  voc_ref={voc_ref:.3f} m")
            for nz in TOA_NOISE_SWEEP:
                td = res_toa_noise[str(N)][str(nz)]["tdoa_only"]["mean"]
                fu = res_toa_noise[str(N)][str(nz)]["fusion"]["mean"]
                flag = "  <-- TDOA worse than VOC" if td > voc_ref else ""
                print(f"         sigma_t={nz*1e3:6.2f} ms  tdoa={td:.3f} m  "
                      f"fusion={fu:.3f} m{flag}")

    if res_voc_gate is not None:
        print(f"\nVOC informativeness-gate sensitivity "
              f"(default CoV gate = {VOC_GATE_COV}):")
        for N in ABLATION_NS:
            td_ref = res_voc_gate[str(N)]["tdoa_ref"]["mean"]
            print(f"  N={N:2d}  tdoa_ref={td_ref:.3f} m")
            for th in VOC_GATE_SWEEP:
                fu = res_voc_gate[str(N)][str(th)]["fusion"]["mean"]
                gr = res_voc_gate[str(N)][str(th)]["gate_rate"]
                flag = "  <-- default" if abs(th - VOC_GATE_COV) < 1e-12 else ""
                print(f"         CoV>={th:5.2f}  fusion={fu:.3f} m  "
                      f"gate_rate={gr:.2f}{flag}")


    print()
    for _p in written_paths:
        print(f"Wrote {_p}")

    _labels.close()
    if recorder.is_active():
        rec_path = Path(args.record)
        if not rec_path.is_absolute():
            rec_path = args.out_dir / rec_path
        written = recorder.write(rec_path)
        written_paths.append(written)
        manifest["record_rows"] = recorder.n_rows()
        print(f"Wrote {written}  ({recorder.n_rows()} per-trial rows)")

    manifest["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    manifest["wall_seconds"] = round(time.time() - _t_start, 1)
    manifest["eval_seconds"] = eval_seconds
    manifest["outputs"] = [{"path": str(Path(p_).resolve()),
                            "sha256": _sha256(p_)} for p_ in written_paths]
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"Wrote {manifest_path}")


if __name__ == "__main__":
    main()