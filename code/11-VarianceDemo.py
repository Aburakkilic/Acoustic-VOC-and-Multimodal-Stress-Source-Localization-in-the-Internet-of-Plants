"""Single-event estimates of the fusion weights.

The inverse-variance fusion weights in the main evaluation come from the
across-trial scatter of each stage: `_estimate_tdoa_variance` takes the
empirical variance of the Stage-1 anchor across 50 noise realizations, and
`_estimate_voc_variance` the scatter of the Stage-2 estimates. A deployed
network observes one click and one plume, so this script evaluates two
substitutes that need only that single event.

*Agent-resampling (jackknife).* From the one realization, leave out each agent
in turn, re-solve, and inflate the spread of the leave-one-out estimates by the
standard (n-1) factor. This estimates how much the answer depends on which
agents happened to contribute -- the geometry/GDOP term that dominates
sigma^2_tdoa -- and needs no repetition of the event at all.

*Sensor-noise Monte Carlo.* Perturb the one recorded measurement by the sensor's
own specified noise and re-localize. This needs a noise specification, which is
a datasheet number, not a repeated experiment. For the onset localizer this is
what `_voc_fit_onset` does across trials.

What is measured
----------------
1. Agreement between each single-event estimator and the multi-trial
   variance, as rank correlation across scenarios, since fusion only needs the
   *relative* precision of the two modalities.
2. The fusion weight w_voc each one implies.
3. Fused MAE when w_voc comes from the single-event estimators, against fused
   MAE with the multi-trial weights, paired per scenario.

    python 11-VarianceDemo.py
    python 11-VarianceDemo.py --quick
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


def load_analyses():
    sys.path.insert(0, str(SCRIPT_DIR))
    spec = importlib.util.spec_from_file_location("analyses",
                                                  SCRIPT_DIR / "3-Analyses.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["analyses"] = mod
    spec.loader.exec_module(mod)
    return mod


def mean_ci95(v):
    v = np.asarray(v, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan"), float("nan")
    ci = float(1.96 * v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else 0.0
    return float(v.mean()), ci


def spearman(a, b):
    """Rank correlation without a scipy dependency."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return float("nan")
    def rank(v):
        order = np.argsort(v)
        r = np.empty(len(v), dtype=np.float64)
        r[order] = np.arange(len(v), dtype=np.float64)
        # average ranks within ties
        _, inv, cnt = np.unique(v, return_inverse=True, return_counts=True)
        for g in np.where(cnt > 1)[0]:
            idx = np.where(inv == g)[0]
            r[idx] = r[idx].mean()
        return r
    ra, rb = rank(a[m]), rank(b[m])
    ra -= ra.mean(); rb -= rb.mean()
    den = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / den) if den > 0 else float("nan")


# ---------------------------------------------------------------------------
# Single-event variance estimators
# ---------------------------------------------------------------------------

def jackknife_variance(estimates):
    """Trace of the jackknife covariance of a set of leave-one-out estimates.

    `estimates` is (n, 2), one per omitted agent. The (n-1) inflation factor is
    the standard jackknife correction: leave-one-out estimates are far less
    dispersed than the sampling distribution they stand in for, so the raw
    spread would badly understate the variance.
    """
    E = np.asarray(estimates, dtype=np.float64)
    n = E.shape[0]
    if n < 2:
        return np.nan
    dev = E - E.mean(axis=0, keepdims=True)
    return float((n - 1) / n * (dev ** 2).sum())


def tdoa_single_event(an, agent_pos, noisy_toa):
    """Point estimate and jackknife variance from ONE noisy ToA vector."""
    P = np.asarray(agent_pos, dtype=np.float64)
    t = np.asarray(noisy_toa, dtype=np.float64)
    n = len(t)
    if n < an.MIN_TDOA_SENSORS:
        # Same degenerate branch the pipeline takes; it has no continuous
        # spread to resample, so report the pipeline's own fallback variance.
        x = P[int(np.argmin(t))] if n else np.array([7.5, 10.0])
        return an._clamp_to_room(x), an.SIGMA2_TDOA_FALLBACK
    x_hat = an._clamp_to_room(an.solve_tdoa_ls(P, t))
    if n <= an.MIN_TDOA_SENSORS:
        # Dropping one agent would leave the solve under-determined.
        return x_hat, an.SIGMA2_TDOA_FALLBACK
    loo = np.array([an._clamp_to_room(
        an.solve_tdoa_ls(np.delete(P, i, axis=0), np.delete(t, i)))
        for i in range(n)])
    return x_hat, max(jackknife_variance(loo), an.SIGMA2_TDOA_FLOOR)


def voc_single_event(an, voc_onset, agent_pos, voc_series, wind, prior, bbox,
                     noise_rel, thresh_mult, seed, n_mc, mode="hybrid"):
    """Onset VOC estimate with both single-event variance estimators.

    Returns (x_hat, sigma2_mc, sigma2_jack). `sigma2_mc` perturbs the one
    recorded measurement by the datasheet noise; `sigma2_jack` leaves out one
    detecting agent at a time from the unperturbed measurement.
    """
    v0 = np.asarray(voc_series, dtype=np.float64)
    if v0.ndim == 3:
        v0 = v0.mean(axis=1)
    ref = float(v0.max()) if v0.size else 0.0
    noise_sd = noise_rel * ref * 1e-2
    thresh = thresh_mult * noise_sd if noise_sd > 0 else None

    def loc(v, pos):
        x, info = voc_onset.onset_localize(pos, v, wind, mode=mode, prior=prior,
                                           bbox=bbox, abs_thresh=thresh)
        return x, info

    # The single observed event, unperturbed.
    x_hat, info = loc(v0, agent_pos)

    # (a) sensor-noise Monte Carlo around that one observation.
    rng = np.random.default_rng(seed)
    mc = []
    for _ in range(n_mc):
        if noise_rel > 0 and ref > 0:
            v = np.maximum(v0 * (1.0 + rng.normal(0.0, noise_rel, v0.shape))
                           + rng.normal(0.0, noise_sd, v0.shape), 0.0)
        else:
            v = v0
        mc.append(loc(v, agent_pos)[0])
    mc = np.asarray(mc)
    s2_mc = (float(max(mc.var(axis=0, ddof=1).sum(), an.SIGMA2_VOC_FLOOR))
             if len(mc) > 1 else np.nan)

    # (b) agent jackknife on the unperturbed observation.
    det = np.where(v0.max(axis=1) > 0)[0]
    if len(det) >= 3:
        loo = np.array([loc(np.delete(v0, i, axis=0),
                            np.delete(agent_pos, i, axis=0))[0]
                        for i in det])
        s2_jack = max(jackknife_variance(loo), an.SIGMA2_VOC_FLOOR)
    else:
        # Too few detecting agents to resample. This is the common case at low
        # N (~19% of receivers see any VOC at all) and is itself the finding.
        s2_jack = np.nan
    return x_hat, s2_mc, s2_jack, int(info["n_detected"])


def fuse(x_voc, x_tdoa, s2_voc, s2_tdoa, bbox_min, bbox_max, an):
    """The pipeline's inverse-variance rule, on scalars rather than batches."""
    s2_tdoa = max(float(s2_tdoa), an.SIGMA2_TDOA_FLOOR)
    s2_voc = max(float(s2_voc), an.SIGMA2_VOC_FLOOR)
    inv_v, inv_t = 1.0 / s2_voc, 1.0 / s2_tdoa
    w = inv_v / (inv_v + inv_t)
    x = w * np.asarray(x_voc) + (1.0 - w) * np.asarray(x_tdoa)
    return np.clip(x, bbox_min, bbox_max), float(w)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--h5", type=Path, default=None)
    p.add_argument("--h5-extra", type=Path, nargs="*", default=None)
    p.add_argument("--agents", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--ns", type=int, nargs="+", default=[5, 10, 20])
    p.add_argument("--mc", type=int, default=50,
                   help="sensor-noise Monte Carlo draws for the single-event "
                        "VOC variance (the paper uses 50 trials)")
    p.add_argument("--onset-mode", default="hybrid")
    p.add_argument("--quick", action="store_true")
    args = p.parse_args()

    an = load_analyses()
    import voc_onset
    import benchmarks as bm

    h5 = args.h5 or an.DATASET_DIR / "dataset.h5"
    ajson = args.agents or an.FIGURES_DIR / "agent_plant_selection.json"
    if not ajson.exists():
        alt = SCRIPT_DIR.parent.parent / "figures" / "agent_plant_selection.json"
        if alt.exists():
            ajson = alt
    out_dir = args.out_dir or ajson.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = [h5] + list(args.h5_extra or [])
    scenarios = an.load_dataset(paths if len(paths) > 1 else h5)
    agents = an.load_agents(ajson)
    if args.quick:
        scenarios = scenarios[:8]
    ns = [N for N in args.ns if N in agents]

    print(f"scenarios {len(scenarios)}  N {ns}  "
          f"multi-trial reference = {an.TRIALS} trials  "
          f"single-event MC = {args.mc} draws\n")

    t0 = time.time()
    rows = []
    for N in ns:
        apos = agents[N]["positions"]
        for s in scenarios:
            pos = s["receiver_positions"]
            truth = s["source_location"][:2]
            idx = an.map_positions_to_scenario(pos, apos)
            ap, at = pos[idx], s["acoustic_toa"][:, 0][idx]
            wind = s["wind_vector"][:2]
            seed = an.make_seed(s["index"], N, an.ROLE_FUSION)

            # -- reference: the multi-trial statistics the paper uses --------
            inits, anchors, bmin, bmax = an.stage1_tdoa(
                ap, at, an.TRIALS, seed=seed, radius=an.COARSE_RADIUS,
                noise_std=an.TOA_NOISE_STD)
            s2_tdoa_multi = an._estimate_tdoa_variance(anchors, at,
                                                       an.TOA_NOISE_STD)
            x_voc_multi, _info = an._voc_fit_onset(
                ap, s["voc"][idx], wind, an.TRIALS, int(seed) + 7919,
                bmin, bmax, prior=anchors, mode=args.onset_mode)
            s2_voc_multi = an._estimate_voc_variance(x_voc_multi)

            # -- the single event: trial 0's realization ---------------------
            # `noisy_toa_trials` replicates stage1_tdoa's RNG sequence, so this
            # is bit-identical to the first of the 50 trials above, i.e. the
            # deployment sees exactly one of the realizations the paper
            # averaged over.
            nt, vi = bm.noisy_toa_trials(at, 1, seed, an.TOA_NOISE_STD)
            x_td_se, s2_tdoa_jack = tdoa_single_event(an, ap[vi], nt[0])

            b0min, b0max = bmin[0], bmax[0]
            x_voc_se, s2_voc_mc, s2_voc_jack, n_det = voc_single_event(
                an, voc_onset, ap, s["voc"][idx], wind, prior=anchors[0],
                bbox=(b0min, b0max), noise_rel=an.VOC_NOISE_REL,
                thresh_mult=an.VOC_ONSET_THRESH_MULT,
                seed=int(seed) + 7919, n_mc=args.mc, mode=args.onset_mode)

            # -- fuse the SAME single-event estimates under each weighting ---
            # Only the variances differ between these rows, so any MAE
            # difference is attributable to the weights alone.
            f_multi, w_multi = fuse(x_voc_se, x_td_se, s2_voc_multi,
                                    s2_tdoa_multi, b0min, b0max, an)
            f_mc, w_mc = fuse(x_voc_se, x_td_se, s2_voc_mc, s2_tdoa_jack,
                              b0min, b0max, an)
            s2_vj = s2_voc_jack if np.isfinite(s2_voc_jack) else s2_voc_mc
            f_jack, w_jack = fuse(x_voc_se, x_td_se, s2_vj, s2_tdoa_jack,
                                  b0min, b0max, an)

            e = lambda x: float(np.linalg.norm(np.asarray(x) - truth))
            rows.append({
                "scenario": s["name"], "n_agents": N,
                "source_group": __import__("recorder").source_group(
                    s["source_location"]),
                "wind_speed": float(np.linalg.norm(wind)),
                "n_voc_detected": n_det,
                "s2_tdoa_multi": float(s2_tdoa_multi),
                "s2_tdoa_jack": float(s2_tdoa_jack),
                "s2_voc_multi": float(s2_voc_multi),
                "s2_voc_mc": float(s2_voc_mc),
                "s2_voc_jack": float(s2_voc_jack),
                "w_multi": w_multi, "w_mc": w_mc, "w_jack": w_jack,
                "err_tdoa_only": e(x_td_se),
                "err_voc_only": e(x_voc_se),
                "err_fused_multi": e(f_multi),
                "err_fused_mc": e(f_mc),
                "err_fused_jack": e(f_jack),
            })
        print(f"  N={N} done ({time.time() - t0:.0f}s)")

    # -- aggregate --------------------------------------------------------
    try:
        from scipy.stats import wilcoxon
    except ImportError:
        wilcoxon = None

    summary = {}
    for N in ns:
        R = [r for r in rows if r["n_agents"] == N]
        get = lambda k: np.array([r[k] for r in R], dtype=np.float64)
        block = {
            "n_scenarios": len(R),
            "voc_jack_available": int(np.isfinite(get("s2_voc_jack")).sum()),
            "mean_voc_detected": float(get("n_voc_detected").mean()),
            "rho_tdoa_multi_vs_jack": spearman(get("s2_tdoa_multi"),
                                               get("s2_tdoa_jack")),
            "rho_voc_multi_vs_mc": spearman(get("s2_voc_multi"),
                                            get("s2_voc_mc")),
            "rho_voc_multi_vs_jack": spearman(get("s2_voc_multi"),
                                              get("s2_voc_jack")),
            "rho_w_multi_vs_mc": spearman(get("w_multi"), get("w_mc")),
            "rho_w_multi_vs_jack": spearman(get("w_multi"), get("w_jack")),
        }
        # A rank correlation is undefined when one series has no variation at
        # all, which happens whenever every scenario's VOC variance sits on
        # SIGMA2_VOC_FLOOR. That is an informative state, not a failure, so
        # record how often each series is pinned to its floor.
        block["frac_voc_multi_at_floor"] = float(np.mean(
            np.isclose(get("s2_voc_multi"), an.SIGMA2_VOC_FLOOR)))
        block["frac_voc_mc_at_floor"] = float(np.mean(
            np.isclose(get("s2_voc_mc"), an.SIGMA2_VOC_FLOOR)))
        for k in ("s2_tdoa_multi", "s2_tdoa_jack", "s2_voc_multi", "s2_voc_mc",
                  "s2_voc_jack", "w_multi", "w_mc", "w_jack",
                  "err_tdoa_only", "err_voc_only", "err_fused_multi",
                  "err_fused_mc", "err_fused_jack"):
            v = get(k)
            mu, ci = mean_ci95(v)
            med = (float(np.nanmedian(v)) if np.isfinite(v).any()
                   else float("nan"))
            block[k] = {"mean": mu, "ci95": ci, "median": med}
        # Paired tests: single-event weights vs multi-trial ones.
        block["paired"] = {}
        base = get("err_fused_multi")
        for k in ("err_fused_mc", "err_fused_jack"):
            a = get(k)
            m = np.isfinite(a) & np.isfinite(base)
            pv = float("nan")
            if wilcoxon is not None and m.sum() > 1 and np.any(a[m] != base[m]):
                try:
                    pv = float(wilcoxon(a[m], base[m]).pvalue)
                except ValueError:
                    pass
            block["paired"][k] = {"delta": float((a[m] - base[m]).mean()),
                                  "worse_in": int((a[m] > base[m]).sum()),
                                  "of": int(m.sum()), "p": pv}
        summary[str(N)] = block

    payload = {"meta": {"scenarios": len(scenarios), "ns": ns,
                        "trials_reference": an.TRIALS, "mc_draws": args.mc,
                        "onset_mode": args.onset_mode,
                        "quick": bool(args.quick)},
               "summary": summary, "per_scenario": rows}
    jpath = out_dir / "results_variance_demo.json"
    jpath.write_text(json.dumps(payload, indent=2))

    # -- markdown ---------------------------------------------------------
    L = []
    A = L.append
    A("# Single-event uncertainty estimates")
    A("")
    A(f"`11-VarianceDemo.py`, {len(scenarios)} scenarios, onset Stage 2 "
      f"(`mode={args.onset_mode}`), multi-trial reference = {an.TRIALS} "
      f"trials, single-event Monte Carlo = {args.mc} draws.")
    if args.quick:
        A("")
        A("**--quick run: smoke test only, do not cite.**")
    A("")
    A("Every row below fuses the *same* single-event TDOA and VOC point "
      "estimates. Only the variances feeding the inverse-variance weight "
      "differ, so differences in fused MAE are caused by the weighting alone.")
    A("")
    A("## Do the single-event variances track the multi-trial ones?")
    A("")
    A("Spearman rank correlation across scenarios. Fusion needs only the "
      "*relative* precision of the two modalities, so rank agreement is the "
      "relevant criterion.")
    A("")
    A("| N | sigma2_tdoa: jackknife vs multi | sigma2_voc: noise-MC vs multi | "
      "sigma2_voc: jackknife vs multi | w_voc: MC vs multi | "
      "w_voc: jackknife vs multi |")
    A("|---|---|---|---|---|---|")
    for N in ns:
        b = summary[str(N)]
        A(f"| {N} | {b['rho_tdoa_multi_vs_jack']:+.3f} | "
          f"{b['rho_voc_multi_vs_mc']:+.3f} | "
          f"{b['rho_voc_multi_vs_jack']:+.3f} | "
          f"{b['rho_w_multi_vs_mc']:+.3f} | "
          f"{b['rho_w_multi_vs_jack']:+.3f} |")
    A("")
    A("A `nan` in a sigma2_voc column means that series had no variation to "
      "correlate: every scenario sat on the SIGMA2_VOC_FLOOR. Share of "
      "scenarios at the floor -- multi-trial / noise-MC: "
      + ", ".join(f"N={N}: {summary[str(N)]['frac_voc_multi_at_floor']*100:.0f}%"
                  f"/{summary[str(N)]['frac_voc_mc_at_floor']*100:.0f}%"
                  for N in ns) + ".")
    A("")
    A("## The variances themselves, and the weight they produce")
    A("")
    A("Reading the weight without the variances is misleading, because the "
      "two modalities' variances differ by orders of magnitude and only their "
      "ratio matters.")
    A("")
    A("| N | sigma2_tdoa multi | sigma2_tdoa jackknife | sigma2_voc multi | "
      "sigma2_voc noise-MC | w_voc multi | w_voc noise-MC | w_voc jackknife | "
      "VOC-detecting agents | VOC jackknife possible |")
    A("|---|---|---|---|---|---|---|---|---|---|")
    for N in ns:
        b = summary[str(N)]
        A(f"| {N} | {b['s2_tdoa_multi']['median']:.3g} | "
          f"{b['s2_tdoa_jack']['median']:.3g} | "
          f"{b['s2_voc_multi']['median']:.3g} | "
          f"{b['s2_voc_mc']['median']:.3g} | "
          f"{b['w_multi']['mean']:.4f} | {b['w_mc']['mean']:.4f} | "
          f"{b['w_jack']['mean']:.4f} | {b['mean_voc_detected']:.2f} | "
          f"{b['voc_jack_available']}/{b['n_scenarios']} |")
    A("")
    A("Medians rather than means for the variances, which are heavy-tailed. "
      "Where the jackknife sigma2_tdoa greatly exceeds the multi-trial one, "
      "the substitution *under*-trusts TDOA and hands the fused estimate to "
      "VOC: leaving out one of a handful of agents changes the geometry far "
      "more than redrawing the timing noise does. This is expected at the "
      "lowest density; the next table gives its cost in fused error.")
    A("")
    A("## Fused error with single-event weights")
    A("")
    A("Mean fused MAE (m) on a single event, by where the weight came from.")
    A("")
    A("| N | TDOA-only | VOC-only | fused, multi-trial w | fused, noise-MC w | "
      "fused, jackknife w | MC vs multi | jackknife vs multi |")
    A("|---|---|---|---|---|---|---|---|")
    for N in ns:
        b = summary[str(N)]
        pmc = b["paired"]["err_fused_mc"]
        pjk = b["paired"]["err_fused_jack"]
        A(f"| {N} | {b['err_tdoa_only']['mean']:.3f} | "
          f"{b['err_voc_only']['mean']:.3f} | "
          f"{b['err_fused_multi']['mean']:.3f} | "
          f"{b['err_fused_mc']['mean']:.3f} | "
          f"{b['err_fused_jack']['mean']:.3f} | "
          f"{pmc['delta']:+.4f} m, {pmc['worse_in']}/{pmc['of']}, "
          f"p={pmc['p']:.4f} | "
          f"{pjk['delta']:+.4f} m, {pjk['worse_in']}/{pjk['of']}, "
          f"p={pjk['p']:.4f} |")
    A("")
    A("Delta columns are paired per scenario against the multi-trial weights; "
      "positive means the single-event weighting is worse. A small delta with "
      "a large p means the multi-trial statistics can be replaced by "
      "quantities a single deployed event provides.")
    A("")
    A("## Availability of the VOC jackknife")
    A("")
    A("The VOC jackknife needs at least three *detecting* agents, and the "
      "coverage measurement (~19% of receivers see any VOC) means that is "
      "often unavailable at low density -- see the availability column above. "
      "Where it is unavailable the sensor-noise Monte Carlo is the only "
      "single-event route, and it requires the sensor's noise specification. "
      "That is a datasheet number rather than a repeated experiment.")
    A("")

    mpath = out_dir / "variance_demo.md"
    mpath.write_text("\n".join(L))
    print(f"\nWrote {jpath}")
    print(f"Wrote {mpath}")
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
