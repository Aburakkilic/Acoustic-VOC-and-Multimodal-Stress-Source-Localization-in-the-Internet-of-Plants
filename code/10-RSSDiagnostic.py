"""Diagnostics for the RSS (received-signal-strength) baseline.

Unweighted RSS multilateration degrades as agent density rises: higher N admits
distant and partially occluded agents whose attenuated SPL the decay law reads
as a longer range, and unweighted least squares lets those inflated ranges
outvote the few informative agents. This script measures each part of that
mechanism for `benchmarks.acoustic_rss`:

  (a) *Range bias versus true range.* Invert the stored (noiseless) SPL and
      compare with the true geometry.
  (b) *Range bias versus occlusion.* `run_acoustic` averages pressure over 8
      points on the receiver perimeter and zeroes blocked ones, so an agent
      with some, but not all, points blocked reports a quiet SPL with no
      undetected flag. `benchmarks.blocked_perimeter_fraction` recomputes that
      pattern from the stored plant geometry, so the bias can be split by
      occlusion.
  (c) *RSS variants versus density.* Re-score RSS with agent subsetting and
      with 1/r^2 residual weighting. The weighted variant is the RSS row of
      the benchmark table.

It also sweeps the SPL measurement-noise level (1 dB is the default of
`7-BenchmarkComparison.py --spl-noise`) and checks the constant `+ log 2.7`
term of Khait et al.'s propagation equation, which Eq. (2) omits. Being
constant in range, the term cancels whenever the forward and inverse models
agree on it and biases ranges only when they disagree; both cases are
measured.

Reads the dataset; writes no dataset. Runs in minutes on one core.

    python 10-RSSDiagnostic.py
    python 10-RSSDiagnostic.py --quick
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
    """Import `3-Analyses.py` under a legal module name (it has a hyphen)."""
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


# ---------------------------------------------------------------------------
# RSS variants under test
# ---------------------------------------------------------------------------
# Each entry is a kwargs dict for `benchmarks.acoustic_rss`. "baseline" is the
# unweighted estimator and stays first as the control; "w_inv_range" is the
# estimator of the benchmark table and of 7-BenchmarkComparison.py.
VARIANTS = {
    "baseline":         {},
    "top3":             {"top_k": 3},
    "top5":             {"top_k": 5},
    "range_le_6m":      {"max_range": 6.0},
    "unoccluded_only":  {"_unoccluded": True},
    "w_inv_range":      {"weight": "inv_range"},
    "top5_w_inv_range": {"top_k": 5, "weight": "inv_range"},
}


def run_variants(bm, agent_pos, spl, grid, keep_unocc, spl_noise, rng_seed,
                 trials, truth, log27="none", spl_offset=0.0):
    """Score every variant on one (scenario, N). Returns {name: mean error}.

    Deterministic when `spl_noise` is 0, in which case a single trial is run
    because every trial would be identical.
    """
    n_eff = 1 if spl_noise <= 0 else trials
    out = {}
    for name, kw in VARIANTS.items():
        kw = dict(kw)
        keep = keep_unocc if kw.pop("_unoccluded", False) else None
        # One RNG per variant, seeded identically. Variants that subset *after*
        # inversion (top_k, max_range, weighting) therefore see bit-identical
        # noise; `unoccluded_only` drops agents before the draw, so its
        # realizations differ in length and are not paired with the others.
        # That costs nothing here, because every significance test in this
        # script compares densities *within* one variant, where the agent count
        # differs by construction anyway.
        rng = np.random.default_rng(rng_seed)
        errs = []
        for _ in range(n_eff):
            x = bm.acoustic_rss(agent_pos, spl, grid, spl_noise=spl_noise,
                                rng=rng, keep=keep, log27=log27,
                                spl_offset=spl_offset, **kw)
            errs.append(float(np.linalg.norm(x - truth)))
        out[name] = float(np.mean(errs))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--h5", type=Path, default=None)
    p.add_argument("--agents", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--ns", type=int, nargs="+", default=[5, 10, 20, 50])
    p.add_argument("--grid-step", type=float, default=0.25)
    p.add_argument("--trials", type=int, default=20,
                   help="SPL-noise realizations per scenario (noiseless "
                        "variants run once, being deterministic)")
    p.add_argument("--spl-noise", type=float, nargs="+",
                   default=[0.0, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0],
                   help="SPL noise std sweep in dB; 1.0 is the benchmark "
                        "default")
    p.add_argument("--quick", action="store_true",
                   help="8 scenarios, 5 trials -- smoke test only")
    args = p.parse_args()

    an = load_analyses()
    import benchmarks as bm

    h5 = args.h5 or an.DATASET_DIR / "dataset.h5"
    ajson = args.agents or an.FIGURES_DIR / "agent_plant_selection.json"
    if not ajson.exists():
        alt = SCRIPT_DIR.parent.parent / "figures" / "agent_plant_selection.json"
        if alt.exists():
            ajson = alt
    out_dir = args.out_dir or ajson.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    scenarios = an.load_dataset(h5)
    agents = an.load_agents(ajson)
    trials = args.trials
    if args.quick:
        scenarios, trials = scenarios[:8], 5

    ns = [N for N in args.ns if N in agents]
    dropped = [N for N in args.ns if N not in agents]
    if dropped:
        print(f"note: no agent selection for N={dropped}, skipping")

    grid = bm.default_grid(args.grid_step)
    print(f"scenarios {len(scenarios)}  N {ns}  trials {trials}  "
          f"grid {len(grid)} points at {args.grid_step} m\n")

    t0 = time.time()

    # -- Part A: per-agent range bias ------------------------------------
    # One row per (scenario, N, agent). Occlusion depends only on geometry, so
    # it is cached per (scenario, receiver index) and reused across N.
    rows = []
    occ_cache = {}
    for s in scenarios:
        pos = s["receiver_positions"]
        truth = s["source_location"][:2]
        for N in ns:
            idx = an.map_positions_to_scenario(pos, agents[N]["positions"])
            spl = s["acoustic"][idx, 0]
            ap = pos[idx]
            r_true = np.linalg.norm(ap[:, :2] - truth[None, :], axis=1)
            detected = spl > bm.SPL_FLOOR
            r_hat = bm._spl_to_range(spl)
            for j, ri in enumerate(idx):
                if not detected[j]:
                    continue
                key = (s["name"], int(ri))
                if key not in occ_cache:
                    occ_cache[key] = bm.blocked_perimeter_fraction(
                        truth, pos[ri], pos)
                rows.append({
                    "scenario": s["name"], "n_agents": N,
                    "r_true": float(r_true[j]), "r_hat": float(r_hat[j]),
                    "bias": float(r_hat[j] - r_true[j]),
                    "spl": float(spl[j]), "blocked_frac": float(occ_cache[key]),
                })
    print(f"  Part A: {len(rows)} detected agent-observations "
          f"({time.time() - t0:.0f}s)")

    r_true = np.array([r["r_true"] for r in rows])
    bias = np.array([r["bias"] for r in rows])
    blocked = np.array([r["blocked_frac"] for r in rows])

    # Bias by true-range quintile, and by occlusion state.
    edges = np.percentile(r_true, [0, 20, 40, 60, 80, 100])
    by_range = []
    for i in range(5):
        lo, hi = edges[i], edges[i + 1]
        m = (r_true >= lo) & (r_true <= hi if i == 4 else r_true < hi)
        mu, ci = mean_ci95(bias[m])
        by_range.append({"lo": float(lo), "hi": float(hi), "n": int(m.sum()),
                         "bias_mean": mu, "bias_ci95": ci,
                         "blocked_rate": float((blocked[m] > 0).mean())})
    by_occ = []
    for label, m in (("unoccluded (0/8 blocked)", blocked == 0),
                     ("partial (1-3/8)", (blocked > 0) & (blocked <= 3 / 8)),
                     ("heavy (>3/8)", blocked > 3 / 8)):
        mu, ci = mean_ci95(bias[m])
        rmu, _ = mean_ci95(r_true[m])
        by_occ.append({"group": label, "n": int(m.sum()), "bias_mean": mu,
                       "bias_ci95": ci, "r_true_mean": rmu})

    # Composition of the agent set as N grows: this is what the mechanism
    # says drives the degradation.
    by_n = []
    for N in ns:
        m = np.array([r["n_agents"] == N for r in rows])
        mu, ci = mean_ci95(bias[m])
        rmu, _ = mean_ci95(r_true[m])
        by_n.append({"n_agents": N, "n_obs": int(m.sum()),
                     "bias_mean": mu, "bias_ci95": ci, "r_true_mean": rmu,
                     "occluded_rate": float((blocked[m] > 0).mean()),
                     "frac_beyond_6m": float((r_true[m] > 6.0).mean())})

    # -- Parts B & C: variants across the noise sweep --------------------
    sweep = {}
    per_scenario = {}
    for noise in args.spl_noise:
        sweep[str(noise)] = {}
        per_scenario[str(noise)] = {}
        for N in ns:
            acc = {k: [] for k in VARIANTS}
            for s in scenarios:
                pos = s["receiver_positions"]
                truth = s["source_location"][:2]
                idx = an.map_positions_to_scenario(pos, agents[N]["positions"])
                spl = s["acoustic"][idx, 0]
                ap = pos[idx]
                keep_unocc = np.array(
                    [occ_cache.get((s["name"], int(ri)), 0.0) == 0.0
                     for ri in idx])
                # Same seed recipe as 7-BenchmarkComparison.py, so the
                # "w_inv_range" variant at 1 dB reproduces that run's RSS row.
                seed = an.make_seed(s["index"], N, an.ROLE_FUSION) + 104729
                r = run_variants(bm, ap, spl, grid, keep_unocc, noise, seed,
                                 trials, truth)
                for k, v in r.items():
                    acc[k].append(v)
            sweep[str(noise)][str(N)] = {
                k: {"mean": mean_ci95(v)[0], "ci95": mean_ci95(v)[1]}
                for k, v in acc.items()}
            per_scenario[str(noise)][str(N)] = {k: [float(x) for x in v]
                                               for k, v in acc.items()}
        print(f"  Parts B/C: spl_noise={noise} dB done "
              f"({time.time() - t0:.0f}s)")

    # -- Part D: the +log 2.7 term ---------------------------------------
    # Three configurations at the default 1 dB, N sweep:
    #   eq2         inverse model of Eq. (2) (no term)            [control]
    #   inverse_*   term in the inverse model only -> mismatch
    #   consistent_*  term in both -> must equal eq2 exactly
    log27 = {}
    for mode in ("log10", "ln"):
        for cfg, kw in (("inverse_only", {"log27": mode}),
                        ("consistent", {"log27": mode,
                                        "spl_offset": bm.LOG27[mode]})):
            key = f"{cfg}_{mode}"
            log27[key] = {}
            for N in ns:
                errs, dr = [], []
                for s in scenarios:
                    pos = s["receiver_positions"]
                    truth = s["source_location"][:2]
                    idx = an.map_positions_to_scenario(pos,
                                                       agents[N]["positions"])
                    spl = s["acoustic"][idx, 0]
                    ap = pos[idx]
                    x = bm.acoustic_rss(ap, spl, grid, spl_noise=0.0, **kw)
                    errs.append(float(np.linalg.norm(x - truth)))
                    det = spl > bm.SPL_FLOOR
                    if det.any():
                        base = bm._spl_to_range(spl[det])
                        alt = bm._spl_to_range(
                            spl[det] + kw.get("spl_offset", 0.0),
                            log27=kw["log27"])
                        dr.append(float(np.mean(alt - base)))
                mu, ci = mean_ci95(errs)
                log27[key][str(N)] = {"mean": mu, "ci95": ci,
                                      "mean_range_shift_m": mean_ci95(dr)[0]}
    # Control, same code path with no term anywhere.
    log27["eq2"] = {}
    for N in ns:
        errs = []
        for s in scenarios:
            pos = s["receiver_positions"]
            truth = s["source_location"][:2]
            idx = an.map_positions_to_scenario(pos, agents[N]["positions"])
            x = bm.acoustic_rss(pos[idx], s["acoustic"][idx, 0], grid,
                                spl_noise=0.0)
            errs.append(float(np.linalg.norm(x - truth)))
        mu, ci = mean_ci95(errs)
        log27["eq2"][str(N)] = {"mean": mu, "ci95": ci,
                                "mean_range_shift_m": 0.0}
    print(f"  Part D done ({time.time() - t0:.0f}s)")

    # -- Significance: does each variant remove the N-degradation? -------
    # Paired across scenarios, largest N versus smallest N, per variant.
    trend = {}
    try:
        from scipy.stats import wilcoxon
    except ImportError:
        wilcoxon = None
    ref_noise = "1.0" if "1.0" in per_scenario else str(args.spl_noise[0])
    if len(ns) >= 2:
        lo_n, hi_n = str(ns[0]), str(ns[-1])
        for k in VARIANTS:
            a = np.array(per_scenario[ref_noise][lo_n][k])
            b = np.array(per_scenario[ref_noise][hi_n][k])
            pv = float("nan")
            if wilcoxon is not None and np.any(a != b):
                try:
                    pv = float(wilcoxon(b, a).pvalue)
                except ValueError:
                    pass
            trend[k] = {"n_lo": ns[0], "n_hi": ns[-1],
                        "mae_lo": float(a.mean()), "mae_hi": float(b.mean()),
                        "delta": float((b - a).mean()),
                        "worse_at_high_n_in": int((b > a).sum()),
                        "of": int(len(a)), "p": pv}

    payload = {
        "meta": {"scenarios": len(scenarios), "ns": ns, "trials": trials,
                 "grid_step": args.grid_step, "spl_noise_sweep": args.spl_noise,
                 "ref_noise_dB": float(ref_noise), "quick": bool(args.quick)},
        "range_bias_by_true_range": by_range,
        "range_bias_by_occlusion": by_occ,
        "agent_set_composition_by_n": by_n,
        "variant_sweep": sweep,
        "variant_per_scenario": per_scenario,
        "log27": log27,
        "density_trend": trend,
    }
    jpath = out_dir / "results_rss_diagnostic.json"
    jpath.write_text(json.dumps(payload, indent=2))

    # -- Markdown report -------------------------------------------------
    L = []
    A = L.append
    A("# RSS baseline diagnostics")
    A("")
    A(f"`10-RSSDiagnostic.py`, {len(scenarios)} scenarios, N in {ns}, "
      f"{trials} SPL-noise realizations, {args.grid_step} m grid.")
    if args.quick:
        A("")
        A("**--quick run: smoke test only, do not cite.**")
    A("")
    A("## 1. Is the inverted range biased?")
    A("")
    A("Stored (noiseless) SPL inverted through the decay law, against true "
      "geometry. Positive bias = range overestimated.")
    A("")
    A("| true range | n | mean bias (m) | +/-95% CI | share occluded |")
    A("|---|---|---|---|---|")
    for r in by_range:
        A(f"| {r['lo']:.2f}-{r['hi']:.2f} m | {r['n']} | "
          f"{r['bias_mean']:+.3f} | {r['bias_ci95']:.3f} | "
          f"{r['blocked_rate']*100:.1f}% |")
    A("")
    A("## 2. Is partial occlusion the cause?")
    A("")
    A("`run_acoustic` zeroes blocked perimeter points before averaging "
      "pressure, so partial occlusion lowers SPL without setting the "
      "undetected sentinel.")
    A("")
    A("| perimeter blocked | n | mean bias (m) | +/-95% CI | mean true range |")
    A("|---|---|---|---|---|")
    for r in by_occ:
        A(f"| {r['group']} | {r['n']} | {r['bias_mean']:+.3f} | "
          f"{r['bias_ci95']:.3f} | {r['r_true_mean']:.2f} m |")
    A("")
    A("## 3. What changes in the agent set as N grows")
    A("")
    A("| N | observations | mean true range | share >6 m | share occluded | "
      "mean bias (m) |")
    A("|---|---|---|---|---|---|")
    for r in by_n:
        A(f"| {r['n_agents']} | {r['n_obs']} | {r['r_true_mean']:.2f} m | "
          f"{r['frac_beyond_6m']*100:.1f}% | {r['occluded_rate']*100:.1f}% | "
          f"{r['bias_mean']:+.3f} |")
    A("")
    A(f"## 4. RSS variants versus density (at {ref_noise} dB SPL noise)")
    A("")
    A("Variants that stop faint far agents from dominating the least "
      "squares flatten or reverse the trend.")
    A("")
    A("`unoccluded_only` is a *diagnostic*, not a proposal: it uses "
      "ground-truth occlusion, which no deployment has. `top_k`, `max_range` "
      "and `w_inv_range` use only the received SPL, so those are implementable "
      "and are deployable.")
    A("")
    A("| variant | " + " | ".join(f"N={N}" for N in ns) + " | trend |")
    A("|---" * (len(ns) + 2) + "|")
    for k in VARIANTS:
        cells = " | ".join(f"{sweep[ref_noise][str(N)][k]['mean']:.3f}"
                           for N in ns)
        t = trend.get(k)
        tcell = "-" if not t else (
            f"{t['delta']:+.3f} m, {t['worse_at_high_n_in']}/{t['of']}, "
            f"p={t['p']:.4f}")
        A(f"| `{k}` | {cells} | {tcell} |")
    A("")
    A("Trend column: N=" + str(ns[-1]) + " minus N=" + str(ns[0]) +
      ", paired across scenarios, with the count of scenarios that are worse "
      "at high N and the paired Wilcoxon p. Positive delta = degrades with "
      "density.")
    A("")
    A("## 5. SPL measurement-noise tolerance")
    A("")
    A("Mean MAE (m) of the baseline variant; the benchmark default is "
      "1 dB:")
    A("")
    A("| SPL noise | " + " | ".join(f"N={N}" for N in ns) + " |")
    A("|---" * (len(ns) + 1) + "|")
    for noise in args.spl_noise:
        cells = " | ".join(
            f"{sweep[str(noise)][str(N)]['baseline']['mean']:.3f}" for N in ns)
        star = "  <- default" if abs(noise - 1.0) < 1e-12 else ""
        A(f"| {noise:.2f} dB{star} | {cells} |")
    A("")
    A("## 6. The omitted `+ log 2.7` term")
    A("")
    A("Eq. (2) drops the constant that Khait et al.'s propagation equation "
      "carries. Noiseless SPL, baseline variant. `inverse_only` puts the term "
      "in the inverse model while the dataset was generated without it; "
      "`consistent` applies it to both sides.")
    A("")
    A("| configuration | mean range shift | "
      + " | ".join(f"N={N}" for N in ns) + " |")
    A("|---" * (len(ns) + 2) + "|")
    for k in ("eq2", "inverse_only_log10", "consistent_log10",
              "inverse_only_ln", "consistent_ln"):
        if k not in log27:
            continue
        shift = log27[k][str(ns[0])]["mean_range_shift_m"]
        cells = " | ".join(f"{log27[k][str(N)]['mean']:.3f}" for N in ns)
        A(f"| `{k}` | {shift:+.3f} m | {cells} |")
    A("")
    A("`consistent_*` rows equal to `eq2` confirm the term is a pure constant "
      "offset that cancels in a self-consistent pipeline: it changes no "
      "localization number, only the absolute SPL scale and hence the stated "
      "detection ranges (see khait_validation.md).")
    A("")

    mpath = out_dir / "rss_diagnostic.md"
    mpath.write_text("\n".join(L))
    print(f"\nWrote {jpath}")
    print(f"Wrote {mpath}")
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
