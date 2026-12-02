"""Compare the pipeline against adapted prior-art baselines.

Scores established localization algorithms, adapted to fixed agent plants,
against the two-stage pipeline.

Every method is scored on the same 52 scenarios at the same densities, with
TDOA-driven methods sharing bit-identical noisy ToA realizations via
`benchmarks.noisy_toa_trials`, so all comparisons are paired.

Run:
    python 7-BenchmarkComparison.py
    python 7-BenchmarkComparison.py --quick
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


def ci95(v):
    v = np.asarray(v, dtype=np.float64)
    return float(1.96 * v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else 0.0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--h5", type=Path, default=None)
    p.add_argument("--agents", type=Path, default=None)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--ns", type=int, nargs="+", default=[5, 10, 20])
    p.add_argument("--grid-step", type=float, default=0.25)
    p.add_argument("--spl-noise", type=float, default=1.0,
                   help="SPL measurement noise std in dB for the RSS baseline")
    p.add_argument("--rss-trials", type=int, default=20,
                   help="SPL-noise realizations per scenario for the RSS "
                        "baseline (same draws as 10-RSSDiagnostic.py)")
    p.add_argument("--voc-method", choices=("greens", "onset"), default="onset")
    p.add_argument("--record", nargs="?", const="per_trial_benchmarks.parquet",
                   default=None, help="also write a per-trial result table")
    p.add_argument("--quick", action="store_true")
    args = p.parse_args()

    an = load_analyses()
    import benchmarks as bm
    import recorder
    if args.record is not None:
        recorder.activate(run_id="benchmarks")

    h5 = args.h5 or an.DATASET_DIR / "dataset.h5"
    ajson = args.agents or an.FIGURES_DIR / "agent_plant_selection.json"
    if not ajson.exists():
        alt = SCRIPT_DIR.parent.parent / "figures" / "agent_plant_selection.json"
        if alt.exists():
            ajson = alt
    out = args.out or (ajson.parent / "results_benchmarks.json")

    scenarios = an.load_dataset(h5)
    agents = an.load_agents(ajson)
    trials = an.TRIALS
    rss_trials = args.rss_trials
    if args.quick:
        scenarios, trials, rss_trials = scenarios[:8], 10, 5

    grid = bm.default_grid(args.grid_step)
    print(f"scenarios {len(scenarios)}  trials {trials}  "
          f"grid {len(grid)} points at {args.grid_step} m\n")

    methods = ["tdoa_only", "fusion", "acoustic_grid_ml", "acoustic_rss",
               "voc_only", "voc_grid_ml", "voc_max_concentration"]
    results = {str(N): {m: [] for m in methods} for N in args.ns}

    t0 = time.time()
    for N in args.ns:
        apos = agents[N]["positions"]
        for s in scenarios:
            pos = s["receiver_positions"]
            idx = an.map_positions_to_scenario(pos, apos)
            ap, at = pos[idx], s["acoustic_toa"][:, 0][idx]
            spl = s["acoustic"][idx, 0]
            wind, truth = s["wind_vector"][:2], s["source_location"][:2]
            seed = an.make_seed(s["index"], N, an.ROLE_FUSION)
            seed_v = an.make_seed(s["index"], N, an.ROLE_VOC_ONLY)
            obs = an.get_voc_obs(s["voc"])[idx]

            rec_ctx = dict(arm="benchmarks", scenario=s["name"],
                           scenario_index=s["index"], n_agents=N,
                           source_group=__import__("recorder").source_group(
                               s["source_location"]),
                           wind_speed=float(np.linalg.norm(wind)))

            def log_bm(name, x):
                """Record a baseline's per-trial estimates."""
                if not recorder.is_active():
                    return
                recorder.log_trials(method=name, x_hat=np.atleast_2d(x),
                                    x_true=truth, **rec_ctx)

            def mae(x):
                x = np.atleast_2d(x)
                return float(np.linalg.norm(x - truth, axis=1).mean())

            # -- pipeline -------------------------------------------------
            fused, _ = an.run_pipeline(s, apos, an.D_DEFAULT, an.QV_DEFAULT,
                                       wind, trials, seed,
                                       voc_method=args.voc_method)
            results[str(N)]["fusion"].append(mae(fused))
            results[str(N)]["tdoa_only"].append(
                mae(an.run_tdoa_only(s, apos, trials, seed=seed)))
            vo, _ = an.run_voc_only(s, apos, an.D_DEFAULT, an.QV_DEFAULT, wind,
                                    trials, seed_v, voc_method=args.voc_method)
            results[str(N)]["voc_only"].append(mae(vo))

            # -- adapted acoustic baselines, same noise realizations -------
            nt, vi = bm.noisy_toa_trials(at, trials, seed, an.TOA_NOISE_STD)
            _x = bm.acoustic_grid_ml_batch(ap[vi], nt, grid)
            log_bm("acoustic_grid_ml", _x)
            results[str(N)]["acoustic_grid_ml"].append(mae(_x))

            # RSS ranging with 1/r_hat^2 residual weights. Same seed recipe
            # as 10-RSSDiagnostic.py, so the two scripts report identical rows.
            rng = np.random.default_rng(seed + 104729)
            rss = np.array([bm.acoustic_rss(ap, spl, grid,
                                            spl_noise=args.spl_noise, rng=rng,
                                            weight="inv_range")
                            for _ in range(rss_trials)])
            log_bm("acoustic_rss", rss)
            results[str(N)]["acoustic_rss"].append(mae(rss))

            # -- adapted VOC baselines (deterministic per scenario) --------
            _x = bm.voc_grid_ml(ap, obs, wind, an.D_DEFAULT, grid)
            log_bm("voc_grid_ml", _x)
            results[str(N)]["voc_grid_ml"].append(mae(_x))
            _x = bm.voc_max_concentration(ap, obs)
            log_bm("voc_max_concentration", _x)
            results[str(N)]["voc_max_concentration"].append(mae(_x))
        print(f"  N={N} done  ({time.time()-t0:.0f}s)")

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"\nWrote {out}\n")
    if recorder.is_active():
        rp = Path(args.record)
        if not rp.is_absolute():
            rp = out.parent / rp
        print(f"Wrote {recorder.write(rp)}  ({recorder.n_rows()} rows)\n")

    hdr = f"{'method':24s}" + "".join(f"{'N='+str(N):>16s}" for N in args.ns)
    print("Mean MAE (m) +/- 95% CI across scenarios")
    print(hdr); print("-" * len(hdr))
    for m in methods:
        cells = ""
        for N in args.ns:
            v = np.asarray(results[str(N)][m])
            cells += f"{v.mean():10.3f}+/-{ci95(v):4.3f}"
        print(f"{m:24s}{cells}")

    # paired tests against the pipeline
    try:
        from scipy.stats import wilcoxon
    except ImportError:
        return
    print("\nPaired Wilcoxon vs the pipeline (negative delta = baseline better)")
    for N in args.ns:
        print(f"\n--- N={N} ---")
        for ref in ("tdoa_only", "fusion"):
            b = np.asarray(results[str(N)][ref])
            for m in methods:
                if m in ("tdoa_only", "fusion"):
                    continue
                a = np.asarray(results[str(N)][m])
                try:
                    pv = wilcoxon(a, b).pvalue
                except ValueError:
                    pv = float("nan")
                d = a - b
                star = " *" if pv < 0.05 else ""
                print(f"  {m:22s} vs {ref:10s} delta={d.mean():+8.3f} "
                      f"wins={int((d<0).sum()):3d}/{len(d):<3d} p={pv:.4f}{star}")


if __name__ == "__main__":
    main()
