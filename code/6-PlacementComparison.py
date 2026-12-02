"""End-to-end comparison of agent-plant placement strategies.

Compares the greedy-QR placement against simpler baselines and reports the
sensitivity to the kernel width (sigma = 2.0 m by default).

Geometric coverage is not the quantity the paper claims, so this script scores
each placement by the metric that matters: localization error through the
actual pipeline, under identical scenarios, trials and noise realizations.

TDOA-only and fusion share seeds per scenario, so the comparison across
strategies is paired. Random placement is evaluated over many seeds and
reported as a distribution, since beating one random draw proves nothing.

Run:
    python 6-PlacementComparison.py                     # tdoa + onset fusion
    python 6-PlacementComparison.py --voc-method greens # concentration-magnitude VOC stage
    python 6-PlacementComparison.py --ns 10 --quick     # smoke test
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


def ci95(values):
    v = np.asarray(values, dtype=np.float64)
    if v.size < 2:
        return 0.0
    return float(1.96 * v.std(ddof=1) / np.sqrt(v.size))


def evaluate_variant(an, scenarios, positions, N, voc_method, trials):
    """Mean MAE over scenarios for one placement at one density.

    Returns dict with tdoa/fusion means, their paired difference, and the
    per-scenario arrays needed for a significance test later.
    """
    e_tdoa, e_fus, w_voc = [], [], []
    for s in scenarios:
        wind = s["wind_vector"][:2]
        truth = s["source_location"][:2]
        seed = an.make_seed(s["index"], N, an.ROLE_FUSION)

        fused, w = an.run_pipeline(
            s, positions, an.D_DEFAULT, an.QV_DEFAULT, wind,
            trials, seed, voc_method=voc_method)
        # Paired: TDOA-only reuses the fusion run's noise realizations.
        tdoa = an.run_tdoa_only(s, positions, trials, seed=seed)

        e_fus.append(float(np.linalg.norm(fused - truth, axis=1).mean()))
        e_tdoa.append(float(np.linalg.norm(tdoa - truth, axis=1).mean()))
        w_voc.append(float(w))

    e_tdoa = np.asarray(e_tdoa)
    e_fus = np.asarray(e_fus)
    diff = e_fus - e_tdoa
    return {
        "tdoa_mean": float(e_tdoa.mean()), "tdoa_ci95": ci95(e_tdoa),
        "tdoa_median": float(np.median(e_tdoa)),
        "fusion_mean": float(e_fus.mean()), "fusion_ci95": ci95(e_fus),
        "fusion_median": float(np.median(e_fus)),
        "paired_diff_mean": float(diff.mean()), "paired_diff_ci95": ci95(diff),
        "fusion_wins": int((diff < 0).sum()), "n_scenarios": int(len(diff)),
        "w_voc_mean": float(np.mean(w_voc)),
        "sr_075": float((e_tdoa <= 0.75).mean()),
        "per_scenario_tdoa": e_tdoa.tolist(),
        "per_scenario_fusion": e_fus.tolist(),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--h5", type=Path, default=None)
    p.add_argument("--placements", type=Path, default=None,
                   help="directory written by placement_baselines.py")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--ns", type=int, nargs="+", default=[5, 10, 20])
    p.add_argument("--voc-method", choices=("greens", "onset"), default="onset")
    p.add_argument("--trials", type=int, default=None)
    p.add_argument("--record", nargs="?", const="per_trial_placement.parquet",
                   default=None,
                   help="also write a per-trial result table")
    p.add_argument("--quick", action="store_true",
                   help="first 8 scenarios and 10 trials, for a smoke test")
    args = p.parse_args()

    an = load_analyses()
    import recorder
    if args.record is not None:
        recorder.activate(run_id="placement")
    h5 = args.h5 or an.DATASET_DIR / "dataset.h5"
    pdir = args.placements or an.FIGURES_DIR / "placements"
    if not pdir.exists():
        alt = SCRIPT_DIR.parent.parent / "figures" / "placements"
        if alt.exists():
            pdir = alt
    out = args.out or (pdir.parent / "results_placement_comparison.json")

    scenarios = an.load_dataset(h5)
    trials = args.trials or an.TRIALS
    if args.quick:
        scenarios, trials = scenarios[:8], 10

    manifest = json.loads((pdir / "manifest.json").read_text())
    print(f"scenarios {len(scenarios)}  trials {trials}  "
          f"VOC method {args.voc_method}  variants {len(manifest)}\n")

    results = {}
    t0 = time.time()
    for entry in manifest:
        name = entry["variant"]
        sel = json.loads((pdir / entry["file"]).read_text())["selections"]
        results[name] = {"meta": entry, "by_N": {}}
        for N in args.ns:
            pos = np.asarray(sel[str(N)]["positions"], dtype=np.float64)
            if len(pos) < N:
                print(f"  skip {name} N={N}: only {len(pos)} agents")
                continue
            with recorder.arm(arm="placement", placement=name,
                              strategy=entry.get("strategy")):
                results[name]["by_N"][str(N)] = evaluate_variant(
                    an, scenarios, pos, N, args.voc_method, trials)
        done = results[name]["by_N"]
        msg = "  ".join(f"N={k}: {v['tdoa_mean']:.3f}" for k, v in done.items())
        print(f"{name:26s} {msg}")
    print(f"\nelapsed {time.time()-t0:.0f}s")

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"Wrote {out}\n")
    if recorder.is_active():
        rp = Path(args.record)
        if not rp.is_absolute():
            rp = out.parent / rp
        print(f"Wrote {recorder.write(rp)}  ({recorder.n_rows()} rows)\n")

    # ---- summary tables -------------------------------------------------
    def group(pred):
        return [k for k in results if pred(results[k]["meta"])]

    randoms = group(lambda m: m["strategy"] == "random")
    print("TDOA-only mean MAE (m) by placement strategy")
    header = "strategy                  " + "".join(f"{'N='+str(N):>12s}"
                                                    for N in args.ns)
    print(header); print("-" * len(header))

    def row(label, getter):
        cells = ""
        for N in args.ns:
            v = getter(N)
            cells += f"{v:>12s}" if isinstance(v, str) else f"{v:12.3f}"
        print(f"{label:26s}{cells}")

    for name in results:
        if name in randoms:
            continue
        row(name, lambda N, n=name: results[n]["by_N"].get(str(N), {})
            .get("tdoa_mean", float("nan")))

    if randoms:
        def rnd(N, stat="tdoa_mean"):
            vals = [results[r]["by_N"][str(N)][stat]
                    for r in randoms if str(N) in results[r]["by_N"]]
            return np.asarray(vals)
        print("-" * len(header))
        row("random (mean of seeds)", lambda N: float(rnd(N).mean()))
        row("random (best seed)", lambda N: float(rnd(N).min()))
        row("random (worst seed)", lambda N: float(rnd(N).max()))
        print("-" * len(header))
        print("\nIs QR (sigma=2) better than random placement?")
        for N in args.ns:
            if "qr_sigma2" not in results or str(N) not in results["qr_sigma2"]["by_N"]:
                continue
            q = results["qr_sigma2"]["by_N"][str(N)]["tdoa_mean"]
            v = rnd(N)
            pct = float((v < q).mean() * 100)
            print(f"  N={N:2d}: QR {q:.3f} m vs random {v.mean():.3f} "
                  f"+/- {ci95(v):.3f} m   "
                  f"random beats QR in {pct:.0f}% of seeds")


if __name__ == "__main__":
    main()
