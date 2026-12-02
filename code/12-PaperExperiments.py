"""Targeted paper experiments for the arrival-time (onset) Stage 2.

One explicit registry maps each manuscript figure/table to the evaluation in
`3-Analyses.py` that produces its data, the Stage-2 method it runs, its
densities and sweep levels, and its scenario set. The reference estimator and
defaults are those of the Table II configuration:
arrival-time Stage 2, hybrid mode, onset threshold 10 x noise sd, 5 %
concentration noise, VOC gate 0.5, 5.5 m search box, 0.5 ms ToA jitter,
canonical seeds.

Each experiment writes its own directory (results.json + records.parquet), so
no two experiments share a file, and the run writes one run_manifest.json.

  # full laminar + turbulent run (all experiments)
  python 12-PaperExperiments.py --profile full --out-dir RUN_DIR

  # smoke test on explicit scenario IDs
  python 12-PaperExperiments.py --profile smoke --scenarios 4 18 48 1 52 \\
      --out-dir RUN_DIR

Smoke levels are subsets of the canonical sweep lists and use the canonical
seeds, so every smoke row equals the corresponding row of a full run.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))


def _load_analyses():
    spec = importlib.util.spec_from_file_location("analyses",
                                                  SCRIPT_DIR / "3-Analyses.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


an = _load_analyses()
import recorder  # noqa: E402  (same module object 3-Analyses uses)

# ---------------------------------------------------------------------------
# Registry. `full` holds the paper settings; `smoke` overrides densities and
# levels with subsets that include every default.
# ---------------------------------------------------------------------------
EXPERIMENTS = {
    "modality": dict(
        paper="Figs. 3-5; Table II reference arms",
        method="onset", scenario_set="laminar",
        note="TDOA-only, arrival-time VOC-only and fusion.",
        full=dict(ns=an.NS), smoke=dict(ns=[5, 10, 20])),
    "wind_error": dict(
        paper="Fig. 6; Table V(a)",
        method="onset", scenario_set="laminar",
        note="One factor at a time around a shared zero-error reference; "
             "same observations and seeds in every condition. +-50 % and "
             "+-45 deg are stress settings. Summaries use the 48 windy "
             "scenarios; the 4 calm scenarios are a fallback check.",
        full=dict(ns=an.ABLATION_NS, speed_errs=an.WIND_SPEED_ERR_SWEEP,
                  dir_errs_deg=an.WIND_DIR_ERR_SWEEP_DEG),
        smoke=dict(ns=[5, 10, 20], speed_errs=an.WIND_SPEED_ERR_SWEEP,
                   dir_errs_deg=an.WIND_DIR_ERR_SWEEP_DEG)),
    "onset_threshold": dict(
        paper="Fig. 7 (VOC panel)",
        method="onset", scenario_set="laminar",
        note="Arrival-time detector threshold, in multiples of the "
             "concentration-noise sd (0 = relative criterion).",
        full=dict(ns=[10], levels=an.ONSET_THRESH_MULT_SWEEP),
        smoke=dict(ns=[10], levels=[0.0, 3.0, 10.0, 50.0])),
    "acoustic_threshold": dict(
        paper="Fig. 7 (TDOA panel)",
        method="none (TDOA-only)", scenario_set="laminar",
        note="SPL tiers calibrated on the 52 laminar scenarios at N=10 "
             "(whatever subset is evaluated); the thresholds in dB SPL are "
             "written to spl_thresholds_dB here, to results.json and to the "
             "spl_threshold column. The archived results_tdoa_thresholds.json "
             "pooled 64 scenarios and is not reused.",
        full=dict(), smoke=dict()),
    "radius": dict(
        paper="Fig. 8; Table V(b)",
        method="onset", scenario_set="laminar",
        note="INTERPRETATION: for arrival time the search box only clamps "
             "the estimate (it sets no multi-start region). Paired: same draws "
             "at every half-width.",
        full=dict(ns=an.ABLATION_NS, levels=an.RADIUS_SWEEP),
        smoke=dict(ns=[5, 10, 20], levels=[2.0, 5.5, 15.0])),
    "toa_noise": dict(
        paper="Fig. 9; Table V(c)",
        method="onset", scenario_set="laminar",
        note="Acoustic ToA jitter sigma_t (s); paired: every level scales the "
             "same standard-normal draws.",
        full=dict(ns=an.ABLATION_NS, levels=an.TOA_NOISE_SWEEP),
        smoke=dict(ns=[5, 10, 20], levels=[0.0, 5e-4, 3e-3])),
    "toa_bias": dict(
        paper="Table IV",
        method="onset", scenario_set="laminar",
        note="Fixed per-agent clock offset: signed Gaussian, std sigma_b (s), "
             "one draw per agent per (scenario, N), held across the 50 trials "
             "and scaled across levels; jitter draws paired across levels; "
             "TDOA-only and fusion share the acoustic inputs.",
        full=dict(ns=an.ABLATION_NS, levels=an.TOA_BIAS_SWEEP),
        smoke=dict(ns=[5, 10, 20], levels=[0.0, 1e-3, 3e-3])),
    "voc_gate": dict(
        paper="Table III",
        method="onset", scenario_set="laminar",
        note="INTERPRETATION: the gate still measures concentration contrast "
             "(CoV of window-mean magnitudes), not onset detectability. Paired: "
             "same draws at every kappa, so equal gating decisions give equal "
             "predictions.",
        full=dict(ns=an.ABLATION_NS, levels=an.VOC_GATE_SWEEP),
        smoke=dict(ns=[5, 10, 20], levels=[0.0, 0.5, 5.0])),
    "turbulence": dict(
        paper="Table IX",
        method="onset", scenario_set="turbulence_pairs",
        note="Saved turbulent scenarios and their matched laminar twins "
             "(matched by source location and mean wind; 4 distinct twins "
             "are the paired units).",
        full=dict(ns=[10, 20]), smoke=dict(ns=[10, 20])),
    "method_comparison": dict(
        paper="Table VI",
        method="both (greens and onset)", scenario_set="laminar",
        note="The one concentration-magnitude comparison: both Stage-2 "
             "formulations on identical inputs and seeds.",
        full=dict(ns=an.NS), smoke=dict(ns=[5, 10, 20])),
}
ORDER = list(EXPERIMENTS)


def twin_map(laminar, turbulent):
    """{turbulent index: laminar index}, matched on source and mean wind."""
    out = {}
    for t in turbulent:
        m = [l["index"] for l in laminar
             if np.allclose(t["source_location"][:2], l["source_location"][:2], atol=1e-6)
             and np.allclose(t["wind_vector"][:2], l["wind_vector"][:2], atol=1e-6)]
        if len(m) != 1:
            raise SystemExit(f"turbulent scenario {t['index']}: expected one "
                             f"laminar twin, found {m}")
        out[int(t["index"])] = int(m[0])
    return out


def run_experiment(name, cfg, prof, scenarios, agents, laminar_all):
    """Dispatch one registry entry. Returns the results dict."""
    kw = cfg[prof]
    if name == "modality":
        return an.evaluate_modality_ablation(scenarios, agents, ns=kw["ns"],
                                             include_tdoa_init=False)
    if name == "wind_error":
        return an.evaluate_wind_error(scenarios, agents, ns=kw["ns"],
                                      speed_errs=kw["speed_errs"],
                                      dir_errs_deg=kw["dir_errs_deg"])
    if name == "onset_threshold":
        return an.evaluate_onset_sensitivity(
            scenarios, agents, ns=kw["ns"],
            sweeps=[("thresh_mult", kw["levels"])])
    if name == "acoustic_threshold":
        for k in ("P25", "P50", "P75", "P95"):
            an.SPL_THRESHOLDS[k] = None
        an.compute_spl_thresholds(laminar_all, agents[10]["positions"])
        res = an.evaluate_tdoa_thresholds(scenarios, agents[10]["positions"])
        return {"thresholds": dict(an.SPL_THRESHOLDS),
                "tier_population": "52 laminar scenarios, N=10 agents",
                "results": res}
    if name == "radius":
        return an.evaluate_bounding_radius(scenarios, agents,
                                           radii=kw["levels"], ns=kw["ns"])
    if name == "toa_noise":
        return an.evaluate_toa_noise(scenarios, agents,
                                     noise_levels=kw["levels"], ns=kw["ns"])
    if name == "toa_bias":
        return an.evaluate_toa_bias(scenarios, agents,
                                    bias_levels=kw["levels"], ns=kw["ns"])
    if name == "voc_gate":
        return an.evaluate_voc_gate(scenarios, agents,
                                    thresholds=kw["levels"], ns=kw["ns"])
    if name == "turbulence":
        return an.evaluate_modality_ablation(scenarios, agents, ns=kw["ns"],
                                             include_tdoa_init=False)
    if name == "method_comparison":
        return an.evaluate_voc_method(scenarios, agents, ns=kw["ns"])
    raise KeyError(name)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--profile", choices=("full", "smoke"), required=True)
    p.add_argument("--experiments", nargs="+", choices=ORDER, default=ORDER)
    p.add_argument("--scenarios", type=int, nargs="+", default=None,
                   help="explicit scenario indices (laminar 0-51, turbulent "
                        "52-63). Default: all.")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--h5", type=Path, default=an.DATASET_DIR / "dataset.h5")
    p.add_argument("--h5-turbulent", type=Path,
                   default=an.DATASET_DIR / "dataset_turbulent.h5")
    p.add_argument("--csv", type=Path, default=an.DATASET_DIR / "metadata.csv")
    p.add_argument("--agents", type=Path,
                   default=an.FIGURES_DIR / "agent_plant_selection.json")
    p.add_argument("--tag", default=None, help="run_id prefix")
    args = p.parse_args()

    out = args.out_dir
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refusing to write into non-empty {out}; "
                         "use a fresh run directory")
    out.mkdir(parents=True, exist_ok=True)
    tag = args.tag or out.name

    # The reference estimator for every non-comparison experiment.
    an.MAIN_VOC_METHOD = "onset"

    laminar_all = an.load_dataset(args.h5)
    turb_all = an.load_dataset(args.h5_turbulent) if args.h5_turbulent.exists() else []
    twins_all = twin_map(laminar_all, turb_all)
    agents = an.load_agents(args.agents)

    sel = set(args.scenarios) if args.scenarios else None
    known = {s["index"] for s in laminar_all + turb_all}
    if sel and not sel <= known:
        raise SystemExit(f"unknown scenario IDs: {sorted(sel - known)}")
    laminar = [s for s in laminar_all if sel is None or s["index"] in sel]
    turbulent = [s for s in turb_all if sel is None or s["index"] in sel]
    if sel is not None:
        missing = {twins_all[t["index"]] for t in turbulent} - sel
        if missing:
            raise SystemExit(f"turbulent scenarios selected without their "
                             f"laminar twins {sorted(missing)}; add them")
    pair_twins = sorted({twins_all[t["index"]] for t in turbulent})
    pairs = [s for s in laminar_all if s["index"] in pair_twins] + turbulent
    sets = {"laminar": laminar, "turbulence_pairs": pairs}

    h5_paths = [args.h5] + ([args.h5_turbulent] if turb_all else [])
    base = an._build_manifest(
        SimpleNamespace(record="per-experiment records.parquet",
                        record_id=tag, csv=args.csv, agents=args.agents),
        h5_paths, laminar_all + turb_all, args.experiments)
    base["code_sha256"]["12-PaperExperiments.py"] = an._sha256(Path(__file__))
    manifest = {
        "workflow": "12-PaperExperiments.py",
        "profile": args.profile,
        "label": ("SMOKE TEST - not for the paper" if args.profile == "smoke"
                  else "full paper run"),
        "reference": "Table II configuration "
                     "(arrival-time Stage 2, default settings, canonical seeds)",
        "scenario_selection": sorted(sel) if sel else "all",
        "scenario_sets": {k: [int(s["index"]) for s in v] for k, v in sets.items()},
        "turbulent_twins": {str(k): v for k, v in twins_all.items()
                            if sel is None or k in sel},
        "turb_intensity": {str(t["index"]): float(t["turb_intensity"])
                           for t in turbulent},
        "experiments": {},
        **{k: v for k, v in base.items()
           if k not in ("main_voc_method", "main_stage2_estimator",
                        "explicit_method_evaluations", "record", "record_id",
                        "onset_redesign_notes", "evaluations_requested")},
    }
    mpath = out / "run_manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2))
    print(f"[{manifest['label']}] out={out}")
    print(f"  scenario sets: {manifest['scenario_sets']}")

    t_run = time.time()
    for name in args.experiments:
        cfg = EXPERIMENTS[name]
        scs = sets[cfg["scenario_set"]]
        if not scs:
            print(f"\n== {name}: no scenarios in set {cfg['scenario_set']}, skipped")
            manifest["experiments"][name] = {"skipped": "empty scenario set"}
            continue
        edir = out / name
        edir.mkdir()
        print(f"\n== {name}  ({cfg['paper']})  scenarios="
              f"{[s['index'] for s in scs]}  settings={cfg[args.profile]}")
        recorder.activate(run_id=f"{tag}:{name}")
        t0 = time.time()
        with recorder.arm(arm=name, experiment=name, paper_ref=cfg["paper"],
                          profile=args.profile, default_voc_method="onset"):
            res = run_experiment(name, cfg, args.profile, scs, agents,
                                 laminar_all)
        dt = time.time() - t0
        (edir / "results.json").write_text(json.dumps(res, indent=1))
        rec = recorder.write(edir / "records.parquet")
        n_rows = recorder.n_rows()
        recorder.deactivate()
        manifest["experiments"][name] = {
            **({"spl_thresholds_dB": res["thresholds"],
                "spl_tier_population": res["tier_population"]}
               if name == "acoustic_threshold" else {}),
            "paper": cfg["paper"], "stage2_method": cfg["method"],
            "scenario_set": cfg["scenario_set"],
            "scenarios": [int(s["index"]) for s in scs],
            "settings": {k: (list(v) if isinstance(v, (list, tuple)) else v)
                         for k, v in cfg[args.profile].items()},
            "note": cfg["note"],
            "seconds": round(dt, 2), "record_rows": n_rows,
            "outputs": [{"path": str(pth.resolve()), "sha256": an._sha256(pth)}
                        for pth in (edir / "results.json", rec)],
        }
        mpath.write_text(json.dumps(manifest, indent=2))
        print(f"  {name}: {dt:.1f} s, {n_rows} rows")

    manifest["wall_seconds"] = round(time.time() - t_run, 1)
    manifest["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    mpath.write_text(json.dumps(manifest, indent=2))
    print(f"\nWrote {mpath}  (experiments wall {manifest['wall_seconds']} s)")


if __name__ == "__main__":
    main()
