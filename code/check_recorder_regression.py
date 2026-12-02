"""Regression check for the per-trial recorder instrumentation.

Purpose
-------
The recorder added to `3-Analyses.py` must be provably inert: with recording
switched off, every number the pipeline produces has to be bit-for-bit what it
was before the instrumentation. This script proves that for all four run
entry points, including the Stage-2 / fusion path that needs real torch.

Run from this directory:

    python check_recorder_regression.py
    python check_recorder_regression.py --n-scenarios 52     # full check

Exit status is 0 only if every comparison is bitwise identical.
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def load_analyses():
    """Import `3-Analyses.py`, whose name is not a valid module identifier."""
    sys.path.insert(0, str(HERE))
    spec = importlib.util.spec_from_file_location("analyses", HERE / "3-Analyses.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--h5", type=Path, default=None)
    p.add_argument("--agents", type=Path, default=None)
    p.add_argument("--n-scenarios", type=int, default=6,
                   help="how many scenarios to check (default 6; use 52 for all)")
    p.add_argument("--ns", type=int, nargs="+", default=[5, 10, 20])
    args = p.parse_args()

    an = load_analyses()
    import recorder

    h5 = args.h5 or an.DATASET_DIR / "dataset.h5"
    agents_json = args.agents or an.FIGURES_DIR / "agent_plant_selection.json"
    if not agents_json.exists():                      # repo layout fallback
        alt = HERE.parent.parent / "figures" / "agent_plant_selection.json"
        if alt.exists():
            agents_json = alt

    scenarios = an.load_dataset(h5)[: args.n_scenarios]
    agents = an.load_agents(agents_json)
    print(f"scenarios : {len(scenarios)}")
    print(f"N values  : {args.ns}")
    print(f"trials    : {an.TRIALS}\n")

    def sweep():
        """One deterministic pass over every run entry point."""
        out = {}
        for s in scenarios:
            wind = s["wind_vector"][:2]
            for N in args.ns:
                pos = agents[N]["positions"]
                seed_f = an.make_seed(s["index"], N, an.ROLE_FUSION)
                seed_v = an.make_seed(s["index"], N, an.ROLE_VOC_ONLY)
                key = (s["name"], N)

                fused, w = an.run_pipeline(
                    s, pos, an.D_DEFAULT, an.QV_DEFAULT, wind,
                    an.TRIALS, seed_f)
                voc, _ = an.run_voc_only(
                    s, pos, an.D_DEFAULT, an.QV_DEFAULT, wind,
                    an.TRIALS, seed_v)
                voc_ti, _ = an.run_voc_only_tdoa_init(
                    s, pos, an.D_DEFAULT, an.QV_DEFAULT, wind,
                    an.TRIALS, seed_v)
                tdoa = an.run_tdoa_only(s, pos, an.TRIALS)

                out[key] = {
                    "fusion": np.asarray(fused, dtype=np.float64),
                    "w_voc": np.float64(w),
                    "voc_only": np.asarray(voc, dtype=np.float64),
                    "voc_only_tdoa_init": np.asarray(voc_ti, dtype=np.float64),
                    "tdoa_only": np.asarray(tdoa, dtype=np.float64),
                }
        return out

    print("pass 1/3  recorder OFF ...", flush=True)
    before = sweep()

    print("pass 2/3  recorder ON  ...", flush=True)
    recorder.activate(run_id="regression")
    with recorder.arm(arm="regression"):
        during = sweep()
    df = recorder.to_frame()
    recorder.deactivate()

    print("pass 3/3  recorder OFF ...", flush=True)
    after = sweep()

    # ---- bitwise comparison -------------------------------------------------
    failures = []
    for key in before:
        for field in before[key]:
            a, b, c = before[key][field], during[key][field], after[key][field]
            if np.asarray(a).tobytes() != np.asarray(b).tobytes():
                failures.append((key, field, "OFF vs ON"))
            if np.asarray(a).tobytes() != np.asarray(c).tobytes():
                failures.append((key, field, "OFF vs OFF-after"))

    n_cmp = sum(len(v) for v in before.values()) * 2
    print(f"\ncomparisons : {n_cmp}")
    print(f"failures    : {len(failures)}")
    for key, field, which in failures[:20]:
        print(f"  MISMATCH {key} {field} [{which}]")

    # ---- recorded-table sanity ---------------------------------------------
    expected = len(scenarios) * len(args.ns) * an.TRIALS * 4
    print(f"\nrecorded rows : {len(df)} (expected {expected})")
    print("methods       :", ", ".join(sorted(df['method'].unique())))
    missing = [c for c in ("err", "w_voc", "cov", "gate_open", "n_valid",
                           "source_group", "sigma2_voc", "sigma2_tdoa",
                           "stage2_path")
               if c not in df.columns or df[c].isna().all()]
    if missing:
        print("WARNING: empty/missing columns:", missing)

    # Cross-check: recorded per-trial errors must reproduce the aggregate MAE.
    truth_err = []
    for s in scenarios:
        for N in args.ns:
            f = before[(s["name"], N)]["fusion"]
            truth_err.append(np.linalg.norm(f - s["source_location"][:2], axis=1))
    truth_mae = float(np.concatenate(truth_err).mean())
    rec_mae = float(df[df["method"] == "fusion"]["err"].mean())
    print(f"\nfusion MAE  direct : {truth_mae:.6f} m")
    print(f"fusion MAE  recorded: {rec_mae:.6f} m")
    agree = abs(truth_mae - rec_mae) < 1e-12
    print(f"agreement          : {agree}")

    ok = not failures and agree and not missing
    print("\nRESULT:", "PASS — recording is inert" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
