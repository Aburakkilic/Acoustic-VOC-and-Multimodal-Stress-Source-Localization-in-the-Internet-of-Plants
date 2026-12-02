"""Post-run analysis over the recorded per-trial tables.

Runs entirely on the parquet/CSV files written by `--record`, so it needs no
simulation and no pipeline execution. It answers questions the aggregate
JSONs cannot:

  - paired significance tests (scenario-level) instead of 95% CI overlap
  - how often fusion beats both single-modality baselines
  - CIs of the *paired* perturbation overhead
  - under what conditions VOC actually helps (stratified)
  - numeric baseline values for the log-scale figures

Run:
    python 8-Analysis.py --record ../figures/results_per_trial.parquet
    python 8-Analysis.py --record ... --out ../figures/analysis_report.md
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


# Only these columns are used by the analyses below. The recorder writes ~35,
# and the per-trial tables run to millions of rows, so reading everything can
# exhaust memory on a modest machine. Restrict at read time.
USED_COLUMNS = [
    "arm", "method", "scenario", "scenario_index", "trial", "n_agents",
    "err", "w_voc", "cov", "wind_speed", "source_group",
    "D", "Qv", "wind_u", "wind_v",
    # Needed to match each turbulent scenario to its laminar twin exactly,
    # rather than to the pooled laminar mean. See analysis_turbulence.
    "x_true", "y_true",
    # Sub-arm labels. The voc_method arm contains BOTH the greens and onset
    # runs (evaluate_voc_method always runs both), and voc_processing contains
    # ten model/observation/window combinations. Without these, pooling within
    # an arm silently averages incomparable configurations together.
    "voc_method_arm", "voc_combo",
]


def load_records(paths, arm=None):
    """Load per-trial tables, pushing the arm filter down to the reader.

    Filtering after a full load is what exhausts memory: the perturbation arm
    alone is ~1.9 M rows. pyarrow can apply the predicate while reading, so
    only the rows we want are ever materialized.
    """
    frames = []
    for p in paths:
        p = Path(p)
        if not p.exists():
            print(f"  (missing, skipped) {p}")
            continue
        if p.suffix == ".parquet":
            import pyarrow.parquet as pq
            available = set(pq.ParquetFile(p).schema.names)
            cols = [c for c in USED_COLUMNS if c in available]
            filters = [("arm", "==", arm)] if arm else None
            try:
                frame = pd.read_parquet(p, columns=cols, filters=filters)
            except (TypeError, ValueError):
                # Older pyarrow without predicate pushdown on this layout.
                frame = pd.read_parquet(p, columns=cols)
                if arm and "arm" in frame.columns:
                    frame = frame[frame["arm"] == arm]
        else:
            frame = pd.read_csv(p)
            if arm and "arm" in frame.columns:
                frame = frame[frame["arm"] == arm]
        frames.append(frame)
        print(f"  loaded {len(frames[-1]):>8d} rows from {p.name}")
    frames = [f for f in frames if len(f)]
    if not frames:
        raise SystemExit("no non-empty record files found -- did the run use "
                         "--record, and did it complete?")
    df = pd.concat(frames, ignore_index=True)
    required = {"err", "method", "scenario", "trial", "n_agents"}
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"record table is missing required columns: {missing}")
    return df


def paired_test(a, b):
    """Wilcoxon signed-rank on paired samples; returns (delta, p, n_better).

    **The unit of pairing decides whether the p-value means anything.**

    A Wilcoxon signed-rank test assumes the pairs are independent. Per-*trial*
    errors are not: the 50 trials within a scenario share the source position,
    the agent geometry and the plume, so they differ only by a ToA noise draw.
    Feeding 52 x 50 = 2600 trial pairs to this function therefore reports a
    sample size 50x larger than the number of independent observations, and the
    p-value collapses accordingly.

    So: pass per-*scenario* aggregates for anything that will be quoted. The
    per-trial variant is retained only as a diagnostic and is always labelled
    as inflated in the output.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    d = a - b
    if len(d) == 0:
        return np.nan, np.nan, 0
    try:
        from scipy.stats import wilcoxon
        p = wilcoxon(a, b).pvalue if np.any(d != 0) else 1.0
    except Exception:
        p = np.nan
    return float(d.mean()), float(p), int((d < 0).sum())


def ci95(v):
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    return float(1.96 * v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else 0.0


def section(out, title):
    out.append(f"\n## {title}\n")
    print(f"\n=== {title} ===")


def emit(out, line):
    out.append(line)
    print(line)


# ---------------------------------------------------------------------------

def analysis_paired_fusion(df, out, arm=None):
    """Is fusion actually different from TDOA-only?

    Reports the scenario-level test as the primary result and the per-trial one
    beside it, because the gap between them is itself informative: trials are
    not independent units, so the per-trial version is not a proper paired
    test. See `paired_test`.
    """
    section(out, "Fusion vs TDOA-only, paired")
    d = df[df["arm"] == arm] if arm else df
    emit(out, "| N | scenarios | fusion | TDOA-only | delta | "
              "p (per scenario) | CI95 of delta | fusion wins | "
              "p (per trial, inflated) |")
    emit(out, "|---|---|---|---|---|---|---|---|---|")
    for N in sorted(d["n_agents"].dropna().unique()):
        sub = d[d["n_agents"] == N]
        if not {"fusion", "tdoa_only"} <= set(sub["method"].unique()):
            continue

        # PRIMARY: one observation per scenario, which is the independent unit.
        per_sc = sub.pivot_table(index="scenario", columns="method",
                                 values="err", aggfunc="mean")
        if not {"fusion", "tdoa_only"} <= set(per_sc.columns):
            continue
        per_sc = per_sc.dropna(subset=["fusion", "tdoa_only"])
        delta, p_sc, _ = paired_test(per_sc["fusion"], per_sc["tdoa_only"])
        d_sc = (per_sc["fusion"] - per_sc["tdoa_only"]).to_numpy()
        wins = int((per_sc["fusion"] < per_sc["tdoa_only"]).sum())
        n_sc = int(len(per_sc))

        # SECONDARY, diagnostic only: the inflated per-trial test.
        piv = sub.pivot_table(index=["scenario", "trial"], columns="method",
                              values="err").dropna(
                                  subset=["fusion", "tdoa_only"])
        _, p_tr, _ = paired_test(piv["fusion"], piv["tdoa_only"])

        emit(out, f"| {int(N)} | {n_sc} | {per_sc['fusion'].mean():.3f} | "
                  f"{per_sc['tdoa_only'].mean():.3f} | {delta:+.4f} | "
                  f"{p_sc:.4f} | {ci95(d_sc):.4f} | {wins}/{n_sc} | "
                  f"{p_tr:.2e} |")

    emit(out, "\n**Quote the per-scenario column.** Each scenario contributes one "
              "observation (its mean over trials), which is the independent "
              "unit and the same unit as the win count and the manuscript's "
              "\"29 of 52\" claim.")
    emit(out, "\nThe per-trial column is shown only to document the difference. "
              "It treats all 50 trials of a scenario as independent when they "
              "share the source position, the agent geometry and the plume, and "
              "differ only by a ToA noise draw. It therefore reports a sample "
              "size ~50x the true one. Where it reads p = 1e-25 against a win "
              "count near half the scenarios, the per-trial number is the "
              "artefact, not the finding: per-trial pooling is not a proper "
              "paired test.")


def analysis_fusion_vs_both(df, out):
    """Fusion beating BOTH single-modality baselines."""
    section(out, "Fusion vs both single-modality baselines (the 29/52 claim)")
    emit(out, "| N | beats both | beats TDOA only | beats VOC only | beats neither |")
    emit(out, "|---|---|---|---|---|")
    for N in sorted(df["n_agents"].dropna().unique()):
        sub = df[df["n_agents"] == N]
        per_sc = sub.pivot_table(index="scenario", columns="method",
                                 values="err", aggfunc="mean")
        need = {"fusion", "tdoa_only", "voc_only"}
        if not need <= set(per_sc.columns):
            continue
        per_sc = per_sc.dropna(subset=list(need))
        bt = per_sc["fusion"] < per_sc["tdoa_only"]
        bv = per_sc["fusion"] < per_sc["voc_only"]
        emit(out, f"| {int(N)} | {int((bt & bv).sum())}/{len(per_sc)} | "
                  f"{int((bt & ~bv).sum())} | {int((~bt & bv).sum())} | "
                  f"{int((~bt & ~bv).sum())} |")


def analysis_voc_benefit(df, out):
    """Under what conditions does VOC provide a meaningful gain?"""
    section(out, "When does VOC help? (stratified)")
    need = {"fusion", "tdoa_only"}
    rows = []
    for N in sorted(df["n_agents"].dropna().unique()):
        sub = df[df["n_agents"] == N]
        per_sc = sub.pivot_table(index="scenario", columns="method",
                                 values="err", aggfunc="mean")
        if not need <= set(per_sc.columns):
            continue
        # w_voc is only meaningful on fusion rows: VOC-only rows carry
        # w_voc = 1.0 by construction and would inflate the average.
        fus = sub[sub["method"] == "fusion"]
        meta = sub.groupby("scenario").agg(
            wind_speed=("wind_speed", "first"),
            source_group=("source_group", "first"),
            cov=("cov", "mean"))
        if not fus.empty and "w_voc" in fus.columns:
            meta = meta.join(fus.groupby("scenario")["w_voc"].mean())
        else:
            meta["w_voc"] = np.nan
        j = per_sc.join(meta)
        j["gain"] = j["tdoa_only"] - j["fusion"]      # positive = VOC helped
        j["N"] = N
        rows.append(j.reset_index())
    if not rows:
        return
    allj = pd.concat(rows, ignore_index=True)

    emit(out, "\nBy wind speed (gain in m; positive means fusion beat TDOA-only):\n")
    emit(out, "| wind (m/s) | n | mean gain | median | frac helped |")
    emit(out, "|---|---|---|---|---|")
    for w, g in allj.groupby(allj["wind_speed"].round(2)):
        emit(out, f"| {w:.2f} | {len(g)} | {g['gain'].mean():+.4f} | "
                  f"{g['gain'].median():+.4f} | {(g['gain']>0).mean():.2f} |")

    emit(out, "\nBy source group:\n")
    emit(out, "| group | n | mean gain | median | frac helped |")
    emit(out, "|---|---|---|---|---|")
    for k, g in allj.groupby("source_group"):
        emit(out, f"| {k} | {len(g)} | {g['gain'].mean():+.4f} | "
                  f"{g['gain'].median():+.4f} | {(g['gain']>0).mean():.2f} |")

    emit(out, "\nBy agent density:\n")
    emit(out, "| N | n | mean gain | median | frac helped | mean w_voc |")
    emit(out, "|---|---|---|---|---|---|")
    for k, g in allj.groupby("N"):
        emit(out, f"| {int(k)} | {len(g)} | {g['gain'].mean():+.4f} | "
                  f"{g['gain'].median():+.4f} | {(g['gain']>0).mean():.2f} | "
                  f"{g['w_voc'].mean():.3f} |")

    if allj["cov"].notna().any():
        emit(out, "\nBy VOC spatial contrast (CoV quartile):\n")
        emit(out, "| CoV quartile | n | mean gain | frac helped |")
        emit(out, "|---|---|---|---|")
        q = pd.qcut(allj["cov"].rank(method="first"), 4,
                    labels=["Q1 (flattest)", "Q2", "Q3", "Q4 (peakiest)"])
        for k, g in allj.groupby(q, observed=True):
            emit(out, f"| {k} | {len(g)} | {g['gain'].mean():+.4f} | "
                      f"{(g['gain']>0).mean():.2f} |")


def analysis_perturbation_overhead(df, out):
    """CI of the paired perturbation overhead, not of the perturbed mean."""
    section(out, "Perturbation overhead, paired")
    sub = df[df["arm"] == "perturbation"] if "arm" in df.columns else df
    if sub.empty or "D" not in sub.columns:
        emit(out, "_No perturbation records found; run with --record._")
        return
    emit(out, "CI of the paired difference between perturbed and "
              "unperturbed runs, which tests whether the overhead is "
              "statistically indistinguishable from zero.\n")
    emit(out, "| N | parameter | overhead | CI95 of paired diff | p |")
    emit(out, "|---|---|---|---|---|")
    # Baseline = unperturbed rows; parameters vary D / Qv / wind components.
    for N in sorted(sub["n_agents"].dropna().unique()):
        s = sub[sub["n_agents"] == N]
        base = s[np.isclose(s["D"], s["D"].mode().iloc[0])] if "D" in s else s
        for col in ("D", "Qv", "wind_u", "wind_v"):
            if col not in s.columns:
                continue
            pert = s[~np.isclose(s[col], s[col].mode().iloc[0])]
            if pert.empty:
                continue
            a = pert.groupby("scenario")["err"].mean()
            b = base.groupby("scenario")["err"].mean()
            common = a.index.intersection(b.index)
            if len(common) < 2:
                continue
            d = (a[common] - b[common]).to_numpy()
            _, p, _ = paired_test(a[common], b[common])
            emit(out, f"| {int(N)} | {col} | {d.mean():+.4f} | "
                      f"{ci95(d):.4f} | {p:.3f} |")


def analysis_numeric_baselines(df, out):
    """Exact numeric values behind the log-scale figures."""
    section(out, "Numeric baselines for the log-scale figures")
    emit(out, "| N | method | mean | CI95 | median | P90 | SR<=0.75 m | SR<=1.0 m |")
    emit(out, "|---|---|---|---|---|---|---|---|")
    for N in sorted(df["n_agents"].dropna().unique()):
        s = df[df["n_agents"] == N]
        for m in sorted(s["method"].dropna().unique()):
            e = s[s["method"] == m]["err"].to_numpy()
            e = e[np.isfinite(e)]
            if e.size == 0:
                continue
            emit(out, f"| {int(N)} | {m} | {e.mean():.3f} | {ci95(e):.3f} | "
                      f"{np.median(e):.3f} | {np.percentile(e,90):.3f} | "
                      f"{(e<=0.75).mean():.3f} | {(e<=1.0).mean():.3f} |")


def _twin_map(df):
    """Map each turbulent scenario to its laminar twin.

    A twin shares the exact snapped source position and the exact mean wind
    vector, so only turbulence differs. Matching on those four numbers is
    exact; matching on `source_group` would not be, since that label is the
    nearest of four nominal positions rather than the position itself.

    Returns (mapping {turb_scenario: laminar_scenario}, n_distinct_twins).
    """
    need = {"x_true", "y_true", "wind_u", "wind_v", "scenario_index"}
    if not need <= set(df.columns):
        return {}, 0
    sc = df.groupby("scenario").agg(
        x=("x_true", "first"), y=("y_true", "first"),
        u=("wind_u", "first"), v=("wind_v", "first"),
        idx=("scenario_index", "first"))
    lam = sc[sc["idx"] < 52]
    turb = sc[sc["idx"] >= 52]
    key = lambda r: (round(float(r["x"]), 4), round(float(r["y"]), 4),
                     round(float(r["u"]), 4), round(float(r["v"]), 4))
    lam_by_key = {}
    for name, r in lam.iterrows():
        lam_by_key.setdefault(key(r), name)
    mapping = {}
    for name, r in turb.iterrows():
        tw = lam_by_key.get(key(r))
        if tw is not None:
            mapping[name] = tw
    return mapping, len(set(mapping.values()))


def analysis_turbulence(df, out):
    """Turbulent vs matched laminar twins, if the turbulent batch was included.

    Each turbulent scenario is compared with its matched laminar twin (same
    source, same mean wind), not with the mean over all laminar scenarios: the
    turbulent batch covers 4 source positions at a single mean wind vector,
    while the laminar set spans 4 sources x 13 wind conditions, so a pooled
    comparison would mix the turbulence effect with a change in the wind and
    source distribution.
    """
    if "scenario_index" not in df.columns:
        return
    turb = df[df["scenario_index"] >= 52]
    if turb.empty:
        return
    section(out, "Turbulent scenarios vs matched laminar twins")

    mapping, n_twins = _twin_map(df)
    if not mapping:
        emit(out, "_Cannot match twins: the record lacks `x_true`/`y_true` or "
                  "the wind columns. Re-run 8-Analysis.py on a record written "
                  "by a current `--record`._")
        return

    n_turb = len(mapping)
    reuse = n_turb / max(n_twins, 1)
    emit(out, f"{n_turb} turbulent scenarios matched onto **{n_twins} distinct "
              f"laminar twins** ({reuse:.0f} turbulence levels per twin).\n")
    emit(out, "> **Do not run a significance test over the "
              f"{n_turb} pairs.** Each laminar baseline is reused {reuse:.0f} "
              "times, so a signed-rank test over pairs would claim "
              f"{n_turb} independent observations where there are at most "
              f"{n_twins}. With {n_twins} independent units no paired test has "
              "usable power, which is why the turbulence result must be "
              "reported as a direction and an effect size, not a p-value. "
              "Extending the turbulent batch to more sources and wind speeds "
              "is the only fix.\n")

    lam_err = (df[df["scenario_index"] < 52]
               .groupby(["scenario", "n_agents", "method"])["err"].mean())
    turb_err = (turb.groupby(["scenario", "n_agents", "method"])["err"].mean())

    emit(out, "Per twin, averaged over the turbulence levels sharing it:\n")
    emit(out, "| N | method | twin | laminar | turbulent | delta |")
    emit(out, "|---|---|---|---|---|---|")
    agg = {}
    for N in sorted(turb["n_agents"].dropna().unique()):
        for m in sorted(turb["method"].dropna().unique()):
            per_twin = {}
            for t_sc, l_sc in mapping.items():
                try:
                    te = float(turb_err.loc[(t_sc, N, m)])
                    le = float(lam_err.loc[(l_sc, N, m)])
                except KeyError:
                    continue
                per_twin.setdefault(l_sc, []).append((le, te))
            for l_sc, pairs in sorted(per_twin.items()):
                le = pairs[0][0]
                te = float(np.mean([p[1] for p in pairs]))
                emit(out, f"| {int(N)} | {m} | {l_sc} | {le:.3f} | {te:.3f} | "
                          f"{te - le:+.3f} |")
                agg.setdefault((int(N), m), []).append(te - le)

    emit(out, "\nAggregated over twins (mean of the per-twin deltas, and how "
              "many of the twins move in the same direction):\n")
    emit(out, "| N | method | mean delta | twins worse under turbulence |")
    emit(out, "|---|---|---|---|")
    for (N, m), deltas in sorted(agg.items()):
        emit(out, f"| {N} | {m} | {np.mean(deltas):+.3f} | "
                  f"{int(sum(d > 0 for d in deltas))}/{len(deltas)} |")

    emit(out, "\nA consistent sign across all twins is the strongest statement "
              "the current batch supports. Acoustics is wind-independent, so "
              "`tdoa_only` moving by roughly zero is the correctness check on "
              "this whole table.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record", type=Path, nargs="+", required=True,
                   help="per-trial table(s) written by --record")
    p.add_argument("--out", type=Path, default=None,
                   help="write the report as markdown")
    p.add_argument("--arm", default=None,
                   help="restrict to one recorded arm. THIS MATTERS: the "
                        "record pools canonical runs with the sweep arms "
                        "(threshold/noise/bias/radius/gate), which evaluate "
                        "off-default conditions. Pooling them makes every "
                        "aggregate meaningless -- e.g. TDOA-only at N=10 is "
                        "0.379 m under 'ablation' but 2.893 m under "
                        "'tdoa_threshold_sweep'. Use 'ablation' for the "
                        "modality comparison and the 29-of-52 recount, or "
                        "'voc_method' for the greens/onset comparison.")
    p.add_argument("--sub-arm", default=None,
                   help="within an arm, select one configuration: a "
                        "voc_method_arm value ('greens'/'onset') or a "
                        "voc_combo label. Required for a meaningful reading "
                        "of --arm voc_method or --arm voc_processing.")
    p.add_argument("--list-arms", action="store_true",
                   help="print the arms present in the record and exit")
    p.add_argument("--scenario-set", choices=("all", "laminar", "turbulent"),
                   default="all",
                   help="restrict the report to a scenario subset. The run "
                        "evaluates 64 scenarios (52 laminar + 12 turbulent), "
                        "so pooled aggregates are NOT comparable to the "
                        "52-scenario laminar numbers. Use 'laminar' for a "
                        "like-for-like comparison with the manuscript.")
    args = p.parse_args()

    print("Loading per-trial records ...")
    df = load_records(args.record, arm=args.arm)

    if args.list_arms:
        if "arm" in df.columns:
            print("\narms present (rows, and tdoa_only mean err at N=10):")
            for a, grp in df.groupby("arm"):
                t = grp[(grp.method == "tdoa_only") & (grp.n_agents == 10)]["err"]
                mt = f"{t.mean():.3f}" if len(t) else "   -  "
                print(f"  {a:24s} {len(grp):>9d}   {mt}")
        raise SystemExit(0)

    if args.sub_arm is not None:
        col = ("voc_method_arm" if "voc_method_arm" in df.columns
               and (df["voc_method_arm"] == args.sub_arm).any() else "voc_combo")
        before = len(df)
        df = df[df[col] == args.sub_arm]
        print(f"  sub-arm {col}='{args.sub_arm}': {len(df)} of {before} rows")

    if args.arm is not None and df.empty:
        raise SystemExit(f"no rows for arm '{args.arm}'")

    # The turbulent batch is indexed 52..63 by construction (see
    # 1-Simulation.py), so the split is a simple index threshold.
    if args.scenario_set != "all" and "scenario_index" in df.columns:
        before = len(df)
        if args.scenario_set == "laminar":
            df = df[df["scenario_index"] < 52]
        else:
            df = df[df["scenario_index"] >= 52]
        print(f"  scenario set '{args.scenario_set}': "
              f"{len(df)} of {before} rows, "
              f"{df['scenario'].nunique()} scenarios")
        if df.empty:
            raise SystemExit(f"no rows left after filtering to "
                             f"'{args.scenario_set}'")
    print(f"  total {len(df)} rows, "
          f"{df['method'].nunique()} methods, "
          f"{df['scenario'].nunique()} scenarios")

    out = ["# Post-run analysis",
           "",
           f"Source: {', '.join(str(r) for r in args.record)}  ",
           f"Arm: **{args.arm or 'ALL (pooled -- see warning)'}**  ",
           f"Scenario set: **{args.scenario_set}** "
           f"({df['scenario'].nunique()} scenarios)  ",
           f"Rows: {len(df)}"]
    if args.arm is None:
        out.append("")
        out.append("> **Warning:** no `--arm` filter. The record pools "
                   "canonical runs with the parameter sweeps, so the "
                   "aggregates below mix default and off-default conditions "
                   "and are not interpretable. Re-run with "
                   "`--arm ablation` (modality comparison) or "
                   "`--arm voc_method` (greens vs onset).")
    if args.scenario_set == "all":
        out.append("")
        out.append("> Aggregates below pool laminar and turbulent scenarios "
                   "and are therefore **not** directly comparable to the "
                   "52-scenario laminar numbers. Re-run with "
                   "`--scenario-set laminar` for a like-for-like comparison.")

    if "arm" in df.columns:
        arms = sorted(a for a in df["arm"].dropna().unique())
        out.append(f"Arms: {', '.join(arms)}")

    analysis_paired_fusion(df, out)
    analysis_fusion_vs_both(df, out)
    analysis_voc_benefit(df, out)
    analysis_perturbation_overhead(df, out)
    analysis_numeric_baselines(df, out)
    analysis_turbulence(df, out)

    if args.out:
        args.out.write_text("\n".join(out))
        print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
