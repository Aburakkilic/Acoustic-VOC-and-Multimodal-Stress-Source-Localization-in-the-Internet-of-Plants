"""Tables, figures and consistency checks for a 12-PaperExperiments.py run.

Reads only RUN_DIR/run_manifest.json and RUN_DIR/<experiment>/records.parquet
and writes RUN_DIR/analysis/. All intervals are 95 % CIs over per-scenario
mean errors (1.96 * SD / sqrt(n_scenarios)); medians and success rates come
from the pooled trial errors, as in Table II. Smoke-test runs are labelled
as such in every output.

  python 13-PaperTables.py --run-dir RUN_DIR
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ONSET = "onset_arrival_time"
GREENS = "greens_magnitude_fit"
EXEC_PATHS = {"fused", "voc_only"}           # Stage 2 estimator executed
SKIP_PATHS = {"gated_bypass", "no_signal_anchor", "no_signal_noanchor"}
KEY = ["scenario_index", "n_agents", "method", "trial"]
DEF = dict(radius=5.5, toa_noise_std=5e-4, toa_bias_std=0.0, voc_gate_cov=0.5,
           thresh="thresh_mult=10.0")


# --------------------------------------------------------------------------
def load(run):
    man = json.loads((run / "run_manifest.json").read_text())
    rec = {}
    for name, e in man["experiments"].items():
        p = run / name / "records.parquet"
        if p.exists():
            rec[name] = pd.read_parquet(p)
    return man, rec


def ci(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return float(1.96 * v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else np.nan


def summ(d):
    """mean, CI over scenario means, median, SRs, n scenarios."""
    if d.empty:
        return dict(mean=np.nan, ci=np.nan, median=np.nan, sr075=np.nan,
                    sr100=np.nan, n_sc=0)
    e = d.err.to_numpy(float)
    ps = d.groupby("scenario_index").err.mean()
    return dict(mean=float(ps.mean()), ci=ci(ps), median=float(np.median(e)),
                sr075=float((e <= 0.75).mean()), sr100=float((e <= 1.0).mean()),
                n_sc=int(ps.size))


def f3(x):
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.3f}"


def mci(s):
    return f"{f3(s['mean'])} ± {f3(s['ci'])}"


class Out:
    def __init__(self, label):
        self.lines = [f"# Paper tables — {label}", ""]

    def h(self, t):
        self.lines += ["", f"## {t}", ""]

    def p(self, *ls):
        self.lines += list(ls)

    def table(self, header, rows):
        self.lines.append("| " + " | ".join(header) + " |")
        self.lines.append("|" + "---|" * len(header))
        for r in rows:
            self.lines.append("| " + " | ".join(str(c) for c in r) + " |")


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------
ARMS = [("tdoa_only", "TDOA-only"), ("voc_only", "VOC-only (arrival time)"),
        ("fusion", "Fusion")]


def t_modality(d, o, csv):
    o.h("Figs. 3–5 / Table II arms — modality, density, source location")
    rows, data = [], []
    for N in sorted(d.n_agents.unique()):
        for m, lab in ARMS:
            s = summ(d[(d.n_agents == N) & (d.method == m)])
            rows.append([N, lab, mci(s), f3(s["median"]), f3(s["sr075"]),
                         f3(s["sr100"]), s["n_sc"]])
            data.append(dict(N=N, method=m, **s))
    o.table(["N", "arm", "mean ± CI95", "median", "SR≤0.75", "SR≤1.0", "scen."], rows)
    pd.DataFrame(data).to_csv(csv / "modality_by_density.csv", index=False)
    t_usage(d, o, "Stage-2 usage (arrival-time estimator; VOC-only keeps its "
                  "room-centre fallback when no agent sees VOC):")

    o.p("", "Fig. 3 data (N = 10, by source group; mean ± CI over scenarios in group):", "")
    rows = []
    for g in ("Center", "Left", "Right", "Corner"):
        r = [g]
        for m, _ in ARMS:
            r.append(mci(summ(d[(d.n_agents == 10) & (d.method == m) & (d.source_group == g)])))
        rows.append(r)
    o.table(["source group"] + [lab for _, lab in ARMS], rows)

    o.p("", "Fig. 4 data (fusion MAE and mean w_voc by density):", "")
    rows = []
    for N in sorted(d.n_agents.unique()):
        f = d[(d.n_agents == N) & (d.method == "fusion")]
        rows.append([N, mci(summ(f)), f3(f.groupby("scenario_index").w_voc.first().mean())])
    o.table(["N", "fusion mean ± CI95", "mean w_voc"], rows)

    o.p("", "Fig. 5 data (fusion mean MAE by source group × density):", "")
    Ns = sorted(d.n_agents.unique())
    rows = []
    for g in ("Center", "Left", "Right", "Corner"):
        rows.append([g] + [f3(summ(d[(d.n_agents == N) & (d.method == "fusion")
                                    & (d.source_group == g)])["mean"]) for N in Ns])
    o.table(["source group"] + [f"N={N}" for N in Ns], rows)


def usage(f):
    """Stage-2 usage over the (scenario, N) runs of one arm.

    invoked  : runs where the arrival-time estimator executed
    usable   : invoked trials whose arrival-time estimate did not fall back
               (to the TDOA prior in fusion, to the agent centroid in VOC-only)
    fallback : invoked trials that fell back
    no_signal / gated : runs where Stage 2 did not execute (no VOC signal at
               the agents -- VOC-only then returns the room centre -- or the
               concentration-contrast gate bypassed it)
    """
    runs = f.groupby(["scenario_index", "n_agents"]).agg(
        est=("stage2_estimator", "first"), fb=("onset_fallback_rate", "first"),
        path=("stage2_path", "first"), n=("trial", "size"))
    inv = runs[runs.est == ONSET]
    fb_tr = int(np.rint((inv.fb.fillna(0.0) * inv.n).sum()))
    inv_tr = int(inv.n.sum())
    return dict(runs=int(len(runs)), invoked=int(len(inv)),
                invoked_trials=inv_tr, usable_trials=inv_tr - fb_tr,
                fallback_trials=fb_tr,
                no_signal=int(runs.path.isna().sum()
                              + (runs.path == "no_signal_anchor").sum()),
                gated=int((runs.path == "gated_bypass").sum()))


def fmt_usage(u):
    return (f"invoked {u['invoked']}/{u['runs']} runs; usable "
            f"{u['usable_trials']}/{u['invoked_trials']} trials; fallback "
            f"{u['fallback_trials']}; not invoked: no signal {u['no_signal']}, "
            f"gated {u['gated']}")


def stage2_usage(f):
    u = usage(f)
    frac = u["usable_trials"] / u["invoked_trials"] if u["invoked_trials"] else np.nan
    return u["runs"], u["invoked"], frac


def t_usage(d, o, title):
    """Invoked / usable / fallback table, with calm scenarios listed apart."""
    calm_mask = np.hypot(d.wind_true_u, d.wind_true_v) == 0
    o.p("", title, "")
    rows = []
    for N in sorted(d.n_agents.unique()):
        for m in ("voc_only", "fusion"):
            for lab, mask in (("windy", ~calm_mask), ("calm", calm_mask)):
                sub = d[(d.n_agents == N) & (d.method == m) & mask]
                if sub.empty:
                    continue
                u = usage(sub)
                rows.append([N, m, lab, f"{u['invoked']}/{u['runs']}",
                             f"{u['usable_trials']}/{u['invoked_trials']}",
                             u["fallback_trials"], u["no_signal"], u["gated"]])
    o.table(["N", "arm", "wind", "invoked runs", "usable trials", "fallback trials",
             "not invoked: no VOC signal", "not invoked: gated"], rows)
    o.p("", "Calm runs that invoke the estimator always fall back (no wind, no "
        "arrival-time range): they are counted both as invoked and as fallback.")


def t_wind(d, o, csv):
    o.h("Fig. 6 / Table V(a) — wind-input error (arrival-time Stage 2)")
    calm = d[np.hypot(d.wind_true_u, d.wind_true_v) == 0]
    windy = d[np.hypot(d.wind_true_u, d.wind_true_v) > 0]
    o.p(f"Windy scenarios: {sorted(int(i) for i in windy.scenario_index.unique())}; "
        f"calm scenarios (fallback check only): {sorted(int(i) for i in calm.scenario_index.unique())}.",
        "Δ = condition MAE − reference MAE per scenario (same observations and seeds), "
        "mean ± 95 % CI over windy scenarios. ±50 % and ±45° are stress settings; "
        "the others are sensitivity settings.", "")
    conds = (d[["wind_condition", "wind_speed_err", "wind_dir_err_deg"]]
             .drop_duplicates().sort_values(["wind_dir_err_deg", "wind_speed_err"]))
    order = (["reference"]
             + [c for c in conds[conds.wind_dir_err_deg == 0].sort_values("wind_speed_err").wind_condition
                if c != "reference"]
             + list(conds[conds.wind_dir_err_deg != 0].sort_values("wind_dir_err_deg").wind_condition))
    data, rows = [], []
    for N in sorted(d.n_agents.unique()):
        for m in ("voc_only", "fusion"):
            w = windy[(windy.n_agents == N) & (windy.method == m)]
            ref = w[w.wind_condition == "reference"].groupby("scenario_index").err.mean()
            for c in order:
                cur = w[w.wind_condition == c].groupby("scenario_index").err.mean()
                dl = (cur - ref).dropna()
                sub = w[w.wind_condition == c]
                n_runs, n_inv, usable = stage2_usage(sub)
                rec = dict(N=N, arm=m, condition=c,
                           speed_err=float(sub.wind_speed_err.iloc[0]),
                           dir_err_deg=float(sub.wind_dir_err_deg.iloc[0]),
                           mae=float(cur.mean()), delta=float(dl.mean()),
                           delta_ci=ci(dl), n_scenarios=int(dl.size),
                           stage2_invoked=n_inv, runs=n_runs, usable_frac=usable)
                data.append(rec)
                rows.append([N, m, c, f3(rec["mae"]),
                             "—" if c == "reference" else f"{rec['delta']:+.3f} ± {f3(rec['delta_ci'])}",
                             f"{n_inv}/{n_runs}", f3(usable)])
    o.table(["N", "arm", "condition", "MAE", "Δ ± CI95", "Stage 2 invoked",
             "usable arrival-time frac."], rows)
    pd.DataFrame(data).to_csv(csv / "wind_error.csv", index=False)

    # calm fallback check
    ok, n = True, 0
    for (N, m), g in calm.groupby(["n_agents", "method"]):
        ref = g[g.wind_condition == "reference"].set_index(["scenario_index", "trial"]).sort_index()
        for c, gc in g.groupby("wind_condition"):
            gc = gc.set_index(["scenario_index", "trial"]).sort_index()
            ok &= bool(np.array_equal(gc.x_hat.values, ref.x_hat.values)
                       and np.array_equal(gc.y_hat.values, ref.y_hat.values))
            n += 1
    cref = calm[calm.wind_condition == "reference"]
    for m in ("voc_only", "fusion"):
        if (cref.method == m).any():
            o.p("", f"Calm cases, {m} (reference condition, all N): "
                f"{fmt_usage(usage(cref[cref.method == m]))}.")
    o.p("", f"Calm-case fallback check: {n} (N, arm, condition) cells; outputs identical "
        f"to the reference in all: **{ok}**. Recorded estimator on calm fused rows: "
        f"{sorted(calm[calm.method == 'fusion'].stage2_estimator.unique())}; "
        f"onset fallback rate: {sorted(float(x) for x in calm[calm.stage2_estimator == ONSET].onset_fallback_rate.unique())} "
        "(1.0 = Stage 2 ran but returned the prior: no usable arrival-time estimate).")
    return pd.DataFrame(data), ok


def t_sweep(d, o, csv, title, level_col, levels_fmt, arms=("fusion",), extra=None):
    o.h(title)
    rows, data = [], []
    for N in sorted(d.n_agents.dropna().unique()):
        lv = sorted(d[level_col].dropna().unique())
        for L in lv:
            r = [int(N), levels_fmt(L)]
            for m in arms:
                s = summ(d[(d.n_agents == N) & (d.method == m) & (d[level_col] == L)])
                r.append(mci(s))
                data.append(dict(N=N, level=L, arm=m, **s))
            if extra:
                r.append(extra(d[(d.n_agents == N) & (d[level_col] == L)]))
            rows.append(r)
    o.table(["N", level_col] + [f"{m} mean ± CI95" for m in arms] + (["gate rate"] if extra else []), rows)
    pd.DataFrame(data).to_csv(csv / f"{title.split(' —')[0].replace(' ', '_').replace('/', '').replace('.', '')}.csv", index=False)


def t_turbulence(d, man, o, csv):
    o.h("Table IX — turbulent scenarios vs matched laminar twins (arrival-time Stage 2)")
    tw = {int(k): v for k, v in man["turbulent_twins"].items()}
    ti = {int(k): v for k, v in man.get("turb_intensity", {}).items()}
    o.p(f"Twin map (source location + mean wind, verified at run time): {tw}.",
        f"Distinct laminar twins (paired units): {sorted(set(tw.values()))}.", "")
    o.p("Matched comparisons, with Stage-2 usage on both sides (usable/invoked "
        "trials; 'no signal' = Stage 2 not invoked, VOC-only at the room centre):", "")
    rows, data = [], []
    for N in sorted(d.n_agents.unique()):
        for m, lab in ARMS:
            sub = d[(d.n_agents == N) & (d.method == m)]
            g = sub.groupby("scenario_index").err.mean()
            for t, l in sorted(tw.items()):
                if t not in g.index or l not in g.index:
                    continue
                if m == "tdoa_only":
                    ul = ut = "—"
                else:
                    a, b = usage(sub[sub.scenario_index == l]), usage(sub[sub.scenario_index == t])
                    f_ = lambda u: ("no signal" if u["invoked"] == 0 else
                                    f"usable {u['usable_trials']}/{u['invoked_trials']}, "
                                    f"fallback {u['fallback_trials']}")
                    ul, ut = f_(a), f_(b)
                rows.append([N, lab, l, f3(g[l]), ul, f"{t} (TI {ti.get(t, float('nan')):g})",
                             f3(g[t]), ut, f"{g[t] - g[l]:+.3f}"])
    o.table(["N", "arm", "laminar twin", "laminar MAE", "laminar usage",
             "turbulent", "turbulent MAE", "turbulent usage", "Δ"], rows)
    o.p("", "Aggregated over twins (each twin's Δ averaged over its turbulence levels):", "")
    rows = []
    for N in sorted(d.n_agents.unique()):
        for m, lab in ARMS:
            g = d[(d.n_agents == N) & (d.method == m)].groupby("scenario_index").err.mean()
            per_twin = {}
            for t, l in tw.items():
                if t in g.index and l in g.index:
                    per_twin.setdefault(l, []).append(g[t] - g[l])
            deltas = {l: float(np.mean(v)) for l, v in per_twin.items()}
            dv = np.array(list(deltas.values()))
            rows.append([N, lab, f"{dv.mean():+.3f}" if dv.size else "n/a",
                         f"{int((dv > 0).sum())}/{dv.size}",
                         "; ".join(f"{l}:{v:+.3f}" for l, v in sorted(deltas.items()))])
            data.append(dict(N=N, arm=m, mean_delta=float(dv.mean()) if dv.size else np.nan,
                             twins_degraded=int((dv > 0).sum()), n_twins=int(dv.size),
                             per_twin=json.dumps(deltas)))
    o.table(["N", "arm", "mean change [m]", "twins degraded", "per twin"], rows)
    pd.DataFrame(data).to_csv(csv / "turbulence.csv", index=False)


def t_method(d, o, csv):
    o.h("Table VI — VOC-only: concentration magnitude vs arrival time (matched inputs)")
    rows, data = [], []
    for N in sorted(d.n_agents.unique()):
        r = [N]
        for stat in ("mean", "median"):
            for arm in ("greens", "onset"):
                s = summ(d[(d.n_agents == N) & (d.method == "voc_only") & (d.voc_method_arm == arm)])
                r.append(f3(s[stat]))
                data.append(dict(N=N, arm=arm, stat=stat, value=s[stat]))
        rows.append(r)
    o.table(["N", "mean: magnitude", "mean: arrival time", "median: magnitude", "median: arrival time"], rows)
    pd.DataFrame(data).to_csv(csv / "method_comparison.csv", index=False)


# --------------------------------------------------------------------------
# Consistency checks
# --------------------------------------------------------------------------
def checks(rec, man):
    out = []

    def add(name, ok, detail=""):
        out.append(dict(check=name, ok=bool(ok), detail=detail))

    # C1 estimator provenance + identifiable skips
    for name, d in rec.items():
        if name == "acoustic_threshold":
            add(f"{name}: TDOA-only rows only, estimator 'none'",
                set(d.method) == {"tdoa_only"} and set(d.stage2_estimator) == {"none"})
            continue
        ex = d[d.stage2_path.isin(EXEC_PATHS)]
        if name == "method_comparison":
            ok = all(set(ex[ex.voc_method_arm == a].stage2_estimator) == {e}
                     for a, e in (("greens", GREENS), ("onset", ONSET)))
            want = "greens->greens_magnitude_fit, onset->onset_arrival_time"
        else:
            ok = len(ex) > 0 and set(ex.stage2_estimator) == {ONSET}
            want = ONSET
        add(f"{name}: estimator matches intended where Stage 2 ran ({want})", ok,
            f"{len(ex)} rows executed")
        sk = d[~d.stage2_path.isin(EXEC_PATHS)]
        paths = sk.stage2_path.fillna("<none: tdoa_only or VOC unavailable>")
        add(f"{name}: skipped rows identifiable (estimator 'none')",
            set(sk.stage2_estimator) == {"none"} and
            set(sk.stage2_path.dropna()) <= SKIP_PATHS,
            "; ".join(f"{k}={v}" for k, v in paths.value_counts().items()))

    ref = rec.get("modality")
    if ref is None:
        return out
    R = ref.set_index(KEY).sort_index()

    def same(sub, label, methods=("fusion", "voc_only", "tdoa_only")):
        sub = sub[sub.method.isin(methods)].set_index(KEY).sort_index()
        if sub.index.has_duplicates:
            add(label, False, "duplicate (scenario, N, method, trial) keys: "
                "split the comparison by sweep level")
            return
        common = sub.index.intersection(R.index)
        if len(common) == 0:
            add(label, False, "no overlapping (scenario, N, method, trial) rows")
            return
        a, b = sub.loc[common], R.loc[common]
        ok = (np.array_equal(a.x_hat.values, b.x_hat.values)
              and np.array_equal(a.y_hat.values, b.y_hat.values))
        add(label, ok, f"{len(common)} rows compared, bitwise")

    # C2 acoustic-only agreement under identical inputs and seeds
    td = lambda d: d[(d.method == "tdoa_only")]
    for name, d in rec.items():
        if name in ("modality",):
            continue
        t = td(d)
        if name == "toa_noise":
            t = t[t.toa_noise_std == DEF["toa_noise_std"]]
        if name == "toa_bias":
            t = t[t.toa_bias_std == DEF["toa_bias_std"]]
        if name == "acoustic_threshold":
            t = t[t.spl_tier == "Ideal"]
        if name == "onset_threshold":
            # TDOA-only is re-evaluated inside every detector-threshold cell.
            for lv in sorted(t.voc_combo.unique()):
                same(t[t.voc_combo == lv],
                     f"acoustic-only: {name}[{lv}] == modality", ("tdoa_only",))
            continue
        if name == "method_comparison":
            for a in ("greens", "onset"):
                same(t[t.voc_method_arm == a], f"acoustic-only: {name}[{a}] == modality", ("tdoa_only",))
            continue
        if not t.empty:
            same(t, f"acoustic-only: {name} (default jitter/bias) == modality", ("tdoa_only",))

    # C3 default sweep points == reference rows
    sel = {
        "radius": lambda d: d[(d.method != "fusion") | (d.radius == DEF["radius"])],
        "toa_noise": lambda d: d[(d.method == "voc_only") | (d.toa_noise_std == DEF["toa_noise_std"])],
        "toa_bias": lambda d: d[(d.method == "voc_only") | (d.toa_bias_std == DEF["toa_bias_std"])],
        "voc_gate": lambda d: d[(d.method != "fusion") | (d.voc_gate_cov == DEF["voc_gate_cov"])],
        "wind_error": lambda d: d[d.wind_condition == "reference"],
        "onset_threshold": lambda d: d[d.voc_combo == DEF["thresh"]],
        "method_comparison": lambda d: d[d.voc_method_arm == "onset"],
        "turbulence": lambda d: d[d.scenario_index < 52],
    }
    for name, f in sel.items():
        if name in rec:
            same(f(rec[name]), f"default point: {name} == modality reference",
                 ("fusion", "voc_only"))

    # C4 TDOA-only and fusion receive the same acoustic inputs at every level:
    # the fusion run's Stage-1 anchors (x_tdoa) equal the TDOA-only estimate.
    K3 = ["scenario_index", "n_agents", "trial"]
    for name, lev in (("toa_noise", "toa_noise_std"), ("toa_bias", "toa_bias_std"),
                      ("radius", None), ("voc_gate", None)):
        if name not in rec:
            continue
        d = rec[name]
        fu, td = d[d.method == "fusion"], d[d.method == "tdoa_only"]
        if lev:
            m = fu.merge(td, on=K3 + [lev], suffixes=("_f", "_t"))
            n_lv = fu[lev].nunique()
        else:  # one TDOA reference; anchors must not depend on r or kappa
            m = fu.merge(td, on=K3, suffixes=("_f", "_t"))
            n_lv = fu["radius" if name == "radius" else "voc_gate_cov"].nunique()
        ok = (len(m) == len(fu) and np.array_equal(m.x_tdoa_f.values, m.x_hat_t.values)
              and np.array_equal(m.y_tdoa_f.values, m.y_hat_t.values))
        add(f"same acoustic inputs: {name} fusion anchors == TDOA-only at every level",
            ok, f"{len(m)} rows over {n_lv} levels, bitwise")

    # C5 gate: settings that make the same gating decision give identical
    # predictions (paired draws), per (scenario, N).
    if "voc_gate" in rec:
        fu = rec["voc_gate"][rec["voc_gate"].method == "fusion"]
        n_groups, ok = 0, True
        for (sc, N), g in fu.groupby(["scenario_index", "n_agents"]):
            g = g.assign(gated=g.stage2_path.eq("gated_bypass"))
            for _, gg in g.groupby("gated"):
                lv = sorted(gg.voc_gate_cov.unique())
                if len(lv) < 2:
                    continue
                ref = gg[gg.voc_gate_cov == lv[0]].sort_values("trial")
                for L in lv[1:]:
                    cur = gg[gg.voc_gate_cov == L].sort_values("trial")
                    ok &= (np.array_equal(cur.x_hat.values, ref.x_hat.values)
                           and np.array_equal(cur.y_hat.values, ref.y_hat.values))
                n_groups += 1
        add("voc_gate: equal gating decision => identical predictions", ok,
            f"{n_groups} (scenario, N, decision) groups with >= 2 kappa levels")
    return out


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def fig_wind(wd, path, label):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharey="row")
    for j, (kind, col, xl) in enumerate((("speed", "speed_err", "speed error (relative)"),
                                         ("direction", "dir_err_deg", "direction error (deg)"))):
        for i, arm in enumerate(("voc_only", "fusion")):
            ax = axes[i, j]
            for N, g in wd[wd.arm == arm].groupby("N"):
                other = "dir_err_deg" if col == "speed_err" else "speed_err"
                g = g[(g[other] == 0)].sort_values(col)
                x = g[col] * (100 if col == "speed_err" else 1)
                y = g.delta.where(g.condition != "reference", 0.0)
                e = g.delta_ci.where(g.condition != "reference", 0.0).fillna(0)
                ax.errorbar(x, y, yerr=e, marker="o", capsize=3, label=f"N={N}")
            ax.axhline(0, color="k", lw=0.8)
            for s in ((-50, 50) if col == "speed_err" else (-45, 45)):
                ax.axvspan(s - (5 if col == "speed_err" else 4), s + (5 if col == "speed_err" else 4),
                           color="0.9", zorder=0)
            ax.set_xlabel(xl + (" [%]" if col == "speed_err" else ""))
            ax.set_ylabel(f"Δ MAE, {'VOC-only' if arm == 'voc_only' else 'fusion'} [m]")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
    fig.suptitle(f"Wind-input error, arrival-time Stage 2 — {label}\n"
                 "paired change vs zero-error reference, mean ± 95% CI over windy scenarios "
                 "(shaded: stress settings)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_density(d, path, label):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for m, lab in ARMS:
        Ns, mu, c = [], [], []
        for N in sorted(d.n_agents.unique()):
            s = summ(d[(d.n_agents == N) & (d.method == m)])
            Ns.append(N); mu.append(s["mean"]); c.append(0 if not np.isfinite(s["ci"]) else s["ci"])
        ax.errorbar(Ns, mu, yerr=c, marker="o", capsize=3, label=lab)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("agents N"); ax.set_ylabel("MAE [m]")
    ax.set_title(f"Modality vs density, arrival-time Stage 2 — {label}", fontsize=10)
    ax.grid(alpha=0.3, which="both"); ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)



def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


GROUPS = ("Center", "Left", "Right", "Corner")


def fig_modality_groups(d, path, label, N=10):
    """Fig. 3: MAE per source group and arm at N (mean ± CI over scenarios)."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    w = 0.26
    for k, (m, lab) in enumerate(ARMS):
        mu, er = [], []
        for g in GROUPS:
            st = summ(d[(d.n_agents == N) & (d.method == m) & (d.source_group == g)])
            mu.append(st["mean"]); er.append(0 if not np.isfinite(st["ci"]) else st["ci"])
        ax.bar(np.arange(len(GROUPS)) + (k - 1) * w, mu, w, yerr=er, capsize=3, label=lab)
    ax.set_xticks(range(len(GROUPS))); ax.set_xticklabels(GROUPS)
    ax.set_yscale("log"); ax.set_ylabel("MAE [m]")
    ax.set_title(f"Modality by source group, N={N}, arrival-time Stage 2 — {label}", fontsize=10)
    ax.grid(alpha=0.3, axis="y"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def fig_persource(d, path, label):
    """Fig. 5: fusion MAE heatmap, source group x density."""
    plt = _plt()
    Ns = sorted(d.n_agents.unique())
    M = np.array([[summ(d[(d.n_agents == N) & (d.method == "fusion") & (d.source_group == g)])["mean"]
                   for N in Ns] for g in GROUPS])
    fig, ax = plt.subplots(figsize=(7, 3.6))
    im = ax.imshow(np.log10(M), cmap="viridis", aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, "n/a" if not np.isfinite(M[i, j]) else f"{M[i, j]:.2f}",
                    ha="center", va="center", color="w", fontsize=8)
    ax.set_xticks(range(len(Ns))); ax.set_xticklabels([f"N={N}" for N in Ns])
    ax.set_yticks(range(len(GROUPS))); ax.set_yticklabels(GROUPS)
    fig.colorbar(im, ax=ax, label="log10 fusion MAE [m]")
    ax.set_title(f"Fusion MAE by source and density — {label}", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def fig_thresholds(dv, da, thr, path, label):
    """Fig. 7: (a) arrival-time detector threshold, (b) SPL tiers in dB."""
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    if dv is not None:
        dv = dv.assign(t=dv.voc_combo.str.split("=").str[1].astype(float))
        for m, lab in (("voc_only", "VOC-only"), ("fusion", "Fusion"), ("tdoa_only", "TDOA-only")):
            lv = sorted(dv.t.unique())
            st = [summ(dv[(dv.method == m) & (dv.t == L)]) for L in lv]
            axes[0].errorbar(range(len(lv)), [x["mean"] for x in st],
                             yerr=[0 if not np.isfinite(x["ci"]) else x["ci"] for x in st],
                             marker="o", capsize=3, label=lab)
        axes[0].set_xticks(range(len(lv))); axes[0].set_xticklabels([f"{L:g}" for L in lv])
        axes[0].set_xlabel("detector threshold [x concentration-noise sd] (0 = relative)")
    if da is not None:
        tiers = ["Ideal", "P25", "P50", "P75", "P95"]
        st = [summ(da[da.spl_tier == t]) for t in tiers]
        axes[1].errorbar(range(5), [x["mean"] for x in st],
                         yerr=[0 if not np.isfinite(x["ci"]) else x["ci"] for x in st],
                         marker="s", capsize=3, color="tab:green", label="TDOA-only")
        axes[1].set_xticks(range(5))
        axes[1].set_xticklabels([f"{t}\n{'none' if t == 'Ideal' else f'{thr[t]:.2f} dB'}" for t in tiers], fontsize=8)
        axes[1].set_xlabel("SPL detection floor (laminar-52 percentiles, N=10)")
    for ax in axes:
        ax.set_yscale("log"); ax.set_ylabel("MAE [m]"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.suptitle(f"Sensor thresholds, N=10, arrival-time Stage 2 — {label}", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def fig_sweep(d, col, xlab, scale, path, label, arms, title):
    """Figs. 8 and 9: MAE vs a sweep level per density (TDOA reference dotted)."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, N in enumerate(sorted(d.n_agents.unique())):
        c = f"C{i}"
        for m, ls in arms:
            sub = d[(d.n_agents == N) & (d.method == m)]
            if col in sub and sub[col].notna().any():
                lv = sorted(sub[col].dropna().unique())
                st = [summ(sub[sub[col] == L]) for L in lv]
                ax.errorbar(np.array(lv) * scale, [x["mean"] for x in st],
                            yerr=[0 if not np.isfinite(x["ci"]) else x["ci"] for x in st],
                            color=c, ls=ls, marker="o", capsize=3, label=f"{m} N={N}")
            else:  # level-independent reference
                ax.axhline(summ(sub)["mean"], color=c, ls=":", label=f"{m} N={N} (ref)")
    ax.set_yscale("log"); ax.set_xlabel(xlab); ax.set_ylabel("MAE [m]")
    ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=7, ncol=2)
    ax.set_title(f"{title} — {label}", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)

# --------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", type=Path, required=True)
    a = p.parse_args()
    man, rec = load(a.run_dir)
    label = man["label"]
    out = a.run_dir / "analysis"
    out.mkdir(exist_ok=True)
    o = Out(label)
    o.p(f"Run: `{a.run_dir}`  ", f"Profile: **{man['profile']}**  ",
        f"Scenario sets: {man['scenario_sets']}  ",
        "Reference: " + man["reference"])
    if "modality" in rec:
        t_modality(rec["modality"], o, out)
    wd, calm_ok = (None, None)
    if "wind_error" in rec:
        wd, calm_ok = t_wind(rec["wind_error"], o, out)
    if "onset_threshold" in rec:
        d = rec["onset_threshold"].copy()
        d["thresh_mult"] = d.voc_combo.str.split("=").str[1].astype(float)
        t_sweep(d, o, out, "Fig. 7 VOC panel — arrival-time detector threshold (× noise sd)",
                "thresh_mult", lambda v: f"{v:g}", arms=("voc_only", "fusion", "tdoa_only"))
    if "acoustic_threshold" in rec:
        d = rec["acoustic_threshold"].copy()
        thr = json.loads((a.run_dir / "acoustic_threshold/results.json").read_text())["thresholds"]
        order = {k: i for i, k in enumerate(["Ideal", "P25", "P50", "P75", "P95"])}
        d["tier"] = d.spl_tier.map(order)
        t_sweep(d, o, out, "Fig. 7 TDOA panel — SPL detection-floor tier (laminar-52 percentiles)",
                "tier", lambda v: f"{list(order)[int(v)]} ({thr[list(order)[int(v)]]:.2f} dB)",
                arms=("tdoa_only",))
    if "radius" in rec:
        d = rec["radius"]
        t_sweep(d[d.method == "fusion"], o, out,
                "Fig. 8 / Table V(b) — search-box half-width r [m] (arrival time: clamp only)",
                "radius", lambda v: f"{v:g}")
        o.p("", "TDOA-only reference (half-width independent): " + "; ".join(
            f"N={N}: {mci(summ(d[(d.method == 'tdoa_only') & (d.n_agents == N)]))}"
            for N in sorted(d.n_agents.unique())))
    if "toa_noise" in rec:
        d = rec["toa_noise"]
        t_sweep(d[d.method != "voc_only"], o, out,
                "Fig. 9 / Table V(c) — ToA jitter sigma_t [s]", "toa_noise_std",
                lambda v: f"{v * 1e3:g} ms", arms=("tdoa_only", "fusion"))
    if "toa_bias" in rec:
        d = rec["toa_bias"]
        t_sweep(d[d.method != "voc_only"], o, out,
                "Table IV — per-agent clock bias sigma_b [s] (on top of sigma_t = 0.5 ms)",
                "toa_bias_std", lambda v: f"{v * 1e3:g} ms", arms=("fusion", "tdoa_only"))
    if "voc_gate" in rec:
        d = rec["voc_gate"]
        gate_rate = lambda g: f3(g[g.method == "fusion"].groupby("scenario_index")
                                 .stage2_path.first().eq("gated_bypass").mean())
        t_sweep(d[d.method == "fusion"], o, out,
                "Table III — VOC gate kappa (still a concentration-contrast gate)",
                "voc_gate_cov", lambda v: f"{v:g}", extra=gate_rate)
    if "turbulence" in rec:
        t_turbulence(rec["turbulence"], man, o, out)
    if "method_comparison" in rec:
        t_method(rec["method_comparison"], o, out)

    ch = checks(rec, man)
    if calm_ok is not None:
        ch.append(dict(check="wind_error: calm cases identical across all conditions",
                       ok=bool(calm_ok), detail=""))
    o.h("Consistency checks")
    o.table(["check", "ok", "detail"],
            [[c["check"], "PASS" if c["ok"] else "**FAIL**", c["detail"]] for c in ch])
    (out / "checks.json").write_text(json.dumps(ch, indent=1))
    (out / "tables.md").write_text("\n".join(o.lines) + "\n")
    # Figures: every panel is drawn from this run's records only; the list of
    # (figure -> source record + sha256) is written to figures.json.
    import hashlib
    sha = lambda p_: hashlib.sha256(p_.read_bytes()).hexdigest()
    src = lambda e: {"experiment": e, "records": str(a.run_dir / e / "records.parquet"),
                     "sha256": sha(a.run_dir / e / "records.parquet")}
    made = []
    def mk(fname, exps, fn):
        if all(e in rec for e in exps):
            fn(out / fname)
            made.append({"figure": fname, "sources": [src(e) for e in exps]})
    mk("fig3_modality_by_source.png", ["modality"],
       lambda p_: fig_modality_groups(rec["modality"], p_, label))
    mk("fig4_density.png", ["modality"], lambda p_: fig_density(rec["modality"], p_, label))
    mk("fig5_persource_heatmap.png", ["modality"],
       lambda p_: fig_persource(rec["modality"], p_, label))
    if wd is not None:
        mk("fig6_wind_error.png", ["wind_error"], lambda p_: fig_wind(wd, p_, label))
    if "onset_threshold" in rec and "acoustic_threshold" in rec:
        thr_ = json.loads((a.run_dir / "acoustic_threshold/results.json").read_text())["thresholds"]
        mk("fig7_thresholds.png", ["onset_threshold", "acoustic_threshold"],
           lambda p_: fig_thresholds(rec["onset_threshold"][rec["onset_threshold"].n_agents == 10],
                                     rec["acoustic_threshold"], thr_, p_, label))
    mk("fig8_radius.png", ["radius"],
       lambda p_: fig_sweep(rec["radius"], "radius", "search-box half-width r [m]", 1.0, p_,
                            label, [("fusion", "-"), ("tdoa_only", ":")],
                            "Fusion MAE vs search-box half-width (clamp only)"))
    mk("fig9_toa_noise.png", ["toa_noise"],
       lambda p_: fig_sweep(rec["toa_noise"][rec["toa_noise"].method != "voc_only"],
                            "toa_noise_std", "ToA jitter sigma_t [ms]", 1e3, p_, label,
                            [("tdoa_only", "--"), ("fusion", "-")],
                            "TDOA-only and fusion MAE vs ToA jitter"))
    (out / "figures.json").write_text(json.dumps(made, indent=1))
    n_fail = sum(not c["ok"] for c in ch)
    print("\n".join(o.lines))
    print(f"\n{len(ch)} checks, {n_fail} failed")
    raise SystemExit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
