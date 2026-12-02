#!/usr/bin/env python3
"""Reassemble sharded simulation output into one HDF5 + one metadata CSV.

`1-Simulation.py --shard I/N` writes `dataset_turbulent.shardIofN.h5` (plus the
matching CSV). This merges them:

    python merge_shards.py --out ../dataset/dataset_turbulent.h5 \
        ../dataset/dataset_turbulent.shard*of4.h5

Scenario groups are copied wholesale, so the merged file is byte-identical in
content to a serial run (the turbulent batch derives every RNG stream from the
scenario index, not from position in the run). The merge refuses to overwrite a
group that already exists with different contents, and verifies that the merged
file has a contiguous set of scenario indices with none missing.

The CSV is rebuilt from the shard CSVs, sorted by scenario_index, header once.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import h5py

# Attributes that must agree across shards; a mismatch means the shards were
# generated with different physics and must not be combined.
CRITICAL_ATTRS = ("random_seed", "dx_m", "sim_time_s", "store_dt_s",
                  "D_voc_m2_s", "emission_flux_nmol_m2_s", "plant_spacing_m")


def merge_h5(shards: list[Path], out: Path) -> list[int]:
    """Copy every scenario group from `shards` into `out`. Returns indices."""
    seen: dict[str, Path] = {}
    root_attrs: dict = {}

    with h5py.File(out, "w") as dst:
        for sp in shards:
            with h5py.File(sp, "r") as src:
                for k, v in src.attrs.items():
                    if k in CRITICAL_ATTRS and k in root_attrs:
                        prev = root_attrs[k]
                        same = (prev == v)
                        if hasattr(same, "all"):
                            same = bool(same.all())
                        if not same:
                            sys.exit(f"error: attribute {k!r} differs between "
                                     f"shards ({prev!r} in {seen.get('__first__')} "
                                     f"vs {v!r} in {sp.name}). Refusing to merge.")
                    root_attrs.setdefault(k, v)
                    dst.attrs[k] = v
                seen.setdefault("__first__", sp)

                for gname in sorted(src.keys()):
                    if gname in seen:
                        sys.exit(f"error: {gname} appears in both "
                                 f"{seen[gname].name} and {sp.name}. Shards "
                                 f"should be disjoint -- check the I/N values.")
                    src.copy(src[gname], dst, name=gname)
                    seen[gname] = sp
                    print(f"[merge] {gname:<16} <- {sp.name}")

    indices = sorted(int(g.split("_")[1]) for g in seen if g.startswith("scenario_"))
    return indices


def merge_csv(shards: list[Path], out: Path) -> int:
    header = None
    rows: list[list[str]] = []
    for sp in shards:
        if not sp.exists():
            print(f"[merge] warning: no CSV for {sp.name}, skipping")
            continue
        with open(sp, newline="") as f:
            r = list(csv.reader(f))
        if not r:
            continue
        if header is None:
            header = r[0]
        elif r[0] != header:
            sys.exit(f"error: CSV header mismatch in {sp.name}")
        rows.extend(r[1:])

    # Deduplicate on scenario_index, then sort numerically.
    by_idx = {}
    for row in rows:
        if row:
            by_idx[int(row[0])] = row
    ordered = [by_idx[k] for k in sorted(by_idx)]

    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        if header:
            w.writerow(header)
        w.writerows(ordered)
    return len(ordered)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("shards", nargs="+", type=Path,
                    help="Shard HDF5 files. The matching .csv beside each one "
                         "is picked up automatically.")
    ap.add_argument("--out", required=True, type=Path,
                    help="Merged HDF5 path. The CSV goes beside it with the "
                         "same stem.")
    ap.add_argument("--csv-shards", nargs="*", type=Path, default=None,
                    help="Shard CSVs, if they are not simply the shard HDF5 "
                         "paths with a .csv suffix.")
    ap.add_argument("--csv-out", type=Path, default=None,
                    help="Merged CSV path (default: --out with .csv suffix).")
    ap.add_argument("--expect", type=int, default=None,
                    help="Expected scenario count; exit nonzero if short. Use "
                         "12 for the turbulent batch.")
    ap.add_argument("--keep-shards", action="store_true",
                    help="Do not print the cleanup hint.")
    args = ap.parse_args()

    missing = [p for p in args.shards if not p.exists()]
    if missing:
        sys.exit("error: missing shard files: "
                 + ", ".join(str(p) for p in missing))

    if args.out in args.shards:
        sys.exit("error: --out is one of the shard files")

    csv_shards = (args.csv_shards if args.csv_shards is not None
                  else [p.with_suffix(".csv") for p in args.shards])
    csv_out = args.csv_out or args.out.with_suffix(".csv")

    indices = merge_h5(args.shards, args.out)
    n_csv = merge_csv(csv_shards, csv_out)

    print(f"\n[merge] wrote {args.out} ({len(indices)} scenarios) and "
          f"{csv_out} ({n_csv} rows)")

    if indices:
        gaps = set(range(indices[0], indices[-1] + 1)) - set(indices)
        if gaps:
            print(f"[merge] WARNING: gaps in scenario indices: "
                  f"{sorted(gaps)} -- rerun those shards with --resume")
    if n_csv != len(indices):
        print(f"[merge] WARNING: {len(indices)} HDF5 groups but {n_csv} CSV "
              f"rows; the metadata and the data disagree")

    if args.expect is not None and len(indices) != args.expect:
        sys.exit(f"[merge] FAIL: expected {args.expect} scenarios, "
                 f"got {len(indices)}")

    if not args.keep_shards:
        print("[merge] shards left in place; delete them once you have "
              "verified the merged file")


if __name__ == "__main__":
    main()
