# Dataset

These files are simulated with `code/1-Simulation.py`. All quantities are in SI units unless noted.

| File | Contents |
|---|---|
| `dataset.h5` | 52 reference (laminar) scenarios, groups `scenario_00` … `scenario_51` |
| `dataset_turbulent.h5` | 12 turbulent scenarios, groups `scenario_52` … `scenario_63` |
| `metadata.csv` | one row per laminar scenario: source position and wind |
| `metadata_turbulent.csv` | one row per turbulent scenario, plus its turbulence settings and its matched laminar scenario |

Scenario indices are unique across the two files, so they can be loaded together, for example with `3-Analyses.py --h5-extra ../dataset/dataset_turbulent.h5`.

## Per-scenario group

| Dataset | Shape | Type | Description |
|---|---|---|---|
| `receiver_positions` | (493, 2) | float32 | x, y of the 493 candidate receiver plants [m] |
| `source_location` | (2,) | float32 | x, y of the source plant [m] |
| `wind_vector` | (2,) | float32 | mean horizontal wind (u_x, u_y) [m/s] |
| `voc` | (493, 3, 120) | float32 | VOC concentration [nmol/m³] per receiver, sensing height (0.75, 1.0, 1.25 m) and time (t = 1 … 120 s) |
| `acoustic` | (493, 1) | float32 | received SPL [dB SPL]; −999 if every ray is blocked |
| `acoustic_toa` | (493, 1) | float32 | acoustic time of arrival [s]; −999 if every ray is blocked |
| `wind_series` | (120, 2) | float32 | turbulent file only: realised wind at 1 s intervals [m/s] |

Group attributes include `transmitter_label` and `wind_dir_label`. Turbulent groups also carry `turbulent`, `turb_intensity`, `turb_T_L_s`, `D_turb_m2_s`, `D_eff_m2_s`, `solver_dt_s` and `laminar_twin_index`.

File attributes record the simulation constants:
- `dx_m`, `domain_m`, `sim_time_s`, `store_dt_s`;
- `D_voc_m2_s`, `emission_flux_nmol_m2_s`;
- `plant_radius_m`, `plant_height_m`, `plant_spacing_m`;
- `c_sound_m_s`, `random_seed`.

## Scenario numbering

**Laminar scenarios, `index = 12·s + 3·d + v` for indices 0–47:**
- source `s`: 0 = center (7.5, 9.75), 1 = corner (1.5, 1.5), 2 = lateral (3.0, 9.75), 3 = lateral (12.0, 9.75);
- wind direction `d`: 0 = +x, 1 = +y, 2 = +45°, 3 = +135°;
- speed `v`: 0 = 0.2, 1 = 0.6, 2 = 1.0 m/s.

**Calm scenarios, indices 48–51:** zero wind, one per source, in the same source order.

**Turbulent scenarios, `index = 52 + 3·s + i`:**
- intensity `i`: 0 = 0.1, 1 = 0.25, 2 = 0.5;
- mean wind 0.6 m/s along +x;
- matched laminar scenarios 1, 13, 25 and 37.

`metadata*.csv` gives the same information per row.

## Checksums (SHA-256)

```
2cbe20cc01618ba5ab06579520456528cd27804319e995b07b32889d23c5ce51  dataset.h5
fd41c22f66832260e906eac1d6a656ab4ca7db67feb1165f57d4c4184414865c  dataset_turbulent.h5
07f978acd56bd6b534d8cbbaa4acb196f793654ebc7f160f2d769710e688d882  metadata.csv
f88500171cd44a8a92dd38604f9fe9fa163ed217a1faeb996cbd2e08327bca59  metadata_turbulent.csv
```

`12-PaperExperiments.py` records these hashes in every `run_manifest.json`.
