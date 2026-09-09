# Predicted Proxy Stop-Loss and External-Input Plan

## Current conclusion

The predicted future-wind proxy route should be paused as a main line.

The experiments show a stable pattern:

- True future wind is very useful for SST forecasting, especially for strong cooling and long leads.
- True C proxy keeps a large part of that signal, but predicted C proxy loses too much quality.
- Targeted proxy loss and cooling/warming gates can move errors between warming and cooling, but they do not create a large net gain.
- Warming-protection gates slightly reduce warming damage, but the ceiling is tiny even when the risk signal is oracle-like.

Representative numbers:

| mode | overall RMSE | day7 RMSE | strong RMSE | warming RMSE | cooling RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| zero proxy | 0.5459 | 0.6823 | 0.8757 | 0.6276 | 1.0728 |
| predicted C proxy | 0.4636 | 0.5816 | 0.7885 | 0.7982 | 0.7784 |
| predicted C + soft warming protection 0.3 | 0.4636 | 0.5819 | 0.7855 | 0.7854 | 0.7856 |
| true C proxy | 0.4146 | 0.5219 | 0.7063 | 0.7615 | 0.6446 |
| true C + soft warming protection 0.5 | 0.4141 | 0.5212 | 0.7010 | 0.7419 | 0.6561 |

The useful information exists, but reconstructing future wind/proxy deterministically from only historical SST/wind is not reliable enough. The nearest-neighbor branching diagnosis also supports this: similar historical states still map to mixed future forcing outcomes.

## What this means

This does not mean wind is useless. It means the current route

```text
history SST/wind -> predicted future wind proxy -> SST correction
```

is a weak main contribution unless the proxy predictor improves substantially.

The more promising next stage is:

```text
history SST + directly observed upstream/external variables -> SST forecast
```

Priority variables should describe future atmospheric forcing precursors better than local historical 10m wind alone:

- near-surface thermal state: `t2m`, `d2m`
- pressure/weather-system state: `msl`
- lower/mid-level circulation: `u850`, `v850`, `z500`
- surface heat exchange if available: `ssr`, `str`, `slhf`, `sshf`

The immediate goal is not to train a large model first. It is to check whether each candidate variable has a measurable relation with strong cooling, strong warming, long lead tendency, and the known error hotspots.

## New code added for the next stage

1. `scripts/check_external_variable_file.py`

Checks one downloaded ERA5/external NetCDF file:

- variable shape and dimensions
- time coverage and daily continuity
- duplicate days after daily normalization
- finite/nan/inf/value ranges
- optional pressure level selection
- optional SST reference-grid comparison

2. `scripts/prepare_external_variable_collection.py`

Merges yearly external-variable files into a single daily STV-ready file:

- accepts multiple files or glob patterns
- supports pressure-level selection
- supports daily mean aggregation
- supports `kelvin_to_celsius`, `pa_to_hpa`, and automatic temperature conversion
- aligns latitude/longitude to the SST reference grid
- writes a JSON report

3. `scripts/diagnose_external_variable_relationships.py`

Measures historical external-variable relation to future SST tendency:

- grouped by lead, lag, event type, month, and season
- event types: all, strong_abs, strong_warming, strong_cooling
- outputs correlation tables and summary JSON

4. `src/stv/data.py`

Adds optional generic external-channel support:

```yaml
data:
  external_paths:
    t2m:
      path: /home/gmm/zjj/gxy/DATA/T2M85-25_celsius.nc
      var: t2m
    msl:
      path: /home/gmm/zjj/gxy/DATA/MSL85-25_hPa.nc
      var: msl

model:
  input_channels: [sst, u10, v10, t2m, msl]
```

Existing configs without `external_path` or `external_paths` are unchanged.

## Suggested next experiment order

1. Download one candidate variable for a short pilot period first, preferably `msl` or `t2m`.
2. Run the external file checker.
3. Merge yearly files into one continuous daily file.
4. Run external-variable relationship diagnostics against SST tendency.
5. Only if the diagnostic signal is plausible, add that variable to a stable SST backbone config.
6. Compare with the current strong-event metrics: strong_abs, strong_warming, strong_cooling, day5-day7, and amp_ratio.

This keeps the next phase controlled: use external variables because they carry missing forcing information, not because another module was added blindly.
