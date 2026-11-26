# Synthetic example: gradient-boosting pipeline on fake mensa data

This folder runs the iteration-1 gradient-boosting pipeline end to end on
**synthetic** sales data. It takes seconds on a CPU.

> **Fake data.** The raw CSVs are generated from a fixed random seed. Dish
> names, prices, quantities and the resulting metrics are invented. No number
> here describes a real canteen, and the metrics say nothing about the real
> model. The example shows how the pipeline is wired, not how well it predicts.

## Run it

From the repository root (or from any directory):

```bash
bash examples/synthetic/run_example.sh
```

Requirements: `python3` with `catboost`, `pandas` and `numpy`. Versions are
listed in `src/gradient-boosting/requirements.txt`, for example:

```bash
python3 -m pip install catboost==1.2.10 pandas==3.0.6 numpy
```

To use another interpreter, set `PYTHON`, for example
`PYTHON=.venv/bin/python bash examples/synthetic/run_example.sh`. If a
package is missing, the script stops before doing any work and prints the
install command.

## What it does

| Step | Command | Output (under `examples/synthetic/work/`) |
|---|---|---|
| 0 | `make_sample_data.py` | `mensa-csv/2023.csv` … `2026.csv` (raw format) |
| 0 | `src/data-processing/mensa/mensa_csv_to_json_conv.py` | `canonical/mensa.json`, `reports/mensa-validation.md` |
| 1 | `src/gradient-boosting/process.py --iteration 1` | `features/iter1.csv` |
| 2 | `src/gradient-boosting/train.py --iteration 1` | `models/iter1/model.cbm`, `run.json`, `predictions.csv` |
| 3 | `src/gradient-boosting/score.py --iteration 1` | `models/iter1/predictions.csv` (regenerated from the frozen model) |
| 4 | `src/gradient-boosting/report.py --iteration 1` | `models/iter1/metrics.json`, `per_component.csv` |

The converter runs its own validation. It fails if the selling-day counts per
year are not 261, 254, 239 and 179, so the generator produces exactly those
numbers. The 2026 data is partial and ends on 30 September, as in the real
files.

To regenerate only the raw CSVs, run `python3 examples/synthetic/make_sample_data.py [OUT_DIR] [--seed N]`.
The default output directory is `examples/synthetic/work/mensa-csv`.

## Data sources

Iteration 1 uses only the mensa sales data. It does not read weather,
holiday, semester-status, LSF or Stud.IP inputs, so the example needs no
external downloads and vendors none of them. Later iterations add those
inputs; they are not part of this example.

## Layout notes

- The raw CSV has no location column. The converter sets the location to a
  single value, so the synthetic data covers one location.
- All paths are resolved relative to the script, and nothing is written
  outside `examples/synthetic/work/`, which is git-ignored.
- Iteration 1 is the naive baseline. The model and the metrics are not
  tuned, and the metrics are fake.
