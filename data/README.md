# Data

The dataset is not redistributed here. To retrain, save it as `data/Living_Standard.csv`.
To try the pipeline without it, generate a stand-in with the same columns:

```bash
uv run living-standard simulate --out data/simulated.csv
uv run living-standard train --data data/simulated.csv --models /tmp/models --metrics /tmp/metrics.json
```

## Contents

One row per record, 15,000 rows, no duplicates. Each row has a city (eight values), 22 other
features and the target, `Human Development Index`. Column names, allowed values and bounds live in
[`schema.py`](../src/living_standard/schema.py), and loading fails with a full list of problems if
a file breaks them.

## Known properties

- **The target looks simulated.** It equals the UNDP formula plus Gaussian noise with a standard
  deviation of 0.038, the same in all eight cities. Real survey error is rarely that tidy. Treat
  the results as a study of this table, not as statistics about Bangladesh.
- **Some gaps were filled before this version.** Results use the project's cleaned v0.1 snapshot,
  where 315 values (2.1%) in each of three context columns (internet penetration, hospital beds,
  green space) equal the column mean. None of them feeds the selected model.
- **The collection method is undocumented**, including what one record represents.
