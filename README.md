![Living Standard](docs/images/banner.svg)

[![CI](https://github.com/Junaid-Ahmed-Rupok/Living-standard/actions/workflows/ci.yml/badge.svg)](https://github.com/Junaid-Ahmed-Rupok/Living-standard/actions/workflows/ci.yml)
![Python 3.11 to 3.13](https://img.shields.io/badge/python-3.11%20to%203.13-00694b)
![Typed with mypy](https://img.shields.io/badge/types-mypy-00694b)
[![MIT license](https://img.shields.io/badge/license-MIT-00694b)](LICENSE)

I compared nine models that predict the Human Development Index (HDI) of places in Bangladesh. The best
R² was 0.48, which looks mediocre. So I asked a better question: **is 0.48 bad, or is it all there is?**

It is all there is. The winner is a formula the United Nations Development Programme (UNDP) already
publishes, it has no trained parameters, and what it misses is pure noise. This repository contains
the evidence, and a small service that predicts HDI *and* says how sure it can be.

![Choosing cities and moving the education slider in the app](docs/images/demo.gif)

## The investigation

### 1. No trained model beats a formula

HDI is the geometric mean of a health, an education and an income index. I entered that definition
in the benchmark as if it were a model. Nothing beat it, including the AdaBoost model that an earlier
version of this project had chosen.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/leaderboard-dark.png">
  <img src="docs/images/leaderboard-light.png" alt="Cross-validated R² of nine models. The UNDP formula leads with 0.482, ahead of Lasso, ridge, random forest and boosting. A single decision tree scores below zero." width="820">
</picture>

### 2. What is left over is noise

Subtract the formula from the recorded HDI and a normal curve remains. A gradient-boosting model given
all 23 features cannot predict any of it.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/noise-dark.png">
  <img src="docs/images/noise-light.png" alt="Histogram of recorded HDI minus the formula, matching a normal curve with standard deviation 0.038." width="820">
</picture>

That fixes the ceiling. Learned models approach it as data grows; the formula starts there.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/ceiling-dark.png">
  <img src="docs/images/ceiling-light.png" alt="Learning curves. Ridge and gradient boosting climb towards an R² of 0.482, where the formula sits from the start." width="820">
</picture>

> [!NOTE]
> Noise this regular suggests that the dataset is simulated. Read these results as a study of the
> table, not as statistics about Bangladesh. The [data notes](data/README.md) have the details.

### 3. Polluted cities are not better off *because* of pollution

Across all records, worse air goes with higher HDI (correlation +0.38). Compare records from the same
city and the link disappears (−0.01). Big cities are both richer and more polluted. Of the 13
strongest context correlations, only literacy and happiness keep any visible link within cities.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/confounding-dark.png">
  <img src="docs/images/confounding-light.png" alt="Correlation of each feature with HDI across all records and within cities. Most fall to zero within cities." width="820">
</picture>

### 4. If half the variance is noise, say so

Every prediction comes with a 90% interval from conformal prediction, which assumes nothing about the
shape of the errors. On 3,000 held-out records it covered 89.9%, and no city strays further
than chance allows.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/calibration-dark.png">
  <img src="docs/images/calibration-light.png" alt="Interval coverage by city, from 87.5% in Sylhet to 92.6% in Rajshahi, all within the range expected by chance." width="820">
</picture>

<details>
<summary><b>Map: mean HDI by city</b></summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/city-map-dark.png">
  <img src="docs/images/city-map-light.png" alt="Map of Bangladesh with mean HDI for eight cities, from 0.652 in Rangpur to 0.722 in Dhaka." width="820">
</picture>

</details>

## Results

| | Earlier version | This version |
|---|---|---|
| Model | AdaBoost, 200 trees | UNDP formula |
| Trained parameters | thousands | **0** |
| Inputs needed | 10 | **3** |
| Held-out R² | 0.456 | **0.479** (ceiling ≈ 0.482) |
| Uncertainty | none | 90% interval, 89.9% measured coverage |

Both were scored on the same 3,000 rows. This version's numbers all come from
[`reports/metrics.json`](reports/metrics.json), which `living-standard train` writes.

## Try it

With [uv](https://docs.astral.sh/uv/) installed (the trained model is included, so no data is needed):

```bash
git clone https://github.com/Junaid-Ahmed-Rupok/Living-standard.git
cd Living-standard
uv run living-standard serve        # http://localhost:5000
```

Or with Docker:

```bash
docker build -t living-standard .
docker run --rm -p 5000:5000 living-standard
```

Or through the API:

```bash
curl localhost:5000/api/v1/predict -H 'Content-Type: application/json' \
  -d '{"Life Expectancy (years)": 73, "Education Index": 0.84, "GDP per Capita (USD)": 3900}'
```

```json
{
  "hdi": 0.7237,
  "interval": [0.6616, 0.7858],
  "confidence": 0.9,
  "tier": "High",
  "extrapolating": [],
  "dimensions": {"health": 0.8154, "education": 0.84, "income": 0.5534}
}
```

## How it is built

```mermaid
flowchart LR
  data[(Data)] --> check[Validate<br/>and split]
  check -- "80%" --> bench[Benchmark<br/>9 models]
  bench --> pick[Pick simplest<br/>of the best]
  pick --> conf[Calibrate<br/>interval]
  check -- "20%, used once" --> test[Evaluate]
  conf --> test
  conf --> app[API and<br/>web page]
```

| Decision | Why |
|---|---|
| [Ship the formula, not a learner](docs/adr/0001-ship-the-formula.md) | A complex model has to earn its place, and none did |
| [Conformal intervals](docs/adr/0002-conformal-intervals.md) | Works for whichever model wins |
| One schema for data, API and form | They cannot drift apart |
| Imputation and encoding inside each fold | Nothing leaks from validation data |
| Checksum verified before the model is unpickled | A swapped file is refused, not executed |
| Figures drawn from the report | Charts and numbers always agree |

```text
src/living_standard/
  schema.py        columns, bounds and categories
  data.py          loading, validation, splitting, simulation
  models.py        the UNDP formula and eight other candidates
  training.py      benchmark, selection, held-out evaluation
  conformal.py     prediction intervals
  diagnostics.py   noise ceiling, ablation, confounding, learning curves
  plots.py         README figures in light and dark
  artifact.py      model bundle, integrity check, prediction
  web/             Flask app
  cli.py           train · figures · predict · serve · simulate
```

## Develop

```bash
make setup      # environment with dev tools
make check      # ruff and mypy
make test       # pytest, fails under 85% coverage
make figures    # retrain and redraw everything (needs the dataset)
```

One test I like: the simulator creates data with a *known* noise level, and the pipeline has to
recover it. CI runs everything on Python 3.11 to 3.13, then builds the image and calls the running container.

More: [model card](docs/MODEL_CARD.md) · [data notes](data/README.md) · [changelog](CHANGELOG.md)

## Author

**Sarder Junaid Ahmed**, machine learning researcher in Dhaka, working on causal and trustworthy AI.
[GitHub](https://github.com/Junaid-Ahmed-Rupok) ·
[LinkedIn](https://www.linkedin.com/in/sarder-junaid-ahmed-059b68240/) ·
[Portfolio](https://junaid-ahmed-rupok.github.io/My-World/)

Map outline: Natural Earth, public domain. Code: [MIT](LICENSE).
