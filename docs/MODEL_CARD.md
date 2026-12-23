# Model card

| | |
|---|---|
| **Model** | UNDP Human Development Index (HDI) formula: the geometric mean of health, education and income indices |
| **Inputs** | Life expectancy (years), education index (0 to 1), GDP per capita (USD) |
| **Output** | HDI, a 90% prediction interval, and the UNDP development group |
| **Trained parameters** | None. The interval width (± 0.062) is calibrated on training data |
| **Version** | 1.0.0 |

## Performance

Measured once, on 3,000 held-out records.

| Metric | Value |
|---|---|
| R² | 0.479 (95% bootstrap interval 0.453 to 0.503) |
| Mean absolute error | 0.030 |
| Coverage of the 90% interval | 89.9% overall, 87.5% to 92.6% by city |

## Suitable uses

Teaching, what-if exploration, and as a benchmark for more complex models on this table.

## Unsuitable uses

- Official statistics, funding or policy decisions. The data appears to be simulated
  ([details](../data/README.md)).
- Causal claims. Raising an input in the app shows what the formula returns, not what a policy
  would achieve.
- Places far from the data. The API lists inputs outside the observed range in `extrapolating`;
  the interval has no guarantee there.

## Limitations

- "GDP per capita" stands in for the gross national income per capita that UNDP uses.
- The interval has the same width everywhere. That suits this data, whose noise is constant across
  cities, and would need revisiting on data where it is not.
- Coverage is guaranteed on average, not for each city separately.
