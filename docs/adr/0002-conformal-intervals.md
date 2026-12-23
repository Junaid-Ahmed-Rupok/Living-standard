# 2. Conformal prediction for uncertainty

**Status:** accepted

## Context

About half the variance in HDI here is noise, so a bare point prediction misleads. Any candidate
may win selection, so the uncertainty method cannot depend on the model type.

## Decision

Take out-of-fold residuals on the training split and use their conformal quantile as a symmetric
interval. Check coverage on the untouched test split, overall and by city.

## Alternatives

- **Gaussian interval:** fits this data, but fails silently when residuals are not normal.
- **Quantile regression:** adapts its width, but adds models to train and has no coverage guarantee.
- **Bootstrap ensembles:** measure model uncertainty, which is negligible here, not noise.

## Consequences

One number in `metadata.json` provides the interval, at no cost at prediction time. The final model
is refitted on all training rows, so the guarantee is approximate; measured coverage is 89.9%.
