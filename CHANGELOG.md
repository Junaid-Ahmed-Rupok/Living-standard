# Changelog

## 1.0.0 (2026-12-24)

A rebuild of the project as an installable, tested package.

### Added

- UNDP formula benchmark, one-standard-error model selection, and a single untouched test split.
- 90% conformal prediction intervals, checked overall and by city.
- Diagnostics for the noise ceiling, feature groups, learning curves and city confounding.
- JSON API, health check, and a redesigned page with live what-if sliders.
- Command line, data contract, synthetic data generator, tests, type checks and CI.

### Fixed

- The app's category encoder was broken: a selected model with a categorical input would have failed.
- The result was labelled "Predicted Mortality Outcome" instead of HDI.
- The overfitting check compared floats for exact equality, so it could never raise a warning.
- Lasso ran on unscaled features with a fixed penalty, which discarded much of the signal.
- Imputation and encoding were fitted on all rows before the train/test split.
- `requirements.txt` was UTF-16, and the data path pointed to one personal computer.
- The container ran the Flask development server in debug mode, exposed on every interface.

### Changed

- The selected model is the UNDP formula. Held-out R² rises from 0.456 to 0.479 on the same rows.
- Docker images are published on version tags instead of on every push.

## 0.1.0 (2025-07-08)

- Styled the web page, introduced Docker, tidied `.gitignore`, refactored.

## 0.0.0 (2025-07-07)

- First commit.
