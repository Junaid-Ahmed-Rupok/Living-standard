# 1. Ship the formula, not the best-looking learner

**Status:** accepted

## Context

Version 0.1 picked AdaBoost from five learners by mean cross-validation score. It never asked what
score was achievable, or whether a trivial model would do as well. HDI has a published definition,
and three of the 23 features are its ingredients.

## Decision

Put the definition in the benchmark as a model with no trained parameters. Order candidates from
simple to complex and take the simplest one within one standard error of the best.

## Consequences

- The formula wins outright (R² 0.482, against 0.476 for the best learner).
- The service needs three inputs instead of ten, and predictions can be checked by hand.
- XGBoost and matplotlib are needed only for training, so the serving image leaves them out.
- The rule is automatic. If better data arrives with real signal beyond the formula, a learned
  model will be selected, and the form and API will adapt to its inputs.
