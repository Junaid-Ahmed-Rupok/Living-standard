"""Benchmark the candidates, pick one, and measure it once on held-out data."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_predict, cross_validate

from living_standard import conformal
from living_standard.data import split
from living_standard.models import CANDIDATES, Candidate
from living_standard.schema import CITY

log = logging.getLogger(__name__)

SEED = 42
ALPHA = 0.10


@dataclass(frozen=True, slots=True)
class Result:
    model: BaseEstimator
    metrics: dict[str, Any]


def benchmark(
    X: pd.DataFrame, y: pd.Series, candidates: tuple[Candidate, ...] = CANDIDATES
) -> list[dict[str, Any]]:
    """Score every candidate on the same five folds."""
    folds = KFold(5, shuffle=True, random_state=SEED)
    rows = []
    for candidate in candidates:
        scores = cross_validate(
            candidate.build(), X, y, cv=folds, scoring=("r2", "neg_mean_absolute_error")
        )
        r2 = scores["test_r2"]
        rows.append(
            {
                "name": candidate.name,
                "note": candidate.note,
                "r2": float(r2.mean()),
                "r2_se": float(r2.std(ddof=1) / np.sqrt(len(r2))),
                "mae": float(-scores["test_neg_mean_absolute_error"].mean()),
            }
        )
        log.info("%-24s R² %+.3f ± %.3f", candidate.name, rows[-1]["r2"], rows[-1]["r2_se"])
    return rows


def select(rows: list[dict[str, Any]]) -> str:
    """One-standard-error rule: the simplest candidate statistically tied with the best."""
    best = max(rows, key=lambda r: r["r2"])
    threshold = best["r2"] - best["r2_se"]
    return next(r["name"] for r in rows if r["r2"] >= threshold)


def _bootstrap_r2(y: np.ndarray, predicted: np.ndarray, draws: int = 2000) -> list[float]:
    rng = np.random.default_rng(SEED)
    scores = []
    for _ in range(draws):
        i = rng.integers(0, len(y), len(y))
        scores.append(r2_score(y[i], predicted[i]))
    return [float(q) for q in np.quantile(scores, [0.025, 0.975])]


def evaluate(model: BaseEstimator, X: pd.DataFrame, y: pd.Series, width: float) -> dict[str, Any]:
    """Held-out accuracy and interval coverage, overall and for each city."""
    truth, predicted = y.to_numpy(), model.predict(X)
    by_city = {}
    for city in sorted(X[CITY].unique()):
        rows = (X[CITY] == city).to_numpy()
        by_city[city] = {
            "n": int(rows.sum()),
            "mae": float(mean_absolute_error(truth[rows], predicted[rows])),
            "coverage": conformal.coverage(truth[rows], predicted[rows], width),
        }
    return {
        "n": len(truth),
        "r2": float(r2_score(truth, predicted)),
        "r2_ci95": _bootstrap_r2(truth, predicted),
        "mae": float(mean_absolute_error(truth, predicted)),
        "rmse": float(root_mean_squared_error(truth, predicted)),
        "coverage": conformal.coverage(truth, predicted, width),
        "by_city": by_city,
    }


def train(df: pd.DataFrame, candidates: tuple[Candidate, ...] = CANDIDATES) -> Result:
    X_train, X_test, y_train, y_test = split(df, SEED)
    rows = benchmark(X_train, y_train, candidates)
    chosen = select(rows)
    log.info("selected: %s", chosen)

    model = next(c.build() for c in candidates if c.name == chosen)
    folds = KFold(5, shuffle=True, random_state=SEED)
    out_of_fold = cross_val_predict(clone(model), X_train, y_train, cv=folds)
    width = conformal.half_width(y_train.to_numpy() - out_of_fold, ALPHA)
    model.fit(X_train, y_train)

    return Result(
        model=model,
        metrics={
            "n_rows": len(df),
            "seed": SEED,
            "benchmark": rows,
            "selected": chosen,
            "interval": {"alpha": ALPHA, "half_width": width},
            "test": evaluate(model, X_test, y_test, width),
        },
    )
