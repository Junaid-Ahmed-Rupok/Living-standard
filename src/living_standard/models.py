"""Candidate models, ordered from simplest to most complex."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Self

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    AdaBoostRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LassoCV, RidgeCV
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from living_standard.schema import CATEGORICAL, COMPONENTS, EDUCATION, GDP, LIFE, NUMERIC

LIFE_MIN, LIFE_MAX = 20.0, 85.0
INCOME_MIN, INCOME_MAX = 100.0, 75_000.0


def sub_indices(life: Any, education: Any, income: Any) -> tuple[Any, Any, Any]:
    """UNDP dimension indices (health, education, income), each on a 0-1 scale."""
    health = (life - LIFE_MIN) / (LIFE_MAX - LIFE_MIN)
    wealth = np.log(income / INCOME_MIN) / np.log(INCOME_MAX / INCOME_MIN)
    return health, education, wealth


def undp_hdi(life: Any, education: Any, income: Any) -> Any:
    """HDI as the geometric mean of its three dimension indices."""
    health, schooling, wealth = sub_indices(life, education, income)
    return np.cbrt(health * schooling * wealth)


class UNDPFormulaRegressor(RegressorMixin, BaseEstimator):
    """The published HDI definition behind the scikit-learn estimator API.

    It has no trained parameters: ``fit`` only records component medians, used
    to fill gaps. It is the benchmark that a learned model must beat to earn
    its complexity.
    """

    def fit(self, X: pd.DataFrame, y: Any = None) -> Self:
        self.feature_names_in_ = np.asarray(COMPONENTS, dtype=object)
        self.medians_ = {c: float(X[c].median()) for c in COMPONENTS}
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        filled = X[COMPONENTS].fillna(self.medians_)
        return np.asarray(undp_hdi(filled[LIFE], filled[EDUCATION], filled[GDP]))


def _preprocess(scale: bool) -> ColumnTransformer:
    impute = SimpleImputer(strategy="median")
    numeric = make_pipeline(impute, StandardScaler()) if scale else impute
    return ColumnTransformer(
        [
            ("num", numeric, NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ]
    )


def on_all_features(estimator: BaseEstimator, *, scale: bool = False) -> Pipeline:
    """Wrap an estimator so every fitted transform stays inside the CV fold."""
    return Pipeline([("prep", _preprocess(scale)), ("model", estimator)])


def _xgboost() -> BaseEstimator:
    # Imported lazily: xgboost is a training-only extra, absent from the serving image.
    from xgboost import XGBRegressor

    model: BaseEstimator = XGBRegressor(
        n_estimators=200, learning_rate=0.2, random_state=42, n_jobs=1
    )
    return model


@dataclass(frozen=True, slots=True)
class Candidate:
    name: str
    build: Callable[[], BaseEstimator]
    note: str


#: Order matters: the one-standard-error rule picks the *first* adequate entry.
CANDIDATES: tuple[Candidate, ...] = (
    Candidate("Mean baseline", DummyRegressor, "predicts the average"),
    Candidate("UNDP formula", UNDPFormulaRegressor, "no trained parameters"),
    Candidate(
        "Ridge",
        lambda: on_all_features(RidgeCV(np.logspace(-2, 4, 13)), scale=True),
        "all 23 features",
    ),
    Candidate(
        "Lasso",
        lambda: on_all_features(LassoCV(cv=5, random_state=42), scale=True),
        "all 23 features",
    ),
    Candidate(
        "Decision tree",
        lambda: on_all_features(DecisionTreeRegressor(random_state=42)),
        "v0.1 settings",
    ),
    Candidate(
        "Random forest",
        lambda: on_all_features(
            RandomForestRegressor(
                200, min_samples_leaf=5, max_features=0.4, n_jobs=-1, random_state=42
            )
        ),
        "200 trees",
    ),
    Candidate(
        "AdaBoost",
        lambda: on_all_features(
            AdaBoostRegressor(n_estimators=200, learning_rate=0.2, random_state=42)
        ),
        "v0.1 winner",
    ),
    Candidate(
        "Hist. gradient boosting",
        lambda: on_all_features(
            HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, random_state=42)
        ),
        "regularised",
    ),
    Candidate("XGBoost", lambda: on_all_features(_xgboost()), "v0.1 settings"),
)
