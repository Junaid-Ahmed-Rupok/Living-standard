"""Why does every model stop at the same score? Four checks that answer it."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold, cross_val_score, learning_curve

from living_standard.models import CANDIDATES, undp_hdi
from living_standard.schema import (
    CITY,
    COMPONENTS,
    CONTEXT,
    EDUCATION,
    FEATURE_NAMES,
    GDP,
    LIFE,
    NUMERIC,
    TARGET,
)
from living_standard.training import SEED

LEARNING_CURVE_MODELS = ("UNDP formula", "Ridge", "Hist. gradient boosting")


def _folds() -> KFold:
    return KFold(5, shuffle=True, random_state=SEED)


def _booster() -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        max_iter=80, learning_rate=0.06, categorical_features="from_dtype", random_state=SEED
    )


def _typed(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    X = df[columns].copy()
    for column in X.columns.difference(NUMERIC):
        X[column] = X[column].astype("category")
    return X


def noise_model(df: pd.DataFrame) -> dict[str, Any]:
    """Describe what is left of HDI after subtracting the UNDP formula."""
    formula = undp_hdi(df[LIFE], df[EDUCATION], df[GDP])
    residual = df[TARGET] - formula
    slope, intercept = np.polyfit(formula, df[TARGET], 1)
    by_city = residual.groupby(df[CITY]).std()
    leftover = cross_val_score(_booster(), _typed(df, FEATURE_NAMES), residual, cv=_folds())
    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "sigma": float(residual.std()),
        "skew": float(stats.skew(residual)),
        "excess_kurtosis": float(stats.kurtosis(residual)),
        "normality_p": float(stats.normaltest(residual).pvalue),
        "sigma_by_city": {str(k): float(v) for k, v in by_city.items()},
        "r2_learnable_from_all_features": float(leftover.mean()),
        "r2_ceiling": float(1 - residual.var() / df[TARGET].var()),
    }


def ablation(df: pd.DataFrame) -> dict[str, float]:
    """Boosted-tree R² with the HDI components, the context columns, and both."""
    groups = {"components": COMPONENTS, "context": CONTEXT, "all": FEATURE_NAMES}
    return {
        name: float(cross_val_score(_booster(), _typed(df, cols), df[TARGET], cv=_folds()).mean())
        for name, cols in groups.items()
    }


def confounding(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Pooled correlation with HDI against the same correlation within cities."""
    centred = df[[*NUMERIC, TARGET]] - df.groupby(CITY)[[*NUMERIC, TARGET]].transform("mean")
    rows = []
    for name in NUMERIC:
        constant = centred[name].std() < 1e-9
        rows.append(
            {
                "feature": name,
                "pooled": float(df[name].corr(df[TARGET])),
                "within_city": None if constant else float(centred[name].corr(centred[TARGET])),
            }
        )
    return sorted(rows, key=lambda r: r["pooled"], reverse=True)


def learning_curves(df: pd.DataFrame) -> dict[str, dict[str, list[float]]]:
    curves: dict[str, dict[str, list[float]]] = {}
    for candidate in CANDIDATES:
        if candidate.name not in LEARNING_CURVE_MODELS:
            continue
        sizes, _, scores = learning_curve(
            candidate.build(),
            df[FEATURE_NAMES],
            df[TARGET],
            cv=_folds(),
            train_sizes=np.geomspace(0.02, 1, 8),
            scoring="r2",
        )
        curves[candidate.name] = {
            "n": [float(s) for s in sizes],
            "r2": [float(s) for s in scores.mean(axis=1)],
        }
    return curves


def diagnose(df: pd.DataFrame) -> dict[str, Any]:
    return {
        "noise": noise_model(df),
        "ablation": ablation(df),
        "confounding": confounding(df),
        "learning_curves": learning_curves(df),
        "city_mean_hdi": {str(k): float(v) for k, v in df.groupby(CITY)[TARGET].mean().items()},
    }
