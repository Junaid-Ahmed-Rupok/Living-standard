"""Loading, validating, splitting and simulating the living-standard table."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from living_standard.schema import (
    CITIES,
    CITY,
    EDUCATION,
    FEATURE_NAMES,
    FEATURES,
    GDP,
    LIFE,
    TARGET,
    Numeric,
)


class DataError(ValueError):
    """The input table breaks the data contract."""


def validate(df: pd.DataFrame) -> pd.DataFrame:
    """Check ``df`` against the schema and return only the contracted columns.

    Missing feature values are allowed (models impute them inside each CV fold,
    so nothing leaks); missing targets, unknown categories and impossible values
    are not. All problems are reported together.
    """
    missing = [c for c in [*FEATURE_NAMES, TARGET] if c not in df.columns]
    if missing:
        raise DataError(f"missing columns: {missing}")

    problems: list[str] = []
    for spec in FEATURES:
        col = df[spec.name].dropna()
        if isinstance(spec, Numeric):
            if not pd.api.types.is_numeric_dtype(col):
                problems.append(f"{spec.name}: expected numbers, got {col.dtype}")
            elif not col.between(spec.low, spec.high).all():
                problems.append(f"{spec.name}: values outside [{spec.low}, {spec.high}]")
        elif unknown := sorted(set(col) - set(spec.levels), key=str):
            problems.append(f"{spec.name}: unknown categories {unknown}")

    target = df[TARGET]
    if target.isna().any():
        problems.append(f"{TARGET}: has missing values")
    elif not target.between(0, 1).all():
        problems.append(f"{TARGET}: values outside [0, 1]")
    if problems:
        raise DataError("; ".join(problems))

    return df[[*FEATURE_NAMES, TARGET]].drop_duplicates().reset_index(drop=True)


def load(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise DataError(f"{path} not found; see data/README.md")
    return validate(pd.read_csv(path))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def split(df: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """80/20 split. The test part is touched exactly once, after model selection."""
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURE_NAMES], df[TARGET], test_size=0.2, random_state=seed
    )
    return X_train, X_test, y_train, y_test


def simulate(n: int, seed: int = 0, noise: float = 0.038) -> pd.DataFrame:
    """Generate a schema-valid stand-in table for tests, CI and demos.

    HDI is the UNDP formula plus Gaussian noise. Context columns are pure noise.
    This is **not** the project's dataset and no reported result comes from it.
    """
    from living_standard.models import undp_hdi

    rng = np.random.default_rng(seed)
    columns: dict[str, np.ndarray] = {}
    for spec in FEATURES:
        if isinstance(spec, Numeric):
            span = spec.high - spec.low
            columns[spec.name] = rng.uniform(spec.low + 0.2 * span, spec.low + 0.8 * span, n)
        else:
            columns[spec.name] = rng.choice(spec.levels, n)

    rank = pd.Series(columns[CITY]).map({c: i for i, c in enumerate(CITIES)}).to_numpy()
    columns[LIFE] = np.clip(rng.normal(70 + rank * 0.4, 1.5), 60, 80)
    columns[EDUCATION] = np.clip(rng.normal(0.70 + rank * 0.015, 0.07), 0.4, 0.98)
    columns[GDP] = np.clip(rng.normal(2600 + rank * 150, 700), 800, 9000)

    df = pd.DataFrame(columns)
    hdi = undp_hdi(df[LIFE], df[EDUCATION], df[GDP]) + rng.normal(0, noise, n)
    df[TARGET] = np.clip(hdi, 0, 1).round(3)
    return df
