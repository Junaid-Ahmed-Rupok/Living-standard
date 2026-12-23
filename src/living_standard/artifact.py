"""Persist and load the deployable model bundle.

``model.joblib`` holds the estimator. ``metadata.json`` holds everything the
service needs to describe it, plus the SHA-256 that is checked *before*
unpickling, so a swapped or truncated file is refused instead of executed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn

from living_standard import __version__
from living_standard.data import sha256
from living_standard.models import sub_indices
from living_standard.schema import EDUCATION, GDP, LIFE, SPECS, Numeric, tier

MODEL_FILE = "model.joblib"
METADATA_FILE = "metadata.json"


class ArtifactError(RuntimeError):
    """The model bundle is missing, corrupt or does not match its metadata."""


class InputError(ValueError):
    """A prediction request is invalid. ``errors`` maps field name to reason."""

    def __init__(self, errors: dict[str, str]) -> None:
        super().__init__("; ".join(f"{k}: {v}" for k, v in errors.items()))
        self.errors = errors


@dataclass(frozen=True, slots=True)
class Bundle:
    model: Any
    metadata: dict[str, Any]

    @property
    def features(self) -> list[dict[str, Any]]:
        features: list[dict[str, Any]] = self.metadata["features"]
        return features

    def parse(self, payload: Any) -> dict[str, float | str]:
        """Validate a raw request, reporting every bad field at once."""
        if not isinstance(payload, dict):
            raise InputError({"body": "expected a JSON object"})
        names = [f["name"] for f in self.features]
        errors = {str(k): "unknown field" for k in payload if k not in names}
        clean: dict[str, float | str] = {}
        for name in names:
            spec, value = SPECS[name], payload.get(name)
            if value is None or value == "":
                errors[name] = "required"
            elif isinstance(spec, Numeric):
                try:
                    number = float("nan") if isinstance(value, bool) else float(value)
                except (TypeError, ValueError):
                    number = float("nan")
                if not spec.low <= number <= spec.high:
                    errors[name] = f"must be a number from {spec.low:g} to {spec.high:g}"
                clean[name] = number
            elif value not in spec.levels:
                errors[name] = f"must be one of {', '.join(spec.levels)}"
            else:
                clean[name] = str(value)
        if errors:
            raise InputError(errors)
        return clean

    def predict(self, payload: Any) -> dict[str, Any]:
        row = self.parse(payload)
        hdi = float(np.clip(self.model.predict(pd.DataFrame([row]))[0], 0, 1))
        width = self.metadata["interval"]["half_width"]
        outside = [
            f["name"]
            for f in self.features
            if "observed" in f and not f["observed"][0] <= row[f["name"]] <= f["observed"][1]
        ]
        result: dict[str, Any] = {
            "hdi": round(hdi, 4),
            "interval": [round(max(0.0, hdi - width), 4), round(min(1.0, hdi + width), 4)],
            "confidence": 1 - self.metadata["interval"]["alpha"],
            "tier": tier(hdi),
            "extrapolating": outside,
        }
        if {LIFE, EDUCATION, GDP} <= row.keys():
            health, education, income = sub_indices(row[LIFE], row[EDUCATION], row[GDP])
            result["dimensions"] = {
                "health": round(float(health), 4),
                "education": round(float(education), 4),
                "income": round(float(income), 4),
            }
        return result


def describe_features(model: Any, X: pd.DataFrame) -> list[dict[str, Any]]:
    """Form and API description of each input: bounds, observed range, default."""
    described: list[dict[str, Any]] = []
    for name in getattr(model, "feature_names_in_", X.columns):
        spec = SPECS[str(name)]
        if isinstance(spec, Numeric):
            col = X[spec.name]
            described.append(
                {
                    "name": spec.name,
                    "type": "number",
                    "bounds": [spec.low, spec.high],
                    "observed": [float(col.min()), float(col.max())],
                    "default": spec.snap(float(col.median())),
                    "step": spec.step,
                }
            )
        else:
            described.append(
                {
                    "name": spec.name,
                    "type": "choice",
                    "options": list(spec.levels),
                    "default": str(X[spec.name].mode()[0]),
                }
            )
    return described


def save(directory: Path, model: Any, metadata: dict[str, Any]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, directory / MODEL_FILE)
    stamped = {
        "version": __version__,
        "sklearn": sklearn.__version__,
        "sha256": sha256(directory / MODEL_FILE),
        **metadata,
    }
    text = json.dumps(stamped, indent=2, ensure_ascii=False)
    (directory / METADATA_FILE).write_text(text + "\n", encoding="utf-8")


def load(directory: Path) -> Bundle:
    model_path, metadata_path = directory / MODEL_FILE, directory / METADATA_FILE
    if not (model_path.exists() and metadata_path.exists()):
        raise ArtifactError(f"no model bundle in {directory}; run `living-standard train`")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if sha256(model_path) != metadata["sha256"]:
        raise ArtifactError(f"{model_path} does not match the checksum in {METADATA_FILE}")
    return Bundle(joblib.load(model_path), metadata)
