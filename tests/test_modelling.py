import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from living_standard import conformal, data
from living_standard.models import CANDIDATES, UNDPFormulaRegressor, undp_hdi
from living_standard.schema import COMPONENTS, EDUCATION, FEATURE_NAMES, GDP, LIFE, TARGET, tier
from living_standard.training import select


def test_formula_is_one_at_the_upper_goalposts_and_zero_at_the_lower() -> None:
    assert undp_hdi(85, 1, 75_000) == pytest.approx(1)
    assert undp_hdi(20, 0.5, 5_000) == pytest.approx(0)


def test_formula_matches_a_hand_calculation() -> None:
    # health = 45.5/65 = 0.7, education = 0.6, income = ln(30)/ln(750) = 0.51377
    assert undp_hdi(65.5, 0.6, 3_000) == pytest.approx((0.7 * 0.6 * 0.51377) ** (1 / 3), abs=1e-5)


def test_formula_regressor_fills_gaps_with_training_medians(table: pd.DataFrame) -> None:
    model = UNDPFormulaRegressor().fit(table)
    row = table[COMPONENTS].head(1).copy()
    row[GDP] = np.nan
    expected = undp_hdi(row[LIFE], row[EDUCATION], table[GDP].median())
    assert model.predict(row) == pytest.approx(expected.to_numpy())


@pytest.mark.parametrize("candidate", CANDIDATES, ids=lambda c: c.name)
def test_every_candidate_survives_gaps_and_unseen_cities(candidate, table: pd.DataFrame) -> None:
    X = table[FEATURE_NAMES].head(200).copy()
    X.loc[:20, GDP] = np.nan
    model = candidate.build().fit(
        X[X["City"] != "Dhaka"], table.loc[X.index][TARGET][X["City"] != "Dhaka"]
    )
    assert np.isfinite(model.predict(X)).all()


def test_selection_prefers_the_simplest_model_within_one_standard_error() -> None:
    rows = [
        {"name": "weak", "r2": 0.10, "r2_se": 0.01},
        {"name": "simple", "r2": 0.495, "r2_se": 0.01},
        {"name": "complex", "r2": 0.50, "r2_se": 0.01},
    ]
    assert select(rows) == "simple"
    rows[1]["r2"] = 0.48
    assert select(rows) == "complex"


def test_conformal_interval_covers_fresh_data_at_the_promised_rate() -> None:
    rng = np.random.default_rng(0)
    width = conformal.half_width(rng.standard_t(4, 20_000), alpha=0.1)
    fresh = rng.standard_t(4, 20_000)
    assert conformal.coverage(fresh, np.zeros_like(fresh), width) == pytest.approx(0.9, abs=0.01)


def test_conformal_refuses_impossible_requests() -> None:
    with pytest.raises(ValueError, match="too few"):
        conformal.half_width(np.ones(5), alpha=0.01)
    with pytest.raises(ValueError, match="between 0 and 1"):
        conformal.half_width(np.ones(5), alpha=1.5)


@pytest.mark.parametrize(
    ("hdi", "label"), [(0.3, "Low"), (0.55, "Medium"), (0.7, "High"), (0.8, "Very high")]
)
def test_tier_boundaries(hdi: float, label: str) -> None:
    assert tier(hdi) == label


def test_training_report_recovers_the_known_generating_process(project: Path) -> None:
    """The simulator uses the formula plus noise of 0.038; the pipeline must find both."""
    report = json.loads((project / "metrics.json").read_text())
    noise = report["diagnostics"]["noise"]
    assert report["selected"] == "UNDP formula"
    assert noise["sigma"] == pytest.approx(0.038, abs=0.003)
    assert noise["r2_learnable_from_all_features"] < 0.02
    assert (
        report["diagnostics"]["ablation"]["components"]
        > report["diagnostics"]["ablation"]["context"]
    )


def test_figures_render_in_both_themes(project: Path, tmp_path: Path) -> None:
    from living_standard.plots import FIGURES, render_all

    metrics = json.loads((project / "metrics.json").read_text())
    written = list(render_all(data.load(project / "data.csv"), metrics, tmp_path))
    assert len(written) == 2 * len(FIGURES)
    assert all(path.stat().st_size > 10_000 for path in written)
