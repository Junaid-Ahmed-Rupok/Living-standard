import numpy as np
import pandas as pd
import pytest

from living_standard import data
from living_standard.schema import CITY, EDUCATION, FEATURE_NAMES, GDP, TARGET


def test_simulated_table_meets_the_contract(table: pd.DataFrame) -> None:
    assert list(data.validate(table).columns) == [*FEATURE_NAMES, TARGET]


def test_missing_features_are_allowed_but_missing_targets_are_not(table: pd.DataFrame) -> None:
    gaps = table.copy()
    gaps.loc[0, GDP] = np.nan
    assert data.validate(gaps)[GDP].isna().sum() == 1
    gaps.loc[0, TARGET] = np.nan
    with pytest.raises(data.DataError, match="missing values"):
        data.validate(gaps)


def test_every_problem_is_reported_at_once(table: pd.DataFrame) -> None:
    bad = table.copy()
    bad.loc[0, CITY] = "Atlantis"
    bad.loc[1, EDUCATION] = 7
    with pytest.raises(data.DataError) as error:
        data.validate(bad)
    assert "Atlantis" in str(error.value)
    assert EDUCATION in str(error.value)


def test_missing_column_and_text_in_numbers(table: pd.DataFrame) -> None:
    with pytest.raises(data.DataError, match="missing columns"):
        data.validate(table.drop(columns=GDP))
    with pytest.raises(data.DataError, match="expected numbers"):
        data.validate(table.assign(**{GDP: "a lot"}))


def test_duplicates_are_dropped_so_they_cannot_straddle_the_split(table: pd.DataFrame) -> None:
    doubled = pd.concat([table, table])
    assert len(data.validate(doubled)) == len(table)


def test_split_is_reproducible_and_disjoint(table: pd.DataFrame) -> None:
    first, second = data.split(table, 1), data.split(table, 1)
    pd.testing.assert_frame_equal(first[0], second[0])
    assert not set(first[0].index) & set(first[1].index)
