from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from flask.testing import FlaskClient

from living_standard import cli
from living_standard.data import simulate
from living_standard.web import create_app


@pytest.fixture(scope="session")
def table() -> pd.DataFrame:
    return simulate(900, seed=7)


@pytest.fixture(scope="session")
def project(tmp_path_factory: pytest.TempPathFactory, table: pd.DataFrame) -> Path:
    """A working directory in which the real `train` command has run."""
    root = tmp_path_factory.mktemp("project")
    table.to_csv(root / "data.csv", index=False)
    code = cli.main(
        [
            "train",
            f"--data={root / 'data.csv'}",
            f"--models={root / 'models'}",
            f"--metrics={root / 'metrics.json'}",
        ]
    )
    assert code == 0
    return root


@pytest.fixture
def client(project: Path) -> FlaskClient:
    return create_app(project / "models").test_client()
