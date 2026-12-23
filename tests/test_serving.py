import json
import shutil
from pathlib import Path

import pytest
from flask.testing import FlaskClient

from living_standard import artifact, cli
from living_standard.schema import EDUCATION, GDP, LIFE

DHAKA = {LIFE: 73.0, EDUCATION: 0.84, GDP: 3900}
URL = "/api/v1/predict"


def test_page_lists_every_model_input(client: FlaskClient) -> None:
    page = client.get("/")
    assert page.status_code == 200
    assert all(name in page.text for name in DHAKA)
    assert "default-src 'self'" in page.headers["Content-Security-Policy"]


def test_health_and_model_description(client: FlaskClient) -> None:
    assert client.get("/healthz").json["status"] == "ok"
    assert client.get("/api/v1/model").json["model"] == "UNDP formula"


def test_prediction_has_an_interval_tier_and_breakdown(client: FlaskClient) -> None:
    body = client.post(URL, json=DHAKA).json
    low, high = body["interval"]
    assert low < body["hdi"] < high
    assert body["tier"] == "High"
    assert set(body["dimensions"]) == {"health", "education", "income"}
    assert body["extrapolating"] == []


def test_prediction_is_not_changed_by_field_order(client: FlaskClient) -> None:
    backwards = dict(reversed(DHAKA.items()))
    assert client.post(URL, json=backwards).json == client.post(URL, json=DHAKA).json


def test_extrapolation_is_flagged(client: FlaskClient) -> None:
    assert client.post(URL, json={**DHAKA, GDP: 60_000}).json["extrapolating"] == [GDP]


@pytest.mark.parametrize("value", ["", None, "abc", "nan", "inf", -5, True, [1], 1e9])
def test_bad_values_are_named_not_crashed_on(client: FlaskClient, value: object) -> None:
    response = client.post(URL, json={**DHAKA, GDP: value})
    assert response.status_code == 422
    assert list(response.json["fields"]) == [GDP]


def test_all_bad_fields_are_reported_together(client: FlaskClient) -> None:
    response = client.post(URL, json={LIFE: 500, "Mood": 1})
    assert set(response.json["fields"]) == {LIFE, EDUCATION, GDP, "Mood"}


def test_malformed_requests_get_json_errors(client: FlaskClient) -> None:
    assert client.post(URL, data="{", content_type="application/json").status_code == 400
    assert client.post(URL, json=[1, 2]).status_code == 422
    assert client.get("/nope").json["error"]
    assert client.post(URL, data=b"x" * 20_000, content_type="application/json").status_code == 413


def test_tampered_model_is_refused_before_unpickling(project: Path, tmp_path: Path) -> None:
    shutil.copytree(project / "models", tmp_path / "models")
    with (tmp_path / "models" / artifact.MODEL_FILE).open("ab") as file:
        file.write(b"tampered")
    with pytest.raises(artifact.ArtifactError, match="checksum"):
        artifact.load(tmp_path / "models")


def test_committed_model_loads_and_predicts() -> None:
    bundle = artifact.load(Path(__file__).parents[1] / "models")
    assert 0.6 < bundle.predict(DHAKA)["hdi"] < 0.8


def test_cli_predict(project: Path, capsys: pytest.CaptureFixture[str]) -> None:
    args = [
        "--life",
        "73",
        "--education",
        "0.84",
        "--gdp",
        "3900",
        "--models",
        str(project / "models"),
    ]
    assert cli.main(["predict", *args]) == 0
    assert json.loads(capsys.readouterr().out)["tier"] == "High"


def test_cli_explains_failures_without_a_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["train", "--data", str(tmp_path / "none.csv")]) == 1
    assert "not found" in capsys.readouterr().err


def test_cli_simulate(tmp_path: Path) -> None:
    out = tmp_path / "sim" / "rows.csv"
    assert cli.main(["simulate", "--rows", "10", "--out", str(out)]) == 0
    assert len(out.read_text().splitlines()) == 11
