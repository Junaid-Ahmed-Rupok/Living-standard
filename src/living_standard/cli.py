"""Command line: ``living-standard {train,figures,predict,serve,simulate}``."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from living_standard import artifact, data
from living_standard.schema import CITY, COMPONENTS, EDUCATION, GDP, LIFE, NUMERIC_SPECS

DATA = Path("data/Living_Standard.csv")
MODELS = Path("models")
METRICS = Path("reports/metrics.json")
IMAGES = Path("docs/images")


def _train(args: argparse.Namespace) -> None:
    from living_standard.diagnostics import diagnose
    from living_standard.training import train

    df = data.load(args.data)
    result = train(df)
    X_train = data.split(df, result.metrics["seed"])[0]
    presets = {
        str(city): {c: NUMERIC_SPECS[c].snap(float(rows[c].median())) for c in COMPONENTS}
        for city, rows in df.groupby(CITY)
    }
    artifact.save(
        args.models,
        result.model,
        {
            "model": result.metrics["selected"],
            "data_sha256": data.sha256(args.data),
            "interval": result.metrics["interval"],
            "test": {k: result.metrics["test"][k] for k in ("n", "r2", "mae", "coverage")},
            "features": artifact.describe_features(result.model, X_train),
            "city_presets": presets,
        },
    )
    report = {**result.metrics, "diagnostics": diagnose(df)}
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    args.metrics.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    test = result.metrics["test"]
    print(
        f"{result.metrics['selected']}: held-out R² {test['r2']:.3f}, "
        f"MAE {test['mae']:.4f}, 90% interval coverage {test['coverage']:.1%}"
    )


def _figures(args: argparse.Namespace) -> None:
    from living_standard.plots import render_all

    metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
    for path in render_all(data.load(args.data), metrics, args.out):
        print(path)


def _predict(args: argparse.Namespace) -> None:
    payload = {LIFE: args.life, EDUCATION: args.education, GDP: args.gdp}
    print(json.dumps(artifact.load(args.models).predict(payload), indent=2))


def _serve(args: argparse.Namespace) -> None:
    from living_standard.web import create_app

    create_app(args.models).run(host=args.host, port=args.port)


def _simulate(args: argparse.Namespace) -> None:
    args.out.parent.mkdir(parents=True, exist_ok=True)
    data.simulate(args.rows, args.seed).to_csv(args.out, index=False)
    print(f"wrote {args.rows} simulated rows to {args.out}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="living-standard", description=__doc__)
    commands = parser.add_subparsers(required=True, metavar="command")

    p = commands.add_parser("train", help="benchmark, select, calibrate and save a model")
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--models", type=Path, default=MODELS)
    p.add_argument("--metrics", type=Path, default=METRICS)
    p.set_defaults(run=_train)

    p = commands.add_parser("figures", help="redraw every README figure")
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--metrics", type=Path, default=METRICS)
    p.add_argument("--out", type=Path, default=IMAGES)
    p.set_defaults(run=_figures)

    p = commands.add_parser("predict", help="score one place from the command line")
    p.add_argument("--life", type=float, required=True, help="life expectancy in years")
    p.add_argument("--education", type=float, required=True, help="education index, 0-1")
    p.add_argument("--gdp", type=float, required=True, help="GDP per capita in USD")
    p.add_argument("--models", type=Path, default=MODELS)
    p.set_defaults(run=_predict)

    p = commands.add_parser("serve", help="run the web app locally")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5000)
    p.add_argument("--models", type=Path, default=MODELS)
    p.set_defaults(run=_serve)

    p = commands.add_parser("simulate", help="write a schema-valid synthetic table")
    p.add_argument("--rows", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("data/simulated.csv"))
    p.set_defaults(run=_simulate)
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = build_parser().parse_args(argv)
    try:
        args.run(args)
    except (data.DataError, artifact.ArtifactError, artifact.InputError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
