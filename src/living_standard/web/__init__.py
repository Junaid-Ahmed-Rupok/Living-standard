"""Flask application factory: one page and a small JSON API."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from flask import Flask, Response, jsonify, render_template, request
from werkzeug.exceptions import HTTPException

from living_standard import artifact


def create_app(models: Path | str | None = None) -> Flask:
    """Build the app. The bundle is loaded once, so a bad artifact fails at startup."""
    bundle = artifact.load(Path(models or os.environ.get("MODEL_DIR", "models")))
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024
    app.json.sort_keys = False  # type: ignore[attr-defined]

    @app.get("/")
    def home() -> str:
        return render_template("index.html", meta=bundle.metadata)

    @app.get("/healthz")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": bundle.metadata["version"]}

    @app.get("/api/v1/model")
    def describe() -> dict[str, Any]:
        return bundle.metadata

    @app.post("/api/v1/predict")
    def predict() -> dict[str, Any]:
        return bundle.predict(request.get_json())

    @app.errorhandler(artifact.InputError)
    def invalid(error: artifact.InputError) -> tuple[Response, int]:
        return jsonify(error="invalid input", fields=error.errors), 422

    @app.errorhandler(HTTPException)
    def http_error(error: HTTPException) -> tuple[Response, int]:
        return jsonify(error=error.description), error.code or 500

    @app.after_request
    def harden(response: Response) -> Response:
        response.headers["Content-Security-Policy"] = "default-src 'self'; frame-ancestors 'none'"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    return app
