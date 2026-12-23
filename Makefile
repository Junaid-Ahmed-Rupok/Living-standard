.PHONY: setup check test train figures serve docker

setup:            ## install everything, including dev tools
	uv sync --all-extras

check:            ## lint, format check and types
	uv run ruff check && uv run ruff format --check && uv run mypy

test:             ## tests with coverage
	uv run pytest --cov

train:            ## benchmark, select, calibrate, save
	uv run living-standard train

figures: train    ## redraw the README figures
	uv run living-standard figures

serve:            ## web app on http://localhost:5000
	uv run living-standard serve

docker:
	docker build -t living-standard . && docker run --rm -p 5000:5000 living-standard
