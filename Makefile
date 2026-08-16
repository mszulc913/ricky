lint:
	uv run ruff check --fix .
	uv run ruff format .
	uv run ty check

test:
	uv run pytest -v --cov=.

check: lint test

.PHONY: lint check test