lint:
	uv run ruff check --fix .
	uv run ruff format .
	uv run ty check

TESTS ?=

test:
	uv run pytest -v --cov=. $(TESTS)

check: lint test

.PHONY: lint check test