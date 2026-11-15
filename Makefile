lint:
	uv run ruff check --fix .
	uv run ruff format .
	uv run ty check

TESTS ?=

test:
	uv run pytest -n auto --dist worksteal $(TESTS)

check: lint test

.PHONY: lint check test