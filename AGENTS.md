# Ricky

AI-powered personal assistant for the [Pollen Robotics ReachyMini](https://pollen-robotics.com/reachy-mini/) humanoid robot.

## Tooling

The repository targets Python 3.13 and uses `uv` for packaging, `pytest` for tests, `ty` for type checking, and `ruff` for linting and formatting.

After making changes, run:

```bash
make check
```

To run a single step:

```bash
make lint
make test
```
Use the commands above instead of `uv run pytest/ruff/ty`

Do not commit your changes.

## Code style

- Write modern, idiomatic Python: `list` instead of `List`, `match` statements where they read better than an `if`/`elif` chain, `pathlib` instead of `os.path`.
- Annotate function signatures, but not variables, unless the annotation improves readability.
- Do not write docstrings or comments that restate the code. Comment only what the code cannot say itself: a hidden constraint, a non-obvious invariant, or a workaround for a specific bug.
- Order each file top to bottom: public API first, private helpers below.
- Get loggers from `ricky.logging`: `logger = get_logger()` at module level, never `structlog.get_logger()` directly. Pass context as keyword arguments rather than interpolating it into the message.
- Do not duct-tape. If something needs refactoring, say so rather than threading a special case through the call chain to make the current task pass.

### Tests
- Helpers, fixtures and constants in tests are public. 
- Define helpers above the tests, not below: they are the vocabulary the tests are written in, so they have to be read first.
- Avoid mocking and monkey patching unless genuinely necessary, and justify it where used.
- Write meaningful tests that guard against real regressions. A test should fail if the behavior it covers breaks, not just exercise a code path for coverage.
- Use `pytest.mark.parametrize` to cover input variations.
- Structure every test as arrange / act / assert, separated by blank lines.
- Compare floats with `pytest.approx`, not `abs(a - b) < tol`
- Repetition between tests is fine; do not abstract test cases away for the sake of DRY.
- Keep parametrize cases formatted uniformly: every case row follows the same shape, even if some would fit on one line. If ruff would reformat only some rows (e.g., wrap long lines inconsistently), suppress it with `# fmt: off` so all cases share the same pattern.
