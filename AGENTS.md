# Ricky

AI-powered personal assistant for the [Pollen Robotics ReachyMini](https://pollen-robotics.com/reachy-mini/) humanoid robot.

## Tooling

The repository targets Python 3.14 and uses `uv` for packaging, `pytest` for tests, `ty` for type checking, and `ruff` for linting and formatting.

After making changes, run:

```bash
make check
```

To run a single step:

```bash
make lint
make test
```

To run a single test file or a subset of tests:

```bash
make test TESTS=tests/test_foo.py
make test TESTS="tests/test_foo.py::test_bar"
```

Always use `make test` and `make lint` to run tests and lints. Never call `uv run pytest/ruff/ty` directly.

Do not commit your changes.

## Code style
- Write modern, idiomatic Python: `list` instead of `List`, `match` statements where they read better than an `if`/`elif` chain, `pathlib` instead of `os.path`.
- Keep every import at the top of the file; never import inside a function. Break import cycles by moving code to a different module, not by deferring imports. A function-level import is acceptable when the module is optional (an extra dependency group) or heavy enough to slow startup for code paths that rarely need it.
- Do not add comments to code unless asked.
- Order each file top to bottom: public API first, private helpers below.
- Name a function after what it returns when it only computes a value (`session_path`); use a verb when it acts, has side effects, or can refuse (`open_document`, `write_atomic`).
- Do not extract helpers for trivial transformations or single expressions; inline them at the call site. Extract only when the function names a meaningful concept, hides real complexity, or can refuse.
- Keep related things together: similar items sit next to each other and every row in the block follows the same shape, so adding one more does not add cognitive load. A trailing comma forces one item per line; if ruff would still reformat only some rows of a uniform block (e.g., wrap long lines inconsistently), suppress it with `# fmt: off`.
- Get loggers from `ricky.logging`: `logger = get_logger()` at module level, never `structlog.get_logger()` directly. Pass context as keyword arguments rather than interpolating it into the message.
- Report a failure that the user notices with `failures.report(...)` and a type from `ricky.failures`. The report plays the error sound and, when `notice_for` gives one, leaves a notice for the model. A new failure type goes into the `Failure` union and into `notice_for`. 
- Do not duct-tape. If something needs refactoring, say so rather than threading a special case through the call chain to make the current task pass.

### Tests
- Helpers, fixtures and constants in tests are public. 
- Define helpers above the tests, not below: they are the vocabulary the tests are written in, so they have to be read first.
- Do not introduce helpers for trivial, single-use transformations. Inline simple expressions when they are clearer at the call site; extract a helper only when it names a meaningful domain concept or reduces substantial repeated complexity.
- Avoid mocking and monkey patching unless genuinely necessary, and justify it where used.
- Write meaningful tests that guard against real regressions. A test should fail if the behavior it covers breaks, not just exercise a code path for coverage.
- Assert everything the test claims: the whole object, not one field; the whole list, not one element.
- Use `pytest.mark.parametrize` to cover input variations.
- Structure every test as arrange / act / assert, separated by blank lines.
- Compare floats with `pytest.approx`, not `abs(a - b) < tol`. Reach for it only where the result is actually computed: values that merely travel through the code unchanged are bit-exact, so assert them with `==`, or `np.array_equal` for arrays.
- Repetition between tests is fine; do not abstract test cases away for the sake of DRY.

## New rules
- When the user corrects you, or states a preference this file does not cover, consider asking the user to introduce it as a new rule here.
