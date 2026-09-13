import sys

import pytest

from ricky.main import _parse_args


@pytest.mark.parametrize(
    ("argv", "command", "text", "debug"),
    [
        ([], "reachy", False, False),
        (["reachy"], "reachy", False, False),
        (["local"], "local", False, False),
        (["local", "--text"], "local", True, False),
        (["--debug"], "reachy", False, True),
        (["--debug", "reachy"], "reachy", False, True),
        (["--debug", "local", "--text"], "local", True, True),
    ],
)
def test_parse_args(argv: list[str], command: str, text: bool, debug: bool) -> None:
    sys.argv = ["ricky", *argv]

    args = _parse_args()

    assert args.command == command
    assert args.text == text
    assert args.debug == debug
