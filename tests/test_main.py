import sys

import pytest

from ricky.main import _parse_args


@pytest.mark.parametrize(
    ("argv", "command", "text"),
    [
        ([], "reachy", False),
        (["reachy"], "reachy", False),
        (["local"], "local", False),
        (["local", "--text"], "local", True),
    ],
)
def test_parse_args(argv: list[str], command: str, text: bool) -> None:
    sys.argv = ["ricky", *argv]

    args = _parse_args()

    assert args.command == command
    assert args.text == text
