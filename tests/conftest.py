import os
from pathlib import Path

import pytest


# Config reads RICKY_ variables and the nearest .env at or above the working
# directory; without this a developer's own setup would decide what tests run under.
@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for name in list(os.environ):
        if name.startswith("RICKY_"):
            monkeypatch.delenv(name)
    monkeypatch.chdir(tmp_path)
