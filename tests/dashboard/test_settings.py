import pytest

from ricky.config.root import Config
from ricky.dashboard.settings import config_values


@pytest.mark.parametrize(
    ("path", "settings", "shown"),
    [
        pytest.param(
            "dashboard.token", {"dashboard": {"token": "secret-token"}}, "<set>", id="set"
        ),
        pytest.param("api.key", {}, "<empty>", id="empty"),
    ],
)
def test_config_values_mask_secrets(path: str, settings: dict[str, object], shown: str) -> None:
    config = Config.model_validate(settings)

    options = {option["path"]: option for option in config_values(config)}

    assert options[path]["value"] == shown


DASHBOARD_ONLY = "the dashboard reads it only at start; edit settings.json on the robot"


def edit_fields(
    type_label: str,
    input_kind: str,
    value: object,
    *,
    optional: bool = False,
    choices: list[object] | None = None,
    read_only_reason: str | None = None,
) -> dict[str, object]:
    return {
        "type": type_label,
        "input": input_kind,
        "optional": optional,
        "choices": choices,
        "value": value,
        "read_only_reason": read_only_reason,
    }


@pytest.mark.parametrize(
    ("path", "settings", "shown"),
    [
        pytest.param(
            "log_level",
            {"log_level": "debug"},
            edit_fields("choice", "choice", "debug", choices=["debug", "info", "warning", "error"]),
            id="choice",
        ),
        pytest.param(
            "timezone",
            {"timezone": "Europe/Warsaw"},
            edit_fields("timezone", "text", "Europe/Warsaw"),
            id="timezone",
        ),
        pytest.param(
            "wake.phrases",
            {"wake": {"phrases": ["hey ricky"]}},
            edit_fields("list", "json", ["hey ricky"]),
            id="list",
        ),
        pytest.param(
            "dashboard.cert",
            {"dashboard": {"cert": "/etc/ricky.crt", "key": "/etc/ricky.key"}},
            edit_fields(
                "path?", "text", "/etc/ricky.crt", optional=True, read_only_reason=DASHBOARD_ONLY
            ),
            id="optional-path",
        ),
        pytest.param(
            "dashboard.cert",
            {},
            edit_fields("path?", "text", None, optional=True, read_only_reason=DASHBOARD_ONLY),
            id="unset-path",
        ),
        pytest.param(
            "dashboard.port",
            {"dashboard": {"port": 9443}},
            edit_fields("int", "number", 9443, read_only_reason=DASHBOARD_ONLY),
            id="int",
        ),
        pytest.param(
            "wake.threshold",
            {"wake": {"threshold": 0.4}},
            edit_fields("float", "number", 0.4),
            id="float",
        ),
        pytest.param(
            "stt.recordings.enabled",
            {"stt": {"recordings": {"enabled": True}}},
            edit_fields("bool", "choice", True, choices=[True, False]),
            id="bool",
        ),
    ],
)
def test_config_values_describe_how_each_setting_is_edited(
    path: str, settings: dict[str, object], shown: dict[str, object]
) -> None:
    config = Config.model_validate(settings)

    options = {option["path"]: option for option in config_values(config)}

    assert {key: options[path][key] for key in shown} == shown
