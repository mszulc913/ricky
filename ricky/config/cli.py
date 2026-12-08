from typing import Literal, get_args, get_origin
from zoneinfo import ZoneInfo

from ricky.config.options import ConfigOption, config_options
from ricky.config.root import Config
from ricky.paths import settings_path


def format_settings(config: Config | None) -> str:
    entries = [(option.section or "top-level", option) for option in config_options()]
    widths: dict[str, int] = {}
    for header, option in entries:
        widths[header] = max(widths.get(header, 0), len(option.name))

    lines = [f"settings: {settings_path()}"]
    current = ""
    for header, option in entries:
        if header != current:
            current = header
            lines.append(f"\n{header}")
        lines.append(_row(option, widths[header], config))
        lines.append(f"    {_description(option)}")
    return "\n".join(lines) + "\n"


def _description(option: ConfigOption) -> str:
    if option.env_variable is None:
        return option.description
    return (
        f"{option.description} The {option.env_variable} environment variable "
        "takes precedence over the settings file."
    )


def _row(option: ConfigOption, width: int, config: Config | None) -> str:
    row = f"  {option.name:<{width}}  {_type_label(option.annotation)}"
    if option.default not in (None, "", ()):
        row += f"  default: {_value(option.default)}"
    if config is not None:
        value = option.read(config)
        if value != option.default:
            shown = "<set>" if option.secret else _value(value)
            row += f"  current: {shown}"
    return row


def _type_label(annotation: object) -> str:
    origin = get_origin(annotation)
    if origin is None:
        return annotation.__name__ if isinstance(annotation, type) else str(annotation)
    if origin is Literal:
        return " | ".join(str(arg) for arg in get_args(annotation))
    return str(annotation)


def _value(value: object) -> str:
    match value:
        case ZoneInfo():
            return value.key
        case str():
            return repr(value)
        case _:
            return str(value)
