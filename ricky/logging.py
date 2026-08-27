import dataclasses
import enum
import logging
from typing import Any

import structlog
from structlog.typing import EventDict, WrappedLogger


def get_logger() -> structlog.BoundLogger:
    return structlog.get_logger()


def setup_logging(level: int | str = logging.INFO) -> None:
    if isinstance(level, str):
        level = logging.getLevelNamesMapping()[level.upper()]

    shared_processors = [
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="%Y-%m-%d %H:%M:%S"),
        _decompose_dataclasses,
        _flatten_dicts,
    ]

    structlog.configure(
        processors=[
            *shared_processors,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    formatter = structlog.stdlib.ProcessorFormatter(
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            structlog.dev.ConsoleRenderer(),
        ],
        foreign_pre_chain=shared_processors,
    )

    handler = logging.StreamHandler()
    handler.setFormatter(formatter)

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level)

    logging.getLogger("websockets").setLevel(logging.WARNING)
    logging.getLogger("reachy_mini.media.audio_control_utils").setLevel(logging.WARNING)


def get_uvicorn_log_config(log_level: str) -> dict:
    level = log_level.upper()
    return {
        "version": 1,
        "disable_existing_loggers": False,
        "handlers": {},
        "loggers": {
            "uvicorn": {"handlers": [], "propagate": True, "level": level},
            "uvicorn.error": {"handlers": [], "propagate": True, "level": level},
            "uvicorn.access": {"handlers": [], "propagate": True, "level": level},
        },
    }


def _convert(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: _convert(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, enum.Enum):
        return obj.value
    return obj


def _decompose_dataclasses(
    _logger: WrappedLogger, _method: str, event_dict: EventDict
) -> EventDict:
    for key, value in list(event_dict.items()):
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            event_dict[key] = _convert(value)
    return event_dict


def _flatten_dicts(
    _logger: WrappedLogger, _method: str, event_dict: EventDict, *, sep: str = "."
) -> EventDict:
    def flatten(target: dict[str, Any], prefix: str, d: dict[str, Any]) -> None:
        for k, v in d.items():
            full = f"{prefix}{sep}{k}"
            if isinstance(v, dict):
                flatten(target, full, v)
            else:
                target[full] = v

    flat = {}
    for key, value in event_dict.items():
        if isinstance(value, dict):
            flatten(flat, key, value)
        else:
            flat[key] = value
    return flat
