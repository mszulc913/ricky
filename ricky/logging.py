import dataclasses
import enum
import logging
from io import TextIOWrapper
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

import structlog
from opentelemetry.trace import format_span_id, format_trace_id, get_current_span
from structlog.typing import EventDict, WrappedLogger

from ricky.paths import LOG_BACKUPS, log_path

LOG_MAX_BYTES = 1_000_000


def get_logger() -> structlog.BoundLogger:
    return structlog.get_logger()


def setup_logging(level: int | str = logging.INFO, *, service: str | None = None) -> None:
    if isinstance(level, str):
        level = logging.getLevelNamesMapping()[level.upper()]

    structlog.configure(
        processors=[
            structlog.stdlib.filter_by_level,
            _decompose_dataclasses,
            _flatten_dicts,
            structlog.stdlib.render_to_log_kwargs,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
    )

    root = logging.getLogger()
    root.handlers.clear()
    console = logging.StreamHandler()
    console.setFormatter(_console_formatter())
    root.addHandler(console)
    root.setLevel(level)
    if service is not None:
        _add_file_handler(root, service)

    logging.getLogger("websockets").setLevel(logging.WARNING)
    logging.getLogger("reachy_mini.media.audio_control_utils").setLevel(logging.WARNING)
    logging.getLogger("primp").setLevel(logging.WARNING)
    logging.getLogger("ddgs").setLevel(logging.WARNING)


def _add_file_handler(root: logging.Logger, service: str) -> None:
    path = log_path(service)
    try:
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        path.parent.chmod(0o700)
        handler: logging.Handler = _PrivateRotatingFileHandler(
            path,
            maxBytes=LOG_MAX_BYTES,
            backupCount=LOG_BACKUPS,
            encoding="utf-8",
        )
        handler.setFormatter(_file_formatter())
    except OSError as error:
        get_logger().warning("log file is unavailable", service=service, error=str(error))
        return
    root.addHandler(handler)


class _PrivateRotatingFileHandler(RotatingFileHandler):
    def _open(self) -> TextIOWrapper:
        stream = super()._open()
        Path(self.baseFilename).chmod(0o600)
        return stream


def _console_formatter() -> structlog.stdlib.ProcessorFormatter:
    return structlog.stdlib.ProcessorFormatter(
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            structlog.dev.ConsoleRenderer(exception_formatter=structlog.dev.plain_traceback),
        ],
        foreign_pre_chain=_pre_chain(structlog.processors.TimeStamper(fmt="%Y-%m-%d %H:%M:%S")),
    )


def _file_formatter() -> structlog.stdlib.ProcessorFormatter:
    return structlog.stdlib.ProcessorFormatter(
        processors=[
            structlog.processors.format_exc_info,
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            structlog.processors.JSONRenderer(),
        ],
        foreign_pre_chain=_pre_chain(structlog.processors.TimeStamper(fmt="iso", utc=True)),
    )


def _pre_chain(timestamp: structlog.processors.TimeStamper) -> list[Any]:
    return [
        structlog.stdlib.ExtraAdder(),
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        timestamp,
        _add_trace_context,
    ]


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


def _add_trace_context(_logger: WrappedLogger, _method: str, event_dict: EventDict) -> EventDict:
    span_context = get_current_span().get_span_context()
    if span_context.is_valid:
        event_dict["trace_id"] = format_trace_id(span_context.trace_id)
        event_dict["span_id"] = format_span_id(span_context.span_id)
    return event_dict
