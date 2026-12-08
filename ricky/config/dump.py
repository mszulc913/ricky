from collections.abc import Iterable, Mapping
from copy import deepcopy

from ricky.config.document import assign, discard, has_path, value_at, without_empty_sections
from ricky.config.options import config_options
from ricky.config.root import Config


def config_dump(
    config: Config, *, pinned_detected: frozenset[str] = frozenset()
) -> dict[str, object]:
    dump = config.model_dump(mode="json")
    for option in config_options():
        if option.read(config) == option.default and option.path not in pinned_detected:
            discard(dump, option.path)
    return without_empty_sections(dump)


def default_config_dump() -> dict[str, object]:
    dump = Config().model_dump(mode="json")
    for option in config_options():
        if option.detected:
            discard(dump, option.path)
    return dump


def merge_settings(
    document: Mapping[str, object], config: Config, paths: Iterable[str]
) -> dict[str, object]:
    values = config.model_dump(mode="json")
    merged = deepcopy(dict(document))
    for path in paths:
        assign(merged, path, value_at(values, path))
    return merged


def pinned_detected_paths(document: Mapping[str, object]) -> frozenset[str]:
    return frozenset(
        option.path
        for option in config_options()
        if option.detected and has_path(document, option.path)
    )
