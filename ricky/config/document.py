from collections.abc import Mapping, Sequence

from ricky.config.errors import ConfigError


def value_at(document: Mapping[str, object], path: str) -> object:
    *sections, name = path.split(".")
    node: Mapping[str, object] = document
    for section in sections:
        child = node.get(section)
        if not isinstance(child, Mapping):
            raise KeyError(path)
        node = child
    return node[name]


def has_path(document: Mapping[str, object], path: str) -> bool:
    try:
        value_at(document, path)
    except KeyError:
        return False
    return True


def setting_paths(document: Mapping[str, object], prefix: str = "") -> list[str]:
    paths: list[str] = []
    for name, value in document.items():
        path = f"{prefix}{name}"
        if isinstance(value, Mapping):
            paths.extend(setting_paths(value, f"{path}."))
        else:
            paths.append(path)
    return paths


def without_empty_sections(document: dict[str, object]) -> dict[str, object]:
    pruned = {
        key: without_empty_sections(value) if isinstance(value, dict) else value
        for key, value in document.items()
    }
    return {key: value for key, value in pruned.items() if value != {}}


def assign(document: dict[str, object], path: str, value: object) -> None:
    *sections, name = path.split(".")
    _ensure_section(document, sections, path)[name] = value


def discard(document: dict[str, object], path: str) -> None:
    *sections, name = path.split(".")
    _ensure_section(document, sections, path).pop(name, None)


def _ensure_section(
    document: dict[str, object], sections: Sequence[str], path: str
) -> dict[str, object]:
    for section in sections:
        nested = document.setdefault(section, {})
        if not isinstance(nested, dict):
            raise ConfigError(f"{path} is not a setting")
        document = nested
    return document
