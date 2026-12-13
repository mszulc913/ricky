from importlib.resources import files
from string import Template


def asset(name: str) -> bytes:
    return (files(__name__) / name).read_bytes()


def render_asset(name: str, **values: object) -> bytes:
    return Template(asset(name).decode()).substitute(values).encode()
