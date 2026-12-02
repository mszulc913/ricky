from ricky.plugins import weather
from ricky.sdk import Plugin

PLUGINS: tuple[Plugin, ...] = (weather.plugin,)
