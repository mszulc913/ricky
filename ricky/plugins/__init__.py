from ricky.plugins import weather, web
from ricky.sdk import Plugin

PLUGINS: tuple[Plugin, ...] = (weather.plugin, web.plugin)
