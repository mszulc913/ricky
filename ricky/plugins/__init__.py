from ricky.plugins import memory, weather, web
from ricky.sdk import Plugin

PLUGINS: tuple[Plugin, ...] = (memory.plugin, weather.plugin, web.plugin)
