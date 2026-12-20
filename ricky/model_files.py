import asyncio
from collections.abc import Sequence
from functools import partial
from zoneinfo import ZoneInfo

from ricky.config_types import ConfigView
from ricky.fs import FileView, Mount
from ricky.llm.sessions import SessionsMount
from ricky.log_reader import LogsMount
from ricky.paths import job_history_path
from ricky.schedule import history_text, job_runs
from ricky.sdk import LoadedPlugin


def model_mounts(
    sessions: SessionsMount, timezone: ConfigView[ZoneInfo], plugins: Sequence[LoadedPlugin]
) -> dict[str, Mount]:
    return {
        "/jobs/history.md": FileView(
            partial(_job_history_text, timezone), "The jobs that ran, newest first."
        ),
        "/conversations": sessions,
        "/logs": LogsMount(),
        **{point: mount for loaded in plugins for point, mount in loaded.mounts.items()},
    }


async def _job_history_text(timezone: ConfigView[ZoneInfo]) -> str:
    runs = await asyncio.to_thread(job_runs, job_history_path())
    return history_text(runs, timezone.read())
