from datetime import datetime
from typing import Annotated
from zoneinfo import ZoneInfo

from croniter import CroniterError, croniter
from pydantic import AfterValidator

_CRON_FIELDS = 5


def is_cron(expression: str) -> bool:
    if len(expression.split()) != _CRON_FIELDS or not croniter.is_valid(expression):
        return False
    try:
        croniter(expression).get_next(datetime)
    except CroniterError:
        return False
    return True


def next_fire(expression: str, after: datetime, timezone: ZoneInfo) -> datetime:
    return croniter(expression, after.astimezone(timezone)).get_next(datetime)


def _valid_cron(expression: str) -> str:
    if not is_cron(expression):
        raise ValueError(f"'{expression}' is not a valid five-field cron expression")
    return expression


CronExpression = Annotated[str, AfterValidator(_valid_cron)]
