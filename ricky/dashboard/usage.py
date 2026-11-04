from collections.abc import Iterable

from ricky.llm.types import Usage


def empty_usage() -> dict[str, float]:
    return {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0, "cost": 0.0}


def add_usage(totals: dict[str, float], usage: Usage) -> None:
    totals["input"] += usage.prompt_tokens
    totals["output"] += usage.completion_tokens
    totals["cache_read"] += usage.cache_read_tokens
    totals["cache_write"] += usage.cache_write_tokens
    totals["cost"] += usage.cost or 0


def usage_totals(usages: Iterable[Usage]) -> dict[str, float]:
    totals = empty_usage()
    for usage in usages:
        add_usage(totals, usage)
    totals["total"] = totals["input"] + totals["output"]
    return totals
