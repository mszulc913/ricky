from collections.abc import Iterable

from ricky.llm.types import Usage


def usage_totals(usages: Iterable[Usage]) -> dict[str, float]:
    totals = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0, "cost": 0.0}
    for usage in usages:
        totals["input"] += usage.prompt_tokens
        totals["output"] += usage.completion_tokens
        totals["cache_read"] += usage.cache_read_tokens
        totals["cache_write"] += usage.cache_write_tokens
        totals["cost"] += usage.cost or 0
    totals["total"] = totals["input"] + totals["output"]
    return totals
