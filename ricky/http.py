def is_retryable_status(status: int) -> bool:
    return status in (408, 429) or status >= 500


def api_base(url: str, default: str) -> str:
    return f"{(url or default).rstrip('/')}/"
