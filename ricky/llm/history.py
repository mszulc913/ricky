import html
from zoneinfo import ZoneInfo

from ricky.config_types import ConfigView
from ricky.llm.prompt import HISTORY_PREAMBLE
from ricky.llm.storage import Session, SessionStore, SummaryEntry

_HISTORY_SESSIONS = 5
_SCANNED_SESSIONS = 20
_DATE_FORMAT = "%Y-%m-%d %H:%M %A"


class SessionHistory:
    name = "history"

    def __init__(self, store: SessionStore, timezone: ConfigView[ZoneInfo]) -> None:
        self._store = store
        self._timezone = timezone

    async def render(self) -> str:
        summarized: list[tuple[Session, SummaryEntry]] = []
        async for session in self._store.recent_sessions(
            _SCANNED_SESSIONS, include_background=False
        ):
            if (summary := session.summary) is not None:
                summarized.append((session, summary))
            if len(summarized) == _HISTORY_SESSIONS:
                break
        if not summarized:
            return ""
        timezone = self._timezone.read()
        conversations = "\n".join(
            _render_summary(session, summary, timezone) for session, summary in reversed(summarized)
        )
        return f"<history>\n{HISTORY_PREAMBLE}\n{conversations}\n</history>"


def _render_summary(session: Session, summary: SummaryEntry, timezone: ZoneInfo) -> str:
    date = session.metadata.timestamp.astimezone(timezone).strftime(_DATE_FORMAT)
    points = "\n".join(f"- {html.escape(point, quote=False)}" for point in summary.points)
    return (
        f'<conversation date="{date}">\n'
        f"<title>{html.escape(summary.title, quote=False)}</title>\n"
        f"{points}\n"
        "</conversation>"
    )
