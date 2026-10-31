import html
from zoneinfo import ZoneInfo

from ricky.config import ConfigView
from ricky.llm.prompt import HISTORY_PREAMBLE
from ricky.llm.storage import Session, SessionStore, SummaryEntry
from ricky.llm.types import Message, Text

_HISTORY_SESSIONS = 5
_SCANNED_SESSIONS = 20
_DATE_FORMAT = "%Y-%m-%d %H:%M %A"


class SessionHistory:
    def __init__(self, store: SessionStore, timezone: ConfigView[ZoneInfo]) -> None:
        self._store = store
        self._timezone = timezone

    async def message(self) -> Message | None:
        summarized: list[tuple[Session, SummaryEntry]] = []
        async for session in self._store.recent_sessions(_SCANNED_SESSIONS):
            if (summary := session.summary) is not None:
                summarized.append((session, summary))
            if len(summarized) == _HISTORY_SESSIONS:
                break
        if not summarized:
            return None
        timezone = self._timezone.read()
        conversations = "\n".join(
            _render_summary(session, summary, timezone) for session, summary in reversed(summarized)
        )
        content = f"<history>\n{HISTORY_PREAMBLE}\n{conversations}\n</history>"
        return Message(role="user", content=[Text(content=content)])


def _render_summary(session: Session, summary: SummaryEntry, timezone: ZoneInfo) -> str:
    date = session.metadata.timestamp.astimezone(timezone).strftime(_DATE_FORMAT)
    points = "\n".join(f"- {html.escape(point, quote=False)}" for point in summary.points)
    return (
        f'<conversation date="{date}">\n'
        f"<title>{html.escape(summary.title, quote=False)}</title>\n"
        f"{points}\n"
        "</conversation>"
    )
