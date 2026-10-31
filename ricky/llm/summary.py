from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, ValidationError

from ricky.llm.completion import Completion, CompletionError, Request
from ricky.llm.context import ClosedSession
from ricky.llm.prompt import STRUCTURED_SUMMARY_PROMPT, SUMMARY_PROMPT
from ricky.llm.storage import SessionStore, SummaryEntry
from ricky.llm.tools import Tool
from ricky.llm.types import Message, Text, ToolCall, Usage
from ricky.logging import get_logger
from ricky.tasks import BackgroundTasks

logger = get_logger()

_TITLE_PREFIX = "TITLE:"
_POINT_PREFIX = "- "
_SWEEP_SESSIONS = 10


class SessionSummarizer:
    def __init__(
        self,
        completion: Completion,
        store: SessionStore,
        tasks: BackgroundTasks,
        *,
        tools: Sequence[Tool],
    ) -> None:
        self._completion = completion
        self._store = store
        self._tasks = tasks
        self._tools = tuple(tools)

    def schedule(self, session: ClosedSession) -> None:
        self._tasks.spawn(self.summarize(session), name="summarize session")

    def schedule_sweep(self) -> None:
        self._tasks.spawn(self.sweep(), name="sweep session summaries")

    async def sweep(self) -> None:
        async for session in self._store.recent_sessions(_SWEEP_SESSIONS):
            if session.summary is not None:
                continue
            messages = tuple(entry.message for entry in session.message_entries)
            try:
                await self.summarize(ClosedSession(session.id, messages))
            except (CompletionError, OSError, ValueError):
                logger.exception("session summary failed", session_id=str(session.id))

    async def summarize(self, session: ClosedSession) -> None:
        # The agent's tools keep the cached prompt prefix valid.
        attempts = (
            (
                Request(_with_prompt(session, SUMMARY_PROMPT), tools=self._tools),
                _parse_text_summary,
            ),
            (
                Request(
                    _with_prompt(session, STRUCTURED_SUMMARY_PROMPT),
                    response_format=_StructuredSummary,
                ),
                _parse_structured_summary,
            ),
        )
        for request, parse in attempts:
            message, usage = await self._completion.complete(request)
            entry = parse(message, usage)
            if entry is not None:
                await self._store.append(session.id, entry)
                logger.info("session summarized", session_id=str(session.id), title=entry.title)
                return
            logger.warning(
                "session summary rejected",
                session_id=str(session.id),
                structured=request.response_format is not None,
                content=message.text,
            )


class _StructuredSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str
    points: list[str]


def _with_prompt(session: ClosedSession, prompt: str) -> list[Message]:
    return [*session.messages, Message(role="user", content=[Text(content=prompt)])]


def _parse_text_summary(message: Message, usage: Usage | None) -> SummaryEntry | None:
    if any(isinstance(block, ToolCall) for block in message.content):
        return None
    match [line.strip() for line in message.text.splitlines() if line.strip()]:
        case [first, *rest] if first.startswith(_TITLE_PREFIX) and all(
            line.startswith(_POINT_PREFIX) for line in rest
        ):
            return _build_summary(
                first.removeprefix(_TITLE_PREFIX),
                [line.removeprefix(_POINT_PREFIX) for line in rest],
                usage,
            )
        case _:
            return None


def _parse_structured_summary(message: Message, usage: Usage | None) -> SummaryEntry | None:
    try:
        reply = _StructuredSummary.model_validate_json(message.text)
    except ValidationError:
        return None
    return _build_summary(reply.title, reply.points, usage)


def _build_summary(title: str, points: Sequence[str], usage: Usage | None) -> SummaryEntry | None:
    title = title.strip()
    points = tuple(point.strip() for point in points)
    if not title or not points or not all(points):
        return None
    return SummaryEntry(title=title, points=points, usage=usage)
