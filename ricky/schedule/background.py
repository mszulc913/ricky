from collections.abc import Callable, Sequence
from contextlib import aclosing
from datetime import UTC, datetime
from zoneinfo import ZoneInfo

from opentelemetry.trace import get_current_span

from ricky.config import LlmConfig
from ricky.config_types import ConfigView
from ricky.conversation.inbox import Delivery, Inbox
from ricky.llm.agent import Agent
from ricky.llm.completion import Completion
from ricky.llm.context import AgentContext, Draft
from ricky.llm.prompt import BACKGROUND_JOB_RULES, BACKGROUND_RESULT_RULES, system_notice
from ricky.llm.tool import Tool
from ricky.llm.types import IncomingMessage, Message, Text
from ricky.logging import get_logger
from ricky.schedule.history import JobHistory, RunKind
from ricky.schedule.jobs import DueJob
from ricky.tasks import BackgroundTasks
from ricky.timefmt import MINUTE_FORMAT

logger = get_logger()


class BackgroundJobRunner:
    def __init__(
        self,
        completion: Completion,
        *,
        new_context: Callable[[], AgentContext],
        llm: ConfigView[LlmConfig],
        timezone: ConfigView[ZoneInfo],
        inbox: Inbox,
        tasks: BackgroundTasks,
        history: JobHistory,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._completion = completion
        self._new_context = new_context
        self._llm = llm
        self._timezone = timezone
        self._inbox = inbox
        self._tasks = tasks
        self._history = history
        self._now = now
        self._running: set[int] = set()

    def spawn(self, due_job: DueJob) -> None:
        job = due_job.job
        if job.id in self._running:
            logger.warning("background job still running, skipped", job_id=job.id)
            return
        self._running.add(job.id)
        self._tasks.spawn(self._run_once(due_job), name=f"background job {job.id}")

    async def run(self, due_job: DueJob) -> None:
        job = due_job.job
        context = self._new_context()
        text = f"Background job {job.id} was due at {due_job.due:{MINUTE_FORMAT}}: {job.text}"
        notice = system_notice(
            f"{text}\n{BACKGROUND_JOB_RULES}", self._now().astimezone(self._timezone.read())
        )
        incoming = IncomingMessage(
            Message(role="user", content=[Text(content=notice)]),
            session_name=job.text,
            user_text="",
        )
        try:
            with self._history.record(str(job.id), RunKind.BACKGROUND, job.text) as active:
                try:
                    await context.open_session()
                    answer = await self._run_turn(context.begin_turn(incoming), context.tools)
                finally:
                    closed = await context.close_session()
                    active.session_id = None if closed is None else closed.id
        except Exception as error:
            logger.exception("background job failed", job_id=job.id)
            self._inbox.add_notice(
                f"Background job {job.id} failed: {error}\n{BACKGROUND_RESULT_RULES}",
                get_current_span().get_span_context(),
                delivery=Delivery.ANY_SESSION,
            )
            return
        if answer:
            self._inbox.add_notice(
                f"Background job {job.id} finished: {answer}\n{BACKGROUND_RESULT_RULES}",
                get_current_span().get_span_context(),
                delivery=Delivery.ANY_SESSION,
            )

    async def _run_turn(self, draft: Draft, tools: Sequence[Tool]) -> str:
        agent = Agent(self._completion, tools, self._llm)
        try:
            async with aclosing(agent.turn(draft)) as events:
                async for _event in events:
                    pass
        finally:
            await draft.finish()
        reply = next(
            message for message in reversed(draft.messages()) if message.role == "assistant"
        )
        return reply.text.strip()

    async def _run_once(self, due_job: DueJob) -> None:
        try:
            await self.run(due_job)
        finally:
            self._running.discard(due_job.job.id)
