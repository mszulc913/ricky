import socket
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest

from ricky.drafts import DraftPublisher, DraftSnapshot
from ricky.fs import TempMount
from ricky.llm.completion import Request
from ricky.llm.context import AgentContext
from ricky.llm.storage import JsonlSessionStore, MessageEntry
from ricky.llm.types import IncomingMessage, Message, Text, TextDelta
from tests.fakes import FakeCompletion, FakeFailures
from tests.helpers import until

DATAGRAM_LIMIT = 1 << 16
QUESTION = Message(role="user", content=[Text(content="What is the weather?")])
INCOMING = IncomingMessage(QUESTION, session_name=None, user_messages=("What is the weather?",))


class DraftInbox:
    def __init__(self, path: Path, receiver: socket.socket) -> None:
        self.path = path
        self.receiver = receiver
        self.snapshots: list[DraftSnapshot] = []

    def receive(self) -> list[DraftSnapshot]:
        while True:
            try:
                datagram = self.receiver.recv(DATAGRAM_LIMIT)
            except BlockingIOError:
                return self.snapshots
            self.snapshots.append(DraftSnapshot.model_validate_json(datagram))


@pytest.fixture
def inbox() -> Iterator[DraftInbox]:
    with (
        tempfile.TemporaryDirectory() as directory,
        socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as receiver,
    ):
        path = Path(directory) / "drafts.sock"
        receiver.bind(str(path))
        receiver.setblocking(False)
        yield DraftInbox(path, receiver)


async def test_following_a_draft_sends_its_progress_and_then_its_end(
    inbox: DraftInbox, tmp_path: Path
) -> None:
    context = AgentContext(
        sections=(), temp=TempMount(), failures=FakeFailures(), storage=JsonlSessionStore(tmp_path)
    )
    await context.open_session()
    draft = context.begin_turn(INCOMING)
    completion = FakeCompletion([[TextDelta(content="It is "), TextDelta(content="sunny.")]])

    async with completion.stream(Request(messages=())) as stream:
        draft.add_reply(stream)
        await anext(aiter(stream))
        with DraftPublisher(inbox.path) as publisher:
            async with publisher.follow(draft):
                await until(lambda: len(inbox.receive()) == 1)
                await anext(aiter(stream))
                await until(lambda: len(inbox.receive()) == 2)
                await draft.finish()
    snapshots = inbox.receive()

    [question, reply] = draft.progress()
    [first, *_] = snapshots
    assert snapshots == [
        DraftSnapshot(
            draft_id=first.draft_id,
            conversation_id=None,
            name="What is the weather?",
            background=False,
            started_at=first.started_at,
            entries=(
                question,
                MessageEntry(
                    message=Message(role="assistant", content=[Text(content="It is ")]),
                    id=reply.id,
                    timestamp=reply.timestamp,
                ),
            ),
        ),
        DraftSnapshot(
            draft_id=first.draft_id,
            conversation_id=None,
            name="What is the weather?",
            background=False,
            started_at=first.started_at,
            entries=(
                question,
                MessageEntry(
                    message=Message(role="assistant", content=[Text(content="It is sunny.")]),
                    id=reply.id,
                    timestamp=reply.timestamp,
                ),
            ),
        ),
        DraftSnapshot(
            draft_id=first.draft_id,
            conversation_id=str(context.session_id),
            name="What is the weather?",
            background=False,
            started_at=first.started_at,
            ended=True,
        ),
    ]


async def test_following_a_draft_without_a_dashboard_does_not_fail(tmp_path: Path) -> None:
    context = AgentContext(
        sections=(), temp=TempMount(), failures=FakeFailures(), storage=JsonlSessionStore(tmp_path)
    )
    await context.open_session()
    draft = context.begin_turn(INCOMING)

    with (
        tempfile.TemporaryDirectory() as directory,
        DraftPublisher(Path(directory) / "missing.sock") as publisher,
    ):
        async with publisher.follow(draft):
            await draft.finish()

    assert context.messages() == (QUESTION,)
