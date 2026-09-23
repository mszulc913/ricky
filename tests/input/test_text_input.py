import asyncio
import io
import os
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest

from ricky.input import TextInput, stdin_lines
from tests.fakes import FakeConversation, Interactions
from tests.helpers import stream, until


@pytest.mark.parametrize(
    ("written", "submitted"),
    [
        (["hello\n"], ("hello",)),
        (["  hello  \n", "again\n"], ("hello", "again")),
        (["\n", "  \n", "hello\n"], ("hello",)),
        ([], ()),
    ],
)
async def test_every_non_blank_line_is_submitted(
    written: Sequence[str], submitted: tuple[str, ...]
) -> None:
    conversation = FakeConversation()
    text = TextInput(conversation, stream(written))

    await text.run()

    assert conversation.interactions == Interactions(submitted=submitted)


async def test_the_last_answer_is_heard_out_before_running_ends() -> None:
    responded = asyncio.Event()
    conversation = FakeConversation(responded=responded)
    text = TextInput(conversation, stream(["hello\n"]))

    running = asyncio.create_task(text.run())
    await until(lambda: conversation.interactions.submitted == ("hello",))
    still_responding = not running.done()
    responded.set()
    await running

    assert still_responding
    assert conversation.interactions == Interactions(submitted=("hello",))


async def test_a_prompt_is_written_before_every_read() -> None:
    out = io.StringIO()
    conversation = FakeConversation()
    text = TextInput(conversation, stream(["hello\n", "again\n"]), out=out)

    await text.run()

    assert out.getvalue() == "> > > "


async def test_the_prompt_for_the_next_line_waits_for_the_answer() -> None:
    out = io.StringIO()
    responded = asyncio.Event()
    conversation = FakeConversation(responded=responded)
    text = TextInput(conversation, stream(["hello\n"]), out=out)

    running = asyncio.create_task(text.run())
    await until(lambda: conversation.interactions.submitted == ("hello",))
    while_answering = out.getvalue()
    responded.set()
    await running

    assert while_answering == "> "
    assert out.getvalue() == "> > "


async def test_no_prompt_is_written_without_a_console() -> None:
    conversation = FakeConversation()
    text = TextInput(conversation, stream(["hello\n"]))

    await text.run()

    assert conversation.interactions == Interactions(submitted=("hello",))


async def test_a_piped_line_is_read(monkeypatch: pytest.MonkeyPatch) -> None:
    read_fd, write_fd = os.pipe()
    with os.fdopen(write_fd, "w") as writer:
        writer.write("hello\nagain\n")

    with os.fdopen(read_fd) as reader:
        monkeypatch.setattr(sys, "stdin", reader)
        lines = [line async for line in stdin_lines()]

    assert lines == ["hello\n", "again\n"]


async def test_a_redirected_file_is_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    prompts = tmp_path / "prompts.txt"
    prompts.write_text("hello\nagain\n")

    with prompts.open() as redirected:
        monkeypatch.setattr(sys, "stdin", redirected)
        lines = [line async for line in stdin_lines()]

    assert lines == ["hello\n", "again\n"]
