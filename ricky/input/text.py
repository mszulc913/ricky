import asyncio
import fcntl
import os
import stat
import sys
from collections.abc import AsyncIterable, AsyncIterator
from typing import TextIO

from ricky.input.base import Input
from ricky.logging import get_logger
from ricky.session.conversation import Conversation

logger = get_logger()

PROMPT = "> "


class TextInput(Input):
    def __init__(
        self, conversation: Conversation, lines: AsyncIterable[str], *, out: TextIO | None = None
    ) -> None:
        self._conversation = conversation
        self._lines = lines
        self._out = out

    async def run(self) -> None:
        self._show_prompt()
        async for line in self._lines:
            if text := line.strip():
                logger.info("read", text=text)
                self._conversation.submit(text)
                # the next prompt belongs under the answer, not racing it onto the screen
                await self._conversation.wait_until_responded()
            self._show_prompt()

    def _show_prompt(self) -> None:
        if self._out is not None:
            self._out.write(PROMPT)
            self._out.flush()


async def stdin_lines() -> AsyncIterator[str]:
    stdin_fd = sys.stdin.fileno()
    lines = _polled_lines(stdin_fd) if _is_pollable(stdin_fd) else _blocking_lines()
    async for line in lines:
        yield line


def _is_pollable(fd: int) -> bool:
    mode = os.fstat(fd).st_mode
    return stat.S_ISFIFO(mode) or stat.S_ISSOCK(mode) or os.isatty(fd)


async def _polled_lines(fd: int) -> AsyncIterator[str]:
    reader = asyncio.StreamReader()
    loop = asyncio.get_running_loop()
    # connect_read_pipe closes the pipe it is given and sets O_NONBLOCK on the open
    # file stdin shares with the shell: hence the dup, and the flag restored below.
    flags = fcntl.fcntl(fd, fcntl.F_GETFL)
    transport, _ = await loop.connect_read_pipe(
        lambda: asyncio.StreamReaderProtocol(reader), os.fdopen(os.dup(fd), "rb", buffering=0)
    )
    try:
        while line := await reader.readline():
            yield line.decode()
    finally:
        transport.close()
        fcntl.fcntl(fd, fcntl.F_SETFL, flags)


async def _blocking_lines() -> AsyncIterator[str]:
    while line := await asyncio.to_thread(sys.stdin.readline):
        yield line
