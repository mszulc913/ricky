from dataclasses import replace

import pytest

from ricky.llm.completion import CompletionError, Request
from ricky.llm.completion_fallback import FallbackCompletion
from ricky.llm.types import Message, Text, TextDelta, Usage, UsageEvent
from tests.fakes import FakeCompletion

REQUEST = Request([Message(role="user", content=[Text(content="hello")])])
USAGE = Usage(prompt_tokens=10, cache_write_tokens=0, cache_read_tokens=0, completion_tokens=2)


def failing(model: str, *, after: str | None = None) -> FakeCompletion:
    events = [] if after is None else [TextDelta(content=after)]
    return FakeCompletion([events], error=CompletionError(f"{model} failed"), model=model)


async def test_the_first_model_that_works_answers() -> None:
    first = FakeCompletion([[TextDelta(content="hi"), UsageEvent(USAGE)]], model="first")
    second = FakeCompletion([[TextDelta(content="unused")]], model="second")

    message, usage = await FallbackCompletion([first, second]).complete(REQUEST)

    assert message == Message(role="assistant", content=[Text(content="hi")])
    assert usage == replace(USAGE, model="first")
    assert (len(first.requests), len(second.requests)) == (1, 0)


async def test_a_model_that_fails_before_it_answers_hands_the_request_to_the_next_one() -> None:
    first = failing("first")
    second = FakeCompletion([[TextDelta(content="hi"), UsageEvent(USAGE)]], model="second")

    message, usage = await FallbackCompletion([first, second]).complete(REQUEST)

    assert message == Message(role="assistant", content=[Text(content="hi")])
    assert usage == replace(USAGE, model="second")
    assert second.requests == [REQUEST]


async def test_a_model_that_fails_after_it_answered_raises_instead_of_asking_again() -> None:
    second = FakeCompletion([[TextDelta(content="unused")]], model="second")
    completion = FallbackCompletion([failing("first", after="Let me"), second])

    with pytest.raises(CompletionError, match="first failed"):
        await completion.complete(REQUEST)

    assert second.requests == []


async def test_when_every_model_fails_the_last_error_is_raised() -> None:
    completion = FallbackCompletion([failing("first"), failing("second")])

    with pytest.raises(CompletionError, match="second failed"):
        await completion.complete(REQUEST)


async def test_closing_closes_every_model() -> None:
    first, second = FakeCompletion(), FakeCompletion()

    async with FallbackCompletion([first, second]):
        pass

    assert (first.closed, second.closed) == (True, True)
