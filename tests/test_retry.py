import time
from collections import deque
from collections.abc import AsyncGenerator, Sequence

import pytest
from structlog.testing import capture_logs

from ricky.retry import RetryPolicy


class ClientError(Exception): ...


class FlakyError(ClientError): ...


class OverloadedError(ClientError): ...


POLICY = RetryPolicy(
    label="Client",
    retry_on=(FlakyError,),
    max_retries=2,
    backoff=0.0,
)


class ScriptedAttempt:
    def __init__(
        self, *, before: Sequence[Exception] = (), then: Exception | str = "a result"
    ) -> None:
        self._before = deque(before)
        self._then = then
        self.calls = 0

    async def __call__(self) -> str:
        self.calls += 1
        outcome = self._before.popleft() if self._before else self._then
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class ScriptedStream:
    def __init__(self, *, scripts: Sequence[Sequence[str | Exception]]) -> None:
        self._scripts = deque(scripts)
        self.calls = 0
        self.closed = 0

    def __call__(self) -> AsyncGenerator[str]:
        self.calls += 1
        return self._emit(self._scripts.popleft())

    async def _emit(self, script: Sequence[str | Exception]) -> AsyncGenerator[str]:
        try:
            for item in script:
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            self.closed += 1


async def test_the_value_is_returned_without_retrying() -> None:
    attempt = ScriptedAttempt(then="a result")

    result = await POLICY.run(attempt)

    assert result == "a result"
    assert attempt.calls == 1


async def test_a_retryable_error_is_retried_until_success() -> None:
    attempt = ScriptedAttempt(before=[FlakyError("overloaded")], then="a result")

    result = await POLICY.run(attempt)

    assert result == "a result"
    assert attempt.calls == 2


async def test_every_listed_error_is_retried() -> None:
    policy = RetryPolicy(
        label="Client",
        retry_on=(FlakyError, OverloadedError),
        max_retries=2,
        backoff=0.0,
    )
    attempt = ScriptedAttempt(before=[FlakyError("dropped"), OverloadedError("busy")])

    result = await policy.run(attempt)

    assert result == "a result"
    assert attempt.calls == 3


async def test_the_parent_of_a_listed_error_is_raised_without_retrying() -> None:
    error = ClientError("forbidden")
    attempt = ScriptedAttempt(then=error)

    with pytest.raises(ClientError) as raised:
        await POLICY.run(attempt)

    assert attempt.calls == 1
    assert raised.value is error


async def test_an_unrelated_error_is_raised_on_the_first_attempt() -> None:
    error = ValueError("mixed sample rates")
    attempt = ScriptedAttempt(then=error)

    with pytest.raises(ValueError, match="mixed sample rates") as raised:
        await POLICY.run(attempt)

    assert attempt.calls == 1
    assert raised.value is error


async def test_exhausted_retries_reraise_the_last_error() -> None:
    last = FlakyError("second")
    attempt = ScriptedAttempt(before=[FlakyError("first")], then=last)
    policy = RetryPolicy(label="Client", retry_on=(FlakyError,), max_retries=1, backoff=0.0)

    with pytest.raises(FlakyError) as raised:
        await policy.run(attempt)

    assert attempt.calls == 2
    assert raised.value is last


@pytest.mark.parametrize("max_retries", [0, -1])
async def test_without_retries_a_single_attempt_is_made(max_retries: int) -> None:
    error = FlakyError("overloaded")
    attempt = ScriptedAttempt(then=error)
    policy = RetryPolicy(
        label="Client",
        retry_on=(FlakyError,),
        max_retries=max_retries,
        backoff=0.0,
    )

    with pytest.raises(FlakyError) as raised:
        await policy.run(attempt)

    assert raised.value is error
    assert attempt.calls == 1


async def test_arguments_are_passed_through() -> None:
    calls: list[tuple[int, str]] = []

    async def attempt(number: int, label: str) -> str:
        calls.append((number, label))
        return label

    result = await POLICY.run(attempt, 7, "x")

    assert result == "x"
    assert calls == [(7, "x")]


async def test_each_retry_is_logged_with_the_operation_and_the_attempt() -> None:
    attempt = ScriptedAttempt(then=FlakyError("overloaded"))

    with capture_logs() as logs, pytest.raises(ClientError):
        await POLICY.run(attempt)

    assert logs == [
        {
            "operation": "Client",
            "attempt": 1,
            "error": "overloaded",
            "event": "retrying request",
            "log_level": "info",
        },
        {
            "operation": "Client",
            "attempt": 2,
            "error": "overloaded",
            "event": "retrying request",
            "log_level": "info",
        },
    ]


async def test_a_delay_is_awaited_between_attempts() -> None:
    attempt = ScriptedAttempt(before=[FlakyError("overloaded")])
    policy = RetryPolicy(label="Client", retry_on=(FlakyError,), max_retries=1, backoff=0.04)

    started = time.monotonic()
    await policy.run(attempt)

    assert time.monotonic() - started >= 0.02


@pytest.mark.parametrize(
    ("backoff", "attempt", "cap"),
    [
        (1.0, 0, 1.0),
        (1.0, 1, 2.0),
        (1.0, 2, 4.0),
        (0.5, 3, 4.0),
        (1.0, 20, 30.0),
        (100.0, 0, 30.0),
    ],
)
def test_the_delay_grows_with_the_attempt_and_stays_under_the_cap(
    backoff: float, attempt: int, cap: float
) -> None:
    policy = RetryPolicy(label="Client", retry_on=(FlakyError,), backoff=backoff)

    delays = [policy.delay(attempt) for _ in range(50)]

    assert all(cap / 2 <= delay <= cap for delay in delays)


def test_the_delay_is_jittered() -> None:
    policy = RetryPolicy(label="Client", retry_on=(FlakyError,), backoff=1.0)

    delays = {policy.delay(3) for _ in range(50)}

    assert len(delays) > 1


async def test_a_stream_yields_every_event_without_retrying() -> None:
    operation = ScriptedStream(scripts=[["a", "b"]])

    events = [event async for event in POLICY.stream(operation)]

    assert events == ["a", "b"]
    assert operation.calls == 1
    assert operation.closed == 1


async def test_a_stream_failing_before_any_event_is_retried() -> None:
    operation = ScriptedStream(scripts=[[FlakyError("overloaded")], ["a"]])

    events = [event async for event in POLICY.stream(operation)]

    assert events == ["a"]
    assert operation.calls == 2
    assert operation.closed == 2


async def test_a_stream_that_already_emitted_is_not_retried() -> None:
    error = FlakyError("dropped")
    operation = ScriptedStream(scripts=[["a", error], ["b"]])

    with pytest.raises(FlakyError) as raised:
        async for _ in POLICY.stream(operation):
            pass

    assert operation.calls == 1
    assert raised.value is error


async def test_a_stream_failing_on_an_unlisted_error_is_not_retried() -> None:
    error = ClientError("forbidden")
    operation = ScriptedStream(scripts=[[error], ["a"]])

    with pytest.raises(ClientError) as raised:
        async for _ in POLICY.stream(operation):
            pass

    assert operation.calls == 1
    assert raised.value is error


async def test_a_stream_reraises_the_last_error_once_retries_run_out() -> None:
    last = FlakyError("second")
    operation = ScriptedStream(scripts=[[FlakyError("first")], [last]])
    policy = RetryPolicy(label="Client", retry_on=(FlakyError,), max_retries=1, backoff=0.0)

    with pytest.raises(FlakyError) as raised:
        async for _ in policy.stream(operation):
            pass

    assert operation.calls == 2
    assert raised.value is last
