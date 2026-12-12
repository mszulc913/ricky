from collections.abc import AsyncGenerator
from contextlib import aclosing

from opentelemetry import trace

from ricky.robot import PCM
from tests.fakes import FakeTextToSpeech
from tests.helpers import RecordedTelemetry, spans_named


class RequestTracingTextToSpeech(FakeTextToSpeech):
    async def _attempt(self, text: str) -> AsyncGenerator[PCM]:
        async with aclosing(super()._attempt(text)) as blocks:
            async for block in blocks:
                with trace.get_tracer(__name__).start_as_current_span("request"):
                    pass
                yield block


async def test_work_inside_the_provider_is_traced_inside_the_synthesis(
    otel: RecordedTelemetry,
) -> None:
    tts = RequestTracingTextToSpeech(block_count=2)

    with trace.get_tracer(__name__).start_as_current_span("speak"):
        async for _block in tts.stream("hello there"):
            pass

    [synthesis] = spans_named(otel, "text_to_speech fake")
    requests = spans_named(otel, "request")
    assert [request.parent for request in requests] == [synthesis.context] * 2


async def test_work_between_streamed_blocks_is_not_traced_inside_the_synthesis(
    otel: RecordedTelemetry,
) -> None:
    tts = FakeTextToSpeech(block_count=2)
    tracer = trace.get_tracer(__name__)

    with tracer.start_as_current_span("speak") as speak:
        async for _block in tts.stream("hello there"):
            with tracer.start_as_current_span("consumer"):
                pass

    [synthesis] = spans_named(otel, "text_to_speech fake")
    consumers = spans_named(otel, "consumer")
    assert synthesis.parent == speak.get_span_context()
    assert [consumer.parent for consumer in consumers] == [speak.get_span_context()] * 2


async def test_a_stream_left_after_the_first_block_ends_its_span(otel: RecordedTelemetry) -> None:
    tts = FakeTextToSpeech(block_count=2)

    async with aclosing(tts.stream("hello there")) as blocks:
        async for _block in blocks:
            break

    [synthesis] = spans_named(otel, "text_to_speech fake")
    assert synthesis.end_time is not None


async def test_unspoken_tags_are_left_out_of_the_synthesized_text() -> None:
    tts = FakeTextToSpeech(unspoken_tags=("[laughs]", "[sighs]"))

    _blocks = [block async for block in tts.stream("[laughs]Fine. [sighs]Again?")]

    assert tts.synthesized == ["Fine. Again?"]


async def test_a_text_of_only_unspoken_tags_is_not_synthesized() -> None:
    tts = FakeTextToSpeech(unspoken_tags=("[laughs]",))

    blocks = [block async for block in tts.stream("[laughs] ")]

    assert (blocks, tts.synthesized) == ([], [])
