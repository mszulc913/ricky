from datetime import UTC, datetime

import pytest

from ricky.llm.prompt import (
    CUT_OFF_NOTE,
    MessagePart,
    SpokenPart,
    message_parts,
    spoken_parts,
    utterance,
)
from ricky.prompts import system_notice
from ricky.speakers import ProfileMatch

NOON = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param("buy milk", [SpokenPart(None, "buy milk")], id="plain"),
        pytest.param(
            "<laugh>Good morning.", [SpokenPart(None, "<laugh>Good morning.")], id="emotion tag"
        ),
        pytest.param(
            f"{system_notice('Tick.\nStay quiet.', NOON)}\nhi",
            [SpokenPart(None, "\nhi")],
            id="notice",
        ),
        pytest.param(CUT_OFF_NOTE, [], id="cut off"),
        pytest.param(
            f"a {CUT_OFF_NOTE} b {system_notice('Job.', NOON)} c",
            [SpokenPart(None, "a  b  c")],
            id="two blocks",
        ),
        pytest.param(
            utterance("buy milk", utterance_id="u-1", speaker="anna"),
            [SpokenPart("anna", "buy milk")],
            id="utterance",
        ),
        pytest.param(
            f"{system_notice('Job.', NOON)}\n"
            f"{utterance('buy milk', utterance_id='u-1', speaker='anna')}\n"
            f"{utterance('and eggs\nplease', utterance_id='u-2', speaker='unknown-3')}",
            [SpokenPart("anna", "buy milk"), SpokenPart("unknown-3", "and eggs\nplease")],
            id="notice and two speakers",
        ),
        pytest.param(
            utterance(
                "buy milk",
                utterance_id="u-1",
                speaker="unknown-3",
                closest=ProfileMatch("anna", 0.34),
            ),
            [SpokenPart("unknown-3", "buy milk")],
            id="utterance with the closest speaker",
        ),
        pytest.param(
            utterance("buy milk", facing=0, voice=0),
            [SpokenPart(None, "buy milk")],
            id="utterance without a speaker",
        ),
        pytest.param(
            utterance("buy milk", utterance_id="u-1", speaker="anna", facing=0, voice=0),
            [SpokenPart("anna", "buy milk")],
            id="utterance with a direction",
        ),
        pytest.param(
            f"hi {utterance('buy milk', utterance_id='u-1', speaker='anna')} bye",
            [SpokenPart(None, "hi "), SpokenPart("anna", "buy milk"), SpokenPart(None, " bye")],
            id="text around an utterance",
        ),
    ],
)
def test_a_message_splits_into_what_each_speaker_said_without_system_markup(
    text: str, expected: list[SpokenPart]
) -> None:
    result = spoken_parts(text)

    assert result == expected


def test_an_utterance_tells_where_ricky_faces_and_where_the_voice_came_from() -> None:
    text = utterance("hi", utterance_id="u1", speaker="anna", facing=45, voice=-90)

    assert text == '<utterance id="u1" speaker="anna" you_face="45" from="-90">hi</utterance>'


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param("buy milk", [MessagePart("text", "buy milk")], id="plain"),
        pytest.param(
            utterance(
                "buy milk",
                utterance_id="u-1",
                speaker="unknown-3",
                closest=ProfileMatch("anna", 0.34),
                facing=45,
                voice=-90,
            ),
            [
                MessagePart(
                    "utterance",
                    "buy milk",
                    {
                        "id": "u-1",
                        "speaker": "unknown-3",
                        "closest": "anna 0.34",
                        "you_face": "45",
                        "from": "-90",
                    },
                )
            ],
            id="utterance",
        ),
        pytest.param(
            f"{system_notice('Job.', NOON)}\n"
            f"{utterance('buy milk', utterance_id='u-1', speaker='anna')}\n"
            f"{utterance('and eggs', utterance_id='u-2', speaker='marcin')} {CUT_OFF_NOTE}",
            [
                MessagePart("system-notice", "Job.", {"at": "2026-11-29 12:00"}),
                MessagePart("text", "\n"),
                MessagePart("utterance", "buy milk", {"id": "u-1", "speaker": "anna"}),
                MessagePart("text", "\n"),
                MessagePart("utterance", "and eggs", {"id": "u-2", "speaker": "marcin"}),
                MessagePart("text", " "),
                MessagePart("system", "You were cut off here; the user did not get the rest."),
            ],
            id="notice, two speakers and a system note",
        ),
    ],
)
def test_a_message_splits_into_its_parts_with_their_attributes(
    text: str, expected: list[MessagePart]
) -> None:
    result = message_parts(text)

    assert result == expected
