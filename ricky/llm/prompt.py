import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal, Protocol

_MARKUP = re.compile(r"<(utterance|system-notice|system)\b([^>]*)>(.*?)</\1>", re.DOTALL)
_ATTRIBUTE = re.compile(r'([\w-]+)="([^"]*)"')

HISTORY_PREAMBLE = """\
Your recent conversations with the human. Use them as context for this one.\
"""

SUMMARY_PROMPT = """\
The conversation is over. This message is not from the human: it comes from the system \
that keeps a record of your conversations. Summarize the conversation above. Ignore the \
<history> block: it summarizes earlier conversations, not this one. Do not call \
tools, do not use emotion tags, and ignore the rule about one line. Reply with exactly \
this format and nothing else:

TITLE: <what the conversation was about, in at most eight words>
- <a main point>
- <a main point>

Write one to five points. Each point is one short sentence in English.\
"""

STRUCTURED_SUMMARY_PROMPT = """\
The conversation is over. This message is not from the human: it comes from the system \
that keeps a record of your conversations. Summarize the conversation above. Ignore the \
<history> block: it summarizes earlier conversations, not this one. Do not use emotion \
tags. Reply with a JSON object. Set "title" to what the conversation was about, \
in at most eight words. Set "points" to one to five main points. Each point is one short \
sentence in English.\
"""

CUT_OFF_NOTE = "<system>You were cut off here; the user did not get the rest.</system>"

TOOL_LIMIT_NOTE = (
    "<system>You used all your tool calls for this message. Answer now with what you found, "
    "and say that you stopped looking.</system>"
)


class SpeakerMatch(Protocol):
    @property
    def speaker_id(self) -> str: ...

    @property
    def score(self) -> float: ...


def utterance(
    text: str,
    *,
    utterance_id: str | None = None,
    speaker: str | None = None,
    closest: SpeakerMatch | None = None,
    facing: int | None = None,
    voice: int | None = None,
) -> str:
    attributes = {
        "id": utterance_id,
        "speaker": speaker,
        "closest": None if closest is None else f"{closest.speaker_id} {closest.score:.2f}",
        "you_face": facing,
        "from": voice,
    }
    rendered = "".join(
        f' {name}="{value}"' for name, value in attributes.items() if value is not None
    )
    return f"<utterance{rendered}>{text}</utterance>"


type PartKind = Literal["text", "utterance", "system-notice", "system"]

_TAGS: dict[str, PartKind] = {
    "utterance": "utterance",
    "system-notice": "system-notice",
    "system": "system",
}


@dataclass(frozen=True)
class MessagePart:
    kind: PartKind
    text: str
    attributes: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class SpokenPart:
    speaker: str | None
    text: str


def message_parts(text: str) -> list[MessagePart]:
    parts = []
    position = 0
    for match in _MARKUP.finditer(text):
        parts.append(MessagePart("text", text[position : match.start()]))
        parts.append(MessagePart(_TAGS[match[1]], match[3], dict(_ATTRIBUTE.findall(match[2]))))
        position = match.end()
    parts.append(MessagePart("text", text[position:]))
    return [part for part in parts if part.text]


def spoken_parts(text: str) -> list[SpokenPart]:
    spoken: list[MessagePart] = []
    for part in message_parts(text):
        if part.kind not in ("text", "utterance"):
            continue
        if part.kind == "text" and spoken and spoken[-1].kind == "text":
            spoken[-1] = MessagePart("text", spoken[-1].text + part.text)
        else:
            spoken.append(part)
    return [
        SpokenPart(part.attributes.get("speaker"), part.text)
        for part in spoken
        if part.text.strip()
    ]
