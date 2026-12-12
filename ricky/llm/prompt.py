import re
from dataclasses import dataclass
from typing import Protocol

_SYSTEM_MARKUP = re.compile(r"<(system-notice|system)\b[^>]*>.*?</\1>", re.DOTALL)
_UTTERANCE = re.compile(r"<utterance\b([^>]*)>(.*?)</utterance>", re.DOTALL)
_SPEAKER = re.compile(r'\bspeaker="([^"]*)"')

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


@dataclass(frozen=True)
class SpokenPart:
    speaker: str | None
    text: str


def spoken_parts(text: str) -> list[SpokenPart]:
    spoken = _SYSTEM_MARKUP.sub("", text)
    parts = []
    position = 0
    for match in _UTTERANCE.finditer(spoken):
        speaker = _SPEAKER.search(match[1])
        parts.append(SpokenPart(None, spoken[position : match.start()]))
        parts.append(SpokenPart(None if speaker is None else speaker[1], match[2]))
        position = match.end()
    parts.append(SpokenPart(None, spoken[position:]))
    return [part for part in parts if part.text.strip()]
