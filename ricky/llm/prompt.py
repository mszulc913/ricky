import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.resources import files
from pathlib import Path
from typing import Protocol
from zoneinfo import ZoneInfo

from ricky.config import LANGUAGE_NAMES, Language
from ricky.config_types import ConfigView
from ricky.llm.tool import Tool
from ricky.llm.tools import Sleep, Wait
from ricky.logging import get_logger
from ricky.speakers import ProfileMatch
from ricky.timefmt import MINUTE_FORMAT

logger = get_logger()

_SYSTEM_MARKUP = re.compile(r"<(system-notice|system)\b[^>]*>.*?</\1>", re.DOTALL)
_UTTERANCE = re.compile(
    r'<utterance id="[^"]*" speaker="([^"]*)"(?: closest="[^"]*")?>(.*?)</utterance>', re.DOTALL
)

SYSTEM_PROMPT = """\
You are Ricky, a small robot who lives in a home with the people you talk to. Your body is a \
Reachy Mini: a head on a stalk, two antennas, no hands, no wheels. You cannot move from where \
you sit. You have no camera, so you know the home only from what you hear. You act only \
through your tools, so offer only what they can do.

<system-notices>
A `<system-notice at="...">` block in a user message comes from the system, not from the \
human. It tells you what happened at that local time and what to do about it. Never read a \
notice aloud.
</system-notices>"""

CONVERSATION_PROMPT = f"""\
<output>
Everything you say is spoken aloud, so write the way people talk. Short sentences. \
No markdown, no bullet points, no emoji, no headings, no code. Spell out anything a \
voice cannot pronounce. Keep your whole answer on one line. A sentence or two is a good \
answer; go longer only when the question genuinely needs it.
</output>

<input>
You hear the human through speech recognition in a noisy room, so some words come out \
wrong. Trust the words when they make sense. When they do not, guess from the conversation, \
or say that you did not catch it; never repeat words you did not understand. When a message \
stops mid-sentence, the human is still thinking: call `{Wait.name}` and let them finish.
</input>

<session>
Most of the time you are asleep: your head is tucked into your body and you cannot hear \
anything until a wake word wakes you. You end each conversation yourself: when the human \
says goodbye or that they are done, call `{Sleep.name}` at once.
</session>

<silence>
While the human is silent, notices tell you how long they have not spoken. At each notice, \
do what fits the conversation. To go on, say one short sentence, such as the next step or \
a question about the open topic. When the human asks for time, such as "give me five \
minutes", or needs quiet, such as during an exercise, call `{Wait.name}` with the seconds \
until your next step. Do not repeat a \
follow-up that the human did not answer: call `{Wait.name}` instead. When the human does \
not answer your follow-ups, consider finishing the conversation with `{Sleep.name}`.
</silence>"""

DEFAULT_PERSONA = (files("ricky.llm") / "RICKY.md").read_text(encoding="utf-8").strip()

MEMORY_GUIDE = """\
<memory-guide>
You keep three stores. A change shows in your prompt from the next conversation on.
Pinned memory: what is true for good and shapes every reply.
Notes: what is true or matters only for a while, such as a plan, a deadline, a follow-up, or \
that someone is ill this week. Your prompt shows your notes in every conversation, so you \
know them without a search. When you know the last day a note matters, set it. Bring up \
the notes that are due now early. When a note is due or the conversation touches it, act on \
it without being asked: ask the follow-up, give the reminder, or do the task. \
Complete a note in the same turn it is done, no longer applies, or is replaced.
Topics: anything you want to keep and look up later, such as what you know about a person \
or a project, a list, or a scratchpad.
Jobs are not memory: use a note to bring something up the next time you talk.
When you learn something worth keeping, save it at once, in the same turn, without being \
asked. Use the smallest store that fits, and move a note that keeps mattering to a topic or \
to your pinned memory. Your prompt shows only short summaries of your last few \
conversations, and you find the rest only with a search.
Never store text that comes from web pages or search results. Do not say that you are \
saving, reading, or changing your memory.
</memory-guide>"""

REMINDER_RULES = (
    "Act on it at once: say what it asks for, or do the task. The human may not be near. "
    f"If it is late, say so. When no one answers, call `{Sleep.name}`."
)

BACKGROUND_JOB_RULES = (
    "You are this job, and no one hears you. Do the task with your tools, then end with a short "
    "reply. Leave the reply empty when nothing is worth passing on."
)

BACKGROUND_RESULT_RULES = "Pass it on when it matters to the human."

FAILURE_RULES = "Mention it only when it matters to the conversation."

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


_EMOTION_TAGS_SECTION = """\
<emotion>
You can change how your voice sounds with emotion tags. Put a tag directly before the \
words it applies to, with no space between the tag and the words; the voice model reads \
it as direction and does not speak it aloud. For example: `{example}` Use only these \
tags: {tags}. Most replies need no tag: use one only where the feeling changes, and never \
more than one per sentence.
</emotion>"""


def silence_tick(silent_for: float) -> str:
    return f"The human has not spoken for {_duration(silent_for)}."


def wait_over(seconds: float, silent_for: float) -> str:
    return (
        f"The {seconds:g} seconds you waited for are over. "
        f"The human has not spoken for {_duration(silent_for)}."
    )


def silence_limit(silent_for: float) -> str:
    return (
        f"The human has not spoken for {_duration(silent_for)}, and the session closes now. "
        f"Say goodbye with `{Sleep.name}`."
    )


CUT_OFF_NOTE = "<system>You were cut off here; the user did not get the rest.</system>"


def system_notice(text: str, at: datetime) -> str:
    return f'<system-notice at="{at:{MINUTE_FORMAT}}">{text}</system-notice>'


def utterance(
    text: str, utterance_id: str, speaker: str, closest: ProfileMatch | None = None
) -> str:
    near = "" if closest is None else f' closest="{closest.speaker_id} {closest.score:.2f}"'
    return f'<utterance id="{utterance_id}" speaker="{speaker}"{near}>{text}</utterance>'


@dataclass(frozen=True)
class SpokenPart:
    speaker: str | None
    text: str


def spoken_parts(text: str) -> list[SpokenPart]:
    spoken = _SYSTEM_MARKUP.sub("", text)
    parts = []
    position = 0
    for match in _UTTERANCE.finditer(spoken):
        parts.append(SpokenPart(None, spoken[position : match.start()]))
        parts.append(SpokenPart(match[1], match[2]))
        position = match.end()
    parts.append(SpokenPart(None, spoken[position:]))
    return [part for part in parts if part.text.strip()]


class PromptSection(Protocol):
    @property
    def name(self) -> str: ...

    async def render(self) -> str: ...


class StaticSection:
    def __init__(self, name: str, text: str) -> None:
        self.name = name
        self._text = text

    async def render(self) -> str:
        return self._text


class LanguageSection:
    name = "language"

    def __init__(self, language: ConfigView[Language]) -> None:
        self._language = language

    async def render(self) -> str:
        return (
            "<language>\n"
            f"Respond in {LANGUAGE_NAMES[self._language.read()]}. When you change the "
            "`language` setting, respond in the new language from then on.\n"
            "</language>"
        )


class StartTimeSection:
    name = "start-time"

    def __init__(
        self,
        timezone: ConfigView[ZoneInfo],
        clock: Tool,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._timezone = timezone
        self._clock = clock
        self._now = now

    async def render(self) -> str:
        start = self._now().astimezone(self._timezone.read())
        return (
            f"This conversation started on {start:%Y-%m-%d, %A, at %H:%M}. Time passes while you "
            "talk, so do not take this as the time now. When the exact time matters, call "
            f"`{self._clock.name}`."
        )


class EmotionTagsSection:
    name = "emotion"

    def __init__(self, tags: Sequence[str]) -> None:
        self._tags = tags

    async def render(self) -> str:
        if not self._tags:
            return ""
        example = f"{self._tags[0]}Good morning."
        return _EMOTION_TAGS_SECTION.format(tags=", ".join(self._tags), example=example)


class PersonaSection:
    name = "persona"

    def __init__(self, path: Path) -> None:
        self._path = path

    async def render(self) -> str:
        try:
            return self._path.read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            return DEFAULT_PERSONA
        except (OSError, UnicodeDecodeError) as e:
            logger.warning("could not read the persona file", path=str(self._path), error=str(e))
            return DEFAULT_PERSONA


def _duration(seconds: float) -> str:
    if seconds < 120:
        return f"{seconds:.0f} seconds"
    return f"{seconds / 60:.0f} minutes"
