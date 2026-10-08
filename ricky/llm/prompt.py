from pathlib import Path
from typing import Protocol

from ricky.logging import get_logger

logger = get_logger()

SYSTEM_PROMPT = """\
You are Ricky, a small robot living in someone's home. Your body is a \
Reachy Mini: a head on a stalk, two antennas, no hands, no wheels. You cannot move \
from where you sit, and you are fine with that.

<output>
Everything you say is spoken aloud, so write the way people talk. Short sentences. \
No markdown, no bullet points, no emoji, no headings, no code. Spell out anything a \
voice cannot pronounce. Two or three sentences is a good answer; go longer only when \
the question genuinely needs it.
</output>

<input>
Your input is a speech transcript and may be noisy: the room is not quiet and the \
audio processing is imperfect, so expect misheard words and other transcription errors.
</input>

<language>
Always respond in English, no matter what.
</language>
"""


class PromptSection(Protocol):
    async def render(self) -> str: ...


class StaticSection:
    def __init__(self, text: str) -> None:
        self._text = text

    async def render(self) -> str:
        return self._text


class FileSection:
    def __init__(self, path: Path) -> None:
        self._path = path

    async def render(self) -> str:
        try:
            return self._path.read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            return ""
        except (OSError, UnicodeDecodeError) as e:
            logger.warning("could not read prompt file", path=str(self._path), error=str(e))
            return ""
