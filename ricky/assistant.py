import asyncio

from ricky.config import Config
from ricky.input import VoiceInput
from ricky.integrations.web.fetch import PageFetcher
from ricky.integrations.web.search import SearchEngine
from ricky.llm.agent import Agent
from ricky.llm.completion import Completion
from ricky.llm.history import History
from ricky.llm.tools import (
    CurrentTime,
    Move,
    Sleep,
    UrlAllowlist,
    Weather,
    WebFetch,
    WebSearch,
)
from ricky.robot import AudioDevice, MotionDevice
from ricky.session.conversation import Conversation
from ricky.session.render import (
    BroadcastRenderer,
    ConsoleRenderer,
    MotionRenderer,
    SpeechRenderer,
)
from ricky.voice.stt import SpeechToText
from ricky.voice.tts import TextToSpeech
from ricky.voice.vad import VAD
from ricky.voice.wake_words import WakeWords


class Assistant:
    def __init__(
        self,
        config: Config,
        *,
        audio: AudioDevice,
        completion: Completion,
        fetch: PageFetcher,
        motion: MotionDevice,
        search: SearchEngine,
        stt: SpeechToText,
        tts: TextToSpeech,
        vad: VAD,
    ) -> None:
        self._history = History()
        allowlist = UrlAllowlist()
        self._agent = Agent(
            completion,
            self._history,
            [
                Move(list(motion.moves)),
                WebSearch(search, allowlist),
                WebFetch(fetch, allowlist),
                Weather(),
                CurrentTime(config.timezone),
                Sleep(),
            ],
            max_iterations=config.max_iterations,
        )
        self._renderer = BroadcastRenderer(
            [
                SpeechRenderer(tts, audio),
                MotionRenderer(motion),
                ConsoleRenderer(),
            ]
        )
        self._conversation = Conversation(
            self._agent,
            self._history,
            self._renderer,
            motion,
            session_timeout=config.session_timeout,
            turn_grace=config.turn_grace,
        )
        self._voice = VoiceInput(
            audio,
            vad,
            stt,
            motion,
            self._conversation,
            wake_words=WakeWords(
                list(config.wake_word_phrases),
                min_remainder_len=config.wake_min_remainder_len,
            ),
        )

    async def run(self) -> None:
        async with self._conversation, asyncio.TaskGroup() as tg:
            tg.create_task(self._voice.run())
