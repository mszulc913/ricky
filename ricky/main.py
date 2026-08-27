import argparse
import asyncio

from ricky.config import Config
from ricky.llm.agent import Agent
from ricky.llm.completion import Completion
from ricky.llm.history import History
from ricky.llm.tools import CurrentTime, Move, Sleep, Weather, WebFetch, WebSearch
from ricky.logging import get_logger, setup_logging
from ricky.reachy.audio import AudioDevice, Motion
from ricky.session.conversation import Conversation
from ricky.session.output import ResponseOutput
from ricky.voice.input import VoiceInput
from ricky.voice.stt import SpeechToText
from ricky.voice.tts import TextToSpeech
from ricky.voice.vad import VoiceActivityDetector
from ricky.voice.wake_words import WakeWords

logger = get_logger()


class RickyApp:
    def __init__(
        self,
        *,
        config: Config,
        audio: AudioDevice,
        motion: Motion,
        tts: TextToSpeech,
        stt: SpeechToText,
        vad: VoiceActivityDetector,
        completion: Completion,
        history: History,
    ) -> None:
        self.config = config
        self.audio = audio
        self.motion = motion
        self.history = history

        agent = Agent(
            completion,
            history,
            [
                Move(list(motion.moves)),
                WebSearch(config.exa_api_key),
                WebFetch(config.exa_api_key),
                Weather(),
                CurrentTime(config.timezone),
                Sleep(),
            ],
            max_iterations=config.max_iterations,
        )
        self.agent = agent
        self.output = ResponseOutput(tts, audio, motion)
        self.conversation = Conversation(agent, history, self.output, motion)
        self.voice = VoiceInput(
            audio,
            vad,
            stt,
            motion,
            self.conversation,
            wake_words=WakeWords(
                list(config.wake_word_phrases),
                min_remainder_len=config.wake_min_remainder_len,
            ),
        )

    @staticmethod
    def from_config(config: Config) -> "RickyApp":
        logger.info("building ricky", api_url=config.api_url, timezone=str(config.timezone))
        raise NotImplementedError(
            "hardware backends (audio/motion/stt/tts/completion) not integrated yet"
        )

    async def run(self) -> None:
        async with asyncio.TaskGroup() as tg:
            for task in [self.voice.run]:
                tg.create_task(task())


def main() -> None:
    args = _parse_args()
    match args.command:
        case "run":
            _cmd_run(args)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="ricky")
    parser.set_defaults(command="run")

    subparsers = parser.add_subparsers(dest="command")
    run = subparsers.add_parser("run", help="run the assistant")  # noqa: F841

    return parser.parse_args()


def _cmd_run(args: argparse.Namespace) -> None:  # noqa: ARG001
    config = Config()
    setup_logging(level=config.log_level.upper())
    asyncio.run(_run(config))


async def _run(config: Config) -> None:
    app = RickyApp.from_config(config)
    await app.run()


if __name__ == "__main__":
    main()
