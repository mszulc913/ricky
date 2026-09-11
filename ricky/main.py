import argparse
import asyncio
from contextlib import suppress
from functools import partial

from ricky.config import Config, ConfigError
from ricky.input import stdin_lines
from ricky.logging import get_logger, setup_logging
from ricky.reachy import RickyApp
from ricky.robot.host import ConsoleMotionDevice, HostAudioDevice
from ricky.runtime import serve

logger = get_logger()


def main() -> None:
    args = _parse_args()
    try:
        match args.command:
            case "run":
                RickyApp().wrapped_run()
            case "local":
                with suppress(KeyboardInterrupt):
                    asyncio.run(_local(text=args.text))
    except ConfigError as e:
        raise SystemExit(str(e)) from None


async def _local(*, text: bool) -> None:
    config = Config()
    setup_logging(level=config.log_level)
    logger.info(
        "starting ricky without a robot",
        model=config.llm.model,
        input="text" if text else "voice",
    )
    await serve(
        config,
        audio=None if text else partial(_build_audio, config),
        motion=ConsoleMotionDevice,
        lines=stdin_lines if text else None,
    )


def _build_audio(config: Config) -> HostAudioDevice:
    return HostAudioDevice(
        input_device=config.audio.input_device,
        output_device=config.audio.output_device,
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="ricky")
    parser.set_defaults(command="run", text=False)

    subparsers = parser.add_subparsers(dest="command")
    subparsers.add_parser("run", help="run the assistant on the robot")
    local = subparsers.add_parser("local", help="run the assistant without a robot")
    local.add_argument(
        "--text",
        action="store_true",
        help="read stdin instead of the microphone, and print instead of speaking",
    )

    return parser.parse_args()


if __name__ == "__main__":
    main()
