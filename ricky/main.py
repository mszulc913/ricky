import argparse
import asyncio
import json
import sys
from contextlib import suppress
from functools import partial
from pathlib import Path

from ricky.config import (
    Config,
    ConfigError,
    ConfigStore,
    config_dump,
    format_settings,
    open_config_store,
)
from ricky.deploy import DeployError, ShellHost, deploy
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
            case "reachy":
                RickyApp(_build_config_store(debug=args.debug)).wrapped_run()
            case "local":
                with suppress(KeyboardInterrupt):
                    asyncio.run(_run_local(_build_config_store(debug=args.debug), text=args.text))
            case "deploy":
                setup_logging(level="debug" if args.debug else "info")
                deploy(
                    ShellHost(None if args.local else args.target),
                    config=open_config_store().current if args.copy_settings else None,
                    dashboard_endpoint=args.dashboard_endpoint,
                    project_root=args.project_root,
                )
            case "config":
                try:
                    config = _build_config_store(debug=False).current
                except ConfigError as e:
                    sys.stderr.write(f"{e}\n")
                    sys.stdout.write(format_settings(None))
                    raise SystemExit(1) from None
                sys.stdout.write(format_settings(config))
            case "default-config":
                _print_default_config()
    except (ConfigError, DeployError) as e:
        raise SystemExit(str(e)) from None


def _build_config_store(*, debug: bool) -> ConfigStore:
    return open_config_store(overrides={"log_level": "debug"} if debug else None)


async def _run_local(config_store: ConfigStore, *, text: bool) -> None:
    config = config_store.current
    setup_logging(level=config.log_level)
    logger.info(
        "starting ricky without a robot",
        model=config.llm.model,
        input="text" if text else "voice",
    )
    await serve(
        config_store=config_store,
        audio=None if text else partial(_build_audio, config_store),
        motion=ConsoleMotionDevice,
        lines=stdin_lines if text else None,
    )


def _build_audio(config_store: ConfigStore) -> HostAudioDevice:
    return HostAudioDevice(
        input_device=config_store.current.audio.input_device,
        output_device=config_store.current.audio.output_device,
    )


def _print_default_config() -> None:
    sys.stdout.write(json.dumps(config_dump(Config()), indent=2) + "\n")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="ricky")
    parser.add_argument("--debug", action="store_true", help="log at debug level")
    parser.set_defaults(text=False)

    subparsers = parser.add_subparsers(dest="command")
    subparsers.add_parser("reachy", help="run the assistant on a robot")

    local = subparsers.add_parser("local", help="run the assistant without a robot")
    local.add_argument(
        "--text",
        action="store_true",
        help="read stdin instead of the microphone, and print instead of speaking",
    )

    subparsers.add_parser("config", help="list the available settings with descriptions")

    deploy_parser = subparsers.add_parser(
        "deploy", help="install and restart ricky and its collector on the robot"
    )
    host = deploy_parser.add_mutually_exclusive_group()
    host.add_argument(
        "--target",
        default="pollen@reachy-mini.local",
        help="SSH destination of the robot, for example pollen@reachy.local",
    )
    host.add_argument(
        "--local",
        action="store_true",
        help="deploy on this host instead of over SSH",
    )
    deploy_parser.add_argument(
        "--dashboard-endpoint",
        help=(
            "OTLP endpoint of the dashboard the robot's collector forwards to, for example "
            "http://192.168.1.14:4318, or here:4318 for a dashboard on this computer. "
            "Omit to deploy without a collector and turn telemetry off"
        ),
    )
    deploy_parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(),
        help="source checkout to deploy from, defaults to the current directory",
    )
    deploy_parser.add_argument(
        "--copy-settings",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="copy ricky's settings to the robot",
    )

    subparsers.add_parser("default-config", help="print a default settings file to stdout")

    args = parser.parse_args()
    args.command = args.command or "reachy"
    return args


if __name__ == "__main__":
    main()
