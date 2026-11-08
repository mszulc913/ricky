import argparse
import asyncio
import json
import sys
from collections.abc import Sequence
from contextlib import suppress
from functools import partial
from pathlib import Path

from ricky.config import (
    ConfigError,
    ConfigStore,
    default_config_dump,
    format_settings,
    open_config_store,
)
from ricky.dashboard.app import run_dashboard
from ricky.dashboard.auth import ensure_token, rotate_token
from ricky.dashboard.errors import DashboardError
from ricky.deploy import DeployError, SettingOverride, deploy
from ricky.input import stdin_lines
from ricky.logging import get_logger, setup_logging
from ricky.reachy import RickyApp
from ricky.remote import RemoteError, ShellHost
from ricky.robot.host import ConsoleMotionDevice, HostAudioDevice
from ricky.runtime import serve
from ricky.service import DASHBOARD_SERVICE, RICKY_LOCAL_SERVICE
from ricky.voice.tts import TextToSpeechError
from ricky.voice.wake.openwakeword import WakeModelError
from ricky.wake_record.robot import record_wake_clips_on_robot
from ricky.wake_record.session import (
    DEFAULT_MAX_TAKE_SECONDS,
    WakeRecordingError,
    record_wake_clips,
)

logger = get_logger()


def main() -> None:
    args = _parse_args()
    try:
        match args.command:
            case "reachy":
                _run_on_robot(_build_config_store(debug=args.debug))
            case "local":
                with suppress(KeyboardInterrupt):
                    asyncio.run(_run_local(_build_config_store(debug=args.debug), text=args.text))
            case "deploy":
                setup_logging(level="debug" if args.debug else "info")
                store = open_config_store() if args.copy_settings else None
                host = ShellHost(None if args.local else args.target)
                token = None
                if store is not None:
                    token = ensure_token(store)
                urls = deploy(
                    host,
                    config=store.current if store else None,
                    overridden=store.overridden if store else frozenset(),
                    confirm=_confirm_overrides if store else None,
                    project_root=args.project_root,
                )
                if urls:
                    logger.info("dashboard ready", urls=urls, token=token)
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
            case "dashboard":
                setup_logging(level="debug" if args.debug else "info", service=DASHBOARD_SERVICE)
                store = _build_config_store(debug=args.debug)
                if args.rotate_token:
                    sys.stdout.write(rotate_token(store) + "\n")
                elif args.show_token:
                    sys.stdout.write(ensure_token(store) + "\n")
                else:
                    run_dashboard(store)
            case "wake-record":
                setup_logging(level="info")
                with suppress(KeyboardInterrupt):
                    record_wake_clips_on_robot(
                        ShellHost(args.target), args.out, max_take_seconds=args.max_take_seconds
                    )
            case "wake-record-here":
                setup_logging(level="warning")
                with suppress(KeyboardInterrupt):
                    asyncio.run(
                        record_wake_clips(
                            open_config_store(),
                            args.out,
                            max_take_seconds=args.max_take_seconds,
                        )
                    )
    except (
        ConfigError,
        DashboardError,
        DeployError,
        RemoteError,
        TextToSpeechError,
        WakeModelError,
        WakeRecordingError,
    ) as e:
        raise SystemExit(str(e)) from None


def _run_on_robot(config_store: ConfigStore) -> None:
    try:
        RickyApp(config_store).wrapped_run()
    except Exception:
        logger.exception("ricky stopped on an error")
        raise SystemExit(1) from None


def _build_config_store(*, debug: bool) -> ConfigStore:
    return open_config_store(overrides={"log_level": "debug"} if debug else None)


def _confirm_overrides(overrides: Sequence[SettingOverride]) -> frozenset[str]:
    accepted: set[str] = set()
    for override in overrides:
        new = _show_value(override.new, secret=override.secret)
        if override.source is None:
            current = _show_value(override.current, secret=override.secret)
            question = f"override {override.path} on the robot ({current} -> {new})? [y/N] "
        else:
            question = f'copy "{override.source}" to the robot as {new}? [y/N] '
        if input(question).strip().lower() in {"y", "yes"}:
            accepted.add(override.path)
    return frozenset(accepted)


def _show_value(value: object | None, *, secret: bool) -> str:
    if value is None:
        return "not set"
    if secret:
        return "<set>"
    return json.dumps(value, default=str)


async def _run_local(config_store: ConfigStore, *, text: bool) -> None:
    config = config_store.current
    setup_logging(level=config.log_level, service=RICKY_LOCAL_SERVICE)
    logger.info(
        "starting ricky without a robot",
        model=config.llm.model,
        input="text" if text else "voice",
    )
    await serve(
        config_store=config_store,
        audio=None
        if text
        else partial(
            HostAudioDevice,
            input_device=config.audio.input_device,
            output_device=config.audio.output_device,
        ),
        motion=lambda _failures: ConsoleMotionDevice(),
        lines=stdin_lines if text else None,
    )


def _print_default_config() -> None:
    sys.stdout.write(json.dumps(default_config_dump(), indent=2) + "\n")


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

    deploy_parser = subparsers.add_parser("deploy", help="install and restart ricky on the robot")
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
        "--project-root",
        type=Path,
        default=Path(),
        help="source checkout to deploy from, defaults to the current directory",
    )
    deploy_parser.add_argument(
        "--copy-settings",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="ask which local settings and files to copy to the robot",
    )

    subparsers.add_parser("default-config", help="print a default settings file to stdout")

    dashboard_parser = subparsers.add_parser("dashboard", help="serve the local control panel")
    tokens = dashboard_parser.add_mutually_exclusive_group()
    tokens.add_argument(
        "--show-token", action="store_true", help="print the dashboard token and exit"
    )
    tokens.add_argument(
        "--rotate-token",
        action="store_true",
        help="replace the dashboard token, invalidate cookies, and exit",
    )

    wake_record_parser = subparsers.add_parser(
        "wake-record",
        help=(
            "record wake word clips through the robot's microphone over SSH, guided in the "
            "terminal; ricky is stopped on the robot while you record"
        ),
    )
    wake_record_parser.add_argument(
        "out",
        type=Path,
        help="directory to add the clips to, as positive|negative|ambient",
    )
    wake_record_parser.add_argument(
        "--target",
        default="pollen@reachy-mini.local",
        help="SSH destination of the robot to record on",
    )
    wake_record_parser.add_argument(
        "--max-take-seconds",
        type=float,
        default=DEFAULT_MAX_TAKE_SECONDS,
        help="longest free take in seconds",
    )

    wake_record_here_parser = subparsers.add_parser(
        "wake-record-here",
        help="record wake word clips in this process, guided in the terminal",
    )
    wake_record_here_parser.add_argument(
        "out",
        type=Path,
        help="directory to add the clips to, as positive|negative|ambient",
    )
    wake_record_here_parser.add_argument(
        "--max-take-seconds",
        type=float,
        default=DEFAULT_MAX_TAKE_SECONDS,
        help="longest free take in seconds",
    )

    args = parser.parse_args()
    args.command = args.command or "reachy"
    return args


if __name__ == "__main__":
    main()
