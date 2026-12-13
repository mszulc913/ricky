import argparse
import asyncio
import json
import os
import sys
from collections.abc import Sequence
from contextlib import suppress
from datetime import UTC, datetime
from functools import partial
from getpass import getpass
from pathlib import Path
from tempfile import TemporaryDirectory

from ricky.app import RickyApp
from ricky.audit import Finding
from ricky.backup import (
    LATEST,
    PARTIAL_BACKUP_EXIT_CODE,
    BackupError,
    PartialBackupError,
    back_up,
    fetch_backup,
    parse_identities,
    read_identity_file,
)
from ricky.config.cli import format_settings
from ricky.config.dump import default_config_dump
from ricky.config.errors import ConfigError
from ricky.config.store import ConfigStore, open_config_store
from ricky.dashboard.app import run_dashboard
from ricky.dashboard.auth import ensure_token, rotate_token
from ricky.dashboard.errors import DashboardError
from ricky.deploy import DeployError, SettingOverride, deploy, restore
from ricky.input import stdin_lines
from ricky.logging import get_logger, setup_logging
from ricky.remote import RemoteError, ShellHost, SshLogin, require_ricky_command
from ricky.robot.host import ConsoleMotionDevice, HostAudioDevice
from ricky.robot.reachy import open_reachy_audio
from ricky.runtime import serve
from ricky.service import DASHBOARD_SERVICE, RICKY_BINARY, RICKY_LOCAL_SERVICE
from ricky.setup.command import set_up
from ricky.setup.wizard import SECTIONS
from ricky.voice.onnx import download_model
from ricky.voice.tts import TextToSpeechError
from ricky.voice.vad import SILERO_MODEL_URL, SileroVAD
from ricky.voice.wake.openwakeword import WakeModelError
from ricky.wake_record.robot import record_wake_clips_on_robot
from ricky.wake_record.session import (
    DEFAULT_MAX_TAKE_SECONDS,
    WakeRecordingError,
    record_wake_clips,
)

logger = get_logger()

_REMOTE_COMMANDS = ("setup", "config", "dashboard", "backup")
_TARGET_HELP = (
    "SSH destination of the robot, for example pollen@reachy.local; "
    "defaults to RICKY_TARGET, then pollen@reachy-mini.local"
)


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
                with TemporaryDirectory() as directory:
                    _deploy(args, Path(directory))
            case "backup":
                setup_logging(level="debug" if args.debug else "info")
                config = open_config_store().current
                if not config.backup.enabled:
                    logger.info("backups are off, nothing to back up")
                    return
                try:
                    asyncio.run(back_up(config, datetime.now(UTC)))
                except PartialBackupError as e:
                    sys.stderr.write(f"{e}\n")
                    raise SystemExit(PARTIAL_BACKUP_EXIT_CODE) from None
            case "restore":
                setup_logging(level="debug" if args.debug else "info")
                with TemporaryDirectory() as directory:
                    unpacked = _fetch_backup(args, args.backup, Path(directory))
                    restore(ShellHost(None if args.local else args.target), unpacked)
                logger.info("restore complete")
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
            case "setup":
                setup_logging(level="debug" if args.debug else "error")
                with suppress(KeyboardInterrupt):
                    asyncio.run(set_up(open_config_store(), args.sections or SECTIONS))
            case "dashboard":
                setup_logging(level="debug" if args.debug else "info", service=DASHBOARD_SERVICE)
                store = _build_config_store(debug=args.debug)
                if args.rotate_token:
                    sys.stdout.write(rotate_token(store) + "\n")
                elif args.show_token:
                    sys.stdout.write(ensure_token(store) + "\n")
                else:
                    run_dashboard(store)
            case "wake-record" if not args.local:
                setup_logging(level="info")
                with suppress(KeyboardInterrupt):
                    record_wake_clips_on_robot(
                        ShellHost(args.target), args.out, max_take_seconds=args.max_take_seconds
                    )
            case "wake-record":
                setup_logging(level="warning")
                config_store = open_config_store()
                stt = config_store.current.stt
                with suppress(KeyboardInterrupt):
                    asyncio.run(
                        record_wake_clips(
                            open_reachy_audio(config_store.current.audio.processor),
                            lambda: SileroVAD(
                                download_model(SILERO_MODEL_URL),
                                threshold=stt.vad_threshold,
                                release_threshold=stt.vad_release_threshold,
                            ),
                            config_store.stt,
                            args.out,
                            max_take_seconds=args.max_take_seconds,
                        )
                    )
            case "remote":
                setup_logging(level="debug" if args.debug else "info")
                robot = ShellHost(args.target)
                require_ricky_command(robot, [args.remote_command])
                debug = ["--debug"] if args.debug else []
                robot.run_interactive(
                    [str(RICKY_BINARY), *debug, args.remote_command, *args.arguments]
                )
    except (
        BackupError,
        ConfigError,
        DashboardError,
        DeployError,
        RemoteError,
        TextToSpeechError,
        WakeModelError,
        WakeRecordingError,
    ) as e:
        raise SystemExit(str(e)) from None


def _deploy(args: argparse.Namespace, directory: Path) -> None:
    store = open_config_store() if args.copy_settings else None
    host = ShellHost(None if args.local else args.target)
    token = None
    if store is not None:
        token = ensure_token(store)
    urls = deploy(
        host,
        config=store.current if store else None,
        pinned_detected=store.pinned_detected if store else frozenset(),
        confirm=_confirm_overrides if store else None,
        project_root=args.project_root,
        back_up=not args.skip_backup,
        unpacked_backup=(
            None if args.restore is None else _fetch_backup(args, args.restore, directory)
        ),
        login=None if args.local else SshLogin(args.target),
        confirm_fix=_confirm_fix,
    )
    if urls:
        logger.info("dashboard ready", urls=urls, token=token)


def _fetch_backup(args: argparse.Namespace, name: str, directory: Path) -> Path:
    identities = (
        parse_identities(getpass("age private key of the backup: "), "the typed key")
        if args.identity is None
        else read_identity_file(args.identity)
    )
    return asyncio.run(
        fetch_backup(
            open_config_store().current.backup,
            source=args.source,
            name=name,
            identities=identities,
            directory=directory,
        )
    )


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


def _confirm_fix(finding: Finding) -> bool:
    sys.stdout.write(f"\n{finding.risk}\n")
    if finding.fix is None:
        sys.stdout.write(f"{finding.action}.\n")
        return False
    return input(f"{finding.action}? [y/N] ").strip().lower() in {"y", "yes"}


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
        models=[entry.model for entry in config.llm.models],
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
        motion=lambda _failures, _privacy_switch: ConsoleMotionDevice(),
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

    setup_parser = subparsers.add_parser(
        "setup", help="choose the API, language, chat models, speech-to-text models and voices"
    )
    setup_parser.add_argument(
        "sections",
        nargs="*",
        choices=SECTIONS,
        metavar="section",
        help=f"parts to set up, all when none is given: {', '.join(SECTIONS)}",
    )

    subparsers.add_parser("config", help="list the available settings with descriptions")

    deploy_parser = subparsers.add_parser("deploy", help="install and restart ricky on the robot")
    _add_target_arguments(deploy_parser, local_help="deploy on this host instead of over SSH")
    deploy_parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(),
        help="source checkout to deploy from, defaults to the current directory",
    )
    settings_source = deploy_parser.add_mutually_exclusive_group()
    settings_source.add_argument(
        "--copy-settings",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="ask which local settings and files to copy to the robot",
    )
    settings_source.add_argument(
        "--restore",
        nargs="?",
        const=LATEST,
        metavar="BACKUP",
        help=f"restore a backup after the install, {LATEST} when no name is given",
    )
    deploy_parser.add_argument(
        "--skip-backup",
        action="store_true",
        help="deploy without a backup of the robot first",
    )
    _add_backup_fetch_arguments(deploy_parser)

    subparsers.add_parser("backup", help="back up what ricky keeps now")

    restore_parser = subparsers.add_parser(
        "restore", help="restore a backup on the robot; ricky is stopped while it runs"
    )
    restore_parser.add_argument(
        "backup",
        nargs="?",
        default=LATEST,
        help=f"name of the backup, defaults to {LATEST}",
    )
    _add_target_arguments(restore_parser, local_help="restore on this host instead of over SSH")
    _add_backup_fetch_arguments(restore_parser)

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
    _add_target_arguments(
        wake_record_parser, local_help="record through the microphone of this host"
    )
    wake_record_parser.add_argument(
        "--max-take-seconds",
        type=float,
        default=DEFAULT_MAX_TAKE_SECONDS,
        help="longest free take in seconds",
    )

    remote_parser = subparsers.add_parser(
        "remote", help="run a ricky command on the robot over SSH"
    )
    remote_parser.add_argument("--target", default=_default_target(), help=_TARGET_HELP)
    remote_parser.add_argument(
        "remote_command",
        choices=_REMOTE_COMMANDS,
        metavar="command",
        help=f"one of: {', '.join(_REMOTE_COMMANDS)}",
    )
    remote_parser.add_argument(
        "arguments", nargs=argparse.REMAINDER, help="arguments of the command"
    )

    args = parser.parse_args()
    args.command = args.command or "reachy"
    return args


def _add_target_arguments(parser: argparse.ArgumentParser, *, local_help: str) -> None:
    host = parser.add_mutually_exclusive_group()
    host.add_argument("--target", default=_default_target(), help=_TARGET_HELP)
    host.add_argument("--local", action="store_true", help=local_help)


def _default_target() -> str:
    return os.environ.get("RICKY_TARGET", "pollen@reachy-mini.local")


def _add_backup_fetch_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--identity",
        type=Path,
        help=(
            "age identity file with the private key the backup is encrypted to; "
            "without it, ricky asks for the key"
        ),
    )
    parser.add_argument(
        "--from",
        dest="source",
        help="rclone target to read the backup from, defaults to the first backup.destinations",
    )


if __name__ == "__main__":
    main()
