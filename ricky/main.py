import argparse

from ricky.logging import get_logger, setup_logging

logger = get_logger()


def main() -> None:
    setup_logging(level="info")

    parser = argparse.ArgumentParser(prog="ricky")
    parser.set_defaults(command="run")

    subparsers = parser.add_subparsers(dest="command")
    subparsers.add_parser("run", help="run the assistant")

    args = parser.parse_args()

    match args.command:
        case "run":
            _cmd_run(args)


def _cmd_run(_args: argparse.Namespace) -> None:
    logger.info("hello world")


if __name__ == "__main__":
    main()
