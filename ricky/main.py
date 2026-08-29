import argparse

from ricky.reachy import RickyApp


def main() -> None:
    args = _parse_args()
    match args.command:
        case "run":
            RickyApp().wrapped_run()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="ricky")
    parser.set_defaults(command="run")

    subparsers = parser.add_subparsers(dest="command")
    subparsers.add_parser("run", help="run the assistant")

    return parser.parse_args()


if __name__ == "__main__":
    main()
