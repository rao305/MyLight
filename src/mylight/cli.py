"""Command-line entry point for MyLight.

The replay, evaluation and benchmark subcommands are planned for later phases;
this module currently reports the package version and the planned commands.
"""

from __future__ import annotations

import argparse

from mylight import __version__

PLANNED_COMMANDS = {
    "inspect": "mylight inspect --input clip.mp4",
    "replay": "mylight replay --input clip.mp4 --movement left",
    "evaluate": "mylight evaluate --split heldout",
    "benchmark": "mylight benchmark --backend onnx-cpu",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mylight",
        description="Offline lane-aware traffic signal recognition (research prototype).",
    )
    parser.add_argument("--version", action="version", version=f"mylight {__version__}")
    parser.add_argument(
        "command",
        nargs="?",
        choices=sorted(PLANNED_COMMANDS),
        help="subcommand to run (not implemented yet)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    print(f"'{args.command}' is not implemented yet: {PLANNED_COMMANDS[args.command]}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
