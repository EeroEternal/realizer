"""Terminal loop for driving a session without the web UI.

    python -m realizer.cli --location "Tokyo night street, neon signs"
"""

from __future__ import annotations

import argparse
import asyncio
import sys

from .config import Settings
from .pricing import active_model
from .session import Engine, EngineError

QUICK = {
    "w": "往前走",
    "a": "左转",
    "d": "右转",
    "s": "停下观察",
}


async def main_async(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    if args.provider:
        settings.h3_provider = args.provider
    if args.director:
        settings.director = args.director

    engine = Engine(settings)
    session = engine.new_session(
        args.location,
        auto_advance=False,
        prefetch=args.prefetch,
        max_shots=args.max_shots,
    )
    print(
        f"session {session.id}  provider={settings.h3_provider} model={active_model(settings)}"
    )
    print("输入意图后回车；w/a/s/d 为快捷方向，q 退出。")

    try:
        while True:
            try:
                raw = input("\n> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not raw:
                continue
            if raw.lower() in {"q", "quit", "exit"}:
                break
            intent = QUICK.get(raw.lower(), raw)

            try:
                shot = await engine.act_and_run(session.id, intent)
            except EngineError as exc:
                print(f"! {exc}")
                continue

            print(f"  [{shot.index}] {shot.plan.mode} {shot.plan.duration}s :: {shot.plan.prompt}")
            if shot.status == "ready":
                print(f"  ready in {shot.latency:.1f}s -> {shot.clip_path}")
                print(f"  last frame -> {shot.last_frame_path}")
            else:
                print(f"  {shot.status}: {shot.error}")
    finally:
        await engine.aclose()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Realizer terminal loop")
    parser.add_argument("--location", required=True, help="初始场景描述")
    parser.add_argument("--provider", choices=["minimax", "sand", "omni", "mock"], default=None)
    parser.add_argument("--director", choices=["auto", "llm", "rule"], default=None)
    parser.add_argument("--max-shots", type=int, default=12)
    parser.add_argument(
        "--prefetch",
        action="store_true",
        help="guess the next intent and generate it ahead of time (a wrong guess is billed)",
    )
    args = parser.parse_args()
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    sys.exit(main())
