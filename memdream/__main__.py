"""MemDream's command line.

    python -m memdream prompts ./prompts      copy the built-in prompts to read or edit
    python -m memdream prompts --list         show what each prompt decides
    python -m memdream inspect --user alice   what MemDream holds about a user, and why

You do not need these files to use MemDream: pass `instructions="..."` and the
built-in rules are used for every step. Copy them out when you want to see
exactly what is sent to the model, or to replace one step's rules with your
own (`MemDream(prompts={"extraction": "..."})` or `prompts="./prompts"`).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any


def template_dir() -> Path:
    from memdream.engine.core.prompts import builtin_dir

    found = builtin_dir()
    if found is None:
        raise SystemExit(
            "The built-in prompts are not bundled with this install. Copy them from\n"
            "https://github.com/Mamlesh18/MemDream/tree/main/prompts"
        )
    return found


def copy_prompts(target: Path, *, force: bool = False) -> int:
    import shutil

    source = template_dir()
    target.mkdir(parents=True, exist_ok=True)

    from memdream.engine.core.prompts import PROMPT_NAMES

    # Named rather than globbed, so what lands in the directory is exactly the
    # set MemDream can ask for. The README beside them comes too, as its
    # documentation.
    written, skipped = [], []
    for name in [f"{prompt}.md" for prompt in PROMPT_NAMES] + ["README.md"]:
        path = source / name
        if not path.is_file():
            continue
        destination = target / name
        # Never overwrite an edited prompt: this command is run again whenever
        # someone forgets whether they already have them.
        if destination.exists() and not force:
            skipped.append(name)
            continue
        shutil.copyfile(path, destination)
        written.append(name)

    for name in written:
        print(f"  wrote   {target / name}")
    for name in skipped:
        print(f"  kept    {target / name}  (already there; --force to replace)")

    if written:
        copied = [name for name in written if name != "README.md"]
        print(f"\n{len(copied)} prompt(s) copied. Now point MemDream at them:")
        print(f"    DREAM_PROMPTS_DIR={target}")
        print(f"    MemDream(prompts={str(target)!r})")
        print("\nThey work as they are. Edit them for your product — start with")
        print("extraction.md, which decides what is worth remembering at all.")
    elif skipped:
        print(f"\nNothing to do: {target} already has prompts.")
    return 0


def list_prompts() -> int:
    from memdream.engine.core.prompts import PROMPT_PURPOSE

    print("MemDream asks for these prompts. Which are required depends on your")
    print("configuration: staged decisions need supersede + merge instead of")
    print("decision, and synthesis and compaction only when enabled.\n")
    for name, purpose in PROMPT_PURPOSE.items():
        print(f"  {name:<11} {purpose}")
    print("\nEach must return the JSON shape MemDream appends to your prompt;")
    print("see docs/prompts.md.")
    return 0


# --------------------------------------------------------------------------- #
# inspect
# --------------------------------------------------------------------------- #

#: Inspect reads; it never calls the model. When no instructions are configured
#: this stands in so the read-only client can be built.
_READ_ONLY_INSTRUCTIONS = "Read-only inspection: no memories are written."


async def collect(mem: Any, *, decisions: int = 20, memories: int = 500) -> dict[str, Any]:
    """Everything `inspect` shows, from the public API only.

    `mem` is an `AsyncMemDream` already scoped to the user.
    """
    records = await mem.list(
        status=["active", "superseded", "merged", "expired"], limit=memories
    )
    by_id = {record.memory_id: record for record in records}

    def row(record: Any) -> dict[str, Any]:
        return {
            "memory_id": record.memory_id,
            "type": record.memory_type,
            "status": record.status,
            "importance": record.importance,
            "created_at": record.created_at.isoformat() if record.created_at else None,
            "content": record.content,
        }

    active = [row(r) for r in records if r.status == "active"]
    replaced = []
    for record in records:
        if record.status == "active":
            continue
        successor_id = record.superseded_by or record.merged_into
        successor = by_id.get(successor_id) if successor_id else None
        replaced.append({
            **row(record),
            "replaced_by": successor_id,
            "replaced_by_content": successor.content if successor else None,
        })

    log = await mem.audit(limit=decisions)
    return {
        "active": active,
        "replaced": replaced,
        "decisions": [
            {
                "timestamp": entry.get("timestamp"),
                "action": entry.get("action"),
                "reason": entry.get("reason"),
                "input": entry.get("inputContent"),
                "memory_id": entry.get("memoryId"),
                "targets": entry.get("targetMemoryIds") or [],
            }
            for entry in log
        ],
    }


def _short(text: str | None, width: int = 90) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= width else text[: width - 1] + "…"


def render(report: dict[str, Any], user: str) -> str:
    lines = [f"MemDream memory for user {user!r}", ""]
    lines.append(f"Active ({len(report['active'])})")
    if not report["active"]:
        lines.append("  (none)")
    for m in sorted(report["active"], key=lambda m: -m["importance"]):
        date = (m["created_at"] or "")[:10]
        lines.append(f"  [{m['type']:<10} {m['importance']:.2f} {date}] {_short(m['content'])}")

    lines += ["", f"Replaced ({len(report['replaced'])})"]
    if not report["replaced"]:
        lines.append("  (none)")
    for m in report["replaced"]:
        lines.append(f"  [{m['status']}] {_short(m['content'])}")
        if m["replaced_by"]:
            lines.append(f"      -> {_short(m['replaced_by_content'] or m['replaced_by'])}")

    lines += ["", f"Last {len(report['decisions'])} decisions (newest first)"]
    if not report["decisions"]:
        lines.append("  (none)")
    for d in report["decisions"]:
        when = str(d["timestamp"] or "")[:19].replace("T", " ")
        lines.append(f"  {when}  {d['action']:<9} {_short(d['input'], 60)}")
        if d["reason"]:
            lines.append(f"      why: {_short(d['reason'], 84)}")
    return "\n".join(lines)


def inspect_user(args: argparse.Namespace) -> int:
    import asyncio
    import json
    import os

    from memdream import AsyncMemDream

    overrides: dict[str, Any] = {}
    if args.database:
        overrides["database"] = args.database
    if not os.environ.get("DREAM_INSTRUCTIONS"):
        overrides["instructions"] = _READ_ONLY_INSTRUCTIONS

    async def run() -> dict[str, Any]:
        mem = AsyncMemDream(
            user_id=args.user, agent_id=args.agent, auto_dream=False, **overrides
        )
        try:
            return await collect(mem, decisions=args.limit)
        finally:
            await mem.close()

    report = asyncio.run(run())
    if args.json:
        print(json.dumps({"user": args.user, "agent": args.agent, **report},
                         indent=2, default=str))
    else:
        print(render(report, args.user))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="memdream", description=__doc__.split("\n")[0])
    subcommands = parser.add_subparsers(dest="command", required=True)

    prompts = subcommands.add_parser("prompts", help="copy the built-in prompts")
    prompts.add_argument("directory", nargs="?", default="./prompts",
                         help="where to copy them (default: ./prompts)")
    prompts.add_argument("--force", action="store_true", help="overwrite existing files")
    prompts.add_argument("--list", action="store_true", dest="show",
                         help="list the prompts and what each decides")

    inspect = subcommands.add_parser(
        "inspect", help="show a user's memories and the decisions behind them",
        description="Uses your DREAM_* settings (environment or .env). Read-only.",
    )
    inspect.add_argument("--user", required=True, help="the user_id to inspect")
    inspect.add_argument("--agent", default=None, help="agent_id, if you scope by agent")
    inspect.add_argument("--limit", type=int, default=20,
                         help="how many recent decisions to show (default: 20)")
    inspect.add_argument("--database", default=None,
                         help="override DREAM_DATABASE, e.g. mongodb://localhost:27017/memdream")
    inspect.add_argument("--json", action="store_true", help="machine-readable output")

    args = parser.parse_args(argv)
    if args.command == "inspect":
        return inspect_user(args)
    if args.command == "prompts":
        return list_prompts() if args.show else copy_prompts(Path(args.directory), force=args.force)
    return 1


if __name__ == "__main__":
    sys.exit(main())
