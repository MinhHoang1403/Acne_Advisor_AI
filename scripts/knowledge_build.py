"""Operator CLI cho build, validate, activate, finalize và xem knowledge status.

``status`` và ``validate --offline`` không ghi datastore. ``build`` tạo candidate
collections/cache/manifest; ``--activate`` còn chuyển Qdrant aliases và thay entity
graph nên bắt buộc có rollback artifacts. Chi tiết side effect thuộc
``src.ingestion.pipeline``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.database.locks import KnowledgeLockBusy, knowledge_write_lock  # noqa: E402
from src.ingestion.pipeline import (  # noqa: E402
    activate_knowledge,
    build_knowledge,
    finalize_knowledge_activation,
    inspect_embedding_cache_reuse,
    knowledge_status,
    validate_knowledge,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build, validate, or inspect the knowledge index.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    build = subparsers.add_parser("build", help="Build immutable Qdrant candidates.")
    build.add_argument("--source", type=Path, default=Path("sample_data"))
    build.add_argument("--replace-candidate", action="store_true")
    build.add_argument(
        "--activate",
        action="store_true",
        help="Activate the validated candidate after building it.",
    )
    build.add_argument(
        "--rollback-root",
        type=Path,
        help="Verified pre-mutation Qdrant/Neo4j backup required by --activate.",
    )
    build.add_argument(
        "--allow-empty-bootstrap",
        action="store_true",
        help="Allow --activate without --rollback-root only when Qdrant logical collections/aliases and Neo4j are empty.",
    )
    validate = subparsers.add_parser("validate", help="Run layered knowledge-build validation.")
    validate.add_argument("--source", type=Path, default=Path("sample_data"))
    validate.add_argument("--offline", action="store_true")
    subparsers.add_parser(
        "inspect-cache",
        help="Verify parser and embedding cache reuse without provider or datastore calls.",
    )
    subparsers.add_parser(
        "finalize-activation",
        help="Validate an activated live build and atomically finalize its manifest.",
    )
    subparsers.add_parser("status", help="Show expected and current build identity.")
    return parser.parse_args(argv)


# Lệnh ghi datastore phải giữ khóa ghi kho để không chạy chồng với job của trang quản trị.
_WRITE_COMMANDS = {"build", "finalize-activation"}


async def async_main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.command not in _WRITE_COMMANDS:
        return await _run_command(args)
    try:
        async with knowledge_write_lock():
            return await _run_command(args)
    except KnowledgeLockBusy as exc:
        print(str(exc), file=sys.stderr)
        return 3


async def _run_command(args: argparse.Namespace) -> int:
    if args.command == "build":
        if args.activate and args.rollback_root is None and not args.allow_empty_bootstrap:
            raise SystemExit("--activate requires --rollback-root or --allow-empty-bootstrap")
        result = await build_knowledge(
            source_dir=args.source, replace_candidate=args.replace_candidate
        )
        if args.activate:
            result = await activate_knowledge(
                source_dir=args.source,
                rollback_root=args.rollback_root,
                allow_empty_bootstrap=args.allow_empty_bootstrap,
            )
    elif args.command == "validate":
        result = await validate_knowledge(source_dir=args.source, live=not args.offline)
    elif args.command == "inspect-cache":
        result = await inspect_embedding_cache_reuse()
    elif args.command == "finalize-activation":
        result = await finalize_knowledge_activation()
    else:
        result = await knowledge_status()
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0 if result.get("passed", result.get("offline_validation", True)) else 1


def cli() -> int:
    return asyncio.run(async_main())


if __name__ == "__main__":
    raise SystemExit(cli())
