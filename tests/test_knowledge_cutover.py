from __future__ import annotations

from pathlib import Path

import pytest

from scripts.knowledge_build import parse_args
from src.ingestion.pipeline import _verify_rollback_artifacts


def test_cutover_requires_qdrant_and_neo4j_rollback_artifacts(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="Qdrant snapshots"):
        _verify_rollback_artifacts(tmp_path)

    snapshots = tmp_path / "qdrant"
    snapshots.mkdir()
    (snapshots / "knowledge.snapshot").write_bytes(b"knowledge")
    (snapshots / "entities.snapshot").write_bytes(b"entities")
    with pytest.raises(RuntimeError, match="Neo4j cold backup"):
        _verify_rollback_artifacts(tmp_path)

    database = tmp_path / "neo4j" / "data" / "databases" / "neo4j"
    database.mkdir(parents=True)
    (database / "store").write_bytes(b"neo4j")
    _verify_rollback_artifacts(tmp_path)


def test_canonical_build_cli_exposes_guarded_activation() -> None:
    root = Path("data/backups/pre-s4a")
    args = parse_args(["build", "--activate", "--rollback-root", str(root)])

    assert args.command == "build"
    assert args.activate is True
    assert args.rollback_root == root


async def test_activation_checks_qdrant_candidates_before_touching_neo4j(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Thiếu candidate Qdrant phải dừng trước khi thay đồ thị Neo4j (tránh lệch build)."""

    from types import SimpleNamespace

    from src.ingestion import pipeline

    build_id = "abcdef0123456789abcd"
    manifest = {
        "build_id": build_id,
        "collections": {
            "knowledge_physical": f"acne_knowledge__{build_id}",
            "entity_physical": f"acne_entities__{build_id}",
        },
    }

    async def passed_validation(**_: object) -> dict[str, object]:
        return {"passed": True, "errors": []}

    async def prepared(**_: object) -> dict[str, object]:
        return {"identity": SimpleNamespace(build_id=build_id)}

    class OnlyKnowledgeCandidate:
        def __init__(self, **_: object) -> None:
            pass

        async def get_collections(self) -> SimpleNamespace:
            return SimpleNamespace(
                collections=[SimpleNamespace(name=manifest["collections"]["knowledge_physical"])]
            )

        async def close(self) -> None:
            return None

    def neo4j_must_not_be_opened() -> None:
        raise AssertionError("Neo4j was modified before the Qdrant candidate check")

    monkeypatch.setattr(pipeline, "_verify_rollback_artifacts", lambda root: None)
    monkeypatch.setattr(pipeline, "validate_knowledge", passed_validation)
    monkeypatch.setattr(pipeline, "load_build_manifest", lambda path: dict(manifest))
    monkeypatch.setattr(pipeline, "prepare_knowledge", prepared)
    monkeypatch.setattr(pipeline, "AsyncQdrantClient", OnlyKnowledgeCandidate)
    monkeypatch.setattr(pipeline, "get_neo4j_driver", neo4j_must_not_be_opened)

    with pytest.raises(RuntimeError, match="Candidate collection missing"):
        await pipeline.activate_knowledge(rollback_root=tmp_path)
