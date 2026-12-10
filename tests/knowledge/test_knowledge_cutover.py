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


async def test_activation_writes_new_build_chunks_into_lexical_graph(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Tài liệu nạp từ trang quản trị đi qua activate_knowledge nên đoạn của build mới phải
    được ghi vào đồ thị Neo4j cùng build ID, trước khi chuyển alias Qdrant."""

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
    uploaded_chunks = [{"point_id": "uploaded-doc-chunk-1"}, {"point_id": "uploaded-doc-chunk-2"}]
    calls: dict[str, object] = {}

    async def passed_validation(**_: object) -> dict[str, object]:
        return {"passed": True, "errors": []}

    async def prepared(**_: object) -> dict[str, object]:
        return {
            "identity": SimpleNamespace(build_id=build_id),
            "graph_records": {"nodes": [], "relationships": []},
            "compiled": SimpleNamespace(records=uploaded_chunks),
        }

    class BothCandidates:
        def __init__(self, **_: object) -> None:
            pass

        async def get_collections(self) -> SimpleNamespace:
            names = manifest["collections"].values()
            return SimpleNamespace(collections=[SimpleNamespace(name=name) for name in names])

        async def close(self) -> None:
            return None

    class FakeDriver:
        async def close(self) -> None:
            return None

    async def replace_entity_graph(driver: object, records: object, *, build_id: str) -> dict:
        return {"validation": {"passed": True, "errors": []}}

    def build_lexical(records: object, *, build_id: str) -> dict[str, object]:
        calls["lexical_input"] = (list(records), build_id)
        return {"records_for": build_id}

    class StopAfterGraph(Exception):
        pass

    async def sync_lexical(driver: object, records: object, *, build_id: str) -> dict:
        calls["synced"] = (records, build_id)
        raise StopAfterGraph

    monkeypatch.setattr(pipeline, "_verify_rollback_artifacts", lambda root: None)
    monkeypatch.setattr(pipeline, "validate_knowledge", passed_validation)
    monkeypatch.setattr(pipeline, "load_build_manifest", lambda path: dict(manifest))
    monkeypatch.setattr(pipeline, "prepare_knowledge", prepared)
    monkeypatch.setattr(pipeline, "AsyncQdrantClient", BothCandidates)
    monkeypatch.setattr(pipeline, "get_neo4j_driver", FakeDriver)
    monkeypatch.setattr(pipeline, "replace_entity_graph", replace_entity_graph)
    monkeypatch.setattr(pipeline, "build_lexical_graph_records", build_lexical)
    monkeypatch.setattr(pipeline, "sync_lexical_graph_to_neo4j", sync_lexical)

    with pytest.raises(StopAfterGraph):
        await pipeline.activate_knowledge(rollback_root=tmp_path)

    assert calls["lexical_input"] == (uploaded_chunks, build_id)
    assert calls["synced"] == ({"records_for": build_id}, build_id)
