"""Quản lý bộ tài liệu: kho đang chạy không bị chạm tới khi job thất bại và tài liệu gốc luôn được bảo vệ."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

import src.ingestion.pipeline as pipeline
from src.ingestion import library
from src.ingestion.build import compute_build_identity
from src.ingestion.library import LibraryError, LibraryPaths
from src.ingestion.manifest import load_build_manifest
from src.ingestion.source_manifest import sha256_file

REPO_ROOT = Path(__file__).resolve().parents[2]
TAXONOMY = REPO_ROOT / "data" / "taxonomy" / "drug_aliases.yaml"


def _identity(manifest_path: Path) -> str:
    return compute_build_identity(manifest_path, TAXONOMY).build_id


def _live_build(paths: LibraryPaths) -> str:
    return load_build_manifest(paths.build_manifest)["build_id"]


def _live_manifest(build_id: str, sources: list[dict]) -> dict:
    return {
        "schema": "phase1_build_manifest",
        "status": "activated",
        "build_id": build_id,
        "created_at": "2026-12-01T00:00:00+00:00",
        "counts": {"knowledge_chunks": 10, "sources": len(sources)},
        "sources": sources,
        "collections": {
            "knowledge_physical": f"acne_knowledge__{build_id}",
            "entity_physical": f"acne_entities__{build_id}",
        },
    }


@pytest.fixture
def paths(tmp_path) -> LibraryPaths:
    source_dir = tmp_path / "sample_data"
    source_dir.mkdir()
    base = source_dir / "base.json"
    base.write_text('[{"raw_text": "Adapalene"}]', encoding="utf-8")
    manifest = tmp_path / "sources" / "manifest.yaml"
    manifest.parent.mkdir()
    manifest.write_text(
        yaml.dump(
            {
                "schema": "phase1_source_manifest",
                "schema_version": 2,
                "sources": [
                    {
                        "source_id": "base_dataset",
                        "title": "Bộ dữ liệu gốc",
                        "authority": "Curated",
                        "source_type": "curated_structured_acne_corpus",
                        "version_date": "2026-11-19",
                        "original_url": "https://example.test/base",
                        "local_filename": "base.json",
                        "media_type": "application/json",
                        "sha256": sha256_file(base),
                    }
                ],
            },
            Dumper=library._IndentedDumper,
            allow_unicode=True,
            sort_keys=False,
            width=1000,
        ),
        encoding="utf-8",
    )
    build_manifest = tmp_path / "knowledge_build_manifest.json"
    build_manifest.write_text(
        json.dumps(_live_manifest(_identity(manifest), [{"source_id": "base_dataset", "chunk_count": 10}])),
        encoding="utf-8",
    )
    return LibraryPaths(
        source_dir=source_dir,
        source_manifest=manifest,
        build_manifest=build_manifest,
        taxonomy=TAXONOMY,
        root=tmp_path / "ingestion",
    )


class FakePipeline:
    """Thay build/activate/finalize thật (cần Qdrant, Neo4j, quota embedding)."""

    def __init__(self, monkeypatch, paths: LibraryPaths, *, fail_at: str | None = None) -> None:
        self.fail_at = fail_at
        self.activations: list[tuple[Path, Path]] = []
        self.builds: list[str] = []
        # Collection Qdrant giả: build đang phục vụ và mọi build đã tạo.
        self.collections = {_live_build(paths)}
        monkeypatch.setattr(pipeline, "build_knowledge", self.build)
        monkeypatch.setattr(library, "_retained_build_available", self.retained)
        monkeypatch.setattr(pipeline, "activate_knowledge", self.activate)
        monkeypatch.setattr(pipeline, "finalize_knowledge_activation", self.finalize)

    async def build(self, *, source_dir, manifest_path):
        if self.fail_at == "build":
            raise RuntimeError("embedding quota exhausted")
        source_manifest = source_dir.parent / "sources" / "manifest.yaml"
        raw = yaml.safe_load(source_manifest.read_text(encoding="utf-8"))
        build_id = _identity(source_manifest)
        self.builds.append(build_id)
        self.collections.add(build_id)
        manifest_path.write_text(
            json.dumps(
                {
                    **_live_manifest(
                        build_id,
                        [{"source_id": item["source_id"], "chunk_count": 3} for item in raw["sources"]],
                    ),
                    "status": "candidate",
                }
            ),
            encoding="utf-8",
        )

    async def activate(self, *, source_dir, manifest_path, retained_build_manifest):
        self.activations.append((manifest_path, retained_build_manifest))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["status"] = "activated"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    async def retained(self, paths: LibraryPaths, build_id: str) -> bool:
        return (paths.build_archive / f"{build_id}.json").is_file() and build_id in self.collections

    async def finalize(self, *, manifest_path, source_dir):
        if self.fail_at == "finalize":
            raise RuntimeError("live validation failed")


def _snapshot(paths: LibraryPaths) -> tuple[bytes, bytes, list[str]]:
    return (
        paths.source_manifest.read_bytes(),
        paths.build_manifest.read_bytes(),
        sorted(path.name for path in paths.source_dir.iterdir()),
    )


def _add(paths: LibraryPaths, content: bytes = b"# Benzoyl peroxide\n\nBoi buoi toi.", name: str = "bp.txt"):
    return library.create_job(
        "add", actor="Admin", paths=paths, title="Benzoyl peroxide", filename=name, content=content
    )


@pytest.mark.asyncio
async def test_add_document_builds_then_swaps_live_manifest(paths, monkeypatch):
    fake = FakePipeline(monkeypatch, paths)
    original = _live_build(paths)
    job = _add(paths)
    assert job["status"] == "queued"
    # Tạo job chưa làm thay đổi kho.
    assert library.list_documents(paths)["active_build"]["build_id"] == original

    finished = await library.run_job(job["id"], paths)

    assert finished["status"] == "succeeded", finished
    documents = library.list_documents(paths)["documents"]
    added = next(item for item in documents if item["source_id"] == job["source_id"])
    assert added["title"] == "Benzoyl peroxide" and added["protected"] is False
    assert (paths.source_dir / added["filename"]).is_file()
    live = load_build_manifest(paths.build_manifest)
    assert live["build_id"] == finished["build_id"] == fake.builds[0] != original
    assert live["status"] == "activated"
    # Build cũ được giữ làm đường lùi khi kích hoạt build mới.
    assert fake.activations[0][1].name == "build_manifest.before.json"
    assert finished["previous_build_id"] == original
    assert json.loads(paths.ledger.read_text(encoding="utf-8")) == [finished["build_id"]]


@pytest.mark.asyncio
async def test_removing_the_new_document_reactivates_the_original_build_without_rebuilding(
    paths, monkeypatch
):
    fake = FakePipeline(monkeypatch, paths)
    before = _snapshot(paths)
    original = _live_build(paths)
    added = await library.run_job(_add(paths)["id"], paths)

    delete = library.create_job("delete", actor="Owner", paths=paths, source_id=added["source_id"])
    removed = await library.run_job(delete["id"], paths)

    assert removed["status"] == "succeeded" and removed.get("reused_build") is True
    # Chỉ một lần build (lúc nạp); lúc xóa dùng lại build gốc, không ghi đè collection của nó.
    assert fake.builds == [added["build_id"]]
    assert _live_build(paths) == original
    # Build gốc không vào sổ build của trang quản trị nên không bao giờ bị dọn.
    assert json.loads(paths.ledger.read_text(encoding="utf-8")) == [added["build_id"]]
    # Source manifest, build manifest (kể cả hồ sơ kích hoạt gốc) và thư mục nguồn trở về
    # đúng từng byte như trước khi nạp: bộ tài liệu gốc không bị ảnh hưởng.
    assert _snapshot(paths) == before


@pytest.mark.asyncio
async def test_failed_build_leaves_running_knowledge_untouched(paths, monkeypatch):
    fake = FakePipeline(monkeypatch, paths, fail_at="build")
    before = _snapshot(paths)
    job = _add(paths)

    finished = await library.run_job(job["id"], paths)

    assert finished["status"] == "failed" and finished["stage"] == "rolled_back"
    assert "embedding quota exhausted" in finished["error"]
    assert _snapshot(paths) == before
    assert fake.activations == []


@pytest.mark.asyncio
async def test_failure_after_cutover_reactivates_previous_build(paths, monkeypatch):
    fake = FakePipeline(monkeypatch, paths, fail_at="finalize")
    before = _snapshot(paths)
    job = _add(paths)

    finished = await library.run_job(job["id"], paths)

    assert finished["status"] == "failed" and finished["stage"] == "rolled_back"
    assert _snapshot(paths) == before
    assert len(fake.activations) == 2
    rollback_manifest, retained = fake.activations[1]
    assert rollback_manifest.name == "build_manifest.rollback.json"
    assert json.loads(rollback_manifest.read_text(encoding="utf-8"))["build_id"] == _live_build(paths)
    assert retained.name == "build_manifest.before.json"


@pytest.mark.asyncio
async def test_update_and_delete_uploaded_document(paths, monkeypatch):
    FakePipeline(monkeypatch, paths)
    added = await library.run_job(_add(paths)["id"], paths)
    source_id = added["source_id"]

    update = library.create_job(
        "update", actor="Owner", paths=paths, source_id=source_id, title="BPO 2,5%"
    )
    assert update["changes"] == {"title": "BPO 2,5%"}
    assert (await library.run_job(update["id"], paths))["status"] == "succeeded"
    document = next(
        item for item in library.list_documents(paths)["documents"] if item["source_id"] == source_id
    )
    assert document["title"] == "BPO 2,5%"

    delete = library.create_job("delete", actor="Owner", paths=paths, source_id=source_id)
    deleted = await library.run_job(delete["id"], paths)
    assert deleted["status"] == "succeeded"
    assert [item["source_id"] for item in library.list_documents(paths)["documents"]] == ["base_dataset"]
    # File cũ được cất vào thư mục job thay vì xóa hẳn.
    assert not (paths.source_dir / document["filename"]).exists()
    assert (paths.jobs / delete["id"] / f"retired_{document['filename']}").is_file()


def test_original_documents_cannot_be_edited_or_deleted(paths):
    for kind in ("update", "delete"):
        with pytest.raises(LibraryError) as error:
            library.create_job(kind, actor="Owner", paths=paths, source_id="base_dataset", title="X")
        assert error.value.code == "document_protected"
    assert library.list_documents(paths)["documents"][0]["protected"] is True


def test_upload_validation(paths):
    with pytest.raises(LibraryError) as error:
        _add(paths, name="virus.exe")
    assert error.value.code == "unsupported_type"
    with pytest.raises(LibraryError) as error:
        _add(paths, content=b"")
    assert error.value.code == "empty_file"
    with pytest.raises(LibraryError) as error:
        _add(paths, content=(paths.source_dir / "base.json").read_bytes(), name="copy.json")
    assert error.value.code == "duplicate_document"
    with pytest.raises(LibraryError) as error:
        library.create_job(
            "add", actor="A", paths=paths, filename="a.txt", content=b"x", original_url="javascript:alert(1)"
        )
    assert error.value.code == "invalid_url"


def test_only_one_job_at_a_time(paths):
    _add(paths)
    with pytest.raises(LibraryError) as error:
        _add(paths, content=b"other", name="other.txt")
    assert error.value.code == "job_running"


@pytest.mark.asyncio
async def test_interrupted_job_is_recovered(paths, monkeypatch):
    fake = FakePipeline(monkeypatch, paths)
    before = _snapshot(paths)
    job = _add(paths)
    # Giả lập tiến trình con bị ngắt ngay sau khi đã sửa manifest và bắt đầu cutover.
    runner = library._Job(job["id"], paths)
    runner.stage("activating", "...")
    import shutil

    shutil.copy2(paths.source_manifest, runner.dir / "source_manifest.before.yaml")
    shutil.copy2(paths.build_manifest, runner.dir / "build_manifest.before.json")
    library._apply_change(runner)
    runner.update(activation_started=True)

    assert library.interrupted_jobs(paths) == [job["id"]]
    await library.rollback_job(job["id"], paths, error="interrupted")

    assert library.load_job(job["id"], paths)["status"] == "failed"
    assert _snapshot(paths) == before
    assert len(fake.activations) == 1


@pytest.mark.asyncio
async def test_prune_only_removes_old_admin_builds(paths, monkeypatch):
    deleted: list[str] = []

    class FakeQdrant:
        def __init__(self, **_kwargs):
            pass

        async def get_collections(self):
            names = [f"{prefix}__{build}" for prefix in ("acne_knowledge", "acne_entities") for build in ("b1", "b2", "b3", "official")]
            return type("R", (), {"collections": [type("C", (), {"name": name}) for name in names]})

        async def delete_collection(self, name):
            deleted.append(name)

        async def close(self):
            pass

    monkeypatch.setattr("qdrant_client.AsyncQdrantClient", FakeQdrant)
    paths.root.mkdir(parents=True, exist_ok=True)
    paths.ledger.write_text(json.dumps(["b1", "b2", "b3"]), encoding="utf-8")
    paths.build_archive.mkdir(parents=True)
    (paths.build_archive / "b1.json").write_text("{}", encoding="utf-8")

    # Đang phục vụ b1 (vừa quay lại), build ngay trước là b3: chỉ b2 bị dọn.
    removed = await library.prune_admin_builds(paths, keep={"b1", "b3"})

    assert removed == ["b2"]
    assert sorted(deleted) == ["acne_entities__b2", "acne_knowledge__b2"]
    assert json.loads(paths.ledger.read_text(encoding="utf-8")) == ["b1", "b3"]
    assert (paths.build_archive / "b1.json").is_file()


async def test_job_fails_cleanly_when_the_knowledge_write_lock_is_busy(paths, monkeypatch):
    # CLI đang build giữ khóa: job quản trị không được chạm kho và không được kẹt "queued".
    from contextlib import asynccontextmanager

    from src.database import locks

    @asynccontextmanager
    async def busy_lock():
        raise locks.KnowledgeLockBusy()
        yield  # pragma: no cover

    monkeypatch.setattr(locks, "knowledge_write_lock", busy_lock)
    monkeypatch.setattr(library, "LibraryPaths", lambda: paths)
    pipeline_calls = FakePipeline(monkeypatch, paths)
    before = _snapshot(paths)
    job = _add(paths)

    assert await library._main(["run", job["id"]]) == 1

    finished = library.load_job(job["id"], paths)
    assert finished["status"] == "failed"
    assert finished["message"] == locks.BUSY_MESSAGE
    assert pipeline_calls.builds == [] and pipeline_calls.activations == []
    assert library.active_job(paths) is None
    assert _snapshot(paths)[:2] == before[:2]
