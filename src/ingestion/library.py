"""Quản lý bộ tài liệu của kho tri thức từ trang quản trị.

Mỗi thao tác thêm/sửa/xóa tài liệu là một *job* chạy trong tiến trình con
(``python -m src.ingestion.library run <job_id>``) để phần parse/compile nặng CPU không
chặn API chat. Job đi qua đúng pipeline vận hành sẵn có:

1. sao lưu source manifest và build manifest đang chạy vào thư mục job;
2. sửa ``data/sources/manifest.yaml`` (chép file mới vào ``sample_data``);
3. ``build_knowledge`` ghi candidate manifest RIÊNG trong thư mục job, nên runtime vẫn
   đọc build cũ trong suốt quá trình build;
4. ``activate_knowledge`` với build cũ làm đường lùi (``retained_build_manifest``), rồi
   ``finalize_knowledge_activation``;
5. chỉ khi mọi bước qua mới thay ``data/knowledge_build_manifest.json`` (ghi nguyên tử).

Lỗi ở bất kỳ bước nào: khôi phục source manifest, gỡ file vừa chép và kích hoạt lại build
cũ nếu đã bắt đầu cutover. Mẫu blue-green/alias swap của Qdrant:
https://qdrant.tech/documentation/concepts/collections/#collection-aliases
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import shutil
import sys
import uuid
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Literal

import yaml

from src.ingestion.build import compute_build_identity
from src.ingestion.manifest import load_build_manifest, save_build_manifest
from src.ingestion.parser import SUPPORTED_SOURCE_SUFFIXES
from src.ingestion.pipeline import (
    DEFAULT_BUILD_MANIFEST,
    DEFAULT_SOURCE_DIR,
    DEFAULT_SOURCE_MANIFEST,
    DEFAULT_TAXONOMY,
)

logger = logging.getLogger(__name__)

JobKind = Literal["add", "update", "delete"]
JobStatus = Literal["queued", "running", "succeeded", "failed"]
ACTIVE_STATUSES = frozenset({"queued", "running"})
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
ADMIN_SOURCE_TYPE = "admin_uploaded_document"
DEFAULT_AUTHORITY = "Tài liệu do quản trị viên nạp"
MEDIA_TYPES = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".txt": "text/plain",
    ".md": "text/markdown",
    ".markdown": "text/markdown",
    ".json": "application/json",
}
EDITABLE_FIELDS = ("title", "authority", "original_url")
_SOURCE_BACKUP = "source_manifest.before.yaml"
_BUILD_BACKUP = "build_manifest.before.json"
_CANDIDATE = "build_manifest.candidate.json"
_ROLLBACK = "build_manifest.rollback.json"


class LibraryError(Exception):
    """Lỗi nghiệp vụ có mã ổn định để API trả về cho giao diện."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


@dataclass(frozen=True)
class LibraryPaths:
    source_dir: Path = DEFAULT_SOURCE_DIR
    source_manifest: Path = DEFAULT_SOURCE_MANIFEST
    build_manifest: Path = DEFAULT_BUILD_MANIFEST
    taxonomy: Path = DEFAULT_TAXONOMY
    root: Path = field(default=Path("data/ingestion"))

    @property
    def jobs(self) -> Path:
        return self.root / "jobs"

    @property
    def build_archive(self) -> Path:
        # Bản sao manifest của mọi build từng phục vụ, để quay lại build cũ mà không build lại.
        return self.root / "builds"

    @property
    def ledger(self) -> Path:
        # Danh sách build do trang quản trị tạo; chỉ các build này mới được dọn bớt.
        return self.root / "admin_builds.json"


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def _read_manifest(paths: LibraryPaths) -> dict[str, Any]:
    raw = yaml.safe_load(paths.source_manifest.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("sources"), list):
        raise LibraryError(500, "manifest_invalid", "Source manifest không hợp lệ.")
    return raw


class _IndentedDumper(yaml.SafeDumper):
    """Thụt lề phần tử danh sách ("  - ") giống manifest viết tay để diff Git chỉ chứa thay đổi thật."""

    def increase_indent(self, flow: bool = False, indentless: bool = False) -> None:
        super().increase_indent(flow, False)


def _write_manifest(paths: LibraryPaths, raw: dict[str, Any]) -> None:
    temporary = paths.source_manifest.with_suffix(".yaml.tmp")
    temporary.write_text(
        yaml.dump(raw, Dumper=_IndentedDumper, allow_unicode=True, sort_keys=False, width=1000),
        encoding="utf-8",
    )
    temporary.replace(paths.source_manifest)


def _find_source(raw: dict[str, Any], source_id: str) -> dict[str, Any] | None:
    return next((item for item in raw["sources"] if item.get("source_id") == source_id), None)


# ---------------------------------------------------------------------------
# Đọc trạng thái cho giao diện
# ---------------------------------------------------------------------------


def list_documents(paths: LibraryPaths = LibraryPaths()) -> dict[str, Any]:
    """Tài liệu trong source manifest kèm số đoạn của build đang phục vụ."""

    raw = _read_manifest(paths)
    live: dict[str, Any] = {}
    if paths.build_manifest.is_file():
        live = load_build_manifest(paths.build_manifest)
    chunk_counts = {
        item.get("source_id"): int(item.get("chunk_count") or 0)
        for item in live.get("sources") or []
    }
    documents = []
    for item in raw["sources"]:
        file_path = paths.source_dir / str(item.get("local_filename") or "")
        source_id = str(item.get("source_id"))
        documents.append(
            {
                "source_id": source_id,
                "title": str(item.get("title") or ""),
                "authority": str(item.get("authority") or ""),
                "original_url": str(item.get("original_url") or ""),
                "source_type": str(item.get("source_type") or ""),
                "version_date": str(item.get("version_date") or ""),
                "filename": str(item.get("local_filename") or ""),
                "media_type": str(item.get("media_type") or ""),
                "size_bytes": file_path.stat().st_size if file_path.is_file() else None,
                "chunk_count": chunk_counts.get(source_id),
                # Chỉ tài liệu nạp qua trang quản trị mới sửa/xóa được; tài liệu gốc luôn được bảo vệ.
                "protected": item.get("source_type") != ADMIN_SOURCE_TYPE,
            }
        )
    counts = live.get("counts") or {}
    return {
        "active_build": {
            "build_id": live.get("build_id"),
            "status": live.get("status"),
            "created_at": live.get("created_at"),
            "knowledge_chunks": counts.get("knowledge_chunks"),
            "sources": counts.get("sources"),
        },
        "documents": documents,
    }


def load_job(job_id: str, paths: LibraryPaths = LibraryPaths()) -> dict[str, Any]:
    path = paths.jobs / _safe_job_id(job_id) / "job.json"
    if not path.is_file():
        raise LibraryError(404, "job_not_found", "Không tìm thấy tác vụ này.")
    return json.loads(path.read_text(encoding="utf-8"))


def list_jobs(paths: LibraryPaths = LibraryPaths(), *, limit: int = 15) -> list[dict[str, Any]]:
    if not paths.jobs.is_dir():
        return []
    jobs = []
    for path in paths.jobs.glob("*/job.json"):
        try:
            jobs.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    jobs.sort(key=lambda job: job.get("created_at") or "", reverse=True)
    return jobs[:limit]


def active_job(paths: LibraryPaths = LibraryPaths()) -> dict[str, Any] | None:
    return next((job for job in list_jobs(paths, limit=1000) if job.get("status") in ACTIVE_STATUSES), None)


def _safe_job_id(job_id: str) -> str:
    try:
        return uuid.UUID(job_id).hex
    except ValueError as exc:
        raise LibraryError(404, "job_not_found", "Không tìm thấy tác vụ này.") from exc


# ---------------------------------------------------------------------------
# Tạo job (chạy trong request API, chỉ kiểm tra và ghi file, không build)
# ---------------------------------------------------------------------------


def create_job(
    kind: JobKind,
    *,
    actor: str,
    paths: LibraryPaths = LibraryPaths(),
    source_id: str | None = None,
    title: str | None = None,
    authority: str | None = None,
    original_url: str | None = None,
    filename: str | None = None,
    content: bytes | None = None,
) -> dict[str, Any]:
    """Kiểm tra yêu cầu, lưu file tải lên và tạo job ở trạng thái ``queued``."""

    if active_job(paths) is not None:
        raise LibraryError(
            409, "job_running", "Đang có một tác vụ cập nhật kho dữ liệu. Vui lòng đợi tác vụ đó xong."
        )
    raw = _read_manifest(paths)
    changes = {
        key: value.strip()
        for key, value in (("title", title), ("authority", authority), ("original_url", original_url))
        if value is not None and value.strip()
    }
    if "original_url" in changes and not changes["original_url"].startswith(("http://", "https://")):
        raise LibraryError(400, "invalid_url", "Đường dẫn nguồn phải bắt đầu bằng http:// hoặc https://.")

    upload: dict[str, Any] | None = None
    if content is not None:
        upload = _validate_upload(raw, filename or "", content)
    target: dict[str, Any] | None = None
    if kind == "add":
        if upload is None:
            raise LibraryError(400, "file_required", "Vui lòng chọn tệp tài liệu cần nạp.")
        changes.setdefault("title", Path(upload["original_name"]).stem.strip() or "Tài liệu mới")
    else:
        target = _find_source(raw, source_id or "")
        if target is None:
            raise LibraryError(404, "document_not_found", "Không tìm thấy tài liệu này.")
        if target.get("source_type") != ADMIN_SOURCE_TYPE:
            # Bộ tài liệu gốc (đã dùng cho đánh giá chính thức) chỉ đổi qua quy trình vận hành.
            raise LibraryError(
                403,
                "document_protected",
                "Đây là tài liệu gốc của hệ thống nên không thể sửa hoặc xóa tại đây.",
            )
        if kind == "delete" and len(raw["sources"]) <= 1:
            raise LibraryError(400, "last_document", "Không thể xóa tài liệu cuối cùng của kho.")
        if kind == "update":
            changes = {key: value for key, value in changes.items() if value != target.get(key)}
            if not changes and upload is None:
                raise LibraryError(400, "no_changes", "Không có thay đổi nào để lưu.")

    job_id = uuid.uuid4().hex
    job_dir = paths.jobs / job_id
    job_dir.mkdir(parents=True)
    if upload is not None:
        (job_dir / f"upload{upload['suffix']}").write_bytes(content or b"")
    job = {
        "id": job_id,
        "kind": kind,
        "status": "queued",
        "stage": "queued",
        "message": "Đang chờ xử lý",
        "actor": actor,
        "source_id": source_id if kind != "add" else f"upload_{upload['sha256'][:12]}" if upload else None,
        "title": changes.get("title") or (target or {}).get("title"),
        "changes": changes,
        "upload": upload,
        "created_at": _now(),
        "updated_at": _now(),
        "finished_at": None,
        "build_id": None,
        "error": None,
    }
    _write_json(job_dir / "job.json", job)
    return job


def _validate_upload(raw: dict[str, Any], filename: str, content: bytes) -> dict[str, Any]:
    suffix = Path(filename).suffix.casefold()
    if suffix not in SUPPORTED_SOURCE_SUFFIXES:
        raise LibraryError(
            400,
            "unsupported_type",
            "Định dạng chưa hỗ trợ. Hãy dùng PDF, DOCX, TXT, Markdown hoặc JSON.",
        )
    if not content:
        raise LibraryError(400, "empty_file", "Tệp tải lên đang trống.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise LibraryError(413, "file_too_large", "Tệp vượt quá 25 MB.")
    digest = hashlib.sha256(content).hexdigest()
    duplicate = next((item for item in raw["sources"] if item.get("sha256") == digest), None)
    if duplicate is not None:
        raise LibraryError(
            409,
            "duplicate_document",
            f"Tài liệu này đã có trong kho: {duplicate.get('title')}.",
        )
    return {
        "original_name": Path(filename).name[:200],
        "suffix": suffix,
        "sha256": digest,
        "size_bytes": len(content),
    }


# ---------------------------------------------------------------------------
# Chạy job (tiến trình con)
# ---------------------------------------------------------------------------


class _Job:
    def __init__(self, job_id: str, paths: LibraryPaths) -> None:
        self.paths = paths
        self.dir = paths.jobs / _safe_job_id(job_id)
        self.data = load_job(job_id, paths)

    def update(self, **values: Any) -> None:
        self.data.update(values, updated_at=_now())
        _write_json(self.dir / "job.json", self.data)

    def stage(self, stage: str, message: str) -> None:
        logger.info("Knowledge library job %s: %s", self.data["id"], stage)
        self.update(status="running", stage=stage, message=message)


async def run_job(job_id: str, paths: LibraryPaths = LibraryPaths()) -> dict[str, Any]:
    """Áp dụng thay đổi, build, kích hoạt và chỉ đổi manifest live khi mọi bước đều qua."""

    from src.ingestion.pipeline import (
        activate_knowledge,
        build_knowledge,
        finalize_knowledge_activation,
    )

    job = _Job(job_id, paths)
    if job.data["status"] != "queued":
        raise LibraryError(409, "job_not_queued", "Tác vụ không ở trạng thái chờ.")
    try:
        job.stage("backup", "Sao lưu trạng thái kho hiện tại")
        previous = load_build_manifest(paths.build_manifest)
        if previous.get("status") != "activated":
            raise RuntimeError("Kho hiện tại chưa ở trạng thái đã kích hoạt")
        shutil.copy2(paths.source_manifest, job.dir / _SOURCE_BACKUP)
        shutil.copy2(paths.build_manifest, job.dir / _BUILD_BACKUP)
        _archive_live_manifest(paths)
        job.update(previous_build_id=previous.get("build_id"))

        job.stage("registering", "Cập nhật danh mục tài liệu")
        retired_file = _apply_change(job)

        build_id = compute_build_identity(paths.source_manifest, paths.taxonomy).build_id
        if build_id == previous.get("build_id"):
            _finish_success(job, previous, retired_file, build_id)
            return job.data

        candidate = job.dir / _CANDIDATE
        job.stage("building", "Phân tích, chia đoạn và tạo vector cho kho mới")
        if await _retained_build_available(paths, build_id):
            # Quay lại một build từng phục vụ (ví dụ xóa tài liệu vừa nạp): collection còn
            # nguyên nên chỉ kích hoạt lại, không ghi đè điểm (và ``ingested_at``) của nó.
            shutil.copy2(paths.build_archive / f"{build_id}.json", candidate)
            job.update(reused_build=True)
        else:
            await build_knowledge(source_dir=paths.source_dir, manifest_path=candidate)

        job.update(activation_started=True)
        job.stage("activating", "Chuyển kho sang phiên bản mới")
        await activate_knowledge(
            source_dir=paths.source_dir,
            manifest_path=candidate,
            retained_build_manifest=job.dir / _BUILD_BACKUP,
        )
        # Alias Qdrant đã trỏ sang build mới: đổi manifest live ngay để runtime không lệch
        # build ID trong lúc kiểm tra cuối. Nếu bước sau lỗi, rollback trả lại cả hai.
        save_build_manifest(paths.build_manifest, load_build_manifest(candidate))
        job.stage("verifying", "Kiểm tra kho mới")
        await finalize_knowledge_activation(manifest_path=candidate, source_dir=paths.source_dir)
        if job.data.get("reused_build"):
            # Build cũ được kích hoạt lại nguyên trạng: trả đúng tệp manifest đã lưu của nó
            # (giữ nguyên hồ sơ kích hoạt gốc, ví dụ build đánh giá chính thức).
            _replace_file(paths.build_archive / f"{build_id}.json", paths.build_manifest)
        else:
            save_build_manifest(paths.build_manifest, load_build_manifest(candidate))
            _archive_live_manifest(paths)
        activated = load_build_manifest(paths.build_manifest)
        _finish_success(job, previous, retired_file, str(activated["build_id"]))
    except Exception as exc:  # noqa: BLE001 - mọi lỗi đều phải dẫn tới rollback.
        logger.exception("Knowledge library job failed")
        await rollback_job(job_id, paths, error=f"{exc.__class__.__name__}: {exc}"[:500])
    return load_job(job_id, paths)


def _apply_change(job: _Job) -> str | None:
    """Sửa source manifest theo job; trả về tên file cũ cần cất đi khi job thành công."""

    paths = job.paths
    raw = _read_manifest(paths)
    data = job.data
    upload = data.get("upload")
    new_entry: dict[str, Any] = {}
    if upload is not None:
        local_filename = f"upload_{upload['sha256'][:12]}{upload['suffix']}"
        shutil.copy2(job.dir / f"upload{upload['suffix']}", paths.source_dir / local_filename)
        job.update(copied_file=local_filename)
        new_entry = {
            "local_filename": local_filename,
            "media_type": MEDIA_TYPES[upload["suffix"]],
            "sha256": upload["sha256"],
            "version_date": date.today().isoformat(),
            "retrieved_at": date.today().isoformat(),
        }
    retired: str | None = None
    if data["kind"] == "add":
        changes = data["changes"]
        raw["sources"].append(
            {
                "source_id": data["source_id"],
                "title": changes["title"],
                "authority": changes.get("authority") or DEFAULT_AUTHORITY,
                "source_type": ADMIN_SOURCE_TYPE,
                "original_url": changes.get("original_url")
                or f"local://uploads/{new_entry['local_filename']}",
                **new_entry,
                "inclusion_reason": f"Nạp qua trang quản trị bởi {data['actor']}",
            }
        )
    else:
        target = _find_source(raw, data["source_id"])
        if target is None:
            raise RuntimeError("Tài liệu không còn trong danh mục")
        if data["kind"] == "delete":
            raw["sources"].remove(target)
            retired = str(target.get("local_filename"))
        else:
            target.update(data["changes"])
            if new_entry:
                retired = str(target.get("local_filename"))
                target.update(new_entry)
    _write_manifest(paths, raw)
    return retired


def _finish_success(
    job: _Job, previous: dict[str, Any], retired_file: str | None, build_id: str
) -> None:
    paths = job.paths
    if retired_file:
        # Cất file cũ vào thư mục job thay vì xóa hẳn để còn khôi phục thủ công được.
        old = paths.source_dir / retired_file
        if old.is_file():
            shutil.move(str(old), str(job.dir / f"retired_{retired_file}"))
    message = "Hoàn tất" if build_id != previous.get("build_id") else "Hoàn tất, nội dung kho không đổi"
    job.update(
        status="succeeded",
        stage="done",
        message=message,
        build_id=build_id,
        finished_at=_now(),
    )
    if build_id != previous.get("build_id") and not job.data.get("reused_build"):
        # Chỉ ghi sổ build do chính trang quản trị tạo; build dùng lại (như build đánh giá
        # chính thức) không bao giờ vào sổ nên không bao giờ bị dọn.
        _remember_build(paths, build_id)


async def rollback_job(job_id: str, paths: LibraryPaths = LibraryPaths(), *, error: str) -> None:
    """Đưa kho về đúng trạng thái trước job: manifest, file nguồn, alias và đồ thị."""

    from src.ingestion.pipeline import activate_knowledge

    job = _Job(job_id, paths)
    job.update(stage="rolling_back", message="Đang khôi phục kho về phiên bản trước")
    try:
        source_backup = job.dir / _SOURCE_BACKUP
        if source_backup.is_file():
            shutil.copy2(source_backup, paths.source_manifest)
        copied = job.data.get("copied_file")
        if copied:
            still_used = any(
                item.get("local_filename") == copied for item in _read_manifest(paths)["sources"]
            )
            if not still_used:
                (paths.source_dir / copied).unlink(missing_ok=True)
        build_backup = job.dir / _BUILD_BACKUP
        if job.data.get("activation_started") and build_backup.is_file():
            # Kích hoạt lại build cũ (collection của nó vẫn còn) trên bản sao manifest để
            # manifest live không bị chạm tới trong lúc khôi phục.
            rollback_manifest = job.dir / _ROLLBACK
            shutil.copy2(build_backup, rollback_manifest)
            await activate_knowledge(
                source_dir=paths.source_dir,
                manifest_path=rollback_manifest,
                retained_build_manifest=build_backup,
            )
            shutil.copy2(build_backup, paths.build_manifest)
        job.update(
            status="failed",
            stage="rolled_back",
            message="Không thành công, kho đã được giữ nguyên như trước",
            error=error,
            finished_at=_now(),
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("Knowledge library rollback failed")
        job.update(
            status="failed",
            stage="rollback_failed",
            message="Không thành công và chưa khôi phục được tự động, cần kiểm tra thủ công",
            error=f"{error} | rollback: {exc.__class__.__name__}: {exc}"[:800],
            finished_at=_now(),
        )


def interrupted_jobs(paths: LibraryPaths = LibraryPaths()) -> list[str]:
    """Job còn ``running`` khi API khởi động nghĩa là tiến trình con đã bị ngắt giữa chừng."""

    return [job["id"] for job in list_jobs(paths, limit=1000) if job.get("status") == "running"]


def _replace_file(source: Path, target: Path) -> None:
    temporary = target.with_suffix(target.suffix + ".tmp")
    shutil.copy2(source, temporary)
    temporary.replace(target)


def _archive_live_manifest(paths: LibraryPaths) -> None:
    """Lưu nguyên tệp manifest đang phục vụ (đúng từng byte) theo build ID của nó."""

    build_id = load_build_manifest(paths.build_manifest)["build_id"]
    path = paths.build_archive / f"{build_id}.json"
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        _replace_file(paths.build_manifest, path)


async def _retained_build_available(paths: LibraryPaths, build_id: str) -> bool:
    """Build đích đã có manifest lưu trữ và còn đủ hai physical collection trong Qdrant."""

    if not (paths.build_archive / f"{build_id}.json").is_file():
        return False
    from qdrant_client import AsyncQdrantClient

    from src.database.vector_store import qdrant_client_kwargs
    from src.ingestion.index import entity_physical_collection, knowledge_physical_collection

    client = AsyncQdrantClient(**qdrant_client_kwargs())
    try:
        existing = {item.name for item in (await client.get_collections()).collections}
    finally:
        await client.close()
    return {knowledge_physical_collection(build_id), entity_physical_collection(build_id)} <= existing


def _remember_build(paths: LibraryPaths, build_id: str) -> None:
    ledger: list[str] = []
    if paths.ledger.is_file():
        ledger = json.loads(paths.ledger.read_text(encoding="utf-8"))
    if build_id not in ledger:
        ledger.append(build_id)
    _write_json(paths.ledger, ledger)


async def prune_admin_builds(paths: LibraryPaths, *, keep: set[str]) -> list[str]:
    """Xóa collection của build do trang quản trị tạo, trừ các build trong ``keep``.

    ``keep`` là build đang phục vụ và build ngay trước nó (đường lùi). Build không có trong
    sổ (ví dụ build đã dùng cho đánh giá chính thức) không bao giờ bị xóa.
    """

    from qdrant_client import AsyncQdrantClient

    from src.database.vector_store import qdrant_client_kwargs
    from src.ingestion.index import entity_physical_collection, knowledge_physical_collection

    if not paths.ledger.is_file():
        return []
    ledger: list[str] = json.loads(paths.ledger.read_text(encoding="utf-8"))
    removable = [build_id for build_id in ledger if build_id not in keep]
    if not removable:
        return []
    client = AsyncQdrantClient(**qdrant_client_kwargs())
    try:
        existing = {item.name for item in (await client.get_collections()).collections}
        for build_id in removable:
            for name in (knowledge_physical_collection(build_id), entity_physical_collection(build_id)):
                if name in existing:
                    await client.delete_collection(name)
            (paths.build_archive / f"{build_id}.json").unlink(missing_ok=True)
    finally:
        await client.close()
    _write_json(paths.ledger, [build_id for build_id in ledger if build_id in keep])
    return removable


async def _main(argv: list[str]) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    if len(argv) != 2 or argv[0] not in {"run", "recover"}:
        print("usage: python -m src.ingestion.library run|recover <job_id>", file=sys.stderr)
        return 2
    command, job_id = argv
    from src.database.locks import KnowledgeLockBusy, knowledge_write_lock

    if command == "recover":
        # Khóa nhả tự động khi tiến trình cũ chết, nên thường lấy được ngay. Nếu CLI đang giữ
        # khóa thì để job nguyên trạng, lần khởi động sau sẽ khôi phục.
        async with knowledge_write_lock():
            await rollback_job(job_id, error="Tiến trình xử lý bị ngắt giữa chừng")
        return 0
    started = False
    try:
        async with knowledge_write_lock():
            started = True
            job = await run_job(job_id)
    except Exception as exc:
        if started:
            raise
        # Chưa đụng gì vào kho (khóa bận hoặc không kết nối được PostgreSQL): đánh dấu job
        # thất bại để trang quản trị không bị kẹt job "đang chờ" và cho tạo job mới.
        message = str(exc) if isinstance(exc, KnowledgeLockBusy) else "Không lấy được khóa ghi kho"
        _Job(job_id, LibraryPaths()).update(
            status="failed",
            stage="lock_unavailable",
            message=message,
            error=exc.__class__.__name__,
            finished_at=_now(),
        )
        return 1
    if job.get("status") == "succeeded":
        try:
            keep = {str(job.get("build_id")), str(job.get("previous_build_id"))}
            await prune_admin_builds(LibraryPaths(), keep=keep)
        except Exception:  # noqa: BLE001 - dọn dẹp lỗi không làm hỏng job đã thành công.
            logger.exception("Pruning old admin builds failed")
    return 0 if job.get("status") == "succeeded" else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(_main(sys.argv[1:])))
