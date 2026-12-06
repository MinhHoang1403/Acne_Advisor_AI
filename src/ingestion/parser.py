"""Parse source thành intermediate representation có content identity.

Markdown/JSON được đọc trực tiếp; PDF được gửi tới LlamaParse khi verified cache
không còn hợp lệ. Output được normalize rồi lưu theo source hash và parser
contract, nên cache chỉ được reuse khi source và contract cùng khớp.

Module không chunk, embed hay index. Muốn đổi provider/config PDF bắt đầu tại
``PARSER_CONFIGURATION`` và ``_parse_pdf``; muốn đổi normalization đọc
``src/ingestion/normalization.py``.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.ingestion.json_loader import load_web_json_documents
from src.ingestion.normalization import NORMALIZATION_CONTRACT_ID, normalize_parsed_text
from src.ingestion.provenance import sha256_text
from src.ingestion.source_manifest import CanonicalSource


PARSER_CONTRACT_ID = "llamaparse_0_6_94_markdown_page_ranges_or_direct_utf8"
PARSER_CONFIGURATION = {
    "pdf": {
        "implementation": "llama-parse",
        "version": "0.6.94",
        "result_type": "markdown",
        "instruction": "Preserve headings, tables, lists, clinical terminology and page order.",
    },
    "markdown": {"implementation": "python_utf8_direct"},
    "json": {"implementation": "python_json_direct", "record_field": "raw_text"},
}
# Bộ đọc cục bộ cho tài liệu admin nạp qua giao diện (backend không có khóa LlamaParse).
# Không đưa vào PARSER_CONFIGURATION để cache path và build ID của kho hiện có không đổi;
# artifact của từng tài liệu vẫn được cache theo SHA-256 của chính file đó.
LOCAL_DOCUMENT_PARSERS = {
    "pdf": "pypdf text per page (khi không cấu hình LLAMA_CLOUD_API_KEY)",
    "docx": "python-docx: heading, list và bảng chuyển thành Markdown",
    "text": "python_utf8_direct",
}
SUPPORTED_SOURCE_SUFFIXES = frozenset({".pdf", ".docx", ".txt", ".md", ".markdown", ".json"})
_MARKDOWN_PAGE_MARKER_RE = re.compile(
    r"^\s*>?\s*Page\s+(?P<page>\d{1,4})\s+of\s+\d{1,4}"
    r"(?P<continuation>\s+.*)?$",
    re.IGNORECASE,
)
_REUSABLE_CACHE_CONTRACTS = {
    (
        "llamaparse_0_6_94_markdown_or_direct_utf8",
        "unicode_nfc_lf_exact_artifacts",
    ),
    (
        "llamaparse_0_6_94_markdown_page_units_or_direct_utf8",
        "unicode_nfc_lf_confirmed_nice_artifacts",
    ),
}


@dataclass(frozen=True)
class ParsedUnit:
    locator: str
    text: str
    page_start: int = 0
    page_end: int = 0
    source_url: str = ""
    metadata: dict[str, Any] | None = None


@dataclass(frozen=True)
class ParsedArtifact:
    source_id: str
    source_hash: str
    parser_contract_id: str
    normalization_contract_id: str
    parsed_output_hash: str
    normalized_output_hash: str
    units: tuple[ParsedUnit, ...]


def artifact_path(cache_root: Path, source: CanonicalSource) -> Path:
    """Tạo cache path từ source hash và parser-configuration hash."""

    contract_hash = sha256_text(
        json.dumps(PARSER_CONFIGURATION, sort_keys=True, separators=(",", ":"))
    )[:16]
    return cache_root / source.source_id / f"{source.sha256}.{contract_hash}.json"


def load_parsed_artifact(path: Path, source: CanonicalSource) -> ParsedArtifact | None:
    """Chỉ trả cache khi identity, contract và normalized-output hash đều hợp lệ."""

    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        units = tuple(ParsedUnit(**unit) for unit in raw["units"])
        artifact = ParsedArtifact(
            source_id=raw["source_id"],
            source_hash=raw["source_hash"],
            parser_contract_id=raw["parser_contract_id"],
            normalization_contract_id=raw["normalization_contract_id"],
            parsed_output_hash=raw["parsed_output_hash"],
            normalized_output_hash=raw["normalized_output_hash"],
            units=units,
        )
    except (OSError, json.JSONDecodeError, KeyError, TypeError):
        return None
    if (
        artifact.source_id != source.source_id
        or artifact.source_hash != source.sha256
        or artifact.parser_contract_id != PARSER_CONTRACT_ID
        or artifact.normalization_contract_id != NORMALIZATION_CONTRACT_ID
        or not artifact.units
    ):
        return None
    normalized_joined = _joined(unit.text for unit in artifact.units)
    if sha256_text(normalized_joined) != artifact.normalized_output_hash:
        return None
    return artifact


def save_parsed_artifact(path: Path, artifact: ParsedArtifact) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {**asdict(artifact), "units": [asdict(unit) for unit in artifact.units]}
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    temporary.replace(path)


async def load_or_parse_source(
    source: CanonicalSource,
    *,
    source_dir: Path,
    cache_root: Path,
    llama_cloud_api_key: str = "",
) -> tuple[ParsedArtifact, bool]:
    """Trả parsed artifact đã kiểm tra cùng cờ cho biết có cache hit hay không."""

    cache_path = artifact_path(cache_root, source)
    cached = load_parsed_artifact(cache_path, source)
    if cached is not None:
        return cached, True

    source_path = source_dir / source.local_filename
    suffix = source_path.suffix.casefold()
    if suffix not in {".md", ".markdown"}:
        migrated = _migrate_compatible_cached_artifact(cache_path, source)
        if migrated is not None:
            save_parsed_artifact(cache_path, migrated)
            return migrated, True
    if suffix == ".json":
        raw_units = _parse_json(source_path)
    elif suffix in {".md", ".markdown", ".txt"}:
        raw_units = _parse_markdown(source_path)
    elif suffix == ".docx":
        raw_units = _parse_docx(source_path)
    elif suffix == ".pdf" and llama_cloud_api_key.strip():
        raw_units = await _parse_pdf(source_path, api_key=llama_cloud_api_key)
    elif suffix == ".pdf":
        raw_units = _parse_pdf_local(source_path)
    else:
        raise ValueError(f"Unsupported canonical source media: {source.local_filename}")

    normalized_units_list: list[ParsedUnit] = []
    for unit in raw_units:
        normalized_text = normalize_parsed_text(unit.text)
        if not normalized_text:
            continue
        normalized_meta = dict(unit.metadata) if unit.metadata else None
        if normalized_meta and isinstance(normalized_meta.get("embedding_text"), str):
            normalized_meta["embedding_text"] = normalize_parsed_text(
                normalized_meta["embedding_text"]
            )
        normalized_units_list.append(
            ParsedUnit(
                locator=unit.locator,
                text=normalized_text,
                page_start=unit.page_start,
                page_end=unit.page_end,
                source_url=unit.source_url,
                metadata=normalized_meta,
            )
        )
    normalized_units = tuple(normalized_units_list)
    if not normalized_units:
        raise ValueError(f"Parser returned no content for {source.source_id}")
    artifact = ParsedArtifact(
        source_id=source.source_id,
        source_hash=source.sha256,
        parser_contract_id=PARSER_CONTRACT_ID,
        normalization_contract_id=NORMALIZATION_CONTRACT_ID,
        parsed_output_hash=sha256_text(_joined(unit.text for unit in raw_units)),
        normalized_output_hash=sha256_text(_joined(unit.text for unit in normalized_units)),
        units=normalized_units,
    )
    save_parsed_artifact(cache_path, artifact)
    return artifact, False


def _migrate_compatible_cached_artifact(
    path: Path,
    source: CanonicalSource,
) -> ParsedArtifact | None:
    """Reuse parser output when only the Markdown page parser changed.

    PDF and JSON parser behavior is unchanged. Re-normalizing their verified
    cached units avoids unnecessary provider calls while still writing the
    current contract and content hash. Markdown is deliberately excluded
    because its unit/page structure changed.
    """

    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        units = tuple(ParsedUnit(**unit) for unit in raw["units"])
    except (OSError, json.JSONDecodeError, KeyError, TypeError):
        return None
    if (
        raw.get("source_id") != source.source_id
        or raw.get("source_hash") != source.sha256
        or (raw.get("parser_contract_id"), raw.get("normalization_contract_id"))
        not in _REUSABLE_CACHE_CONTRACTS
        or not units
        or sha256_text(_joined(unit.text for unit in units))
        != raw.get("normalized_output_hash")
    ):
        return None

    migrated_units_list: list[ParsedUnit] = []
    for unit in units:
        normalized_text = normalize_parsed_text(unit.text)
        if normalized_text:
            migrated_units_list.append(
                ParsedUnit(
                    locator=unit.locator,
                    text=normalized_text,
                    page_start=unit.page_start,
                    page_end=unit.page_end,
                    source_url=unit.source_url,
                )
            )
    migrated_units = tuple(migrated_units_list)
    return ParsedArtifact(
        source_id=source.source_id,
        source_hash=source.sha256,
        parser_contract_id=PARSER_CONTRACT_ID,
        normalization_contract_id=NORMALIZATION_CONTRACT_ID,
        parsed_output_hash=str(raw.get("parsed_output_hash") or ""),
        normalized_output_hash=sha256_text(_joined(unit.text for unit in migrated_units)),
        units=migrated_units,
    )


def _parse_markdown(path: Path) -> tuple[ParsedUnit, ...]:
    # Dùng utf-8-sig để tự động bỏ BOM nếu file Markdown được lưu từ Windows/trình soạn thảo.
    text = path.read_text(encoding="utf-8-sig")
    marker = "Markdown Content:"
    if marker in text[:500]:
        text = text.split(marker, 1)[1].lstrip()
    return _markdown_page_units(text)


def _markdown_page_units(text: str) -> tuple[ParsedUnit, ...]:
    """Split only on explicit rendered PDF page markers.

    The NICE transport places a page marker before the following page content.
    Content before the first marker keeps page ``0`` because no reliable page
    locator exists for that prelude.
    """

    units: list[ParsedUnit] = []
    current_page = 0
    lines: list[str] = []

    def flush() -> None:
        content = "\n".join(lines).strip()
        if not content:
            lines.clear()
            return
        locator = f"page:{current_page}" if current_page else "document:prelude"
        units.append(
            ParsedUnit(
                locator=locator,
                text=content,
                page_start=current_page,
                page_end=current_page,
            )
        )
        lines.clear()

    for line in text.splitlines():
        marker = _MARKDOWN_PAGE_MARKER_RE.fullmatch(line)
        if marker is None:
            lines.append(line)
            continue
        flush()
        current_page = int(marker.group("page"))
        continuation = str(marker.group("continuation") or "").strip()
        if continuation:
            lines.append(f"> {continuation}")
    flush()
    return _join_cross_page_continuations(tuple(units))


def _join_cross_page_continuations(
    units: tuple[ParsedUnit, ...],
) -> tuple[ParsedUnit, ...]:
    """Attach explicit next-page continuations to the preceding page range."""

    if not units:
        return ()
    joined: list[ParsedUnit] = [units[0]]
    for current in units[1:]:
        previous = joined[-1]
        previous_text = normalize_parsed_text(previous.text).rstrip()
        pages_are_adjacent = (
            previous.page_end > 0
            and current.page_start > 0
            and current.page_start == previous.page_end + 1
        )
        if not pages_are_adjacent or not _needs_next_page_continuation(previous_text):
            joined.append(current)
            continue

        blocks = [
            block.strip()
            for block in re.split(r"\n\s*\n", current.text)
            if block.strip()
        ]
        if not blocks or _is_structural_start(blocks[0]):
            joined.append(current)
            continue

        moved = [blocks.pop(0)]
        while blocks and _is_list_start(moved[-1]) and _is_list_start(blocks[0]):
            moved.append(blocks.pop(0))
        moved_text = "\n\n".join(moved)
        joined[-1] = ParsedUnit(
            locator=previous.locator,
            text=f"{previous.text.rstrip()}\n\n{moved_text}",
            page_start=previous.page_start,
            page_end=current.page_end,
            source_url=previous.source_url,
        )
        if blocks:
            joined.append(
                ParsedUnit(
                    locator=current.locator,
                    text="\n\n".join(blocks),
                    page_start=current.page_start,
                    page_end=current.page_end,
                    source_url=current.source_url,
                )
            )
    return tuple(joined)


def _needs_next_page_continuation(text: str) -> bool:
    # Bỏ dấu đóng markdown/ngoặc ở cuối trước khi kiểm tra dấu kết câu
    # để không nối nhầm trang khi câu kết thúc bằng **chữ.** hoặc "(xem thêm)."
    stripped = (text or "").rstrip(" \t\r\n*_`\"'”’)")
    return bool(stripped) and stripped[-1] not in ".!?"


def _is_structural_start(block: str) -> bool:
    first = block.splitlines()[0].strip()
    return bool(
        first.startswith("#")
        or re.fullmatch(r">\s*\d+(?:\.\d+)+", first)
    )


def _is_list_start(block: str) -> bool:
    first = block.splitlines()[0].lstrip("> ")
    return bool(re.match(r"^(?:[-*•－]|\d+[.)])\s+", first))


def _parse_json(path: Path) -> tuple[ParsedUnit, ...]:
    documents = load_web_json_documents(path)
    units: list[ParsedUnit] = []
    for index, item in enumerate(documents):
        meta = item.get("metadata") or {}
        if meta.get("structured_record"):
            page_start = _extract_page_number({"page": meta.get("page")})
            page_end = _extract_page_number({"page": meta.get("page_end")}) or page_start
            locator = str(
                meta.get("chunk_id")
                or meta.get("record_id_hint")
                or meta.get("source_url")
                or f"record:{index}"
            )
            units.append(
                ParsedUnit(
                    locator=locator,
                    text=item["text"],
                    page_start=page_start,
                    page_end=page_end,
                    source_url=str(meta.get("source_url") or ""),
                    metadata=dict(meta),
                )
            )
        else:
            units.append(
                ParsedUnit(
                    locator=str(meta.get("source_url") or f"record:{index}"),
                    text=item["text"],
                    source_url=str(meta.get("source_url") or ""),
                )
            )
    return tuple(units)


def _extract_page_number(metadata: dict[str, Any]) -> int:
    """Trích số trang an toàn từ metadata LlamaParse, không lỗi với số La Mã hoặc nhãn chữ."""
    for key in ("page", "page_label"):
        raw_value = metadata.get(key)
        if raw_value is None:
            continue
        if isinstance(raw_value, int) and not isinstance(raw_value, bool) and raw_value > 0:
            return raw_value
        text = str(raw_value).strip()
        if text.isdigit():
            parsed = int(text)
            if parsed > 0:
                return parsed
    return 0


async def _parse_pdf(path: Path, *, api_key: str) -> tuple[ParsedUnit, ...]:
    if not api_key.strip():
        raise RuntimeError(
            f"Parsed cache missing for {path.name}; LLAMA_CLOUD_API_KEY is required."
        )
    from llama_parse import LlamaParse  # type: ignore[import-not-found]

    parser = LlamaParse(
        api_key=api_key,
        result_type="markdown",
        parsing_instruction=PARSER_CONFIGURATION["pdf"]["instruction"],
        verbose=False,
    )
    documents = await parser.aload_data(str(path))
    units: list[ParsedUnit] = []
    for index, document in enumerate(documents or []):
        text = str(getattr(document, "text", "") or "").strip()
        metadata: dict[str, Any] = getattr(document, "metadata", {}) or {}
        if not text:
            continue
        page = _extract_page_number(metadata)
        units.append(ParsedUnit(locator=f"parser_document:{index}", text=text, page_start=page, page_end=page))
    return tuple(units)


def _parse_pdf_local(path: Path) -> tuple[ParsedUnit, ...]:
    """Trích văn bản từng trang bằng pypdf; giữ số trang để trích dẫn được tới trang.

    PDF chỉ chứa ảnh quét (không có lớp chữ) sẽ không có nội dung và bị từ chối ở bước
    kiểm tra "Parser returned no content". https://pypdf.readthedocs.io/en/stable/user/extract-text.html
    """

    from pypdf import PdfReader

    units: list[ParsedUnit] = []
    for page_number, page in enumerate(PdfReader(str(path)).pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            units.append(
                ParsedUnit(
                    locator=f"page:{page_number}",
                    text=text,
                    page_start=page_number,
                    page_end=page_number,
                )
            )
    return tuple(units)


def _parse_docx(path: Path) -> tuple[ParsedUnit, ...]:
    """Chuyển DOCX sang Markdown theo đúng thứ tự đoạn văn và bảng trong thân tài liệu.

    Heading N thành ``#`` × N để bước chia đoạn giữ được đường dẫn mục; đoạn danh sách
    thành ``-``; bảng thành bảng Markdown. https://python-docx.readthedocs.io/
    """

    from docx import Document
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    document = Document(str(path))
    blocks: list[str] = []
    for item in document.iter_inner_content():
        if isinstance(item, Paragraph):
            text = item.text.strip()
            if not text:
                continue
            style = (item.style.name if item.style is not None else "") or ""
            heading = re.fullmatch(r"Heading (\d)", style)
            if heading:
                blocks.append(f"{'#' * min(int(heading.group(1)), 6)} {text}")
            elif style == "Title":
                blocks.append(f"# {text}")
            elif style.startswith("List"):
                blocks.append(f"- {text}")
            else:
                blocks.append(text)
        elif isinstance(item, Table):
            rows = [
                [" ".join(cell.text.split()).replace("|", "/") for cell in row.cells]
                for row in item.rows
            ]
            if rows and any(any(cell for cell in row) for row in rows):
                header, *body = rows
                lines = [
                    "| " + " | ".join(header) + " |",
                    "| " + " | ".join("---" for _ in header) + " |",
                    *("| " + " | ".join(row) + " |" for row in body),
                ]
                blocks.append("\n".join(lines))
    text = "\n\n".join(blocks).strip()
    return (ParsedUnit(locator="document:body", text=text),) if text else ()


def _joined(values: Any) -> str:
    return "\n\n".join(str(value) for value in values)


__all__ = [
    "PARSER_CONFIGURATION",
    "PARSER_CONTRACT_ID",
    "SUPPORTED_SOURCE_SUFFIXES",
    "ParsedArtifact",
    "ParsedUnit",
    "artifact_path",
    "load_or_parse_source",
    "load_parsed_artifact",
    "save_parsed_artifact",
]
