"""Parser cục bộ cho tài liệu admin nạp: DOCX, TXT và PDF không cần LlamaParse."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.ingestion.parser import SUPPORTED_SOURCE_SUFFIXES, load_or_parse_source
from src.ingestion.source_manifest import CanonicalSource, sha256_file


def _source(path: Path, media_type: str) -> CanonicalSource:
    return CanonicalSource(
        source_id=path.stem,
        title=path.stem,
        authority="Admin",
        source_type="admin_uploaded_document",
        version_date="2026-12-07",
        original_url="https://example.test/doc",
        local_filename=path.name,
        media_type=media_type,
        sha256=sha256_file(path),
    )


def _minimal_pdf(text: str) -> bytes:
    """PDF một trang tự dựng (font Helvetica chuẩn) để kiểm thử pypdf không cần file mẫu."""

    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("latin-1")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    body = b"%PDF-1.4\n"
    offsets = []
    for number, obj in enumerate(objects, start=1):
        offsets.append(len(body))
        body += f"{number} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref = len(body)
    body += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    body += b"".join(f"{offset:010d} 00000 n \n".encode() for offset in offsets)
    body += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode()
    return body


def test_supported_suffixes_cover_admin_upload_types():
    assert {".pdf", ".docx", ".txt", ".md", ".json"} <= SUPPORTED_SOURCE_SUFFIXES


@pytest.mark.asyncio
async def test_docx_keeps_headings_lists_and_tables(tmp_path):
    docx = pytest.importorskip("docx")
    document = docx.Document()
    document.add_heading("Isotretinoin", 1)
    document.add_paragraph("Thuốc uống cho mụn nặng, cần theo dõi men gan.")
    document.add_paragraph("Uống cùng bữa ăn", style="List Bullet")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Liều"
    table.cell(0, 1).text = "Ghi chú"
    table.cell(1, 0).text = "0,5 mg/kg"
    table.cell(1, 1).text = "Khởi đầu"
    path = tmp_path / "guide.docx"
    document.save(path)

    artifact, cache_hit = await load_or_parse_source(
        _source(path, "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
        source_dir=tmp_path,
        cache_root=tmp_path / "parsed",
    )

    assert cache_hit is False
    text = artifact.units[0].text
    assert text.startswith("# Isotretinoin")
    assert "- Uống cùng bữa ăn" in text
    assert "| Liều | Ghi chú |" in text and "| 0,5 mg/kg | Khởi đầu |" in text


@pytest.mark.asyncio
async def test_txt_uses_markdown_parser(tmp_path):
    path = tmp_path / "note.txt"
    path.write_text("# Benzoyl peroxide\n\nBôi một lần mỗi tối.", encoding="utf-8")

    artifact, _ = await load_or_parse_source(
        _source(path, "text/plain"), source_dir=tmp_path, cache_root=tmp_path / "parsed"
    )

    assert "Bôi một lần mỗi tối." in artifact.units[0].text


@pytest.mark.asyncio
async def test_pdf_without_llamaparse_key_is_parsed_locally_per_page(tmp_path):
    pytest.importorskip("pypdf")
    path = tmp_path / "leaflet.pdf"
    path.write_bytes(_minimal_pdf("Adapalene gel 0.1 percent once nightly"))

    artifact, _ = await load_or_parse_source(
        _source(path, "application/pdf"),
        source_dir=tmp_path,
        cache_root=tmp_path / "parsed",
        llama_cloud_api_key="",
    )

    assert len(artifact.units) == 1
    assert "Adapalene gel" in artifact.units[0].text
