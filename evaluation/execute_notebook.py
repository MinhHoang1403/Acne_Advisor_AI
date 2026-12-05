"""Thực thi ``evaluation/report.ipynb`` và lưu output ngay trong notebook.

    python -m evaluation.execute_notebook
"""

from __future__ import annotations

from pathlib import Path
from typing import cast

NOTEBOOK = Path(__file__).resolve().parent / "report.ipynb"
# Lần chạy đủ 100 ca bị giới hạn 15 RPM của Gemini nên một cell có thể chạy hàng giờ.
CELL_TIMEOUT_SECONDS = 6 * 3600


def main() -> None:
    import nbformat
    from nbclient import NotebookClient

    notebook = cast(nbformat.NotebookNode, nbformat.read(NOTEBOOK, as_version=4))
    NotebookClient(
        notebook,
        timeout=CELL_TIMEOUT_SECONDS,
        kernel_name="python3",
        resources={"metadata": {"path": str(NOTEBOOK.parent.parent)}},
    ).execute()
    nbformat.write(notebook, NOTEBOOK)
    print(f"Đã lưu output vào {NOTEBOOK}")


if __name__ == "__main__":
    main()
