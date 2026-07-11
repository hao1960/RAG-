"""Web 服务输入边界与页面转义回归测试。"""
from __future__ import annotations

from pathlib import Path

import pytest

from src.web_app import (
    HTML_PAGE,
    _storage_filename,
    _validate_index_dir,
    _validate_pdf_upload,
)


def test_validate_index_dir_rejects_path_outside_index_root(tmp_path):
    index_root = tmp_path / "indexes"
    index_root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()

    with pytest.raises(ValueError, match="索引根目录"):
        _validate_index_dir(outside, index_root=index_root)


def test_validate_pdf_upload_checks_size_and_magic():
    with pytest.raises(ValueError, match="PDF 格式"):
        _validate_pdf_upload(b"not a pdf")
    with pytest.raises(ValueError, match="大小上限"):
        _validate_pdf_upload(b"%PDF-" + b"x" * 20, max_bytes=10)


def test_storage_filename_avoids_same_name_collision():
    first = _storage_filename("paper.pdf", b"%PDF-first")
    second = _storage_filename("paper.pdf", b"%PDF-second")

    assert first != second
    assert first.endswith(".pdf")


def test_html_escapes_untrusted_figure_metadata():
    assert "function escapeHtml" in HTML_PAGE
    assert "escapeHtml(fig.caption" in HTML_PAGE
    assert "escapeHtml(fig.figure_id" in HTML_PAGE
