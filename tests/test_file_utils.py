"""file_utils 单元测试。"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.utils.file_utils import ensure_dir, load_json, save_json


def test_ensure_dir_creates_path(tmp_path: Path):
    target = tmp_path / "deep" / "nested" / "dir"
    result = ensure_dir(target)
    assert target.exists() and target.is_dir()
    assert result == target


def test_ensure_dir_idempotent(tmp_path: Path):
    target = tmp_path / "x"
    ensure_dir(target)
    ensure_dir(target)  # 第二次调用不报错
    assert target.exists()


def test_save_and_load_json_roundtrip(tmp_path: Path):
    path = tmp_path / "out" / "data.json"
    data = {"name": "测试中文", "numbers": [1, 2, 3], "nested": {"a": True}}
    save_json(data, path)
    assert path.exists()
    loaded = load_json(path)
    assert loaded == data


def test_save_json_creates_parent_dirs(tmp_path: Path):
    path = tmp_path / "a" / "b" / "c.json"
    save_json({"k": "v"}, path)
    assert path.exists()


def test_load_json_missing_file_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_json(tmp_path / "nonexistent.json")


def test_save_json_handles_unicode(tmp_path: Path):
    path = tmp_path / "u.json"
    save_json({"content": "你好世界 🌏"}, path, ensure_ascii=False)
    raw = path.read_text(encoding="utf-8")
    assert "你好世界" in raw  # ensure_ascii=False 保留原文
