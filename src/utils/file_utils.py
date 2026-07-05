"""通用文件与目录工具。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def ensure_dir(path: Path) -> Path:
    """确保目录存在（不存在则创建），返回路径本身。"""
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(data: Any, path: Path, *, indent: int = 2, ensure_ascii: bool = False) -> None:
    """保存数据为 JSON 文件。自动创建父目录。"""
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, ensure_ascii=ensure_ascii)


def load_json(path: Path) -> Any:
    """读取 JSON 文件。"""
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)
