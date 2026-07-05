"""
项目配置加载模块。

从 .env 文件加载敏感信息（API Key）和可调参数，并提供全局单例访问入口。

设计原则：
- 敏感信息（API Key）只从 .env 读取，绝不硬编码
- 路径配置走 Path 对象，方便跨平台
- 提供一个 get_config() 单例，避免重复读取 .env
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field


# 项目根目录 = src/utils/config.py 的上两级
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class DeepSeekConfig(BaseModel):
    """DeepSeek API 配置（OpenAI 兼容协议）。"""
    api_key: str
    base_url: str = "https://api.deepseek.com/v1"
    model: str = "deepseek-chat"


class PathsConfig(BaseModel):
    """项目路径配置。"""
    project_root: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "data"
    papers_dir: Path = PROJECT_ROOT / "data" / "papers"
    processed_dir: Path = PROJECT_ROOT / "data" / "processed"
    index_dir: Path = PROJECT_ROOT / "data" / "index"
    models_dir: Path = PROJECT_ROOT / "models"


class AppConfig(BaseModel):
    """应用全局配置。"""
    deepseek: DeepSeekConfig
    paths: PathsConfig = Field(default_factory=PathsConfig)
    log_level: str = "INFO"


def _load_env() -> None:
    """加载 .env 文件（如果存在）。不报错，仅静默忽略。"""
    env_path = PROJECT_ROOT / ".env"
    if env_path.exists():
        load_dotenv(env_path)


@lru_cache(maxsize=1)
def get_config() -> AppConfig:
    """
    获取全局配置单例（首次调用时从 .env 读取）。

    Raises:
        ValueError: 缺少必填配置（如 DEEPSEEK_API_KEY）时抛出。
    """
    _load_env()

    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise ValueError(
            "DEEPSEEK_API_KEY 未配置。请：\n"
            "1. 复制 .env.example 为 .env\n"
            "2. 在 .env 中填入你的 DeepSeek API Key\n"
            "3. 重新运行"
        )

    deepseek = DeepSeekConfig(
        api_key=api_key,
        base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"),
        model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
    )

    return AppConfig(
        deepseek=deepseek,
        log_level=os.getenv("LOG_LEVEL", "INFO"),
    )


def reset_config_cache() -> None:
    """清空配置缓存（用于测试时强制重新加载）。"""
    get_config.cache_clear()
