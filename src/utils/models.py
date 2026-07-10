"""
模型加载工具。

统一处理：
- 本地优先（models/<name>/ 目录）
- Hub fallback（首次自动下载到 cache_dir）
- device 自动选择（CUDA → MPS → CPU）

Week 2 用的两个模型：
- BAAI/bge-small-zh-v1.5（文本嵌入，~100MB）
- openai/clip-vit-base-patch32（图片嵌入，~600MB）

Week 3 还会加：
- BAAI/bge-reranker-v2-m3（重排，~2GB）
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import torch

from src.utils.config import PROJECT_ROOT

MODELS_DIR = PROJECT_ROOT / "models"
HF_CACHE_ROOT = PROJECT_ROOT / ".cache" / "huggingface"
CACHE_DIR = HF_CACHE_ROOT / "transformers"

# Transformers 会自动探测 TensorFlow/Keras。当前项目只用 PyTorch，
# 禁用 TF 可以避开本机 Keras 3 与 transformers 4.46 的兼容问题。
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("HF_HOME", str(HF_CACHE_ROOT))
os.environ.setdefault("TRANSFORMERS_CACHE", str(CACHE_DIR))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# 哪些模型走本地路径（用户在 models/ 目录放）
LOCAL_MODEL_REGISTRY = {
    "BAAI/bge-small-zh-v1.5": MODELS_DIR / "bge-small-zh-v1.5",
    "openai/clip-vit-base-patch32": MODELS_DIR / "clip-vit-base-patch32",
    "BAAI/bge-reranker-v2-m3": MODELS_DIR / "bge-reranker-v2-m3",
}


def get_device(prefer_cuda: bool = True) -> torch.device:
    """
    自动选择 device。

    优先级：CUDA > CPU（Apple MPS 在 Windows 上不适用，所以跳过）。
    """
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def resolve_model_path(model_name: str) -> Optional[Path]:
    """
    检查模型是否在本地 models/ 目录。

    Returns:
        本地路径（如果存在），否则 None。
    """
    local = LOCAL_MODEL_REGISTRY.get(model_name)
    if local and local.exists() and any(local.iterdir()):
        return local
    return None


def load_sentence_transformer(
    model_name: str = "BAAI/bge-small-zh-v1.5",
    device: Optional[torch.device] = None,
    cache_dir: Optional[Path] = None,
):
    """
    加载 sentence-transformers 模型，懒加载到全局。

    Args:
        model_name: HF Hub 模型名或本地路径。
        device: 计算设备（None 时自动选）。
        cache_dir: HF Hub 下载缓存目录。

    Returns:
        SentenceTransformer 实例。
    """
    from sentence_transformers import SentenceTransformer

    if device is None:
        device = get_device()
    if cache_dir is None:
        cache_dir = CACHE_DIR

    local_path = resolve_model_path(model_name)
    if local_path is not None:
        print(f"[model] 本地加载: {local_path}")
        model = SentenceTransformer(str(local_path), device=str(device))
    else:
        try:
            print(f"[model] 缓存加载: {model_name}")
            return SentenceTransformer(
                model_name,
                device=str(device),
                cache_folder=str(cache_dir),
                local_files_only=True,
            )
        except Exception:
            print(f"[model] 缓存未命中，Hub 加载: {model_name}（首次需下载）")
        print(f"[model] Hub 加载: {model_name}（首次需下载）")
        model = SentenceTransformer(
            model_name,
            device=str(device),
            cache_folder=str(cache_dir),
        )
    return model


def load_clip(
    model_name: str = "openai/clip-vit-base-patch32",
    device: Optional[torch.device] = None,
    cache_dir: Optional[Path] = None,
):
    """
    加载 CLIP 模型（processor + model）。

    Returns:
        (processor, model) 元组。
    """
    from transformers import CLIPModel, CLIPProcessor

    if device is None:
        device = get_device()
    if cache_dir is None:
        cache_dir = CACHE_DIR

    local_path = resolve_model_path(model_name)
    if local_path is not None:
        print(f"[model] 本地加载 CLIP: {local_path}")
        processor = CLIPProcessor.from_pretrained(str(local_path))
        model = CLIPModel.from_pretrained(str(local_path)).to(device)
    else:
        try:
            print(f"[model] 缓存加载 CLIP: {model_name}")
            processor = CLIPProcessor.from_pretrained(
                model_name,
                cache_dir=str(cache_dir),
                local_files_only=True,
            )
            model = CLIPModel.from_pretrained(
                model_name,
                cache_dir=str(cache_dir),
                local_files_only=True,
            ).to(device)
            model.eval()
            return processor, model
        except Exception:
            print(f"[model] 缓存未命中，Hub 加载 CLIP: {model_name}（首次需下载）")
        print(f"[model] Hub 加载 CLIP: {model_name}（首次需下载）")
        processor = CLIPProcessor.from_pretrained(
            model_name,
            cache_dir=str(cache_dir),
        )
        model = CLIPModel.from_pretrained(
            model_name,
            cache_dir=str(cache_dir),
        ).to(device)
    model.eval()
    return processor, model


def ensure_models_dir() -> Path:
    """确保 models/ 目录存在。"""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    return MODELS_DIR
