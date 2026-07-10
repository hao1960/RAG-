"""DeepSeek/OpenAI 兼容 LLM 接口。"""
from __future__ import annotations

from src.generation.prompt_builder import SYSTEM_PROMPT
from src.utils.config import get_config


class DeepSeekLLM:
    """使用 OpenAI 兼容协议调用 DeepSeek。"""

    def __init__(self) -> None:
        from openai import OpenAI

        config = get_config()
        self.model = config.deepseek.model
        self.client = OpenAI(api_key=config.deepseek.api_key, base_url=config.deepseek.base_url)

    def generate(self, user_prompt: str) -> str:
        """生成回答。"""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
        )
        return response.choices[0].message.content or ""
