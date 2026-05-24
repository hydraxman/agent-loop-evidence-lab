"""LLM 抽象层 —— 把"思考点"从硬编码字符串切换成真实模型调用。

设计原则
═════════

1. **工具仍确定**。Evidence Loop 的核心是把 LLM 的「主观判断」
   和工具的「客观验证」分开。LLM 负责思考（决定调哪个工具、
   产出 plan、写 hypothesis、做 reflection），工具/验证器
   一律是 deterministic Python 代码。

2. **可离线**。默认 ``MockLLM`` 返回与原硬编码逻辑一致的回答，
   CI 不联网也能跑全部测试。

3. **可换后端**。``CopilotLLM`` 走 GitHub Copilot 订阅；后续可
   增加 OpenAI / Anthropic / 本地 vLLM 等实现，只要符合
   ``LLM`` 协议。

切换方式
═════════

::

    AGENT_LOOP_LLM=mock     python -m agent_loop_lab run 01 "..."   # 默认
    AGENT_LOOP_LLM=copilot  python -m agent_loop_lab run 01 "..."

或在代码里显式注入：

::

    from agent_loop_lab.llm import CopilotLLM
    run_episode("01", "...", llm=CopilotLLM())
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass
from typing import Any, Optional, Protocol

logger = logging.getLogger(__name__)


# ─── 协议 ───────────────────────────────────────────────────────────────────


@dataclass
class LLMResponse:
    """模型一次调用的返回。"""

    content: str
    model: str = ""
    raw: Optional[dict[str, Any]] = None

    def json(self) -> Any:
        """把 content 解析成 JSON。容忍 ```json ... ``` 围栏。"""
        text = self.content.strip()
        m = re.search(r"```(?:json)?\s*(.+?)\s*```", text, re.DOTALL)
        if m:
            text = m.group(1).strip()
        return json.loads(text)


class LLM(Protocol):
    """最小化 LLM 接口：吃 messages，吐字符串。"""

    name: str

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.2,
        max_tokens: Optional[int] = None,
        json_mode: bool = False,
    ) -> LLMResponse:
        ...


# ─── 实现 1：Mock ───────────────────────────────────────────────────────────


class MockLLM:
    """离线 stub。为每种 loop 的 prompt 返回固定但合理的答案。

    匹配规则故意保持非常窄 —— 只覆盖本仓库的 7 个 loop 用到的
    prompt 形态。命中失败时返回空字符串而不是瞎编。
    """

    name = "mock"

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.2,
        max_tokens: Optional[int] = None,
        json_mode: bool = False,
    ) -> LLMResponse:
        user = next((m["content"] for m in reversed(messages) if m.get("role") == "user"), "")
        sys = next((m["content"] for m in messages if m.get("role") == "system"), "")
        tag = self._tag(sys)

        if tag == "tool_router":
            # loop01：决定调哪个工具，固定 calculator + 用户里出现的表达式
            expr = _extract_expr_from_text(user)
            return LLMResponse(
                json.dumps({"tool": "calculator", "args": {"expression": expr}}),
                model="mock",
            )
        if tag == "planner":
            # loop03：给出 3 步计划
            return LLMResponse(
                json.dumps([
                    "extract arithmetic expression",
                    "call calculator",
                    "summarize observation",
                ]),
                model="mock",
            )
        if tag == "reflector":
            # loop05：失败后的 reflection
            return LLMResponse(
                "do not trust guessed arithmetic; call calculator tool",
                model="mock",
            )
        if tag == "code_diagnoser":
            # loop07：诊断 bug
            return LLMResponse(
                json.dumps({
                    "hypothesis": "add subtracts instead of adding",
                    "patch": {"file": "buggy.py", "from": "return a - b", "to": "return a + b"},
                }),
                model="mock",
            )
        # 其它情况下返回空，让调用方自己 fallback
        return LLMResponse("", model="mock")

    @staticmethod
    def _tag(system_prompt: str) -> str:
        s = system_prompt.lower()
        if "tool_router" in s:
            return "tool_router"
        if "planner" in s:
            return "planner"
        if "reflector" in s:
            return "reflector"
        if "code_diagnoser" in s:
            return "code_diagnoser"
        return ""


def _extract_expr_from_text(text: str) -> str:
    # 与 core.extract_expression 行为一致但避免 import 环
    m = re.search(r"[-+]?\d+(?:\s*[\+\-\*/]\s*[-+]?\d+)+", text)
    if m:
        return m.group(0).replace(" ", "")
    nums = re.findall(r"\d+", text)
    return "+".join(nums) if nums else "0"


# ─── 实现 2：GitHub Copilot ─────────────────────────────────────────────────


class CopilotLLM:
    """``CopilotClient`` 的薄包装，符合 ``LLM`` 协议。"""

    def __init__(
        self,
        *,
        model: str = "gpt-4o-mini",
        raw_token: Optional[str] = None,
    ):
        from .copilot_client import CopilotClient  # 局部 import：避免 mock-only 场景加载网络栈

        self._client = CopilotClient(raw_token=raw_token, default_model=model)
        self.name = f"copilot:{model}"

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.2,
        max_tokens: Optional[int] = None,
        json_mode: bool = False,
    ) -> LLMResponse:
        extra: dict[str, Any] = {}
        if json_mode:
            extra["response_format"] = {"type": "json_object"}
        result = self._client.chat(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            extra=extra or None,
        )
        return LLMResponse(content=result.content, model=result.model, raw=result.raw)


# ─── Factory ───────────────────────────────────────────────────────────────


def get_llm(name: Optional[str] = None) -> LLM:
    """按 ``AGENT_LOOP_LLM`` 选实现，默认 mock。"""
    name = (name or os.getenv("AGENT_LOOP_LLM") or "mock").lower().strip()
    if name in ("mock", "stub", "offline"):
        return MockLLM()
    if name in ("copilot", "github", "gh"):
        model = os.getenv("AGENT_LOOP_MODEL", "gpt-4o-mini")
        return CopilotLLM(model=model)
    raise ValueError(f"未知 LLM 后端: {name!r}（支持: mock, copilot）")
