"""测试 LLM 抽象层 + runner 与 LLM 的契约。

不联网。CopilotLLM 的真实调用走 ``pytest -m live``（未提供，
留给后续 evidence-loop-on-real-model 的端到端测试）。
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from agent_loop_lab.llm import MockLLM, LLMResponse, get_llm
from agent_loop_lab.runner import run_episode


# ─── MockLLM 基础行为 ──────────────────────────────────────────────────────


def test_mock_returns_calculator_decision_for_tool_router():
    llm = MockLLM()
    resp = llm.chat([
        {"role": "system", "content": "tag=tool_router. pick a tool."},
        {"role": "user", "content": "compute 7 + 8 please"},
    ])
    data = resp.json()
    assert data["tool"] == "calculator"
    assert data["args"]["expression"] == "7+8"


def test_mock_returns_plan_for_planner():
    llm = MockLLM()
    resp = llm.chat([
        {"role": "system", "content": "tag=planner."},
        {"role": "user", "content": "Goal: 1 + 1"},
    ])
    plan = resp.json()
    assert isinstance(plan, list) and len(plan) >= 2


def test_mock_returns_empty_for_unknown_tag():
    llm = MockLLM()
    resp = llm.chat([
        {"role": "system", "content": "you are nobody"},
        {"role": "user", "content": "hi"},
    ])
    assert resp.content == ""


# ─── LLMResponse.json() 容忍 markdown 围栏 ─────────────────────────────────


def test_response_json_strips_markdown_fences():
    r = LLMResponse(content='```json\n{"a": 1}\n```')
    assert r.json() == {"a": 1}


# ─── Factory ───────────────────────────────────────────────────────────────


def test_get_llm_defaults_to_mock(monkeypatch):
    monkeypatch.delenv("AGENT_LOOP_LLM", raising=False)
    assert get_llm().name == "mock"


def test_get_llm_rejects_unknown(monkeypatch):
    with pytest.raises(ValueError):
        get_llm("totally-not-a-backend")


# ─── 契约：runner 不带 LLM 跑通时事件流里必须出现 llm 思考点 ──────────────


def test_loop01_emits_llm_decision_event(tmp_path):
    result = run_episode("01", "what is 4 + 9?", run_dir=tmp_path)
    llm_events = [e for e in result.events if e.event == "llm"]
    assert llm_events, "loop01 must record at least one LLM event"
    # 第一个 LLM 事件应该是 tool router 的决策
    payload = llm_events[0].data
    assert payload.get("backend") in {"mock", "copilot"} or "backend" in payload


def test_loop03_uses_llm_plan(tmp_path):
    result = run_episode("03", "compute 3 + 4", run_dir=tmp_path)
    plan_events = [e for e in result.events if e.event == "plan"]
    assert plan_events, "loop03 must emit a plan event"
    plan = plan_events[0].data.get("plan")
    assert isinstance(plan, list) and len(plan) >= 2


def test_loop05_reflection_is_recorded(tmp_path):
    result = run_episode("05", "calculate 7 * 6", run_dir=tmp_path)
    reflections = [e for e in result.events if e.event == "reflection"]
    assert reflections, "loop05 must record a reflection between attempts"
    assert "lesson" in reflections[0].data


# ─── 注入自定义 LLM：验证 LLM 控制流真正生效 ─────────────────────────────


class _ScriptedLLM:
    """每次调用返回脚本里的下一条预设答复 —— 用于验证 runner 真的接了 LLM。"""

    name = "scripted"

    def __init__(self, replies):
        self._replies = list(replies)

    def chat(self, messages, *, temperature=0.2, max_tokens=None, json_mode=False):
        if not self._replies:
            return LLMResponse(content="")
        return LLMResponse(content=self._replies.pop(0), model="scripted")


def test_loop01_uses_expression_from_custom_llm(tmp_path):
    # 让 LLM 故意把题目改成 "1+1"，验证 runner 真的拿了模型的输出
    scripted = _ScriptedLLM([json.dumps({"tool": "calculator", "args": {"expression": "1+1"}})])
    result = run_episode("01", "ignore the original 999+999 goal", run_dir=tmp_path, llm=scripted)
    assert "1+1" in result.final_answer
    assert "2" in result.final_answer


def test_loop01_falls_back_when_llm_output_invalid(tmp_path):
    scripted = _ScriptedLLM(["not json at all"])
    result = run_episode("01", "what is 2 + 3?", run_dir=tmp_path, llm=scripted)
    # fallback 用确定性 extract_expression 抽出来 "2+3" → "5"
    assert "5" in result.final_answer
