
from pathlib import Path

from agent_loop_lab.runner import run_episode
from agent_loop_lab.memory import JsonMemory
from agent_loop_lab.visualize import render_trace_html


def test_loop01_basic_function_call_produces_final_answer(tmp_path):
    result = run_episode("01", "what is 2 + 3?", run_dir=tmp_path)
    assert result.done is True
    assert "5" in result.final_answer
    assert result.trace_path.exists()


def test_loop04_evidence_loop_requires_validator_pass(tmp_path):
    result = run_episode("04", "create evidence for 2 + 3", run_dir=tmp_path)
    assert result.done is True
    assert result.evidence is not None
    assert result.evidence.verdict == "pass"
    assert any(v.passed for v in result.evidence.validations)


def test_loop05_reflexion_retries_after_failed_validation(tmp_path):
    result = run_episode("05", "calculate 7 * 6", run_dir=tmp_path)
    assert result.done is True
    assert result.metrics["attempts"] >= 2
    assert any("reflection" in e.event for e in result.events)


def test_loop06_memory_persists_and_recalls_lessons(tmp_path):
    memory_path = tmp_path / "memory.json"
    memory = JsonMemory(memory_path)
    result1 = run_episode("06", "remember tool calc is reliable", run_dir=tmp_path, memory=memory)
    result2 = run_episode("06", "use prior lesson to calculate 10 + 1", run_dir=tmp_path, memory=memory)
    assert result1.done is True
    assert result2.done is True
    assert "calc is reliable" in memory.search("calc")[0]


def test_loop07_coding_agent_repairs_bug_and_generates_html_trace(tmp_path):
    result = run_episode("07", "fix the broken add function", run_dir=tmp_path)
    assert result.done is True
    assert result.evidence.verdict == "pass"
    html = render_trace_html(result.trace_path, tmp_path / "trace.html")
    assert html.exists()
    assert "Agent Loop Trace" in html.read_text(encoding="utf-8")
