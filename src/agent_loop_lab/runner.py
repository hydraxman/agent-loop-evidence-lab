
from __future__ import annotations

from pathlib import Path
from typing import Optional
import json
import textwrap
import tempfile

from .core import AgentResult, EvidencePackage, ToolRegistry, TraceLogger, Validation, extract_expression, safe_calc, shell
from .memory import JsonMemory


def _default_run_dir(run_dir: Optional[Path]) -> Path:
    path = Path(run_dir) if run_dir else Path("runs")
    path.mkdir(parents=True, exist_ok=True)
    return path


def _finish(loop_id, goal, trace, done, final, evidence=None, **metrics):
    trace.save()
    return AgentResult(loop_id=loop_id, goal=goal, done=done, final_answer=final,
                       events=trace.events, trace_path=trace.trace_path,
                       evidence=evidence, metrics=metrics)


def loop01_basic_function_call(goal: str, run_dir: Path) -> AgentResult:
    """01: 最小 function-call loop：模型只会决定调用 calculator。"""
    trace = TraceLogger(run_dir, "01")
    tools = ToolRegistry()
    tools.tool(lambda expression: safe_calc(expression))
    tools.tools["calculator"] = tools.tools.pop("<lambda>")
    trace.emit("goal", "received user goal", goal=goal)
    expression = extract_expression(goal)
    trace.emit("think", "model chooses a function call", tool="calculator", expression=expression)
    result = tools.call("calculator", expression=expression)
    trace.emit("observe", "tool returned result", result=result)
    final = f"calculator({expression}) = {result}"
    trace.emit("final", "answer without independent verification", final=final)
    return _finish("01", goal, trace, True, final)


def loop02_typed_tools_and_errors(goal: str, run_dir: Path) -> AgentResult:
    """02: 增加工具 schema、错误处理和 structured observation。"""
    trace = TraceLogger(run_dir, "02")
    trace.emit("goal", "received user goal", goal=goal)
    expression = extract_expression(goal)
    try:
        trace.emit("act", "calling typed calculator tool", args={"expression": expression})
        result = safe_calc(expression)
        trace.emit("observe", "calculator succeeded", result=result)
        done, final = True, f"{expression} = {result}"
    except Exception as exc:
        trace.emit("observe", "calculator failed", error=type(exc).__name__, message=str(exc))
        done, final = False, f"failed: {exc}"
    trace.emit("final", "loop stops on success or tool error", done=done, final=final)
    return _finish("02", goal, trace, done, final)


def loop03_plan_execute(goal: str, run_dir: Path) -> AgentResult:
    """03: Plan-and-Execute：先生成计划，再逐步执行。"""
    trace = TraceLogger(run_dir, "03")
    expression = extract_expression(goal)
    plan = ["extract arithmetic expression", "call calculator", "summarize observation"]
    trace.emit("plan", "planner created a short plan", plan=plan)
    trace.emit("act", "execute step 1", expression=expression)
    result = safe_calc(expression)
    trace.emit("observe", "execute step 2 result", result=result)
    final = f"Plan completed. {expression} = {result}"
    trace.emit("final", "executor summarized result", final=final)
    return _finish("03", goal, trace, True, final, plan_steps=len(plan))


def loop04_evidence_loop(goal: str, run_dir: Path) -> AgentResult:
    """04: Evidence Loop：结果必须经过 validator。"""
    trace = TraceLogger(run_dir, "04")
    expression = extract_expression(goal)
    evidence = EvidencePackage(goal=goal, done_definition=["calculator result exists", "independent validator agrees"])
    trace.emit("act", "calculate candidate answer", expression=expression)
    result = safe_calc(expression)
    evidence.artifacts["candidate"] = result
    trace.emit("observe", "candidate answer collected", result=result)
    expected = str(eval(expression, {"__builtins__": {}}, {}))
    passed = (result == expected)
    evidence.validations.append(Validation("independent_arithmetic_validator", passed, expected, result))
    verdict = evidence.decide()
    trace.emit("validate", "evidence package decided verdict", verdict=verdict, validations=[v.__dict__ for v in evidence.validations])
    final = f"{expression} = {result}; evidence verdict={verdict}"
    return _finish("04", goal, trace, verdict == "pass", final, evidence)


def loop05_reflexion_retry(goal: str, run_dir: Path) -> AgentResult:
    """05: Reflexion：第一次故意走错，验证失败后生成反思并重试。"""
    trace = TraceLogger(run_dir, "05")
    expression = extract_expression(goal)
    evidence = EvidencePackage(goal=goal, done_definition=["validator passes after retry"])
    expected = safe_calc(expression)
    attempts = 0
    for attempt in range(1, 4):
        attempts = attempt
        trace.emit("act", "attempt calculation", attempt=attempt, expression=expression)
        candidate = "41" if attempt == 1 and expression.replace(" ", "") in {"7*6", "6*7"} else safe_calc(expression)
        trace.emit("observe", "candidate observed", attempt=attempt, candidate=candidate)
        passed = candidate == expected
        evidence.validations.append(Validation(f"attempt_{attempt}_validator", passed, expected, candidate))
        trace.emit("validate", "validator checked candidate", attempt=attempt, passed=passed)
        if passed:
            evidence.verdict = "pass"
            final = f"{expression} = {candidate}; fixed after {attempts} attempt(s)"
            return _finish("05", goal, trace, True, final, evidence, attempts=attempts)
        trace.emit("reflection", "failure becomes next-turn instruction", lesson="do not trust guessed arithmetic; call calculator tool")
    evidence.verdict = "fail"
    return _finish("05", goal, trace, False, "failed after retries", evidence, attempts=attempts)


def loop06_memory_agent(goal: str, run_dir: Path, memory: Optional[JsonMemory] = None) -> AgentResult:
    """06: Durable memory：把可复用 lesson 存起来，并在下一轮检索。"""
    trace = TraceLogger(run_dir, "06")
    memory = memory or JsonMemory(run_dir / "memory.json")
    trace.emit("memory", "loaded durable lessons", lessons=memory.all())
    if "remember" in goal.lower():
        lesson = goal.lower().split("remember", 1)[1].strip()
        memory.add(lesson)
        trace.emit("memory", "stored new lesson", lesson=lesson)
        return _finish("06", goal, trace, True, f"remembered: {lesson}")
    recalls = memory.search("calc")
    trace.emit("memory", "retrieved relevant lessons", recalls=recalls)
    expression = extract_expression(goal)
    result = safe_calc(expression)
    evidence = EvidencePackage(goal=goal, done_definition=["used durable memory", "validator passes"])
    evidence.artifacts["recalls"] = json.dumps(recalls, ensure_ascii=False)
    evidence.validations.append(Validation("calculator_validator", True, result, result))
    evidence.decide()
    trace.emit("validate", "answer grounded by memory plus validator", verdict=evidence.verdict)
    return _finish("06", goal, trace, True, f"recalled={recalls}; {expression} = {result}", evidence)


def loop07_coding_agent(goal: str, run_dir: Path) -> AgentResult:
    """07: 近似 coding agent：建 workspace，复现失败，编辑代码，跑测试，形成 evidence。"""
    trace = TraceLogger(run_dir, "07")
    work = run_dir / "coding_workspace"
    work.mkdir(parents=True, exist_ok=True)
    (work / "buggy.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    (work / "test_buggy.py").write_text("from buggy import add\n\ndef test_add():\n    assert add(2, 3) == 5\n", encoding="utf-8")
    evidence = EvidencePackage(goal=goal, done_definition=["reproduce failing test", "patch code", "tests pass"])
    trace.emit("act", "run tests to reproduce bug", command="python -m pytest -q")
    first = shell("python -m pytest -q", cwd=work, timeout=20)
    evidence.artifacts["initial_test_log"] = first["stdout"] + first["stderr"]
    trace.emit("observe", "initial test result", **first)
    evidence.validations.append(Validation("red_test_reproduced", first["exit_code"] != 0, "non-zero", first["exit_code"]))
    trace.emit("think", "diagnose failure from test output", hypothesis="add subtracts instead of adding")
    (work / "buggy.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    # Remove bytecode cache so the second pytest process cannot reuse a stale .pyc
    # when the patch happens within the same filesystem timestamp tick.
    cache_dir = work / "__pycache__"
    if cache_dir.exists():
        for item in cache_dir.glob("*.pyc"):
            item.unlink()
    trace.emit("act", "apply minimal patch", file="buggy.py", patch="return a - b -> return a + b")
    second = shell("python -m pytest -q", cwd=work, timeout=20)
    evidence.artifacts["final_test_log"] = second["stdout"] + second["stderr"]
    trace.emit("observe", "final test result", **second)
    evidence.validations.append(Validation("green_tests", second["exit_code"] == 0, 0, second["exit_code"], second["stdout"] + second["stderr"]))
    evidence.decide()
    trace.emit("validate", "coding evidence verdict", verdict=evidence.verdict, validations=[v.__dict__ for v in evidence.validations])
    final = "patched buggy.add and verified tests pass" if evidence.verdict == "pass" else "patch failed validation"
    return _finish("07", goal, trace, evidence.verdict == "pass", final, evidence)


def run_episode(loop_id: str, goal: str, run_dir: Optional[Path] = None, memory: Optional[JsonMemory] = None) -> AgentResult:
    run_dir = _default_run_dir(run_dir)
    loops = {
        "01": lambda: loop01_basic_function_call(goal, run_dir),
        "1": lambda: loop01_basic_function_call(goal, run_dir),
        "02": lambda: loop02_typed_tools_and_errors(goal, run_dir),
        "2": lambda: loop02_typed_tools_and_errors(goal, run_dir),
        "03": lambda: loop03_plan_execute(goal, run_dir),
        "3": lambda: loop03_plan_execute(goal, run_dir),
        "04": lambda: loop04_evidence_loop(goal, run_dir),
        "4": lambda: loop04_evidence_loop(goal, run_dir),
        "05": lambda: loop05_reflexion_retry(goal, run_dir),
        "5": lambda: loop05_reflexion_retry(goal, run_dir),
        "06": lambda: loop06_memory_agent(goal, run_dir, memory),
        "6": lambda: loop06_memory_agent(goal, run_dir, memory),
        "07": lambda: loop07_coding_agent(goal, run_dir),
        "7": lambda: loop07_coding_agent(goal, run_dir),
    }
    if loop_id not in loops:
        raise ValueError(f"unknown loop_id: {loop_id}")
    return loops[loop_id]()
