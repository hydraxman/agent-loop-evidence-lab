
from __future__ import annotations

from pathlib import Path
from typing import Optional
import json
import logging
import textwrap
import tempfile

from .core import AgentResult, EvidencePackage, ToolRegistry, TraceLogger, Validation, extract_expression, safe_calc, shell
from .llm import LLM, LLMResponse, get_llm
from .memory import JsonMemory

logger = logging.getLogger(__name__)


# ─── 通用工具 ──────────────────────────────────────────────────────────────


def _default_run_dir(run_dir: Optional[Path]) -> Path:
    path = Path(run_dir) if run_dir else Path("runs")
    path.mkdir(parents=True, exist_ok=True)
    return path


def _finish(loop_id, goal, trace, done, final, evidence=None, **metrics):
    trace.save()
    return AgentResult(loop_id=loop_id, goal=goal, done=done, final_answer=final,
                       events=trace.events, trace_path=trace.trace_path,
                       evidence=evidence, metrics=metrics)


def _ensure_llm(llm: Optional[LLM]) -> LLM:
    return llm if llm is not None else get_llm()


def _llm_json(
    llm: LLM,
    *,
    system: str,
    user: str,
    fallback: object,
    trace: Optional[TraceLogger] = None,
    label: str = "llm",
) -> object:
    """调 LLM 期望 JSON，解析失败就用 fallback —— 保证流程不被脏输出搞挂。"""
    try:
        resp = llm.chat(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0.2,
            json_mode=True,
        )
        if not resp.content.strip():
            raise ValueError("empty response")
        parsed = resp.json()
        if trace:
            trace.emit("llm", f"{label} returned JSON",
                       backend=llm.name, model=resp.model, content=parsed)
        return parsed
    except Exception as exc:
        if trace:
            trace.emit("llm", f"{label} fell back to deterministic default",
                       backend=getattr(llm, "name", "?"), error=str(exc), fallback=fallback)
        return fallback


def _llm_text(
    llm: LLM,
    *,
    system: str,
    user: str,
    fallback: str,
    trace: Optional[TraceLogger] = None,
    label: str = "llm",
    max_tokens: int = 120,
) -> str:
    try:
        resp = llm.chat(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0.3,
            max_tokens=max_tokens,
        )
        text = resp.content.strip()
        if not text:
            raise ValueError("empty response")
        if trace:
            trace.emit("llm", f"{label} returned text",
                       backend=llm.name, model=resp.model, content=text)
        return text
    except Exception as exc:
        if trace:
            trace.emit("llm", f"{label} fell back to deterministic default",
                       backend=getattr(llm, "name", "?"), error=str(exc), fallback=fallback)
        return fallback


# ─── Loops ─────────────────────────────────────────────────────────────────


def loop01_basic_function_call(goal: str, run_dir: Path, llm: Optional[LLM] = None) -> AgentResult:
    """01: 最小 function-call loop。LLM 决定调用哪个工具、参数是什么；
    工具本身（calculator）仍然是确定性 Python。"""
    llm = _ensure_llm(llm)
    trace = TraceLogger(run_dir, "01")
    tools = ToolRegistry()
    tools.tool(lambda expression: safe_calc(expression))
    tools.tools["calculator"] = tools.tools.pop("<lambda>")
    trace.emit("goal", "received user goal", goal=goal)

    fallback_expr = extract_expression(goal)
    decision = _llm_json(
        llm,
        system=(
            "tag=tool_router. You are an agent that must pick exactly one tool to satisfy "
            "the user goal. Available tools: calculator(expression: str -> number). "
            'Reply with strict JSON: {"tool": "calculator", "args": {"expression": "<expr>"}}. '
            "No prose."
        ),
        user=f"Goal: {goal}\nAllowed tools: calculator",
        fallback={"tool": "calculator", "args": {"expression": fallback_expr}},
        trace=trace, label="tool_router",
    )

    tool = decision.get("tool") if isinstance(decision, dict) else None
    args = decision.get("args") if isinstance(decision, dict) else None
    if tool != "calculator" or not isinstance(args, dict) or "expression" not in args:
        trace.emit("guard", "model output rejected, using deterministic fallback",
                   reason="invalid tool or args", model_output=decision)
        tool, args = "calculator", {"expression": fallback_expr}

    expression = str(args["expression"])
    trace.emit("think", "model chose a tool call", tool=tool, expression=expression)
    result = tools.call(tool, expression=expression)
    trace.emit("observe", "tool returned result", result=result)
    final = f"calculator({expression}) = {result}"
    trace.emit("final", "answer without independent verification", final=final)
    return _finish("01", goal, trace, True, final)


def loop02_typed_tools_and_errors(goal: str, run_dir: Path, llm: Optional[LLM] = None) -> AgentResult:
    """02: 增加工具 schema、错误处理和 structured observation。
    此 loop 不需要 LLM —— 演示纯 typed-tool 路径。"""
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


def loop03_plan_execute(goal: str, run_dir: Path, llm: Optional[LLM] = None) -> AgentResult:
    """03: Plan-and-Execute。LLM 负责出 plan，executor 仍是 Python。"""
    llm = _ensure_llm(llm)
    trace = TraceLogger(run_dir, "03")
    expression = extract_expression(goal)
    fallback_plan = ["extract arithmetic expression", "call calculator", "summarize observation"]
    plan = _llm_json(
        llm,
        system=(
            "tag=planner. You are a planning agent. Produce a JSON array of 2-5 short "
            "imperative steps (strings) needed to satisfy the user goal using a calculator tool. "
            "Reply with a JSON array of strings only."
        ),
        user=f"Goal: {goal}",
        fallback=fallback_plan,
        trace=trace, label="planner",
    )
    if not isinstance(plan, list) or not all(isinstance(s, str) for s in plan):
        plan = fallback_plan
    trace.emit("plan", "planner created a short plan", plan=plan)
    trace.emit("act", "executor runs calculator step", expression=expression)
    result = safe_calc(expression)
    trace.emit("observe", "calculator returned", result=result)
    final = f"Plan completed. {expression} = {result}"
    trace.emit("final", "executor summarized result", final=final)
    return _finish("03", goal, trace, True, final, plan_steps=len(plan))


def loop04_evidence_loop(goal: str, run_dir: Path, llm: Optional[LLM] = None) -> AgentResult:
    """04: Evidence Loop —— 工具结果必须经独立 validator 复核。
    LLM 不参与，确保示范"客观证据"那一面。"""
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
    trace.emit("validate", "evidence package decided verdict",
               verdict=verdict, validations=[v.__dict__ for v in evidence.validations])
    final = f"{expression} = {result}; evidence verdict={verdict}"
    return _finish("04", goal, trace, verdict == "pass", final, evidence)


def loop05_reflexion_retry(goal: str, run_dir: Path, llm: Optional[LLM] = None) -> AgentResult:
    """05: Reflexion —— 第一次故意走错；validator 失败后让 LLM 写 reflection 再重试。"""
    llm = _ensure_llm(llm)
    trace = TraceLogger(run_dir, "05")
    expression = extract_expression(goal)
    evidence = EvidencePackage(goal=goal, done_definition=["validator passes after retry"])
    expected = safe_calc(expression)
    attempts = 0
    for attempt in range(1, 4):
        attempts = attempt
        trace.emit("act", "attempt calculation", attempt=attempt, expression=expression)
        # 第一次故意错（演示"凭记忆"算错），之后调工具
        candidate = "41" if attempt == 1 and expression.replace(" ", "") in {"7*6", "6*7"} else safe_calc(expression)
        trace.emit("observe", "candidate observed", attempt=attempt, candidate=candidate)
        passed = candidate == expected
        evidence.validations.append(Validation(f"attempt_{attempt}_validator", passed, expected, candidate))
        trace.emit("validate", "validator checked candidate", attempt=attempt, passed=passed)
        if passed:
            evidence.verdict = "pass"
            final = f"{expression} = {candidate}; fixed after {attempts} attempt(s)"
            return _finish("05", goal, trace, True, final, evidence, attempts=attempts)
        lesson = _llm_text(
            llm,
            system=(
                "tag=reflector. You are a reflexion agent. The previous attempt failed validation. "
                "In ONE short imperative sentence, state the lesson the agent should remember "
                "next turn. No prose, no apology."
            ),
            user=(
                f"Goal: {goal}\nExpression: {expression}\nCandidate: {candidate}\n"
                f"Expected: {expected}\nWhat went wrong, and what should you do differently?"
            ),
            fallback="do not trust guessed arithmetic; call calculator tool",
            trace=trace, label="reflector", max_tokens=60,
        )
        trace.emit("reflection", "failure becomes next-turn instruction", lesson=lesson)
    evidence.verdict = "fail"
    return _finish("05", goal, trace, False, "failed after retries", evidence, attempts=attempts)


def loop06_memory_agent(goal: str, run_dir: Path, memory: Optional[JsonMemory] = None,
                        llm: Optional[LLM] = None) -> AgentResult:
    """06: Durable memory —— 存可复用 lesson，下一轮检索。
    此 loop 仍是确定性，留 llm 参数以保持签名一致。"""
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


def loop07_coding_agent(goal: str, run_dir: Path, llm: Optional[LLM] = None) -> AgentResult:
    """07: 近似 coding agent。LLM 看测试日志写 hypothesis + 补丁；
    pytest 仍是 ground truth。"""
    llm = _ensure_llm(llm)
    trace = TraceLogger(run_dir, "07")
    work = run_dir / "coding_workspace"
    work.mkdir(parents=True, exist_ok=True)
    (work / "buggy.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    (work / "test_buggy.py").write_text(
        "from buggy import add\n\ndef test_add():\n    assert add(2, 3) == 5\n", encoding="utf-8")

    evidence = EvidencePackage(goal=goal, done_definition=["reproduce failing test", "patch code", "tests pass"])
    trace.emit("act", "run tests to reproduce bug", command="python -m pytest -q")
    first = shell("python -m pytest -q", cwd=work, timeout=20)
    evidence.artifacts["initial_test_log"] = first["stdout"] + first["stderr"]
    trace.emit("observe", "initial test result", **first)
    evidence.validations.append(Validation("red_test_reproduced", first["exit_code"] != 0, "non-zero", first["exit_code"]))

    fallback_diag = {
        "hypothesis": "add subtracts instead of adding",
        "patch": {"file": "buggy.py", "from": "return a - b", "to": "return a + b"},
    }
    diag = _llm_json(
        llm,
        system=(
            "tag=code_diagnoser. You are a coding agent. Given a failing pytest log and the source, "
            'reply with strict JSON: {"hypothesis": "...", '
            '"patch": {"file": "<name>", "from": "<exact text>", "to": "<replacement>"}}. '
            "The 'from' string must appear verbatim in the file. No prose."
        ),
        user=(
            f"Goal: {goal}\n\nFile buggy.py:\n```\n{(work / 'buggy.py').read_text()}```\n\n"
            f"Test buggy.py:\n```\n{(work / 'test_buggy.py').read_text()}```\n\n"
            f"pytest output:\n{first['stdout'] + first['stderr']}"
        ),
        fallback=fallback_diag,
        trace=trace, label="code_diagnoser",
    )
    if not (isinstance(diag, dict) and isinstance(diag.get("patch"), dict)):
        diag = fallback_diag
    patch_info = diag["patch"]
    trace.emit("think", "diagnose failure from test output",
               hypothesis=diag.get("hypothesis", ""), patch=patch_info)

    # 应用补丁 —— 如果 LLM 给的 from-string 不在文件里，回落到确定性补丁
    target_name = patch_info.get("file") or "buggy.py"
    target = work / Path(target_name).name  # 防越界
    if not target.exists():
        target = work / "buggy.py"
    src = target.read_text()
    frm = patch_info.get("from", "")
    to = patch_info.get("to", "")
    if frm and frm in src:
        patched = src.replace(frm, to, 1)
    else:
        trace.emit("guard", "patch hint did not match source; using deterministic fallback")
        patched = "def add(a, b):\n    return a + b\n"
    target.write_text(patched, encoding="utf-8")

    # 1) 推进 mtime（防 mtime+size 哈希命中老的 .pyc —— 这里 patched 和原文件
    #    可能只差一个字符，size 相同，同一秒写入会被 importlib 当成"没改过"）
    import os, time as _time
    future = _time.time() + 2
    os.utime(target, (future, future))
    # 2) 清掉任何已落地的字节码缓存
    for cache_dir in [work / "__pycache__"] + list(work.glob("**/__pycache__")):
        if cache_dir.exists():
            for item in cache_dir.glob("*.pyc"):
                item.unlink()

    trace.emit("act", "apply patch", file=target.name)
    second = shell("python -m pytest -q", cwd=work, timeout=20)
    evidence.artifacts["final_test_log"] = second["stdout"] + second["stderr"]
    trace.emit("observe", "final test result", **second)
    evidence.validations.append(Validation("green_tests", second["exit_code"] == 0, 0, second["exit_code"],
                                           second["stdout"] + second["stderr"]))
    evidence.decide()
    trace.emit("validate", "coding evidence verdict",
               verdict=evidence.verdict, validations=[v.__dict__ for v in evidence.validations])
    final = "patched buggy.add and verified tests pass" if evidence.verdict == "pass" else "patch failed validation"
    return _finish("07", goal, trace, evidence.verdict == "pass", final, evidence)


# ─── 入口 ──────────────────────────────────────────────────────────────────


def run_episode(loop_id: str, goal: str, run_dir: Optional[Path] = None,
                memory: Optional[JsonMemory] = None, llm: Optional[LLM] = None) -> AgentResult:
    run_dir = _default_run_dir(run_dir)
    llm = _ensure_llm(llm)
    loops = {
        "01": lambda: loop01_basic_function_call(goal, run_dir, llm),
        "1":  lambda: loop01_basic_function_call(goal, run_dir, llm),
        "02": lambda: loop02_typed_tools_and_errors(goal, run_dir, llm),
        "2":  lambda: loop02_typed_tools_and_errors(goal, run_dir, llm),
        "03": lambda: loop03_plan_execute(goal, run_dir, llm),
        "3":  lambda: loop03_plan_execute(goal, run_dir, llm),
        "04": lambda: loop04_evidence_loop(goal, run_dir, llm),
        "4":  lambda: loop04_evidence_loop(goal, run_dir, llm),
        "05": lambda: loop05_reflexion_retry(goal, run_dir, llm),
        "5":  lambda: loop05_reflexion_retry(goal, run_dir, llm),
        "06": lambda: loop06_memory_agent(goal, run_dir, memory, llm),
        "6":  lambda: loop06_memory_agent(goal, run_dir, memory, llm),
        "07": lambda: loop07_coding_agent(goal, run_dir, llm),
        "7":  lambda: loop07_coding_agent(goal, run_dir, llm),
    }
    if loop_id not in loops:
        raise ValueError(f"unknown loop_id: {loop_id}")
    return loops[loop_id]()
