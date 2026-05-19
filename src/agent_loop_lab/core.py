
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
import json
import logging
import re
import subprocess
import sys
import tempfile
import textwrap
import time
import uuid


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class TraceEvent:
    step: int
    event: str
    message: str
    data: Dict[str, Any] = field(default_factory=dict)
    ts: str = field(default_factory=utc_now)


@dataclass
class Validation:
    name: str
    passed: bool
    expected: Any = None
    actual: Any = None
    details: str = ""


@dataclass
class EvidencePackage:
    goal: str
    done_definition: List[str]
    artifacts: Dict[str, str] = field(default_factory=dict)
    validations: List[Validation] = field(default_factory=list)
    verdict: str = "unknown"

    def decide(self) -> str:
        self.verdict = "pass" if self.validations and all(v.passed for v in self.validations) else "fail"
        return self.verdict


@dataclass
class AgentResult:
    loop_id: str
    goal: str
    done: bool
    final_answer: str
    events: List[TraceEvent]
    trace_path: Path
    evidence: Optional[EvidencePackage] = None
    metrics: Dict[str, Any] = field(default_factory=dict)


class TraceLogger:
    def __init__(self, run_dir: Path, loop_id: str):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.loop_id = loop_id
        self.events: List[TraceEvent] = []
        self._step = 0
        self.text_log = self.run_dir / f"loop{loop_id}.log"
        self.trace_path = self.run_dir / f"loop{loop_id}.trace.json"
        self.logger = logging.getLogger(f"agent_loop_lab.{loop_id}.{uuid.uuid4().hex[:6]}")
        self.logger.setLevel(logging.INFO)
        self.logger.handlers.clear()
        handler = logging.FileHandler(self.text_log, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        self.logger.addHandler(handler)

    def emit(self, event: str, message: str, **data: Any) -> TraceEvent:
        self._step += 1
        item = TraceEvent(self._step, event, message, data)
        self.events.append(item)
        self.logger.info("%s | %s | %s", event, message, json.dumps(data, ensure_ascii=False, default=str))
        print(f"[{self.loop_id}:{self._step:02d}] {event:<16} {message}")
        self.save()
        return item

    def save(self) -> Path:
        payload = [asdict(e) for e in self.events]
        self.trace_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return self.trace_path


class ToolRegistry:
    def __init__(self):
        self.tools: Dict[str, Callable[..., Any]] = {}

    def tool(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        self.tools[fn.__name__] = fn
        return fn

    def call(self, name: str, **kwargs: Any) -> Any:
        if name not in self.tools:
            raise KeyError(f"unknown tool: {name}")
        return self.tools[name](**kwargs)


def safe_calc(expression: str) -> str:
    if not re.fullmatch(r"[0-9+\-*/ ().]+", expression.strip()):
        raise ValueError("calculator only accepts numbers and + - * / ( )")
    return str(eval(expression, {"__builtins__": {}}, {}))


def extract_expression(goal: str) -> str:
    # Pull simple arithmetic expressions from natural language.
    expr = goal.lower()
    expr = expr.replace("what is", "").replace("calculate", "").replace("create evidence for", "")
    expr = expr.replace("plus", "+").replace("minus", "-").replace("times", "*").replace("x", "*")
    expr = expr.replace("?", " ")
    m = re.findall(r"[0-9][0-9+\-*/ ().]*[0-9]", expr)
    return m[0].strip() if m else "2+3"


def shell(command: str, cwd: Optional[Path] = None, timeout: int = 10) -> Dict[str, Any]:
    p = subprocess.run(command, cwd=str(cwd) if cwd else None, shell=True, text=True,
                       capture_output=True, timeout=timeout)
    return {"command": command, "exit_code": p.returncode, "stdout": p.stdout, "stderr": p.stderr}
