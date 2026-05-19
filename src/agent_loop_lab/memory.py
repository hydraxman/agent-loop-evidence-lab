
from __future__ import annotations

from pathlib import Path
from typing import List
import json


class JsonMemory:
    """Tiny durable memory store for tutorial purposes."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.write_text(json.dumps({"lessons": []}, ensure_ascii=False, indent=2), encoding="utf-8")

    def add(self, lesson: str) -> None:
        data = json.loads(self.path.read_text(encoding="utf-8"))
        if lesson not in data["lessons"]:
            data["lessons"].append(lesson)
        self.path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    def search(self, keyword: str) -> List[str]:
        data = json.loads(self.path.read_text(encoding="utf-8"))
        return [x for x in data["lessons"] if keyword.lower() in x.lower()]

    def all(self) -> List[str]:
        return json.loads(self.path.read_text(encoding="utf-8"))["lessons"]
