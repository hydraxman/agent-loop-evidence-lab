
from __future__ import annotations

import argparse
from pathlib import Path

from .memory import JsonMemory
from .runner import run_episode
from .visualize import render_trace_html


def main() -> None:
    parser = argparse.ArgumentParser(description="Agent Loop Evidence Lab")
    parser.add_argument("loop", help="01..07")
    parser.add_argument("goal", nargs="?", default="what is 2 + 3?")
    parser.add_argument("--run-dir", default="runs/latest")
    parser.add_argument("--html", action="store_true", help="render trace HTML")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    memory = JsonMemory(run_dir / "memory.json")
    result = run_episode(args.loop, args.goal, run_dir=run_dir, memory=memory)
    print("\nFINAL:", result.final_answer)
    print("DONE:", result.done)
    print("TRACE:", result.trace_path)
    if result.evidence:
        print("EVIDENCE VERDICT:", result.evidence.verdict)
    if args.html:
        html = render_trace_html(result.trace_path, run_dir / f"loop{args.loop}.trace.html")
        print("HTML:", html)


if __name__ == "__main__":
    main()
