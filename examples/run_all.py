from pathlib import Path

from agent_loop_lab.runner import run_episode
from agent_loop_lab.visualize import render_trace_html

RUN_DIR = Path("runs/all")
CASES = [
    ("01", "what is 2 + 3?"),
    ("02", "calculate 9 + 8"),
    ("03", "calculate 12 / 3"),
    ("04", "create evidence for 2 + 3"),
    ("05", "calculate 7 * 6"),
    ("06", "remember tool calc is reliable"),
    ("06", "use prior lesson to calculate 10 + 1"),
    ("07", "fix the broken add function"),
]

for loop_id, goal in CASES:
    result = run_episode(loop_id, goal, run_dir=RUN_DIR)
    html = render_trace_html(result.trace_path, RUN_DIR / f"loop{loop_id}.trace.html")
    print(loop_id, result.done, result.final_answer, html)
