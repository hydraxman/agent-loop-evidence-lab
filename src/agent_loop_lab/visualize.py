
from __future__ import annotations

from pathlib import Path
import html
import json


def render_trace_html(trace_path: Path, output_path: Path) -> Path:
    events = json.loads(Path(trace_path).read_text(encoding="utf-8"))
    rows = []
    for e in events:
        data = html.escape(json.dumps(e.get("data", {}), ensure_ascii=False, indent=2))
        rows.append(f"""
        <section class='event {html.escape(e['event'])}'>
          <div class='step'>{e['step']:02d}</div>
          <div class='body'>
            <h3>{html.escape(e['event'])}</h3>
            <p>{html.escape(e['message'])}</p>
            <pre>{data}</pre>
          </div>
        </section>
        """)
    doc = f"""<!doctype html>
<html><head><meta charset='utf-8'><title>Agent Loop Trace</title>
<style>
body{{margin:0;background:#08111f;color:#e5eefb;font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Arial,sans-serif}}
main{{max-width:980px;margin:40px auto;padding:0 20px}}h1{{font-size:42px}}.event{{display:grid;grid-template-columns:64px 1fr;gap:18px;margin:18px 0;padding:18px;border:1px solid #334155;border-radius:18px;background:#0f172acc}}
.step{{width:52px;height:52px;border-radius:999px;background:#164e63;display:grid;place-items:center;font-weight:800;color:#67e8f9}}
h3{{margin:0 0 8px;color:#7dd3fc}}p{{font-size:18px;margin:0 0 10px}}pre{{white-space:pre-wrap;background:#020617;padding:12px;border-radius:12px;color:#cbd5e1;max-height:220px;overflow:auto}}
.tool,.act{{border-color:#fbbf24}}.observe{{border-color:#34d399}}.validate{{border-color:#86efac}}.reflection{{border-color:#fb7185}}
</style></head><body><main><h1>Agent Loop Trace</h1><p>可审计轨迹：每一步 action / observation / validation 都被记录。</p>{''.join(rows)}</main></body></html>"""
    output_path = Path(output_path)
    output_path.write_text(doc, encoding="utf-8")
    return output_path
