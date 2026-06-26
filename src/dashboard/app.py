"""FastAPI dashboard demo cho Hackaithon Bảng C (§9 README).

4 tab: Run | Trace | Retrieval | Multi-task.
Đọc trạng thái từ filesystem (output/pred_checkpoint.csv, vector_store/*),
không IPC với pipeline. Mọi I/O bọc try/except → không 500.
"""
from __future__ import annotations

import json
import os
import sqlite3
from html import escape
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse

app = FastAPI(title="Hackaithon Bảng C — Dashboard")

_OUTPUT_DIR = os.getenv("OUTPUT_DIR", "/output")
_VECTOR_DB_PATH = os.getenv("VECTOR_DB_PATH", "/models/vector_db")
_SUBJECTS = ("math", "physics", "chemistry", "literature", "english", "others")


def _read_checkpoint() -> dict[str, Any]:
    path = Path(_OUTPUT_DIR) / "pred_checkpoint.csv"
    if not path.exists():
        return {"exists": False, "count": 0, "rows": [], "path": str(path)}
    try:
        with path.open("r", encoding="utf-8") as f:
            lines = [ln.rstrip("\n") for ln in f if ln.strip()]
        if not lines:
            return {"exists": True, "count": 0, "rows": [], "path": str(path)}
        header, *data = lines
        tail = data[-10:]
        return {
            "exists": True,
            "count": len(data),
            "header": header,
            "rows": tail,
            "path": str(path),
        }
    except OSError as exc:
        return {"exists": False, "error": str(exc), "count": 0, "rows": []}


def _load_config_trace() -> dict[str, Any]:
    try:
        from src.config import AgentConfig
        cfg = AgentConfig.from_env()
        return {"ok": True, "config": cfg.model_dump()}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def _retrieval_status() -> dict[str, Any]:
    base = Path(_VECTOR_DB_PATH)
    index_path = base / "index.faiss"
    sqlite_path = base / "knowledge.sqlite"
    out: dict[str, Any] = {
        "vector_db_path": str(base),
        "index_exists": index_path.exists(),
        "sqlite_exists": sqlite_path.exists(),
        "index_size": None,
        "sqlite_size": None,
        "doc_count": None,
        "mode": "No-RAG",
        "error": None,
    }
    try:
        if index_path.exists():
            out["index_size"] = index_path.stat().st_size
        if sqlite_path.exists():
            out["sqlite_size"] = sqlite_path.stat().st_size
            with sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True) as conn:
                cur = conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
                tables = [r[0] for r in cur.fetchall()]
                for tname in ("blocks", "documents", "chunks"):
                    if tname in tables:
                        cur = conn.execute(f"SELECT COUNT(*) FROM {tname}")
                        out["doc_count"] = cur.fetchone()[0]
                        out["table"] = tname
                        break
                out["tables"] = tables
        if out["index_exists"] and out["sqlite_exists"]:
            out["mode"] = "RAG-augmented"
    except (OSError, sqlite3.Error) as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def _subject_breakdown(count: int) -> list[dict[str, Any]]:
    return [
        {"subject": s, "solved": "N/A", "note": "Cần input mapping (qid → subject)"}
        for s in _SUBJECTS
    ] + [{"subject": "TOTAL", "solved": count, "note": "Tổng đã chốt đáp án"}]


_BASE_CSS = """
body{font-family:system-ui,sans-serif;margin:0;background:#0f172a;color:#e2e8f0}
header{padding:16px 24px;background:#1e293b;border-bottom:1px solid #334155}
h1{margin:0;font-size:20px}
.tabs{display:flex;gap:0;background:#1e293b;border-bottom:1px solid #334155}
.tabs input[type=radio]{display:none}
.tabs label{padding:12px 20px;cursor:pointer;color:#94a3b8;border-bottom:2px solid transparent}
.tabs label:hover{color:#e2e8f0}
.panel{display:none;padding:24px}
#t-run:checked~.panels #p-run,
#t-trace:checked~.panels #p-trace,
#t-rag:checked~.panels #p-rag,
#t-multi:checked~.panels #p-multi{display:block}
#t-run:checked~.tabs label[for=t-run],
#t-trace:checked~.tabs label[for=t-trace],
#t-rag:checked~.tabs label[for=t-rag],
#t-multi:checked~.tabs label[for=t-multi]{color:#38bdf8;border-bottom-color:#38bdf8}
pre{background:#0b1220;padding:12px;border-radius:6px;overflow:auto;font-size:13px}
table{border-collapse:collapse;width:100%;margin-top:12px}
th,td{text-align:left;padding:6px 10px;border-bottom:1px solid #334155;font-size:13px}
th{background:#1e293b;color:#94a3b8}
.k{color:#94a3b8}.v{color:#e2e8f0}
.badge{display:inline-block;padding:2px 8px;border-radius:4px;font-size:12px}
.b-ok{background:#065f46;color:#d1fae5}.b-warn{background:#78350f;color:#fed7aa}
"""


def _render_run(ck: dict[str, Any]) -> str:
    if not ck.get("exists"):
        body = (
            "<p>Inference chưa bắt đầu hoặc đang khởi động.</p>"
            f"<p class='k'>Watching: <code>{escape(ck.get('path',''))}</code></p>"
        )
        if ck.get("error"):
            body += f"<pre>{escape(ck['error'])}</pre>"
        return body
    rows = "".join(
        f"<tr><td>{escape(r)}</td></tr>" for r in ck.get("rows", [])
    )
    return (
        f"<p>Đã chốt <b>{ck['count']}</b> câu. "
        f"Auto-refresh 5s.</p>"
        f"<table><thead><tr><th>{escape(ck.get('header','qid,answer'))}</th></tr>"
        f"</thead><tbody>{rows}</tbody></table>"
    )


def _render_trace(tr: dict[str, Any]) -> str:
    if not tr.get("ok"):
        return f"<p>Không load được config:</p><pre>{escape(tr.get('error',''))}</pre>"
    pretty = json.dumps(tr["config"], indent=2, ensure_ascii=False, default=str)
    return (
        "<p>Trace cấu hình agent hiện tại (AgentConfig.from_env):</p>"
        f"<pre>{escape(pretty)}</pre>"
    )


def _render_rag(rs: dict[str, Any]) -> str:
    badge = (
        "<span class='badge b-ok'>RAG-augmented</span>"
        if rs["mode"] == "RAG-augmented"
        else "<span class='badge b-warn'>No-RAG</span>"
    )
    rows = [
        ("Mode", badge),
        ("vector_db_path", f"<code>{escape(rs['vector_db_path'])}</code>"),
        ("index.faiss", "có" if rs["index_exists"] else "thiếu"),
        ("knowledge.sqlite", "có" if rs["sqlite_exists"] else "thiếu"),
        ("index size", str(rs.get("index_size"))),
        ("sqlite size", str(rs.get("sqlite_size"))),
        ("table used", str(rs.get("table"))),
        ("doc count", str(rs.get("doc_count"))),
        ("tables", str(rs.get("tables"))),
    ]
    if rs.get("error"):
        rows.append(("error", f"<code>{escape(rs['error'])}</code>"))
    trs = "".join(f"<tr><td class='k'>{k}</td><td class='v'>{v}</td></tr>" for k, v in rows)
    return f"<table>{trs}</table>"


def _render_multi(count: int) -> str:
    rows = "".join(
        f"<tr><td>{escape(r['subject'])}</td>"
        f"<td>{escape(str(r['solved']))}</td>"
        f"<td class='k'>{escape(r['note'])}</td></tr>"
        for r in _subject_breakdown(count)
    )
    return (
        "<p>6 môn + tổng. Per-subject count cần mapping qid→subject "
        "(claim agent quyết định lúc runtime, chưa persist).</p>"
        f"<table><thead><tr><th>Subject</th><th>Solved</th><th>Note</th></tr>"
        f"</thead><tbody>{rows}</tbody></table>"
    )


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    ck = _read_checkpoint()
    tr = _load_config_trace()
    rs = _retrieval_status()
    html = f"""<!doctype html>
<html lang="vi"><head>
<meta charset="utf-8">
<meta http-equiv="refresh" content="5">
<title>Hackaithon Bảng C — Dashboard</title>
<style>{_BASE_CSS}</style>
</head><body>
<header><h1>Hackaithon Bảng C — Multi-Agent MCQ Dashboard</h1></header>
<input type="radio" name="tab" id="t-run" checked>
<input type="radio" name="tab" id="t-trace">
<input type="radio" name="tab" id="t-rag">
<input type="radio" name="tab" id="t-multi">
<div class="tabs">
  <label for="t-run">Run</label>
  <label for="t-trace">Trace</label>
  <label for="t-rag">Retrieval</label>
  <label for="t-multi">Multi-task</label>
</div>
<div class="panels">
  <div class="panel" id="p-run">{_render_run(ck)}</div>
  <div class="panel" id="p-trace">{_render_trace(tr)}</div>
  <div class="panel" id="p-rag">{_render_rag(rs)}</div>
  <div class="panel" id="p-multi">{_render_multi(ck.get('count', 0))}</div>
</div>
</body></html>"""
    return HTMLResponse(html)


@app.get("/health")
def health() -> JSONResponse:
    return JSONResponse({"status": "ok"})


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("DASHBOARD_PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="info")
