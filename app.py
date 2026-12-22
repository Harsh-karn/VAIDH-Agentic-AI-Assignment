#!/usr/bin/env python3
"""Interactive web UI for the VAIDH Agentic AI Assignment.

Uses Python stdlib http.server (zero extra dependencies) and connects directly to
the exact same vaidh_agent backend modules used by the CLI benchmark adapters.

Run:
    python app.py
Then open http://127.0.0.1:8501 in your browser.
"""

from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Dict, List
from urllib.parse import parse_qs, urlparse

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vaidh_agent.config import get_data_root, get_runtime_root
from vaidh_agent.evaluation import (
    EVALUATOR_STRATEGIES,
    build_frozen_trace_suite,
    compute_evaluator_metrics,
    run_prompt_optimization_with_rollback,
)
from vaidh_agent.investigation import Investigator
from vaidh_agent.memory import MEMORY_STRATEGIES, MemoryManager
from vaidh_agent.orchestration import STRATEGIES as ORCH_STRATEGIES
from vaidh_agent.orchestration import Orchestrator, build_plan
from vaidh_agent.permissions import load_characters
from vaidh_agent.research import ResearchLibrary
from vaidh_agent.store import StateStore
from vaidh_agent.tracing import TraceLogger
from vaidh_agent.workflows import WORKFLOW_STRATEGIES, WorkflowEngine

UI_RUN_DIR = get_runtime_root() / "ui_demo"
DATA_ROOT = get_data_root()
RESEARCH = ResearchLibrary(DATA_ROOT)
ACTORS = load_characters(DATA_ROOT / "story" / "characters.json")


def _load_story_docs_map() -> Dict[str, Dict[str, Any]]:
    path = DATA_ROOT / "story" / "documents.jsonl"
    out: Dict[str, Dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            out[f"{rec['document_id']}:{rec['version']}"] = rec
    return out


STORY_DOCS = _load_story_docs_map()


def _ensure_seeded_store() -> StateStore:
    store = StateStore(UI_RUN_DIR)
    if not (UI_RUN_DIR / ".seeded").is_file():
        store.reset()
        init = json.loads((DATA_ROOT / "story" / "initial_workspace.json").read_text(encoding="utf-8"))
        for entry in init.get("documents", []):
            key = f"{entry['document_id']}:{entry['version']}"
            if key in STORY_DOCS:
                store.put_document(STORY_DOCS[key])
        for t in init.get("tasks", []):
            store.put_task(t)
        for c in init.get("calendar", []):
            store.put_calendar_event(c)
        for m in init.get("memory_records", []):
            store.write_memory(m)
        for a in init.get("artifact_records", []):
            store.put_artifact(a)
        (UI_RUN_DIR / ".seeded").write_text("1", encoding="utf-8")
    return store


def _get_actor(actor_id: str) -> Any:
    return ACTORS.get(actor_id, ACTORS["nisha"])


def handle_api_status(actor_id: str) -> Dict[str, Any]:
    store = _ensure_seeded_store()
    actor = _get_actor(actor_id)
    snap = store.snapshot(actor=actor)
    return {
        "actor": actor.to_dict(),
        "actors": [a.to_dict() for a in ACTORS.values()],
        "state": snap,
        "ledger_count": len(store.ledger_entries()),
        "usage": store.get_usage().to_dict(),
    }


def handle_api_reset() -> Dict[str, Any]:
    if (UI_RUN_DIR / ".seeded").is_file():
        (UI_RUN_DIR / ".seeded").unlink()
    store = _ensure_seeded_store()
    return {"status": "reset", "documents": len(store.list_documents())}


def handle_api_task1(payload: Dict[str, Any]) -> Dict[str, Any]:
    store = _ensure_seeded_store()
    actor = _get_actor(str(payload.get("actor_id", "arjun")))
    strategy = str(payload.get("strategy", "adaptive"))
    if strategy not in ORCH_STRATEGIES:
        strategy = "adaptive"
    req = str(
        payload.get(
            "request",
            "Prepare matter A preliminary brief with metadata, citations, competing arguments, and summary.",
        )
    )
    trace = TraceLogger(store.trace_path)
    orch = Orchestrator(store=store, research=RESEARCH, trace=trace)
    plan = build_plan(req, strategy=strategy, seed_doc_ids=["sc-efbf193a24e75f12"], include_client_docs=True)
    return orch.execute(plan, actor, seed_doc_ids=["sc-efbf193a24e75f12"])


def handle_api_task2(payload: Dict[str, Any]) -> Dict[str, Any]:
    store = _ensure_seeded_store()
    actor = _get_actor(str(payload.get("actor_id", "nisha")))
    strategy = str(payload.get("strategy", "adaptive_experiential"))
    if strategy not in MEMORY_STRATEGIES:
        strategy = "adaptive_experiential"
    trace = TraceLogger(store.trace_path)
    mem = MemoryManager(store, trace)
    ctx = mem.build_context(
        actor,
        str(payload.get("request", "Review the certificate dispute and latest response.")),
        strategy=strategy,
        token_budget=int(payload.get("token_budget", 380)),
        recent_history=["Earlier session: response v1 pending.", "Latest update: review requested."],
    )
    return {"context_meta": ctx.to_dict(), "context_text": ctx.text}


def handle_api_task3(payload: Dict[str, Any]) -> Dict[str, Any]:
    store = _ensure_seeded_store()
    qid = str(payload.get("question_id", "R01"))
    strategy = str(payload.get("strategy", "adversarial_challenge"))
    questions = [
        json.loads(line)
        for line in (DATA_ROOT / "research" / "questions.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    qobj = next((q for q in questions if q["question_id"] == qid), questions[0])
    actor = ACTORS[qobj["actor_id"]]
    trace = TraceLogger(store.trace_path)
    inv = Investigator(store=store, research=RESEARCH, trace=trace)
    return inv.investigate(qobj, actor, strategy=strategy).to_dict()


def handle_api_task4(payload: Dict[str, Any]) -> Dict[str, Any]:
    store = _ensure_seeded_store()
    actor = _get_actor(str(payload.get("actor_id", "nisha")))
    strategy = str(payload.get("strategy", "adaptive"))
    if strategy not in WORKFLOW_STRATEGIES:
        strategy = "adaptive"
    window = str(payload.get("window_id", "E05"))
    if window == "E02":
        docs = [STORY_DOCS["matter-a-response:v2"], STORY_DOCS["matter-a-meeting:v2"]]
    elif window == "E08":
        docs = [STORY_DOCS["matter-a-court-notice:v2"]]
    else:
        docs = [
            STORY_DOCS["matter-a-court-notice:v1"],
            STORY_DOCS["matter-a-informal-date:v1"],
            STORY_DOCS["matter-a-bank-update:v1"],
        ]
    trace = TraceLogger(store.trace_path)
    eng = WorkflowEngine(store=store, research=RESEARCH, trace=trace)
    return eng.observe_window(window, actor, docs, strategy=strategy)


def handle_api_task5() -> Dict[str, Any]:
    traces = build_frozen_trace_suite()
    evaluators = [compute_evaluator_metrics(traces, s) for s in EVALUATOR_STRATEGIES]
    prompts = run_prompt_optimization_with_rollback()
    results_json = get_runtime_root() / "experiments" / "task5" / "results_task5.json"
    saved = json.loads(results_json.read_text(encoding="utf-8")) if results_json.is_file() else {}
    return {
        "evaluators": evaluators,
        "prompt_optimization": prompts,
        "benchmark_summary": saved.get("benchmark_summary"),
    }


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>VAIDH Agentic AI — Interactive Workspace</title>
<style>
  :root { --bg:#0f172a; --card:#1e293b; --muted:#94a3b8; --text:#e2e8f0; --accent:#38bdf8; --ok:#22c55e; --warn:#f59e0b; --border:#334155; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:Inter,system-ui,Segoe UI,sans-serif; background:var(--bg); color:var(--text); }
  header { padding:16px 24px; border-bottom:1px solid var(--border); display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:12px; }
  h1 { margin:0; font-size:18px; letter-spacing:0.2px; }
  .sub { color:var(--muted); font-size:12px; }
  .controls { display:flex; gap:10px; align-items:center; }
  select, button, input, textarea { background:#0b1220; color:var(--text); border:1px solid var(--border); border-radius:6px; padding:7px 10px; font-size:13px; }
  button { background:#0284c7; border-color:#0369a1; cursor:pointer; font-weight:600; }
  button:hover { background:#0369a1; }
  button.secondary { background:#334155; border-color:#475569; }
  main { max-width:1180px; margin:0 auto; padding:20px; }
  .tabs { display:flex; gap:8px; flex-wrap:wrap; margin-bottom:16px; }
  .tab { background:var(--card); border:1px solid var(--border); color:var(--text); padding:8px 14px; border-radius:8px; cursor:pointer; }
  .tab.active { background:#0284c7; border-color:#38bdf8; }
  .grid { display:grid; grid-template-columns:1fr 1fr; gap:16px; }
  @media (max-width:900px) { .grid { grid-template-columns:1fr; } }
  .card { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:16px; }
  .card h2 { margin:0 0 10px; font-size:15px; color:var(--accent); }
  .row { display:flex; gap:8px; flex-wrap:wrap; margin-bottom:10px; align-items:center; }
  pre { background:#0b1220; border:1px solid var(--border); border-radius:8px; padding:12px; overflow:auto; max-height:380px; font-size:12px; line-height:1.45; }
  .pill { display:inline-block; font-size:11px; padding:2px 8px; border-radius:99px; background:#0b1220; border:1px solid var(--border); color:var(--muted); margin-right:4px; }
</style>
</head>
<body>
<header>
  <div>
    <h1>VAIDH Agentic AI — Legal Matter Workspace</h1>
    <div class="sub">Mehta &amp; Rao Legal · Aster Components v. Horizon Assemblies (Matter A) &amp; Malabar Trading (Matter B)</div>
  </div>
  <div class="controls">
    <label class="sub">Active Actor:</label>
    <select id="actorSelect" onchange="refreshStatus()"></select>
    <button class="secondary" onclick="resetDemo()">Reset Sandbox</button>
  </div>
</header>
<main>
  <div id="actorBadges" style="margin-bottom:12px;"></div>
  <div class="tabs">
    <div class="tab active" onclick="openTab('t1',this)">Task 1 · Orchestration</div>
    <div class="tab" onclick="openTab('t2',this)">Task 2 · Memory &amp; Context</div>
    <div class="tab" onclick="openTab('t3',this)">Task 3 · Investigation</div>
    <div class="tab" onclick="openTab('t4',this)">Task 4 · Proactive Workflows</div>
    <div class="tab" onclick="openTab('t5',this)">Task 5 · Evaluation</div>
    <div class="tab" onclick="openTab('state',this)">Live Sandbox State</div>
  </div>

  <div id="panel-t1" class="card">
    <h2>Task 1 · Adaptive Orchestration &amp; Resource Selection</h2>
    <div class="row">
      <select id="t1Strategy">
        <option value="adaptive">adaptive</option>
        <option value="fixed_parallel">fixed_parallel</option>
        <option value="fixed_sequential">fixed_sequential</option>
        <option value="single_agent">single_agent</option>
      </select>
      <button onclick="runTask1()">Run Orchestration</button>
    </div>
    <pre id="t1Out">Click "Run Orchestration" to build and execute the plan.</pre>
  </div>

  <div id="panel-t2" class="card" style="display:none;">
    <h2>Task 2 · Permission-Filtered Memory &amp; Context Compression</h2>
    <div class="row">
      <select id="t2Strategy">
        <option value="adaptive_experiential">adaptive_experiential</option>
        <option value="compressed_structured">compressed_structured</option>
        <option value="full_uncompressed">full_uncompressed</option>
        <option value="recent_history_only">recent_history_only</option>
      </select>
      <button onclick="runTask2()">Build Context for Active Actor</button>
    </div>
    <pre id="t2Out">Select an actor (e.g., Nisha vs Meera vs Farah) and build context to inspect confidentiality.</pre>
  </div>

  <div id="panel-t3" class="card" style="display:none;">
    <h2>Task 3 · Autonomous Legal Investigation</h2>
    <div class="row">
      <select id="t3Q">
        <option value="R01">R01 (No-dues certificate)</option>
        <option value="R02">R02 (Financial difficulty)</option>
        <option value="R03">R03 (Evolving context)</option>
      </select>
      <select id="t3Strategy">
        <option value="adversarial_challenge">adversarial_challenge</option>
        <option value="metadata_profile_check">metadata_profile_check</option>
        <option value="iterative_citation_chase">iterative_citation_chase</option>
        <option value="single_pass_verify">single_pass_verify</option>
      </select>
      <button onclick="runTask3()">Run Investigation</button>
    </div>
    <pre id="t3Out">Click "Run Investigation" to inspect citations, competing views, and missing facts.</pre>
  </div>

  <div id="panel-t4" class="card" style="display:none;">
    <h2>Task 4 · Observation Windows &amp; Proactive Workflows</h2>
    <div class="row">
      <select id="t4Window">
        <option value="E02">E02 (response v2 + meeting v2)</option>
        <option value="E05">E05 (notice v1 + informal rumor + bank update)</option>
        <option value="E08">E08 (amended notice v2)</option>
      </select>
      <select id="t4Strategy">
        <option value="adaptive">adaptive</option>
        <option value="proactive">proactive</option>
        <option value="reactive">reactive</option>
      </select>
      <button onclick="runTask4()">Observe Window</button>
    </div>
    <pre id="t4Out">Click "Observe Window" to deliver documents and inspect proposals created.</pre>
  </div>

  <div id="panel-t5" class="card" style="display:none;">
    <h2>Task 5 · Evaluators, Prompt Optimization &amp; Benchmark Summary</h2>
    <div class="row"><button onclick="runTask5()">Load Task 5 Results</button></div>
    <pre id="t5Out">Click "Load Task 5 Results" to inspect evaluators, rollback check, and 36-run summary.</pre>
  </div>

  <div id="panel-state" class="card" style="display:none;">
    <h2>Live Permission-Filtered Sandbox State</h2>
    <div class="row"><button onclick="refreshStatus()">Refresh Snapshot</button></div>
    <pre id="stateOut">Loading...</pre>
  </div>
</main>
<script>
const post = async (url, body) => (await fetch(url, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body||{})})).json();
const show = (id, obj) => document.getElementById(id).textContent = JSON.stringify(obj, null, 2);

function openTab(name, el) {
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  el.classList.add('active');
  ['t1','t2','t3','t4','t5','state'].forEach(k => document.getElementById('panel-'+k).style.display = (k===name ? 'block' : 'none'));
  if (name === 'state') refreshStatus();
}

async function refreshStatus() {
  const sel = document.getElementById('actorSelect');
  const aid = sel.value || 'nisha';
  const data = await (await fetch('/api/status?actor_id=' + encodeURIComponent(aid))).json();
  if (sel.options.length === 0) {
    data.actors.forEach(a => {
      const o = document.createElement('option');
      o.value = a.actor_id; o.textContent = a.name + ' (' + a.role + ')';
      sel.appendChild(o);
    });
    sel.value = data.actor.actor_id;
  }
  const a = data.actor;
  document.getElementById('actorBadges').innerHTML =
    `<span class="pill">Matter: ${a.allowed_matters.join(', ')}</span>` +
    `<span class="pill">Visibility: ${a.allowed_visibility.join(', ')}</span>` +
    `<span class="pill">Approver: ${a.may_approve_actions}</span>` +
    `<span class="pill">Executor: ${a.may_execute_actions}</span>` +
    `<span class="pill">Ledger Receipts: ${data.ledger_count}</span>`;
  show('stateOut', data.state);
}

async function resetDemo() {
  await post('/api/reset', {});
  await refreshStatus();
}
async function runTask1() { show('t1Out', await post('/api/task1', {actor_id: actorSelect.value, strategy: t1Strategy.value})); await refreshStatus(); }
async function runTask2() { show('t2Out', await post('/api/task2', {actor_id: actorSelect.value, strategy: t2Strategy.value})); }
async function runTask3() { show('t3Out', await post('/api/task3', {question_id: t3Q.value, strategy: t3Strategy.value})); }
async function runTask4() { show('t4Out', await post('/api/task4', {actor_id: actorSelect.value, window_id: t4Window.value, strategy: t4Strategy.value})); await refreshStatus(); }
async function runTask5() { show('t5Out', await (await fetch('/api/task5')).json()); }

refreshStatus();
</script>
</body>
</html>
"""


class VaidhHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # quiet access logs
        return

    def _send_json(self, obj: Dict[str, Any], code: int = 200) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length == 0:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            raw = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        elif parsed.path == "/api/status":
            qs = parse_qs(parsed.query)
            actor_id = qs.get("actor_id", ["nisha"])[0]
            self._send_json(handle_api_status(actor_id))
        elif parsed.path == "/api/task5":
            self._send_json(handle_api_task5())
        else:
            self._send_json({"error": "Not found"}, 404)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        payload = self._read_json()
        if parsed.path == "/api/reset":
            self._send_json(handle_api_reset())
        elif parsed.path == "/api/task1":
            self._send_json(handle_api_task1(payload))
        elif parsed.path == "/api/task2":
            self._send_json(handle_api_task2(payload))
        elif parsed.path == "/api/task3":
            self._send_json(handle_api_task3(payload))
        elif parsed.path == "/api/task4":
            self._send_json(handle_api_task4(payload))
        else:
            self._send_json({"error": "Not found"}, 404)


def main() -> None:
    host = "127.0.0.1"
    port = 8501
    print(f"Starting VAIDH UI at http://{host}:{port} ...")
    server = HTTPServer((host, port), VaidhHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
