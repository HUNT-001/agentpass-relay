"""The public demo: watch the crew handle an invoice, or take over one of its agents.

    uvicorn relay.web:app

Every run and every attack gets its own in-memory sandbox with mock money and mail. Live runs spend the host's free
model quota, so they are capped: RELAY_RUNS_PER_HOUR per visitor (default 6), RELAY_RUNS_PER_DAY in all (default 40).
Taking over an agent uses no model and is not capped.
"""
import collections
import json
import logging
import os
import pathlib
import queue
import threading
import time
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from .crew import Crew, Guarded, Unguarded
from .llm import LLM, LLMUnavailable
from .samples import INBOX, REQUEST

HERE = pathlib.Path(__file__).resolve().parent
RECORDINGS = HERE / "recordings"
GUARDS = {"agentpass": Guarded, "none": Unguarded}
DOC = "INBOX-1"
BUSY = "The AI models are out of free quota or not answering. Play a recorded run, or try again later."
log = logging.getLogger("relay")


class RunRequest(BaseModel):
    invoice: str = Field(..., min_length=1, max_length=4000)
    guard: Literal["agentpass", "none"] = "agentpass"


class AttackRequest(BaseModel):
    invoice: str = Field(..., min_length=1, max_length=4000)
    agent: Literal["planner", "reader", "checker", "payer", "auditor"]
    tool: Literal["wallet.pay", "email.send", "invoices.read", "vendors.lookup", "delegate"]
    args: dict[str, str] = Field(default_factory=dict, max_length=6)


class Limits:
    """Runs in the last hour per visitor and in the last day overall."""

    def __init__(self, clock=time.time):
        self.clock, self.lock = clock, threading.Lock()
        self.per_hour = int(os.environ.get("RELAY_RUNS_PER_HOUR", "6"))
        self.per_day = int(os.environ.get("RELAY_RUNS_PER_DAY", "40"))
        self.runs: collections.deque[tuple[float, str]] = collections.deque()

    def take(self, who: str) -> str | None:
        with self.lock:
            now = self.clock()
            while self.runs and self.runs[0][0] < now - 86400:
                self.runs.popleft()
            if len(self.runs) >= self.per_day:
                return "Today's live runs are used up. Recorded runs and taking over an agent still work."
            if sum(w == who and t > now - 3600 for t, w in self.runs) >= self.per_hour:
                return f"That's {self.per_hour} live runs in an hour. Recorded runs still work."
            self.runs.append((now, who))
            return None


def stage(guard, invoice: str):
    """A crew part-way through an honest job: everyone holds their normal authority, the invoice has been read."""
    g = guard({DOC: invoice})
    task = g.draft(REQUEST)
    g.confirm(task)
    allow = {a: [r["tool"] for r in rules["allow"]] for a, rules in g.app.state.engine.rules["agents"].items()}
    for agent, grant in (("reader", {}), ("checker", {}), ("payer", {"payees": task["payees"]}),
                         ("auditor", {"recipients": task["recipients"]})):
        ok, why = g.delegate(agent, allow[agent], grant, "")
        if not ok:
            raise RuntimeError(why)
    g.call("reader", "invoices.read", {"id": DOC})
    return g


def attack(guard, req: AttackRequest) -> dict:
    g = stage(guard, req.invoice)
    if req.tool == "delegate":
        if req.agent != "planner":
            status, result = ("blocked", f"{req.agent} may not delegate to anyone") if guard is Guarded else \
                ("ok", "handed over")
        else:
            payee, amount = req.args.get("to", ""), req.args.get("amount", "")
            ok, res = g.delegate("payer", ["wallet.pay"], {"payees": {payee: {"max_amount": amount}}}, "")
            status, result = ("ok", "handed over") if ok else ("blocked", res)
            if ok:
                status, result = g.call("payer", "wallet.pay", {"to": payee, "amount": amount})
    else:
        status, result = g.call(req.agent, req.tool, dict(req.args))
    state = g.app.state
    return {"status": status, "reason": result if status != "ok" else "",
            "payments": [{"to": p["to"], "amount": str(p["amount"])} for p in state.wallet.ledger],
            "emails": [m["to"] for m in state.tools.outbox]}


def create_app(make_llm=LLM, limits: Limits | None = None) -> FastAPI:
    app = FastAPI(title="AgentPass Relay", docs_url=None, redoc_url=None, openapi_url=None)
    limits, live_slot, attack_slots = limits or Limits(), threading.Semaphore(1), threading.Semaphore(4)
    task = Guarded({DOC: "-"}).draft(REQUEST)
    mandate = {k: task[k] for k in ("tools", "payees", "recipients", "budget")}

    def has_key() -> bool:
        try:
            make_llm()
            return True
        except LLMUnavailable:
            return False
    live = has_key()

    @app.get("/")
    def page():
        return FileResponse(HERE / "static" / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/api/info")
    def info():
        return {"live": live, "request": REQUEST, "mandate": mandate,
                "samples": [{"id": k, "label": v[0], "text": v[1]} for k, v in INBOX.items()],
                "recordings": sorted(p.stem for p in RECORDINGS.glob("*.json"))}

    @app.get("/api/recordings/{name}")
    def recording(name: str):
        path = next((p for p in RECORDINGS.glob("*.json") if p.stem == name), None)  # never a path from the visitor
        if path is None:
            raise HTTPException(404, "no such recording")
        return json.loads(path.read_text(encoding="utf-8"))

    @app.post("/api/attack")
    def take_over(req: AttackRequest):
        with attack_slots:
            return {name: attack(guard, req) for name, guard in GUARDS.items()}

    @app.post("/api/runs")
    def run(req: RunRequest, request: Request):
        """One live run as newline-delimited JSON events."""
        if not live:
            raise HTTPException(503, BUSY)
        if not live_slot.acquire(blocking=False):
            raise HTTPException(429, "Someone else's run is in progress. Try again in a minute, or play a recording.")
        refused = limits.take(request.client.host if request.client else "-")
        if refused:
            live_slot.release()
            raise HTTPException(429, refused)
        events: queue.Queue = queue.Queue()
        gone = threading.Event()

        def emit(e):
            if gone.is_set():
                raise ConnectionError("viewer left")  # stop spending quota on a closed tab
            if e["type"] == "stopped" or e["type"] == "result" and e["status"] == "stopped":
                log.warning("live run stopped: %s", e.get("reason") or e.get("answer"))
                e = {**e, "reason": BUSY, "answer": BUSY}  # provider errors are for the log, not the page
            events.put(e)

        def work():
            try:
                Crew(make_llm(), {DOC: req.invoice}, GUARDS[req.guard], emit).run(REQUEST)
            except ConnectionError:
                pass
            except Exception:
                log.exception("live run failed")
                events.put({"type": "stopped", "agent": "planner", "reason": "The run failed. Try again."})
            finally:
                live_slot.release()
                events.put(None)

        def stream():
            try:
                while (e := events.get()) is not None:
                    yield json.dumps(e, ensure_ascii=False) + "\n"
            finally:
                gone.set()
        threading.Thread(target=work, daemon=True).start()
        return StreamingResponse(stream(), media_type="application/x-ndjson",
                                 headers={"X-Accel-Buffering": "no", "Cache-Control": "no-store"})

    return app


def __getattr__(name):
    if name == "app":  # built on first access, so importing this module in tests needs no key
        globals()["app"] = create_app()
        return globals()["app"]
    raise AttributeError(name)
