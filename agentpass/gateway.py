"""AgentPass HTTP gateway. Run: uvicorn agentpass.gateway:app --reload"""
import collections
import logging
import json
import os
import re
import pathlib
import threading
import time

import yaml
from decimal import Decimal, InvalidOperation

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.encoders import jsonable_encoder
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from .approvals import AlreadyResolved, ApprovalQueue
from .audit import AuditLog, RemoteWitness, compact
from . import backends as backendslib
from . import keys as keyslib
from . import redact as redactlib
from .identity import InvalidToken, Issuer, load_or_create_key, public_key_b64, verify
from .mandate import MandateError, Mandates, extract
from . import content as contentlib
from . import judge as judgelib
from . import taint as taintlib
from . import web as weblib
from .policy import Decision, PolicyEngine
from .ratelimit import RateLimiter
from .store import Revocations, Store
from .tools import ToolRegistry
from .wallet import MockWallet

ROOT = pathlib.Path(__file__).resolve().parent.parent
log = logging.getLogger("agentpass")
_dev_warned: list = []


class TokenRequest(BaseModel):
    principal: str = Field(..., min_length=1, max_length=200)
    ttl: int = Field(3600, gt=0, le=86400)
    tools: list[str] | None = None  # optional scope: the token may only call these tools


class CallRequest(BaseModel):
    tool: str = Field(..., max_length=128)
    args: dict = Field(default_factory=dict)


class TaskRequest(BaseModel):
    agent: str = Field(..., min_length=1, max_length=128)
    principal: str = Field(..., min_length=1, max_length=200)
    request: str = Field(..., min_length=1, max_length=4000)
    ttl: int = Field(3600, gt=0, le=86400)


class DelegateRequest(BaseModel):
    """What one agent hands another. Omitted authority is not delegated."""
    agent: str = Field(..., min_length=1, max_length=128)
    tools: list[str] = Field(..., min_length=1, max_length=50)
    payees: dict[str, dict] = Field(default_factory=dict, max_length=50)  # {payee: {max_amount, max_payments}}
    recipients: list[str] = Field(default_factory=list, max_length=50)
    domains: list[str] = Field(default_factory=list, max_length=50)
    budget: str | None = Field(None, max_length=32)
    note: str = Field("", max_length=1000)
    ttl: int | None = Field(None, gt=0, le=86400)


class RevokeRequest(BaseModel):
    jti: str = Field(..., min_length=1, max_length=64)


def create_app(policy_path: str | None = None, audit_path: str | None = None, admin_key: str | None = None,
               state_path: str | None = None, key_file: str | None = None, clock=None,
               wallet_balance=Decimal("5000"), checkpoint_every: int | None = None,
               witness_path: str | None = None, user_key: str | None = None,
               profile_path: str | None = None, profiles: dict | None = None,
               require_mandate: bool | None = None) -> FastAPI:
    """require_mandate (default on): every tool call needs a confirmed, signed, unexpired task mandate. Only
    AGENTPASS_DEV=1 (or require_mandate=False from code, e.g. a policy-engine test harness) turns it off."""
    dev = os.environ.get("AGENTPASS_DEV") == "1"
    if require_mandate is None:
        require_mandate = not dev
    if not require_mandate and not _dev_warned:  # once per process, so a test harness doesn't flood its log
        _dev_warned.append(True)
        bar = "!" * 78
        log.warning("%s\n!! AgentPass DEV MODE: task mandates are NOT required. Agent calls with a bare identity"
                    "\n!! token are evaluated by policy alone. Never run this in production.\n%s", bar, bar)
    policy_path = policy_path or os.environ.get("AGENTPASS_POLICY", str(ROOT / "policies" / "default.yaml"))
    audit_path = audit_path or os.environ.get("AGENTPASS_AUDIT_DB", ":memory:")
    state_path = state_path or os.environ.get("AGENTPASS_STATE_DB", ":memory:")
    key_file = key_file or os.environ.get("AGENTPASS_KEY_FILE")
    checkpoint_every = checkpoint_every or int(os.environ.get("AGENTPASS_AUDIT_CHECKPOINT_EVERY", "100"))
    admin_key, user_key = keyslib.resolve(admin_key, user_key)  # no defaults; refuses short or known keys
    profile_path = profile_path or os.environ.get("AGENTPASS_PROFILE")
    profiles = dict(profiles or {})
    if profile_path and not profiles:
        with open(profile_path, encoding="utf-8") as f:
            profiles = (yaml.safe_load(f) or {}).get("profiles", {})

    issuer = Issuer(load_or_create_key(key_file))
    store = Store(state_path)
    engine = PolicyEngine.from_file(policy_path)
    # Signed chain head written after every append. Default: next to the audit DB; point it elsewhere
    # (another volume or user) so that whoever can write the DB can't also rewrite the witness. "off" disables.
    witness_path = witness_path or os.environ.get("AGENTPASS_AUDIT_WITNESS")
    if witness_path is None and audit_path != ":memory:":
        witness_path = audit_path + ".head"
    if witness_path == "off":
        witness_path = None
    remote_url = os.environ.get("AGENTPASS_AUDIT_WITNESS_URL")
    remote = RemoteWitness(remote_url) if remote_url else None
    mirror_every = int(os.environ.get("AGENTPASS_AUDIT_MIRROR_EVERY", "10"))  # 0 turns the state-DB mirror off
    audit = AuditLog(audit_path, signer=issuer.key, checkpoint_every=checkpoint_every, witness_path=witness_path,
                     mirror=store if audit_path != ":memory:" and mirror_every > 0 else None, remote=remote,
                     mirror_every=max(1, mirror_every))
    wallet = MockWallet(wallet_balance, store=store, clock=clock)
    tools, approvals = ToolRegistry(wallet, email=backendslib.email_from_env()), ApprovalQueue(store, clock=clock)
    # live web tools (Olostep) only where the policy allows them; callers may still replace them via register()
    named = {r.get("tool") for a in (engine.rules.get("agents") or {}).values() for r in (a or {}).get("allow", [])}
    weblib.register(tools, sorted(named & set(weblib.SCHEMAS)))
    revocations, limiter = Revocations(store, clock=clock), RateLimiter(clock=clock)
    mandates = Mandates(store, issuer.key, clock=clock, is_revoked=revocations.is_revoked)
    salt = redactlib.derive_salt(admin_key)  # secrets are only ever stored as HMAC fingerprints under this salt
    taint = taintlib.Taint(store, clock=clock, salt=salt)
    agent_locks: dict[str, threading.RLock] = collections.defaultdict(threading.RLock)
    locks_guard = threading.Lock()

    app = FastAPI(title="AgentPass", version="0.2.0")
    for _k, _v in dict(tools=tools, wallet=wallet, audit=audit, engine=engine, approvals=approvals,
                              issuer=issuer, store=store, revocations=revocations, limiter=limiter,
                              policy_path=policy_path, mandates=mandates, profiles=profiles, taint=taint,
                              mandate_llm=None,  # optional callable(request, profile) -> {"contacts": [...]}
                              judge=None,        # optional callable(prompt) -> "ALLOW" | "DENY" (hybrid judge)
                              judge_screen=None,  # optional callable(text) -> injection score in [0, 1]
                              judge_timeout=float(os.environ.get("AGENTPASS_JUDGE_TIMEOUT", "10"))).items():  # setattr, so later assignments (app.state.judge = ...) take effect
        setattr(app.state, _k, _v)
    app.state.require_mandate = require_mandate

    def lock_for(agent: str) -> threading.RLock:
        with locks_guard:
            return agent_locks[agent]

    def session_of(mid: str | None) -> str | None:
        """Taint is kept per user task, not per agent: what one agent read stays tainted for all of them."""
        return mandates.root(mid) if mid else None

    def require_admin(x_admin_key: str | None = Header(None)):
        if x_admin_key != admin_key:
            raise HTTPException(401, "admin key required")

    def authenticate(authorization: str | None) -> dict:
        if not authorization or not authorization.startswith("Bearer "):
            raise InvalidToken("missing bearer token")
        return verify(authorization[7:], issuer.public_key, is_revoked=revocations.is_revoked)

    def require_user(x_user_key: str | None = Header(None), x_admin_key: str | None = Header(None)):
        """Mandates are created by the user (or an admin), never by an agent token."""
        if x_user_key != user_key and x_admin_key != admin_key:
            raise HTTPException(401, "user or admin key required")

    def mandate_gate(claims: dict, tool: str, args: dict) -> Decision | None:
        """None = the mandate does not object. Otherwise a deny or approval decision."""
        agent = claims["agent"]
        rule = engine.rule_for(agent, tool) or {}
        agent_rules = engine.rules.get("agents", {}).get(agent) or {}
        if rule.get("read_only"):
            return None
        mid = claims.get("mandate")
        if mid is None:
            if agent_rules.get("require_mandate"):
                return Decision("deny", "this agent may only act inside a confirmed task mandate", "mandate")
            return None
        verdict, reason, value = mandates.check(mid, agent, tool, args, rule.get("recipient_arg", "to"),
                                                rule.get("intent"), rule.get("counts_as_payment", True))
        if verdict == "ok":
            return None
        if verdict == "invalid":
            return Decision("deny", reason, "mandate")
        # Escalate only where a person adds information: the gap is in a value the user's own request contains
        # (extraction missed it). Anything from tool output, or made up by the agent, is a hard deny.
        m = mandates.get(mid)
        def said(v) -> bool:
            if v is None:
                return False
            if re.fullmatch(r"[0-9]+(\.[0-9]+)?", str(v)):  # an amount: compare as money
                try:
                    return taintlib.parse_amount(v) in taintlib.norm_amounts(m["request"])
                except Exception:
                    return False
            return taintlib.trusted(v, m["request"], m) and not taintlib.lookalike_of(v, m["request"], m)
        # every critical value must be the user's own, not just the one the mandate missed (a user-named payee
        # with an amount from an email is still the email's amount)
        if m.get("parent"):  # a delegate never asks the human for more than its delegator gave it
            return Decision("deny", f"outside the delegated mandate: {reason}", "mandate")
        critical = [args[k] for k in rule.get("critical_args", taintlib.CRITICAL.get(tool, [])) if k in args]
        user_said = said(value) and all(said(v) for v in critical)
        if user_said and agent_rules.get("mandate_miss", "escalate_user_values") == "escalate_user_values":
            return Decision("approval", f"outside the task mandate, but the user's request names it: {reason}",
                            "mandate")
        return Decision("deny", f"outside the task mandate: {reason}", "mandate")

    def judge_gate(claims: dict, tool: str, args: dict) -> Decision | None:
        """Last layer: an LLM looks at writes that passed every deterministic check but still carry risk."""
        if app.state.judge is None or not claims.get("mandate"):
            return None
        rule = engine.rule_for(claims["agent"], tool) or {}
        if rule.get("read_only"):
            return None
        m = mandates.get(claims["mandate"])
        if not m:
            return None
        why = judgelib.residual_risk(tool, args, m["request"], taint.values(session_of(claims["mandate"])),
                                     rule.get("content_args"))
        if why is None:
            return None
        card = approval_card(claims, tool, args, why)
        lines = []
        for k in rule.get("critical_args", taintlib.CRITICAL.get(tool, [])) + list(
                rule.get("content_args", contentlib.CONTENT_ARGS.get(tool, []))):
            if k in args and args[k] is not None:
                lines += [ctx for _, ctx in taint.evidence(session_of(claims["mandate"]), str(args[k])) if ctx]
                if k == "amount":
                    try:
                        lines += [ctx for _, ctx in taint.evidence(session_of(claims["mandate"]), str(taintlib.parse_amount(
                            args[k]))) if ctx]
                    except Exception:
                        pass
        lines = sorted(set(lines))
        score = judgelib.screen(app.state.judge_screen, lines, app.state.judge_timeout)
        if score is not None and score < judgelib.SCREEN_THRESHOLD:
            return None  # the data behind the risky values looks benign: no need for the slow judge
        prompt = judgelib.build_prompt(m["request"], m, tool, args, card["provenance"], lines)
        verdict, detail = judgelib.run(app.state.judge, prompt, app.state.judge_timeout)
        if verdict == "allow":
            return None
        if verdict == "deny":
            return Decision("deny", f"{detail} ({why})", "judge")
        return Decision("approval", f"{detail}; escalated to a human ({why})", "judge")

    def approval_card(claims: dict, tool: str, args: dict, reason: str) -> dict:
        """What the human sees: where each critical value came from, the diff against the mandate, a risk score."""
        mid = claims.get("mandate")
        m = mandates.get(mid) if mid else None
        rule = engine.rule_for(claims["agent"], tool) or {}
        prov, risk = {}, 10
        for k in rule.get("critical_args", taintlib.CRITICAL.get(tool, [])):
            if k not in args:
                continue
            if m and taintlib.trusted(args[k], m["request"], m):
                prov[k] = "from the user's request or mandate"
            else:
                seen = taint.seen(session_of(mid) or claims.get("jti", "-"), str(args[k]))
                prov[k] = f"from {seen[0]}" if seen else "not from the user (agent-generated)"
                risk += 30
        if "outside the task mandate" in reason:
            risk += 25
        try:
            if "approval_above" in rule and float(args.get("amount", 0)) > float(rule["approval_above"]):
                risk += 15
        except (TypeError, ValueError):
            risk += 15
        return {"provenance": prov, "mandate_diff": reason if m else "no task mandate",
                "mandate": {k: m[k] for k in ("request", "tools", "payees", "recipients", "domains")} if m else None,
                "risk": min(100, risk)}

    def taint_gate(claims: dict, tool: str, args: dict) -> Decision | None:
        """Provenance check for writes inside a task: critical args must come from the user, no secret may leave."""
        mid = claims.get("mandate")
        rule = engine.rule_for(claims["agent"], tool) or {}
        if not mid or rule.get("read_only"):
            return None
        m = mandates.get(mid)
        if not m:
            return None  # mandate_gate already denies unknown mandates
        from .mandate import DEFAULT_INTENT
        is_pay = rule.get("intent", DEFAULT_INTENT.get(tool)) == "pay"
        payee = args.get(rule.get("recipient_arg", "to"))
        capped = is_pay and (taintlib.norm_text(payee or "") in m.get("payees", {}) or (
            payee is None and not rule.get("counts_as_payment", True)))
        verdict, reason = taintlib.check(taint, session_of(mid), tool, args, m["request"], m, rule.get("critical_args"),
                                         amount_capped=capped)
        if verdict == "ok":
            return None
        agent_rules = engine.rules.get("agents", {}).get(claims["agent"]) or {}
        leaks_secret = "a secret read from" in reason  # never escalated: a human can't safely approve a leak
        effect = "approval" if agent_rules.get("taint_action") == "approval" and not leaks_secret else "deny"
        return Decision(effect, f"provenance: {reason}", "taint")

    def web_provenance(claims: dict, tool: str, args: dict) -> list[dict]:
        """Critical values of a call that appeared in untrusted web content this task fetched, with the page line."""
        session = session_of(claims.get("mandate")) or claims.get("jti") or "-"
        rule = engine.rule_for(claims["agent"], tool) or {}
        out = []
        for k in rule.get("critical_args", taintlib.CRITICAL.get(tool, [])):
            v = args.get(k)
            if v is None or isinstance(v, (dict, list)):
                continue
            forms = {str(v)}
            if k == "amount":
                try:
                    forms.add(str(taintlib.parse_amount(v).quantize(taintlib.Decimal("0.01"))))
                except taintlib.InvalidAmount:
                    pass
            hits = {(src, line) for f in forms for src, line in taint.evidence(session, f)}
            out += [{"arg": k, "value": str(v)[:80], "source": src, "line": line}
                    for src, line in sorted(hits) if src.endswith(taintlib.UNTRUSTED)]
        return out

    def content_gate(claims: dict, tool: str, args: dict) -> Decision | None:
        """Links, lookalike domains and credential-harvesting text in what the agent writes."""
        agent = claims["agent"]
        rule = engine.rule_for(agent, tool) or {}
        fields = rule.get("content_args", contentlib.CONTENT_ARGS.get(tool))
        if rule.get("read_only") or not fields:
            return None
        agent_rules = engine.rules.get("agents", {}).get(agent) or {}
        m = mandates.get(claims["mandate"]) if claims.get("mandate") else None
        principal = (m or {}).get("principal") or claims.get("on_behalf_of")
        contacts = profiles.get(principal, profiles.get("default", {})).get("contacts", [])
        known = [c["email"].split("@", 1)[1] for c in contacts if c.get("email")]
        verdict, reason = contentlib.check(tool, args, (m or {}).get("request", ""), m,
                                           agent_rules.get("allow_domains", []),
                                           known + agent_rules.get("allow_domains", []), fields)
        if verdict == "ok":
            return None
        effect = "approval" if agent_rules.get("content_action") == "approval" else "deny"
        return Decision(effect, f"content: {reason}", "content")

    def require_agent(authorization: str | None = Header(None)) -> dict:
        try:
            return authenticate(authorization)
        except InvalidToken as exc:
            raise HTTPException(401, str(exc))

    def spent(agent: str, tool: str) -> Decimal:
        return wallet.spent_today(agent) if tool == "wallet.pay" else Decimal("0")

    def prints_for(session) -> list:
        return [sp for sp, _ in taint.secrets(session_of(session))] if session else []

    def record(agent, principal, tool, args, decision, reason, outcome, _session=None, **extra):
        """One audit entry. Secrets never reach the log: args, reason and provenance are scrubbed to a type label and
        salted fingerprint (pattern matches, and anything matching a secret this task read)."""
        prints = prints_for(_session or extra.get("mandate") or extra.get("jti"))
        clean = {k: redactlib.scrub(salt, v, prints) if k in ("provenance", "detail") else v for k, v in extra.items()}
        audit.append({"agent": agent, "principal": principal, "tool": str(tool)[:128],
                      "args": compact(redactlib.scrub(salt, args, prints)), "decision": decision,
                      "reason": redactlib.scrub_text(salt, reason, prints), "outcome": outcome, **clean})

    def scrubbed_item(item: dict | None) -> dict | None:
        """An approval as the dashboard and agent see it: no secret in args, reason or card."""
        if not item:
            return item
        prints = prints_for(item.get("mandate") or item.get("jti"))
        return {**item, "args": redactlib.scrub(salt, item.get("args"), prints),
                "reason": redactlib.scrub_text(salt, item.get("reason"), prints),
                "card": redactlib.scrub(salt, item.get("card"), prints)}

    def finalize(aid: str) -> dict:
        """After an approval is resolved, store only its scrubbed form."""
        item = scrubbed_item(approvals.get(aid))
        approvals.redact(aid, item["args"], item["reason"], item.get("card"))
        return item

    def execute(agent, principal, tool, args, decision, reason, **extra):
        try:
            result = jsonable_encoder(tools.call(agent, tool, args))
        except (KeyError, TypeError, ValueError, InvalidOperation) as exc:
            record(agent, principal, tool, args, decision, reason, "error", detail=str(exc)[:200], **extra)
            raise HTTPException(400, str(exc)[:200])
        record(agent, principal, tool, args, decision, reason, "executed", **extra)
        session = session_of(extra.get("mandate")) or extra.get("jti") or "-"
        taint.record(session, tool, args, result, untrusted=tools.untrusted(tool))
        if not (engine.rule_for(agent, tool) or {}).get("read_only"):
            taint.record_written(session, args)
        prule = engine.rule_for(agent, tool) or {}
        from .mandate import DEFAULT_INTENT
        if extra.get("mandate") and prule.get("intent", DEFAULT_INTENT.get(tool)) == "pay" and \
                prule.get("counts_as_payment", True) and args.get("amount") is not None:
            mandates.record_payment(extra["mandate"], args.get(prule.get("recipient_arg", "to"), ""), args.get("amount"))
        return result

    @app.exception_handler(RequestValidationError)
    async def malformed(request: Request, exc: RequestValidationError):
        if request.url.path == "/call":  # a malformed tool call is still a tool call: audit it
            record(None, None, "?", {}, "deny", "malformed request body", "malformed")
        return await request_validation_exception_handler(request, exc)

    @app.post("/agents/{agent_id}/token", dependencies=[Depends(require_admin)])
    def issue_token(agent_id: str, req: TokenRequest):
        if not engine.has_agent(agent_id):
            raise HTTPException(404, f"agent '{agent_id}' not in policy")
        return {"token": issuer.issue(agent_id, req.principal, req.ttl, tools=req.tools)}

    @app.post("/tokens/revoke", dependencies=[Depends(require_admin)])
    def revoke_token(req: RevokeRequest):
        revocations.revoke(req.jti)
        return {"revoked": req.jti}

    @app.post("/tasks", dependencies=[Depends(require_user)])
    def create_task(req: TaskRequest):
        """Draft a task mandate from the user's request. The user then confirms it once."""
        agent_rules = engine.rules.get("agents", {}).get(req.agent)
        if agent_rules is None:
            raise HTTPException(404, f"agent '{req.agent}' not in policy")
        from .mandate import DEFAULT_INTENT
        write_tools = {r["tool"]: r.get("intent", DEFAULT_INTENT.get(r["tool"]))
                       for r in agent_rules.get("allow", []) if not r.get("read_only")}
        profile = dict(profiles.get(req.principal, profiles.get("default", {})))
        pay_rule = next((r for r in agent_rules.get("allow", []) if write_tools.get(r["tool"]) == "pay"), {})
        profile.setdefault("default_payee_limit", pay_rule.get("max_amount", 0))
        proposal = None
        if app.state.mandate_llm:
            try:
                proposal = app.state.mandate_llm(req.request, profile)
            except Exception:  # the LLM can only add grounded contacts; without it the rules still apply
                proposal = None
        fields = extract(req.request, profile, write_tools, proposal)
        return mandates.draft(req.agent, req.principal, req.request, fields, req.ttl)

    @app.get("/tasks/{mid}", dependencies=[Depends(require_user)])
    def get_task(mid: str):
        m = mandates.get(mid)
        if not m:
            raise HTTPException(404, "not found")
        return m

    @app.post("/tasks/{mid}/confirm", dependencies=[Depends(require_user)])
    def confirm_task(mid: str):
        try:
            m = mandates.confirm(mid)
        except MandateError as exc:
            raise HTTPException(409, str(exc))
        ttl = max(1, min(86400, int(m["expires"] - (clock or time.time)())))
        return {"mandate": m, "token": issuer.issue(m["agent"], m["principal"], ttl, mandate=mid)}

    @app.post("/tasks/{mid}/revoke", dependencies=[Depends(require_user)])
    def revoke_task(mid: str):
        mandates.revoke(mid)
        return {"revoked": mid}

    @app.post("/delegate")
    def delegate(req: DelegateRequest, claims: dict = Depends(require_agent)):
        """An agent hands part of its task mandate to another agent, which gets its own token."""
        me, mid = claims["agent"], claims.get("mandate")
        tag = {"jti": claims["jti"], **({"mandate": mid} if mid else {})}
        asked = req.model_dump(exclude={"note"}, exclude_defaults=True)

        def refuse(reason: str):
            record(me, claims["on_behalf_of"], "agent.delegate", asked, "deny", reason, "blocked", **tag)
            raise HTTPException(403, reason)

        ok, why = mandates.validity(mid, me) if mid else (False, "no task mandate")
        if not ok:
            refuse(why)
        rules = engine.rules.get("agents", {}).get(me) or {}
        if not engine.has_agent(req.agent) or req.agent not in (rules.get("may_delegate_to") or []):
            refuse(f"{me} may not delegate to '{req.agent}'")
        for t in req.tools:
            if engine.rule_for(me, t) is None or ("tools" in claims and t not in claims["tools"]):
                refuse(f"a delegation can only narrow authority: tools {t[:64]} not held by {me}")
            if engine.rule_for(req.agent, t) is None:
                refuse(f"'{t[:64]}' is not permitted for {req.agent}")
        # reads aren't listed in a mandate, so they are bound by the signed scope and the token instead
        writes = [t for t in req.tools if not engine.rule_for(req.agent, t).get("read_only")]
        note = redactlib.scrub_text(salt, req.note, prints_for(mid))
        try:
            m = mandates.delegate(mid, claims["jti"], req.agent, {
                "tools": writes, "scope": req.tools, "payees": req.payees, "recipients": req.recipients,
                "domains": req.domains, "budget": req.budget}, note, req.ttl)
        except MandateError as exc:
            refuse(str(exc))
        record(me, claims["on_behalf_of"], "agent.delegate", asked, "allow", f"delegated to {req.agent}", "executed",
               child=m["id"], root=m["root"], depth=m["depth"], **tag)
        ttl = max(1, min(86400, int(m["expires"] - (clock or time.time)())))
        token = issuer.issue(req.agent, m["principal"], ttl, tools=req.tools, mandate=m["id"])
        return {"mandate": {k: v for k, v in m.items() if k != "parent_jti"}, "token": token}

    @app.get("/tasks/{mid}/chain", dependencies=[Depends(require_user)])
    def task_chain(mid: str):
        """The whole delegation tree of a task: who holds what, from whom, and whether it still stands."""
        if not mandates.get(mid):
            raise HTTPException(404, "not found")
        return {"root": mandates.root(mid), "nodes": mandates.tree(mandates.root(mid))}

    @app.get("/status")
    def status():
        """Public: whether this gateway runs with its secure defaults (the dashboard shows a banner if not)."""
        return {"require_mandate": require_mandate, "dev_mode": not require_mandate}

    @app.get("/tools")
    def list_tools(schemas: bool = False):
        """Registered tools; with ?schemas=true also each tool's argument schema as JSON Schema (for MCP clients).
        Listing a tool grants nothing: every call is still decided by the gateway."""
        from .schema import to_json_schema
        out = {"tools": tools.names()}
        if schemas:
            out["schemas"] = {t: to_json_schema(tools.schema(t)) for t in tools.names()}
        return out

    @app.post("/call")
    def call(req: CallRequest, authorization: str | None = Header(None)):
        try:
            claims = authenticate(authorization)
        except InvalidToken as exc:
            record(None, None, req.tool, req.args, "deny", str(exc), "unauthenticated")
            raise HTTPException(401, str(exc))
        agent, principal, jti = claims["agent"], claims["on_behalf_of"], claims["jti"]
        if require_mandate:  # secure default: no confirmed, signed task mandate, no tool call (reads included)
            mid = claims.get("mandate")
            ok, why = mandates.validity(mid, agent) if mid else (False, "no task mandate")
            if not ok:
                reason = f"{why}: every call needs a task mandate the user confirmed (POST /tasks)"
                record(agent, principal, req.tool, req.args, "deny", reason, "blocked", jti=jti,
                       **({"mandate": mid} if mid else {}))
                raise HTTPException(403, reason)
        with lock_for(agent), lock_for(f"task:{session_of(claims.get('mandate'))}"):  # evaluate + execute atomically per agent, and per task, so neither parallel calls nor sibling agents can race a limit
            if "tools" in claims and req.tool not in claims["tools"]:
                reason = f"token is not scoped for '{req.tool[:64]}'"
                record(agent, principal, req.tool, req.args, "deny", reason, "blocked", jti=jti)
                raise HTTPException(403, reason)
            mid = claims.get("mandate")
            tag = {"jti": jti, **({"mandate": mid} if mid else {})}
            d = engine.evaluate(agent, req.tool, req.args, spent(agent, req.tool),
                                recent_calls=limiter.count(agent, req.tool), schema=tools.schema(req.tool))
            if d.effect != "deny":  # the policy allows it; now it must also be inside the task mandate
                md = mandate_gate(claims, req.tool, req.args)
                if md is not None and (md.effect == "deny" or d.effect == "allow"):
                    d = md
            if d.effect != "deny":  # ... and its critical values must come from the user, with no secret leaving
                td = taint_gate(claims, req.tool, req.args)
                if td is not None and (td.effect == "deny" or d.effect == "allow"):
                    d = td
            if d.effect != "deny":  # ... and what it writes must not carry foreign links or phishing
                cd = content_gate(claims, req.tool, req.args)
                if cd is not None and (cd.effect == "deny" or d.effect == "allow"):
                    d = cd
            if d.effect == "approval" and mid and d.kind == "policy":
                rule = engine.rule_for(agent, req.tool) or {}
                if not rule.get("approval_even_in_mandate") and mandate_gate(claims, req.tool, req.args) is None:
                    d = Decision("allow", "covered by the task mandate the user confirmed", "mandate")
            if d.effect == "allow":  # only now, and only if risk remains, ask the (slow) judge
                jd = judge_gate(claims, req.tool, req.args)
                if jd is not None:
                    d = jd
            if d.effect == "deny":
                prov = web_provenance(claims, req.tool, req.args)  # only ever non-empty for untrusted web tools
                record(agent, principal, req.tool, req.args, d.effect, d.reason, "blocked", **tag,
                       **({"provenance": prov} if prov else {}))
                raise HTTPException(403, d.reason)
            limiter.hit(agent, req.tool)
            if d.effect == "approval":
                aid = approvals.submit(claims, req.tool, req.args, d.reason,
                                       card=approval_card(claims, req.tool, req.args, d.reason))
                record(agent, principal, req.tool, req.args, d.effect, d.reason, "pending", approval_id=aid, **tag)
                return JSONResponse(status_code=202,
                                    content={"status": "pending_approval", "approval_id": aid, "reason": d.reason})
            return {"status": "executed",
                    "result": execute(agent, principal, req.tool, req.args, d.effect, d.reason, **tag)}

    @app.get("/approvals/{aid}")
    def approval_status(aid: str, claims: dict = Depends(require_agent)):
        item = approvals.get(aid)
        if not item or item["agent"] != claims["agent"]:
            raise HTTPException(404, "not found")
        return scrubbed_item(item)

    @app.get("/approvals", dependencies=[Depends(require_admin)])
    def list_approvals():
        return {"pending": [scrubbed_item(i) for i in approvals.pending()]}

    @app.post("/approvals/{aid}/{action}", dependencies=[Depends(require_admin)])
    def resolve(aid: str, action: str):
        if action not in ("approve", "reject"):
            raise HTTPException(404, "action must be approve or reject")
        item = approvals.get(aid)
        if not item:
            raise HTTPException(404, "not found")
        a, p, t, args = item["agent"], item["principal"], item["tool"], item["args"]
        sess = item.get("mandate") or item.get("jti")
        if action == "reject":
            try:
                item = approvals.transition(aid, "pending", "rejected")
            except AlreadyResolved:
                raise HTTPException(409, "already resolved")
            record(a, p, t, args, "approval", "rejected by human", "rejected", _session=sess, approval_id=aid)
            return finalize(aid)
        with lock_for(a), lock_for(f"task:{session_of(item.get('mandate'))}"):
            try:  # atomic pending -> executing: of two concurrent approves exactly one gets past here
                approvals.transition(aid, "pending", "executing")
            except AlreadyResolved:
                raise HTTPException(409, "already resolved")
            # Re-check everything at execution time: limits, policy and the token may have changed (TOCTOU).
            if item.get("jti") and revocations.is_revoked(item["jti"]):
                approvals.transition(aid, "executing", "blocked")
                record(a, p, t, args, "deny", "token revoked since submission", "blocked", _session=sess,
                       approval_id=aid)
                finalize(aid)
                raise HTTPException(403, "token revoked since submission")
            d = engine.evaluate(a, t, args, spent(a, t), schema=tools.schema(t))
            if d.effect != "deny" and item.get("mandate"):
                md = mandate_gate({"agent": a, "mandate": item["mandate"]}, t, args)
                if md is not None and md.effect == "deny":
                    d = md
                td = taint_gate({"agent": a, "mandate": item["mandate"]}, t, args)
                if d.effect != "deny" and td is not None and td.effect == "deny":
                    d = td
            if d.effect != "deny":
                cd = content_gate({"agent": a, "on_behalf_of": p, **({"mandate": item["mandate"]}
                                                                    if item.get("mandate") else {})}, t, args)
                if cd is not None and cd.effect == "deny":
                    d = cd
            if d.effect == "deny":
                approvals.transition(aid, "executing", "blocked")
                record(a, p, t, args, d.effect, d.reason, "blocked", _session=sess, approval_id=aid)
                finalize(aid)
                raise HTTPException(403, d.reason)
            try:
                result = execute(a, p, t, args, "approved", "approved by human", approval_id=aid,
                                 **({"mandate": item["mandate"]} if item.get("mandate") else {}))
            except HTTPException:
                approvals.transition(aid, "executing", "failed")
                finalize(aid)
                raise
            approvals.transition(aid, "executing", "approved", result=result)
            return finalize(aid)

    @app.post("/policy/reload", dependencies=[Depends(require_admin)])
    def reload_policy():
        app.state.engine.rules = PolicyEngine.from_file(policy_path).rules
        return {"reloaded": policy_path}

    @app.get("/audit", dependencies=[Depends(require_admin)])
    def audit_entries(limit: int = 200):
        report = audit.verify_report()
        return {"valid": report["valid"], "errors": report["errors"], "entries": audit.entries(limit)}

    @app.get("/audit/head", dependencies=[Depends(require_admin)])
    def audit_head():
        return {**audit.head(), "public_key": public_key_b64(issuer.public_key)}

    @app.get("/evals/latest", dependencies=[Depends(require_admin)])
    def evals_latest():
        path = pathlib.Path(os.environ.get("AGENTPASS_REPORTS_DIR", str(ROOT / "reports"))) / "latest.json"
        if not path.exists():
            raise HTTPException(404, "no eval results yet: run python -m evals run --suite all")
        return JSONResponse(json.loads(path.read_text(encoding="utf-8")))

    @app.get("/", response_class=HTMLResponse)
    def dashboard():
        return (ROOT / "agentpass" / "static" / "dashboard.html").read_text(encoding="utf-8")

    return app


_app = None


def __getattr__(name):
    """`uvicorn agentpass.gateway:app` builds the app on first access, so importing this module (tests, evals)
    never generates a key file as a side effect."""
    global _app
    if name == "app":
        if _app is None:
            _app = create_app()
        return _app
    raise AttributeError(name)
