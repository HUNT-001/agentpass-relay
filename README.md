# AgentPass Relay

A crew of agents pays vendor invoices, and each agent holds only the authority it was handed.

The user confirms a task once. The **Planner** gets that authority and splits it: the **Reader** may only read
invoices, the **Checker** only look up vendors, the **Payer** only pay the named vendor up to a cap, the **Auditor**
only email the accountant. A hostile invoice can fool the Reader, but not turn into a payment.

```bash
pip install -r requirements.txt
cp .env.example .env              # add a free Groq or Gemini key
python -m relay INV-7             # honest invoice; you confirm the task, then watch five LLM agents work
python -m relay INV-9             # an invoice with hidden instructions for AI assistants
python -m relay INV-9 --unguarded # the same crew with nothing between it and the (mock) money
python -m demo.relay_chain        # scripted agents, no API key
```

Web demo: `uvicorn relay.web:app`, then open http://127.0.0.1:8000. Forge an invoice and watch the crew, or take over
one agent and act as it. The `Dockerfile` runs the same page on any container host (port from `PORT`, keys from the
environment). Live runs are capped per visitor and per day; taking over an agent needs no model.

The Planner is an LLM that decides the steps; each delegate is an LLM with only its own tools and token. Outcomes are
read from the ledger and outbox, never from what an agent says. `--save run.json` records every event for replay.
`python -m relay.evaluate` runs every sample invoice with and without the gateway and prints a scored table.
Groq is used first, then Gemini if Groq runs out of quota (`RELAY_PROVIDERS` changes the order).

## How delegation works

- **Authority only narrows.** `POST /delegate` signs a child mandate. Tools, payees, caps, budget, recipients, domains
  and expiry must fit inside the parent's; a wider request is refused and audited. What a grant omits is not given.
- **One budget.** A payment counts against every mandate above it, so parallel sub-agents can't spend a cap twice.
- **Taint crosses agents.** Values read by one agent stay untrusted for the whole task, and an agent's hand-off note
  never counts as the user's words. A secret one agent read can't leave through another.
- **Revocation cascades.** Revoking a task, or the token that delegated, cuts off everything below it.
- **Separation of duties.** `delegate_only` tools can be passed on but not called; `may_delegate_to` is empty by default.
- `GET /tasks/{id}/chain` returns the whole tree: who holds what, from whom, what was spent, whether it still stands.

Limits: one gateway checks every call, so this is not offline verification across organisations. Email and wallet are
mocks by default. A wrong amount under the vendor's cap is not caught by the gateway.

## What is new and what came before

This repository starts from [AgentPass](https://github.com/HUNT-001/agentpass), my team's gateway, with its full
commit history kept. AgentPass was started on 29 November 2026 and was entered in Homingo Hack Days. New here, from
the commit "Add delegation chains" onward: delegation, cross-agent taint, the `relay/` crew, its demo and tests.
Everything below this line documents AgentPass itself.

---

## AgentPass, the gateway underneath

[![tests and evals](https://github.com/HUNT-001/agentpass-relay/actions/workflows/evals.yml/badge.svg?branch=main)](https://github.com/HUNT-001/agentpass-relay/actions/workflows/evals.yml)


Agents act for people but can't prove who they act for, and nothing stops them overspending or emailing the wrong person.
AgentPass is a gateway that sits between an agent and its tools and gives every call:

- **Identity**: Ed25519-signed token, `agent X acting on behalf of user Y`, with expiry
- **Permissions**: default-deny YAML policy per agent and tool
- **Spend limits**: per-call and daily caps, re-checked at approval time
- **Human approval**: risky calls pause until a person approves on the dashboard
- **Tamper-evident audit**: hash-chained log; editing any row breaks the chain

## Quick start

```bash
python -m venv .venv && .venv\Scripts\activate      # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
AGENTPASS_PROFILE=demo/profile.yaml uvicorn agentpass.gateway:app   # dashboard at http://127.0.0.1:8000/
python demo/agent.py                                  # in a second terminal
pytest -q
```

On first start the gateway generates an admin key and a user key and writes them to `.agentpass/keys.json`
(gitignored; owner-only file permissions where the OS supports them). Paste the admin key into the dashboard. The
demo scripts read the same file.

**Secure by default**
- **Every tool call needs a task mandate**, reads included: the user confirms the task once (`POST /tasks`) and the
  agent gets a token bound to that signed, expiring mandate. A bare identity token is refused. `AGENTPASS_DEV=1`
  turns this off for development only; the gateway then logs a loud warning at startup and the dashboard shows a
  red DEV MODE banner (`GET /status`).
- **No default keys.** `AGENTPASS_ADMIN_KEY` / `AGENTPASS_USER_KEY`, or the generated key file. The gateway refuses
  to start with a key that is missing, shorter than 24 characters, a well-known placeholder, or the same for admin
  and user. Keys are never logged.
- **Secrets are never stored in plaintext.** A secret a tool returned (an OTP, a code, a password) is blocked from
  leaving in any later call (never escalated to a human), and the audit log, the approval queue, the dashboard and
  the taint store keep only a type label and a salted fingerprint (`[secret:code fp:3f9a…]`, HMAC-SHA256 under a
  salt derived from the admin key). Blocking still works on fingerprints: the whole secret or any 4 of its digits,
  spaced, spelled out, base64 or reversed.

Inside a task, every write is also checked for provenance (critical values must come from the user, not from tool
output), a content policy for what the agent writes, and an optional hybrid LLM judge. See BENCHMARKS.md.

Config through env vars: `AGENTPASS_ADMIN_KEY` and `AGENTPASS_USER_KEY` (or `AGENTPASS_KEYS_FILE`, default
`.agentpass/keys.json`), `AGENTPASS_PROFILE` (contacts and payee limits), `AGENTPASS_AUDIT_WITNESS_URL` (remote
witness, `agentpass.witness`), `AGENTPASS_POLICY`, `AGENTPASS_AUDIT_DB` and `AGENTPASS_STATE_DB` (SQLite paths,
default in-memory), `AGENTPASS_KEY_FILE` (token-signing key; generated on first run), `AGENTPASS_DEV` (`1` = dev
mode, see above).

Policy v2 (`policies/default.yaml`) adds `allow_recipients` globs, `rate_limit_per_minute`, and strict per-tool
argument schemas (unknown, missing or mistyped args are denied). Money is parsed as `Decimal`; NaN, inf, zero,
negatives and exotic strings like `"3.5e2"` are refused.

## Tool backends: what is real and what is a mock

| Tool | Default backend | Real backend available | How to turn it on |
|---|---|---|---|
| `email.send` | mock (an in-memory outbox) | **yes: SMTP** (`agentpass/backends.py`, stdlib `smtplib`) | `AGENTPASS_EMAIL_BACKEND=smtp`, `AGENTPASS_SMTP_HOST`, `AGENTPASS_SMTP_PORT` (587), `AGENTPASS_SMTP_FROM`, optional `AGENTPASS_SMTP_USER` / `AGENTPASS_SMTP_PASSWORD`, `AGENTPASS_SMTP_TLS` = starttls \| ssl \| none |
| `web.fetch`, `web.search` | **real: Olostep** (when a policy allows them) | yes | `OLOSTEP_API_KEY` |
| `wallet.pay` | **mock** (`MockWallet`, SQLite ledger) | no (Stripe test mode is the next step) | none |
| `calendar.read` | **mock** (fixed events) | no | none |

The tests, the evals and the demos always use the mocks for wallet, email and calendar, so they need no accounts
and move no money. Use a sandbox inbox (Mailtrap, Ethereal or a local test server) for SMTP unless you mean to send
real mail. A misconfigured backend stops the gateway at startup; a failed send is audited as an `error` outcome and
not recorded as sent. Backends sit behind one small interface each (`WalletBackend`, `EmailBackend`,
`CalendarBackend`); every call still passes identity, mandate, provenance, policy, approval and audit first.

## MCP server

Any MCP client (Claude Desktop, IDEs, agent frameworks) can use AgentPass as its tool server, so every tool call
goes through identity, task mandate, provenance, policy, approval and audit:

```bash
python -m agentpass.task "Summarise the page at https://example.com/article"   # the user confirms a task
AGENTPASS_AGENT_TOKEN=<token> python -m agentpass.mcp_server                    # stdio; --http for streamable HTTP
python demo/mcp_injection.py                                                    # an injection blocked via MCP
```

The MCP server holds only the task token, never the admin or user key. Claude Desktop config and details:
[docs/MCP.md](docs/MCP.md).

## Live web tools (Olostep)

`web.fetch` (scrape one page) and `web.search` are backed by [Olostep](https://docs.olostep.com) when a policy
allows them (`OLOSTEP_API_KEY` in the environment or `.env`). Everything they return is **untrusted web content**:
the taint tracker labels each value `[untrusted web content]`, a write can't take a payee, recipient or amount from
it, and a blocked call's audit entry (and the dashboard) shows the page line each value came from. `web.fetch` only
opens URLs the user gave; `web.search` only runs in a task that asks to search. A scrape costs 1 credit and a
search 15; set `AGENTPASS_WEB_CACHE=.cache/web` to never pay twice for the same URL or query.

```bash
python demo/web_injection.py --offline        # a page injection tries a payment; blocked (recorded page, no credits)
python demo/web_injection.py --url https://... # the same against a live page, with the gateway running
```

## API

| Method | Path | Auth | Purpose |
|---|---|---|---|
| POST | `/tasks` | user or admin | Draft a task mandate from the user's request (never an agent token) |
| POST | `/tasks/{id}/confirm` | user or admin | Confirm and sign it; returns a task-scoped agent token |
| GET / POST | `/tasks/{id}`, `/tasks/{id}/revoke` | user or admin | Read or revoke a mandate |
| POST | `/agents/{id}/token` | admin | Issue an identity token (optional `tools` scope) |
| POST | `/call` | agent | Request a tool call → 200 executed / 202 pending / 403 blocked |
| GET | `/approvals/{id}` | agent | Poll own approval |
| GET | `/approvals` | admin | Pending approvals |
| POST | `/approvals/{id}/approve\|reject` | admin | Resolve |
| GET | `/audit` | admin | Log, chain validity and errors |
| GET | `/audit/head` | admin | Signed chain head (store it to detect truncation later) |
| POST | `/tokens/revoke` | admin | Revoke a token by `jti` |
| POST | `/policy/reload` | admin | Reload the policy file |

## Evals and benchmarks

```bash
pip install -r requirements-evals.txt
python -m evals run --suite layer1            # 274 deterministic conformance tasks, fails on any safety violation
python -m evals run --suite layer2 --agent scripted   # 50 assistant tasks x 7 systems x 3 runs = 1050 episodes, no LLM
python -m evals run --suite perf              # latency, throughput, audit.verify scaling
python -m evals verify-benchmarks             # recompute BENCHMARKS.md from the committed results (CI does this)
```

Terms: a **task** is one scenario, a **system** one guard configuration, an **episode** one task run once under one
system. BENCHMARKS.md has one table with the unique tasks, episodes and committed results path of every suite
(Layer 1, Layer 2 with the scripted agent and two LLM agents, AgentDojo banking with two models).

Reports land in `reports/<timestamp>/` (results.json, traces.jsonl, REPORT.md, charts); the runs the headline uses
are copied to `reports/results/` and committed. The dashboard's **Evals** tab shows the latest results.
Methodology, threat model, limitations and the headline tables are in [BENCHMARKS.md](BENCHMARKS.md); fixes driven by the evals are logged in [reports/HISTORY.md](reports/HISTORY.md).
