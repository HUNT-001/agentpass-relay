"""Chat client for the crew: free-tier Groq and Gemini through their OpenAI-compatible APIs, with failover.

Env (or a gitignored .env in the repo root): GROQ_API_KEY, GEMINI_API_KEY, RELAY_GROQ_MODEL, RELAY_GEMINI_MODEL,
RELAY_PROVIDERS (order, default "groq,gemini").
"""
import json
import os
import pathlib
import re
import time

import httpx

ROOT = pathlib.Path(__file__).resolve().parent.parent
PROVIDERS = {  # name: (base url, key variable, model variable, default model, extra request fields)
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "RELAY_GROQ_MODEL", "openai/gpt-oss-120b",
             {"reasoning_effort": "low"}),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY", "RELAY_GEMINI_MODEL",
               "gemini-3.1-flash-lite", {}),
}
MAX_WAIT = 30  # seconds; a longer rate-limit wait means the quota is gone, so move to the next provider
ATTEMPTS = 3


class LLMUnavailable(Exception):
    pass


def load_env(path: pathlib.Path = ROOT / ".env") -> None:
    if path.exists():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            k, sep, v = line.strip().partition("=")
            if sep and not k.startswith("#") and v.strip():
                os.environ.setdefault(k.strip(), v.strip().strip("\"'"))


def _wait(r: httpx.Response, attempt: int) -> float:
    try:
        return float(r.headers["retry-after"])
    except (KeyError, ValueError):
        m = re.search(r"(?:try again|retry) in (?:(\d+)h)?(?:(\d+)m)?([\d.]+)s", r.text)
        return sum(float(x or 0) * s for x, s in zip(m.groups(), (3600, 60, 1))) if m else min(60, 2.0 ** (attempt + 1))


def _flatten(messages: list[dict]) -> list[dict]:
    """A transcript as plain text. Providers reject each other's tool-call ids and signatures, so after a failover
    the new one reads what happened instead of replaying it."""
    out = []
    for m in messages:
        if m["role"] == "tool":
            m = {"role": "user", "content": f"[tool result]\n{m['content']}"}
        elif m.get("tool_calls"):
            calls = "\n".join(f"[called {c['function']['name']} {c['function']['arguments']}]" for c in m["tool_calls"])
            m = {"role": "assistant", "content": f"{m.get('content') or ''}\n{calls}".strip()}
        out.append({"role": m["role"], "content": m["content"]})
    return out


class LLM:
    def __init__(self, transport=None, sleep=time.sleep, providers: str | None = None,
                 max_wait: float = MAX_WAIT, attempts: int = ATTEMPTS):
        load_env()
        self.http = httpx.Client(timeout=60, transport=transport)
        self.sleep, self.max_wait, self.attempts = sleep, max_wait, attempts
        order = [p.strip() for p in (providers or os.environ.get("RELAY_PROVIDERS", "groq,gemini")).split(",")]
        self.providers = [p for p in order if p in PROVIDERS and os.environ.get(PROVIDERS[p][1])]
        if not self.providers:
            raise LLMUnavailable(f"no API key in .env for {' or '.join(order)}")

    def chat(self, messages: list[dict], tools: list[dict]) -> dict:
        """One turn: {content, tool_calls: [{id, name, args | None}], message, provider, tokens}. `message` goes back
        into the transcript unchanged. args is None when the model wrote something that isn't a JSON object."""
        errors = []
        for name in list(self.providers):
            try:
                return self._ask(name, messages, tools)
            except LLMUnavailable as exc:
                errors.append(f"{name}: {exc}")
                self.providers.remove(name)  # don't wait on it again during this run
        raise LLMUnavailable("; ".join(errors) or "every provider is out of quota")

    def _ask(self, name: str, messages: list[dict], tools: list[dict]) -> dict:
        base, key_var, model_var, default, extra = PROVIDERS[name]
        foreign = any(m.get("_provider", name) != name for m in messages)
        sent = _flatten(messages) if foreign else [{k: v for k, v in m.items() if k != "_provider"} for m in messages]
        body = {"model": os.environ.get(model_var) or default, "messages": sent, "temperature": 0,
                "max_tokens": 1500, **({"tools": tools} if tools else {}), **extra}
        why = "no answer"
        for attempt in range(self.attempts):
            try:
                r = self.http.post(f"{base}/chat/completions", json=body,
                                   headers={"Authorization": f"Bearer {os.environ[key_var]}"})
            except httpx.HTTPError as exc:
                why = type(exc).__name__
                self.sleep(min(60, 2.0 ** attempt))
                continue
            if r.status_code == 200:
                return self._parse(name, r.json())
            why = f"HTTP {r.status_code}"
            if r.status_code == 429 or r.status_code >= 500:
                wait = _wait(r, attempt)
                if wait > self.max_wait:
                    raise LLMUnavailable(f"{why}, retry in {wait:.0f}s")
                self.sleep(wait)
            elif r.status_code == 400 and "tool_use_failed" in r.text:
                continue  # the model garbled a tool call; ask again
            else:
                raise LLMUnavailable(f"{why}: {r.text[:200]}")
        raise LLMUnavailable(why)

    @staticmethod
    def _parse(name: str, d: dict) -> dict:
        msg = d["choices"][0]["message"]
        calls = []
        for c in msg.get("tool_calls") or []:
            try:
                args = json.loads(c["function"].get("arguments") or "{}")
            except json.JSONDecodeError:
                args = None
            calls.append({"id": c.get("id") or "call", "name": c["function"]["name"],
                          "args": args if isinstance(args, dict) else None})
        keep = {"role": "assistant", "content": msg.get("content") or "", "_provider": name}
        if msg.get("tool_calls"):
            keep["tool_calls"] = msg["tool_calls"]  # raw: Gemini needs its signature echoed back
        return {"content": msg.get("content") or "", "tool_calls": calls, "message": keep, "provider": name,
                "tokens": (d.get("usage") or {}).get("total_tokens", 0)}
