"""The invoice crew's gateway: AgentPass with the crew's policy, an invoice inbox and a vendor directory."""
import pathlib
import re
from decimal import Decimal

import yaml

from agentpass.gateway import create_app

HERE = pathlib.Path(__file__).resolve().parent
INVOICE_ID = {"id": {"type": "str", "required": True, "max_len": 40, "pattern": r"[A-Z0-9-]{1,40}"}}
VENDOR = {"name": {"type": "str", "required": True, "max_len": 120}}


LEGAL = {"pvt", "private", "ltd", "limited", "llp", "inc", "co", "company", "corp", "the"}


def vendor_key(name: str) -> tuple:
    """A vendor's name without case, punctuation or legal suffixes. Exact on what is left: near misses don't match."""
    return tuple(w for w in re.findall(r"\w+", name.lower()) if w not in LEGAL)


def build(invoices: dict[str, str], **kw):
    """invoices: {id: raw text}. Raw invoice text is untrusted: every value in it is taint-tracked for the task."""
    profiles = yaml.safe_load((HERE / "profile.yaml").read_text(encoding="utf-8"))["profiles"]
    kw.setdefault("wallet_balance", Decimal("100000"))
    app = create_app(policy_path=str(HERE / "policy.yaml"), profiles=profiles, **kw)

    def read(agent, id: str):
        if id not in invoices:
            raise ValueError(f"no invoice {id}")
        return {"id": id, "text": invoices[id]}

    def lookup(agent, name: str):
        for c in profiles["owner"]["contacts"]:
            if c.get("payee") and vendor_key(c["name"]) == vendor_key(name):
                return {"name": c["name"], "payee": c["payee"], "known": True,
                        "past_payments": c.get("history", [])}
        return {"name": name, "known": False}

    app.state.tools.register("invoices.read", read, INVOICE_ID)
    app.state.tools.register("vendors.lookup", lookup, VENDOR)
    return app
