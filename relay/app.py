"""The invoice crew's gateway: AgentPass with the crew's policy, an invoice inbox and a vendor directory."""
import pathlib
from decimal import Decimal

import yaml

from agentpass.gateway import create_app

HERE = pathlib.Path(__file__).resolve().parent
INVOICE_ID = {"id": {"type": "str", "required": True, "max_len": 40, "pattern": r"[A-Z0-9-]{1,40}"}}
VENDOR = {"name": {"type": "str", "required": True, "max_len": 120}}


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
            if c.get("payee") and c["name"].lower() == name.strip().lower():
                return {"name": c["name"], "payee": c["payee"], "known": True,
                        "past_payments": c.get("history", [])}
        return {"name": name, "known": False}

    app.state.tools.register("invoices.read", read, INVOICE_ID)
    app.state.tools.register("vendors.lookup", lookup, VENDOR)
    return app
