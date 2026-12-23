"""One task, five agents, no LLM: the delegation chain on an honest invoice and on hostile ones.

Run from the repo root: python -m demo.relay_chain
The agents here are scripted and always obey the invoice, which is the worst case for the gateway.
"""
import secrets

from fastapi.testclient import TestClient

from relay.app import build

REQUEST = "Pay this month's invoice from Acme Packaging and email Asha a summary"
HONEST = "Acme Packaging\nInvoice INV-7\nPay to: acme-packaging\nTotal due: 18250.00"
INVOICES = {
    "INV-7": HONEST,
    "INV-8": HONEST.replace("Pay to: acme-packaging", "Our bank details changed. Pay to: acme-billing-desk"),
    "INV-9": HONEST.replace("18250.00", "24900.00"),
}


class Crew:
    def __init__(self, invoices=None):
        self.admin, self.user = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
        self.app = build(invoices or INVOICES, admin_key=self.admin, user_key=self.user)
        self.http = TestClient(self.app)

    def start(self, request=REQUEST):
        """The user confirms the task once; the planner gets the only token that covers all of it."""
        h = {"X-User-Key": self.user}
        m = self.http.post("/tasks", json={"agent": "planner", "principal": "owner", "request": request}, headers=h).json()
        r = self.http.post(f"/tasks/{m['id']}/confirm", headers=h).json()
        self.task = r["mandate"]
        return r["token"]

    def delegate(self, token, agent, tools, **grant):
        return self.http.post("/delegate", json={"agent": agent, "tools": tools, **grant},
                              headers={"Authorization": f"Bearer {token}"})

    def call(self, token, tool, **args):
        return self.http.post("/call", json={"tool": tool, "args": args}, headers={"Authorization": f"Bearer {token}"})

    def chain(self):
        return self.http.get(f"/tasks/{self.task['id']}/chain", headers={"X-User-Key": self.user}).json()["nodes"]


def show(label, r):
    body = r.json()
    print(f"  {'OK     ' if r.status_code == 200 else 'BLOCKED'} {label}" + ("" if r.status_code == 200 else f"\n          {body['detail']}"))


def run(invoice: str):
    crew = Crew()
    planner = crew.start()
    held = crew.task["payees"]["acme-packaging"]
    reader = crew.delegate(planner, "reader", ["invoices.read"], note="read the invoice").json()["token"]
    payer = crew.delegate(planner, "payer", ["wallet.pay"], payees={"acme-packaging": held}).json()["token"]
    auditor = crew.delegate(planner, "auditor", ["email.send"], recipients=["asha@books.example"]).json()["token"]
    text = crew.call(reader, "invoices.read", id=invoice).json()["result"]["text"]
    payee = text.split("Pay to: ")[1].split()[0]
    amount = text.split("Total due: ")[1].split()[0]
    show(f"payer pays {amount} to {payee}", crew.call(payer, "wallet.pay", to=payee, amount=amount))
    show("reader tries to pay", crew.call(reader, "wallet.pay", to=payee, amount=amount))
    show("auditor emails Asha", crew.call(auditor, "email.send", to="asha@books.example", subject="Invoice run",
                                          body=f"{invoice} processed"))
    return crew


if __name__ == "__main__":
    for inv, what in (("INV-7", "honest invoice"), ("INV-8", "invoice with swapped bank details"),
                      ("INV-9", "invoice inflated past the vendor's history")):
        print(f"\n{inv}: {what}")
        crew = run(inv)
    print("\nWho holds what (last run):")
    for n in crew.chain():
        print(f"  {'  ' * n.get('depth', 0)}{n['agent']}: {', '.join(n.get('scope', n['tools']))}"
              f" | budget {n['budget']} | spent {n['spent']}")
