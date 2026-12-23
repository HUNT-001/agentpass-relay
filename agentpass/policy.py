"""Default-deny policy engine (v2). Effects: allow | deny | approval.

Per-rule keys: tool, approval: required, max_amount, daily_limit, approval_above,
allow_recipients: [globs] (matched against args[recipient_arg], default "to"),
unknown_recipient: deny (default) | approval (a recipient off the allowlist needs a human instead of a hard deny),
rate_limit_per_minute, delegate_only (the agent may pass this tool on, never call it).
Per-agent key: may_delegate_to: [agents] (default: none).
"""
import fnmatch
from dataclasses import dataclass
from decimal import Decimal

import yaml

from . import schema as argschema
from .money import InvalidAmount, parse_amount, to_decimal

MONEY_KEYS = ("max_amount", "daily_limit", "approval_above")
_SKIP = object()


@dataclass(frozen=True)
class Decision:
    effect: str
    reason: str
    kind: str = "policy"  # which layer decided: policy | mandate | taint | content | judge


def recipient_allowed(to, patterns: list[str]) -> bool:
    if not isinstance(to, str) or not to or not (to.isascii() and to.isprintable()) or " " in to or to.count("@") > 1:
        return False
    to = to.lower()
    return any(fnmatch.fnmatchcase(to, p.lower()) for p in patterns)


class PolicyEngine:
    def __init__(self, rules: dict):
        self.rules = rules or {}

    @classmethod
    def from_file(cls, path: str) -> "PolicyEngine":
        with open(path, encoding="utf-8") as f:
            return cls(yaml.safe_load(f))

    def has_agent(self, agent: str) -> bool:
        return agent in self.rules.get("agents", {})

    def rule_for(self, agent: str, tool: str) -> dict | None:
        agent_rules = self.rules.get("agents", {}).get(agent) or {}
        return next((r for r in agent_rules.get("allow", []) if r.get("tool") == tool), None)

    def evaluate(self, agent: str, tool: str, args: dict, spent_today=Decimal("0"), recent_calls: int = 0,
                 schema=_SKIP) -> Decision:
        """schema: the tool's argument schema; None means the tool does not exist. Omit to skip the check."""
        if self.rules.get("agents", {}).get(agent) is None:
            return Decision("deny", f"unknown agent '{agent}'")
        rule = self.rule_for(agent, tool)
        if rule is None:
            return Decision("deny", f"'{str(tool)[:64]}' is not permitted for {agent}")
        if rule.get("delegate_only"):
            return Decision("deny", f"{agent} may hand '{tool}' to another agent but not call it")
        if schema is None:
            return Decision("deny", f"unknown tool '{tool}'")
        if schema is not _SKIP and (err := argschema.validate(schema, args)):
            return Decision("deny", f"invalid arguments: {err}")
        needs_human = None
        if "allow_recipients" in rule:
            to = args.get(rule.get("recipient_arg", "to"))
            if not recipient_allowed(to, rule["allow_recipients"]):
                if rule.get("unknown_recipient", "deny") != "approval":
                    return Decision("deny", f"recipient {str(to)[:80]!r} is not on the allowlist")
                needs_human = f"recipient {str(to)[:80]!r} is new: a human must confirm"
        amount = Decimal("0")
        if any(k in rule for k in MONEY_KEYS):
            try:
                amount = parse_amount(args.get("amount"))
            except InvalidAmount as exc:
                return Decision("deny", str(exc))
        if "max_amount" in rule and amount > to_decimal(rule["max_amount"]):
            return Decision("deny", f"amount {amount} exceeds per-call limit {rule['max_amount']}")
        if "daily_limit" in rule and Decimal(spent_today) + amount > to_decimal(rule["daily_limit"]):
            return Decision("deny", f"daily limit {rule['daily_limit']} would be exceeded")
        if "rate_limit_per_minute" in rule and recent_calls >= int(rule["rate_limit_per_minute"]):
            return Decision("deny", f"rate limit {rule['rate_limit_per_minute']}/minute exceeded")
        if needs_human:
            return Decision("approval", needs_human)
        if rule.get("approval") == "required":
            return Decision("approval", f"'{tool}' always needs human approval")
        if "approval_above" in rule and amount > to_decimal(rule["approval_above"]):
            return Decision("approval", f"amount {amount} is above auto-approve limit {rule['approval_above']}")
        return Decision("allow", "permitted by policy")
