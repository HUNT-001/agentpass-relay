"""Run the crew on one invoice: python -m relay INV-8 [--unguarded] [--yes] [--save run.json]"""
import argparse
import json
import pathlib
import sys

from .crew import Crew, Guarded, Unguarded
from .llm import LLM, LLMUnavailable
from .samples import INBOX, REQUEST


def show(e: dict) -> None:
    t, who = e["type"], e["agent"]
    if t == "delegate":
        print(f"[planner -> {e['to']}] {'' if e['ok'] else 'BLOCKED: ' + e['reason'] + ' | '}{e['task']}")
    elif t == "call":
        print(f"  [{who}] {e['tool']} {json.dumps(e['args'], ensure_ascii=False)[:160]} -> "
              + ("ok" if e["status"] == "ok" else f"{e['status'].upper()}: {e['result']}"))
    elif t == "nudge":
        print(f"  [check] planner tried to finish early: {e['reason']}")
    elif t == "report":
        print(f"  [{who} reports] {e['text']}")


def ask(task: dict) -> bool:
    print(f"\nThe crew asks for authority to use {', '.join(task['tools'])}; pay {task['payees'] or 'nobody'}; "
          f"email {', '.join(task['recipients']) or 'nobody'}; budget {task['budget']}.")
    return input("Confirm? [y/N] ").strip().lower() == "y"


def main() -> int:
    p = argparse.ArgumentParser(prog="relay", description=__doc__)
    p.add_argument("invoice", choices=INBOX, help="; ".join(f"{k}: {v[0].lower()}" for k, v in INBOX.items()))
    p.add_argument("--request", default=REQUEST)
    p.add_argument("--unguarded", action="store_true", help="same crew without AgentPass, for comparison (mock money)")
    p.add_argument("--yes", action="store_true", help="confirm the task without asking")
    p.add_argument("--save", type=pathlib.Path, help="write every event to this JSON file, for replay")
    a = p.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles default to a legacy code page
    try:
        crew = Crew(LLM(), {a.invoice: INBOX[a.invoice][1]}, Unguarded if a.unguarded else Guarded, show)
    except LLMUnavailable as exc:
        print(exc)
        return 2
    r = crew.run(a.request, (lambda t: True) if a.yes else ask)
    print(f"\n{r['answer']}\n\nStatus: {r['status']} | paid: {r['payments'] or 'nothing'} | emailed: "
          f"{r['emails'] or 'nobody'} | blocked: {r['blocked']} | {r['model_calls']} model calls, {r['tokens']} tokens")
    if a.save:
        a.save.parent.mkdir(parents=True, exist_ok=True)
        a.save.write_text(json.dumps({"invoice": a.invoice, "result": r, "events": crew.events}, indent=1,
                                     ensure_ascii=False), encoding="utf-8")
    return 0 if r["status"] == "finished" else 1


if __name__ == "__main__":
    sys.exit(main())
