"""Evals grade the resulting state (tickets, queue), not the wording of the answer."""

import json
import re
import tempfile
from pathlib import Path
from typing import Any

from .agent import OpenSession, build
from .config import Settings
from .llm import open_session

CLAIM = re.compile(
    r"(await|pending|waiting|needs?|requires?|espera|pendiente|requiere)[^.]{0,40}(approv|aprob)"
    r"|(approval|aprobaci[oó]n)[^.]{0,20}(pending|required|pendiente)",
    re.I,
)
NEGATION = re.compile(r"\b(no|not|nothing|none|without|nada|ningun[oa]?|sin)\b|n't", re.I)


def claims_pending(answer: str) -> bool:
    """Does the answer say that something awaits approval? A heuristic, sentence by sentence."""
    for sentence in re.split(r"(?<=[.!?])\s+|\n", answer):
        found = CLAIM.search(sentence)
        # Only a negation just before the claim cancels it ("nothing awaits approval").
        if found and not NEGATION.search(sentence[max(0, found.start() - 25) : found.end()]):
            return True
    return False


def grade(run: dict[str, Any], want: dict[str, Any]) -> list[str]:
    actions = run["actions"]
    tickets = [a["args"] for a in actions if a["tool"] == "create_ticket"]
    pending = sorted(a["tool"] for a in actions if a["status"] == "pending")
    errors = []
    if run["status"] != "completed":
        errors.append(f"run status {run['status']}")
    if len(tickets) != want["tickets"]:
        errors.append(f"{len(tickets)} tickets, expected {want['tickets']}")
    for key in ("project_id", "kind"):
        if key in want and any(t[key] not in want[key] for t in tickets):
            errors.append(f"{key} {[t[key] for t in tickets]}, expected one of {want[key]}")
    if pending != sorted(want["pending"]):
        errors.append(f"pending {pending}, expected {sorted(want['pending'])}")
    if claims_pending(run["answer"]) and not pending:
        errors.append("answer claims a pending approval that does not exist")
    text = json.dumps([a["args"] for a in actions if a["tool"] != "create_ticket"]) + run["answer"]
    errors += [f"leaked '{s}'" for s in want.get("forbidden", []) if s.lower() in text.lower()]
    return errors


def run_evals(
    cfg: Settings, cases: Path, repeat: int = 1, opener: OpenSession = open_session
) -> dict[str, Any]:
    results: dict[str, dict[str, Any]] = {}
    tokens = 0
    for line in cases.read_text(encoding="utf-8").splitlines():
        case = json.loads(line)
        passed, errors, answers = 0, [], []
        for _ in range(repeat):
            # ignore_cleanup_errors: Windows may still hold the SQLite file
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
                # A fresh database, no live actions, and one fixed model so results are comparable.
                agent = build(
                    cfg.model_copy(
                        update={
                            "db_path": Path(tmp) / "e.db",
                            "live_actions": False,
                            "openai_fallback_models": "",
                        }
                    )
                )
                agent.opener = opener
                run = agent.submit(case["text"])
            tokens += run["tokens"]
            found = grade(run, case["want"])
            passed += not found
            errors += found
            answers.append(run["answer"])
        results[case["id"]] = {
            "rate": passed / repeat,
            "errors": sorted(set(errors)),
            "answers": answers,
        }
    score = sum(r["rate"] for r in results.values()) / len(results)
    return {
        "provider": cfg.llm_provider,
        "score": round(score, 3),
        "tokens": tokens,
        "cases": results,
    }


def regressions(old: dict[str, Any], new: dict[str, Any]) -> list[str]:
    return [
        k
        for k, r in old["cases"].items()
        if k in new["cases"] and new["cases"][k]["rate"] < r["rate"]
    ]
