"""Tool contracts, guardrails and execution.

The model only *proposes*. Everything here runs in plain code, so the limits hold
even when the model is wrong or has been prompt-injected.
"""

import html
import json
import re
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal

import httpx2
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from .config import Settings
from .store import Store


class ToolError(Exception):
    """Sent back to the model, so the message must say how to fix the call."""


class Args(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class LookupProject(Args):
    """Find projects by client name or domain. Always call this first."""

    query: str = Field(min_length=2, max_length=300)


class CreateTicket(Args):
    """Create one work ticket in a project."""

    project_id: str
    title: str = Field(min_length=5, max_length=120)
    summary: str = Field(min_length=10, max_length=3000)
    kind: Literal["bug", "content", "design", "seo", "ads", "other"]
    hours: float = Field(gt=0, le=200, description="Estimated hours of work")


class CreateWpDraft(Args):
    """Propose a WordPress draft page. Plain text only. A person approves it first."""

    project_id: str
    title: str = Field(min_length=3, max_length=120)
    paragraphs: list[Annotated[str, StringConstraints(max_length=2000)]] = Field(
        min_length=1, max_length=30
    )


class NotifySlack(Args):
    """Propose a message to the project's own Slack channel. A person approves it first."""

    project_id: str
    text: str = Field(min_length=5, max_length=500)


TOOLS: dict[str, type[Args]] = {
    "lookup_project": LookupProject,
    "create_ticket": CreateTicket,
    "create_wp_draft": CreateWpDraft,
    "notify_slack": NotifySlack,
}


def tool_specs() -> list[dict[str, Any]]:
    return [
        {"name": n, "description": m.__doc__ or "", "schema": m.model_json_schema()}
        for n, m in TOOLS.items()
    ]


@dataclass
class RunContext:
    run_id: str
    seen_projects: set[str] = field(default_factory=set)


class Toolbox:
    def __init__(
        self, cfg: Settings, store: Store, transport: httpx2.BaseTransport | None = None
    ) -> None:
        self.cfg, self.store = cfg, store
        raw = json.loads(cfg.projects_path.read_text(encoding="utf-8"))
        self.projects: dict[str, dict[str, str]] = {p["id"]: p for p in raw}
        self.http = httpx2.Client(timeout=15, transport=transport)

    # ---- called by the agent ----
    def call(self, ctx: RunContext, name: str, raw: dict[str, Any]) -> dict[str, Any]:
        if name not in TOOLS:
            raise ToolError(f"Unknown tool. Available: {', '.join(TOOLS)}")
        try:
            args = TOOLS[name].model_validate(raw)
        except ValidationError as e:
            problems = "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors())
            raise ToolError(f"Invalid arguments: {problems}") from e

        if isinstance(args, LookupProject):
            return self.lookup(ctx, args.query)

        data = args.model_dump()
        if data["project_id"] not in ctx.seen_projects:
            raise ToolError("project_id was not matched by lookup_project in this run")

        reason = self.approval_reason(args)
        status = "pending" if reason else "executing"
        action, created = self.store.add_action(ctx.run_id, name, data, status, reason)
        if created and not reason:
            action = self.execute(action)
        if action["status"] == "failed":
            raise ToolError("The action failed. Do not retry; tell the user.")
        if action["status"] == "pending":
            return {"status": "pending_approval", "action_id": action["id"]}
        return {"status": action["status"], **json.loads(action["result"])}

    def lookup(self, ctx: RunContext, query: str) -> dict[str, Any]:
        q = query.lower()
        every = list(self.projects.values())
        hosts = {w.strip(".-") for w in re.findall(r"[\w.-]+", q)}
        # Longest domain wins: ads.globex.example is not globex.example.
        by_domain = {
            max(found, key=len)
            for h in hosts
            if (found := [p["domain"] for p in every if f".{h}".endswith("." + p["domain"])])
        }
        hits = (
            [p for p in every if p["domain"] in by_domain]
            or [p for p in every if q in p["client"].lower() or p["client"].lower() in q]
            or [p for p in every if p["client"].lower().split()[0] in q.split()]
        )
        # Only an unambiguous match unlocks writes.
        if len(hits) == 1:
            ctx.seen_projects.add(hits[0]["id"])
        return {"matches": [{k: p[k] for k in ("id", "client", "domain")} for p in hits]}

    def approval_reason(self, args: Args) -> str:
        if isinstance(args, CreateTicket):
            limit = self.cfg.ticket_approval_hours
            return f"estimate above {limit:g} h" if args.hours > limit else ""
        return "writes to an external system"

    # ---- called by a person ----
    def approve(self, action_id: str, by: str) -> dict[str, Any] | None:
        action = self.store.claim(action_id, "pending", "executing", by)
        if action is None:
            return None
        self.store.log(action["run_id"], "approved", action=action_id, by=by)
        return self.execute(action)

    def reject(self, action_id: str, by: str) -> dict[str, Any] | None:
        action = self.store.claim(action_id, "pending", "rejected", by)
        if action:
            self.store.log(action["run_id"], "rejected", action=action_id, by=by)
        return action

    def rollback(self, action_id: str, by: str) -> dict[str, Any] | None:
        action = self.store.claim(action_id, "done", "rolling_back", by)
        if action is None:
            return None
        result = json.loads(action["result"])
        try:
            self._undo(action["tool"], result)
            status = "rolled_back"
        except Exception as e:
            status, result = "done", {**result, "rollback_error": type(e).__name__}
        return self._finish(action, status, result)

    # ---- execution ----
    def execute(self, action: dict[str, Any]) -> dict[str, Any]:
        """Runs exactly the stored arguments: what was reviewed is what happens.

        Writes are never retried automatically: after a timeout the remote side may
        already have acted, so a person checks first.
        """
        try:
            result = self._do(action["tool"], json.loads(action["args"]))
            status = "done"
        except Exception as e:
            detail = str(e) if isinstance(e, ToolError) else type(e).__name__
            status, result = "failed", {"error": detail, "note": "check before trying again"}
        return self._finish(action, status, result)

    def _finish(
        self, action: dict[str, Any], status: str, result: dict[str, Any]
    ) -> dict[str, Any]:
        self.store.finish_action(action["id"], status, result)
        self.store.log(
            action["run_id"],
            "action",
            id=action["id"],
            tool=action["tool"],
            status=status,
            result=result,
        )
        return {**action, "status": status, "result": json.dumps(result, ensure_ascii=False)}

    def _do(self, tool: str, a: dict[str, Any]) -> dict[str, Any]:
        if tool == "create_ticket":
            with self.store.db() as db:
                cur = db.execute(
                    "INSERT INTO tickets(project_id,title,summary,kind,hours) VALUES(?,?,?,?,?)",
                    (a["project_id"], a["title"], a["summary"], a["kind"], a["hours"]),
                )
                return {"ticket_id": cur.lastrowid}
        if not self.cfg.live_actions:
            return {"simulated": True}
        if tool == "create_wp_draft":
            # Escaped text and a fixed status: the model can neither inject HTML nor publish.
            content = "".join(f"<p>{html.escape(p)}</p>" for p in a["paragraphs"])
            body = {"title": html.escape(a["title"]), "content": content, "status": "draft"}
            post = self._wp("POST", "/wp-json/wp/v2/pages", body)
            return {"wp_id": post["id"], "link": post.get("link")}
        channel = self.projects[a["project_id"]]["slack_channel"]
        # Escaping &<> disables <!channel> and disguised links.
        msg = self._slack(
            "chat.postMessage", {"channel": channel, "text": html.escape(a["text"], quote=False)}
        )
        return {"channel": msg["channel"], "ts": msg["ts"]}

    def _undo(self, tool: str, r: dict[str, Any]) -> None:
        if tool == "create_ticket":
            with self.store.db() as db:
                db.execute("UPDATE tickets SET status='cancelled' WHERE id=?", (r["ticket_id"],))
        elif r.get("simulated"):
            return
        elif tool == "create_wp_draft":
            self._wp("DELETE", f"/wp-json/wp/v2/pages/{r['wp_id']}", None)  # goes to the trash
        else:
            self._slack("chat.delete", {"channel": r["channel"], "ts": r["ts"]})

    def _wp(self, method: str, path: str, body: dict[str, Any] | None) -> dict[str, Any]:
        c = self.cfg
        if not (c.wp_url and c.wp_user and c.wp_app_password):
            raise ToolError("WordPress is not configured")
        if not c.wp_url.startswith("https://"):
            raise ToolError("WP_URL must use https")
        auth = (c.wp_user, c.wp_app_password.get_secret_value())
        res = self.http.request(method, c.wp_url.rstrip("/") + path, json=body, auth=auth)
        res.raise_for_status()
        return dict(res.json())

    def _slack(self, method: str, body: dict[str, Any]) -> dict[str, Any]:
        if not self.cfg.slack_bot_token:
            raise ToolError("Slack is not configured")
        token = self.cfg.slack_bot_token.get_secret_value()
        res = self.http.post(
            f"https://slack.com/api/{method}",
            json=body,
            headers={"Authorization": f"Bearer {token}"},
        )
        res.raise_for_status()
        data = dict(res.json())
        if not data.get("ok"):  # Slack reports errors with HTTP 200
            raise ToolError(f"Slack error: {data.get('error')}")
        return data
