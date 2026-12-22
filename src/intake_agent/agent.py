"""The agent loop: bounded, audited, and it always ends in an explicit status."""

import json
import logging
import time
from collections.abc import Callable
from typing import Any

from .config import Settings
from .llm import Session, ToolResult, open_session
from .store import Store
from .tools import RunContext, Toolbox, ToolError, tool_specs

log = logging.getLogger("intake")
OpenSession = Callable[[Settings, str, str, list[dict[str, Any]]], Session]


class Agent:
    def __init__(
        self, cfg: Settings, store: Store, tools: Toolbox, opener: OpenSession = open_session
    ) -> None:
        self.cfg, self.store, self.tools, self.opener = cfg, store, tools, opener

    def submit(self, request: str, event_id: str | None = None) -> dict[str, Any]:
        run_id, created = self.store.create_run(request, self.cfg.llm_provider, event_id)
        if created:
            self.process(run_id, request)
        return self.view(run_id)

    def process(self, run_id: str, request: str) -> None:
        start, tokens, model = time.monotonic(), 0, ""
        status, answer = "needs_human", "Stopped: step limit reached."
        ctx = RunContext(run_id)
        try:
            system = self.cfg.prompt_path.read_text(encoding="utf-8")
            safe = request.replace("<", "‹").replace(">", "›")  # cannot close the data tag
            user = f"<client_request>\n{safe}\n</client_request>"
            session = self.opener(self.cfg, system, user, tool_specs())
            results: list[ToolResult] = []
            for _ in range(self.cfg.max_steps):
                turn = session.next(results)
                tokens += turn.tokens
                model = turn.model
                if turn.stopped:  # never execute calls from a truncated or refused reply
                    answer = f"Stopped: model returned '{turn.stopped}'."
                    break
                if not turn.calls:
                    status, answer = "completed", turn.text
                    break
                if tokens > self.cfg.max_run_tokens:
                    answer = "Stopped: token budget reached."
                    break
                results = [self._call(ctx, c) for c in turn.calls]
        except Exception as e:
            log.exception("run %s failed", run_id)
            status, answer = "failed", f"Internal error: {type(e).__name__}"
        ms = round((time.monotonic() - start) * 1000)
        self.store.finish_run(run_id, status, answer, tokens, ms)
        self.store.log(run_id, "run", status=status, model=model, tokens=tokens, ms=ms)
        log.info(json.dumps({"run": run_id, "status": status, "tokens": tokens, "ms": ms}))

    def _call(self, ctx: RunContext, call: Any) -> ToolResult:
        try:
            out, err = self.tools.call(ctx, call.name, call.args), False
        except ToolError as e:
            out, err = {"error": str(e)}, True
        self.store.log(ctx.run_id, "tool", name=call.name, args=call.args, result=out, error=err)
        return ToolResult(call, json.dumps(out, ensure_ascii=False), err)

    def view(self, run_id: str) -> dict[str, Any]:
        run = self.store.rows("SELECT * FROM runs WHERE id=?", run_id)[0]
        run["actions"] = [
            {**a, "args": json.loads(a["args"]), "result": json.loads(a["result"])}
            for a in self.store.rows("SELECT * FROM actions WHERE run_id=? ORDER BY rowid", run_id)
        ]
        return run


def build(cfg: Settings | None = None) -> Agent:
    cfg = cfg or Settings()
    store = Store(cfg.db_path)
    return Agent(cfg, store, Toolbox(cfg, store))
