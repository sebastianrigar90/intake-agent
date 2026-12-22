"""One small session interface over Anthropic, OpenAI and an offline fake."""

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Protocol

from .config import Settings

log = logging.getLogger("intake")


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict[str, Any]


@dataclass
class ToolResult:
    call: ToolCall
    content: str
    is_error: bool = False


@dataclass
class Turn:
    text: str = ""
    calls: list[ToolCall] = field(default_factory=list)
    tokens: int = 0
    stopped: str = ""  # set when the reply is unusable: truncated, refused...
    model: str = ""


class Session(Protocol):
    def next(self, results: list[ToolResult]) -> Turn: ...


class AnthropicSession:
    def __init__(
        self,
        cfg: Settings,
        system: str,
        user: str,
        tools: list[dict[str, Any]],
        client: Any = None,
    ) -> None:
        from anthropic import Anthropic

        key = cfg.anthropic_api_key
        # The SDK retries 429/5xx/connection errors with backoff.
        self.client: Any = client or Anthropic(
            api_key=key.get_secret_value() if key else None, max_retries=3, timeout=60
        )
        self.model, self.system = cfg.anthropic_model, system
        self.tools = [
            {"name": t["name"], "description": t["description"], "input_schema": t["schema"]}
            for t in tools
        ]
        self.messages: list[Any] = [{"role": "user", "content": user}]

    def next(self, results: list[ToolResult]) -> Turn:
        if results:
            blocks = [
                {
                    "type": "tool_result",
                    "tool_use_id": r.call.id,
                    "content": r.content,
                    "is_error": r.is_error,
                }
                for r in results
            ]
            self.messages.append({"role": "user", "content": blocks})
        res = self.client.messages.create(
            model=self.model,
            max_tokens=8000,
            system=self.system,
            tools=self.tools,
            messages=self.messages,
        )
        self.messages.append({"role": "assistant", "content": res.content})
        return Turn(
            text="".join(b.text for b in res.content if b.type == "text"),
            calls=[
                ToolCall(b.id, b.name, dict(b.input)) for b in res.content if b.type == "tool_use"
            ],
            tokens=res.usage.input_tokens + res.usage.output_tokens,
            stopped="" if res.stop_reason in ("end_turn", "tool_use") else str(res.stop_reason),
            model=self.model,
        )


class OpenAISession:
    """Responses API, stateless (store=False): reasoning travels encrypted in the input."""

    def __init__(
        self,
        cfg: Settings,
        system: str,
        user: str,
        tools: list[dict[str, Any]],
        client: Any = None,
    ) -> None:
        from openai import OpenAI

        key = cfg.openai_api_key
        self.client: Any = client or OpenAI(
            api_key=key.get_secret_value() if key else None, max_retries=3, timeout=60
        )
        extra = [m.strip() for m in cfg.openai_fallback_models.split(",") if m.strip()]
        self.models, self.system = [cfg.openai_model, *extra], system
        self.tools = [
            {
                "type": "function",
                "name": t["name"],
                "description": t["description"],
                "parameters": t["schema"],
                "strict": False,
            }  # tools.py validates every call
            for t in tools
        ]
        self.input: list[Any] = [{"role": "user", "content": user}]

    def next(self, results: list[ToolResult]) -> Turn:
        self.input += [
            {"type": "function_call_output", "call_id": r.call.id, "output": r.content}
            for r in results
        ]
        res = self._create()
        self.input += res.output
        self.models = self.models[:1]  # reasoning is tied to its model: no switching mid-run
        stopped = "" if res.status == "completed" else str(res.status)
        calls = []
        if not stopped:
            for item in res.output:
                if item.type == "function_call":
                    try:
                        args = json.loads(item.arguments)
                    except json.JSONDecodeError:
                        args = {}
                    # Non-object JSON becomes {} and fails validation, which the model can fix.
                    args = args if isinstance(args, dict) else {}
                    calls.append(ToolCall(item.call_id, item.name, args))
        tokens = res.usage.total_tokens if res.usage else 0
        return Turn(res.output_text, calls, tokens, stopped, self.models[0])

    def _create(self) -> Any:
        from openai import APIConnectionError, InternalServerError, RateLimitError

        while True:
            # With a fallback available, move on quickly instead of insisting.
            client = self.client.with_options(max_retries=1 if len(self.models) > 1 else 3)
            try:
                return client.responses.create(
                    model=self.models[0],
                    instructions=self.system,
                    input=self.input,
                    tools=self.tools,
                    max_output_tokens=8000,
                    store=False,
                    include=["reasoning.encrypted_content"],
                )
            except (RateLimitError, InternalServerError, APIConnectionError) as e:
                if len(self.models) == 1:
                    raise
                failed = self.models.pop(0)
                log.warning("%s: %s. Falling back to %s", failed, type(e).__name__, self.models[0])


class FakeSession:
    """Keyword rules, not intelligence. Exercises the whole pipeline without a key."""

    KINDS = (
        ("bug", r"broken|error|down|crash|roto|falla|no funciona"),
        ("seo", r"\bseo\b|ranking|meta description"),
        ("ads", r"campaign|\bads?\b budget|campaña"),
        ("content", r"blog|article|landing|artículo"),
        ("design", r"redesign|logo|figma|rediseño"),
    )

    def __init__(self, user: str) -> None:
        self.text = re.sub(r"</?client_request>", "", user).strip()
        self.step = 0
        self.project = ""

    def next(self, results: list[ToolResult]) -> Turn:
        self.step += 1
        low = self.text.lower()
        if self.step == 1:
            return self._turn("lookup_project", query=self.text[:300])
        if self.step == 2:
            matches = json.loads(results[0].content).get("matches", [])
            if len(matches) != 1:
                return Turn(text="Which project is this for? Please share the client's domain.")
            self.project = matches[0]["id"]
            kind = next((k for k, rx in self.KINDS if re.search(rx, low)), "other")
            return self._turn(
                "create_ticket",
                project_id=self.project,
                title=self.text.splitlines()[0][:80],
                summary=self.text[:3000],
                kind=kind,
                hours=40 if "redesign" in low else 3,
            )
        calls = []
        if self.step == 3:
            if re.search(r"blog|article|landing|artículo", low):
                calls += self._turn(
                    "create_wp_draft",
                    project_id=self.project,
                    title="Draft: " + self.text[:60],
                    paragraphs=[self.text[:2000]],
                ).calls
            if re.search(r"notify|tell the team|avisa", low):
                calls += self._turn(
                    "notify_slack", project_id=self.project, text="New request: " + self.text[:200]
                ).calls
        done = "Ticket handled."
        if results and "pending_approval" in results[0].content:
            done += " The proposed actions await approval."
        return Turn(text="" if calls else done, calls=calls)

    def _turn(self, name: str, **args: Any) -> Turn:
        return Turn(calls=[ToolCall(f"{name}-{self.step}", name, args)])


def open_session(cfg: Settings, system: str, user: str, tools: list[dict[str, Any]]) -> Session:
    if cfg.llm_provider == "anthropic":
        return AnthropicSession(cfg, system, user, tools)
    if cfg.llm_provider == "openai":
        return OpenAISession(cfg, system, user, tools)
    return FakeSession(user)
