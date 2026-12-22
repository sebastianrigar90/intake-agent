import hashlib
import hmac
import json
import time
from pathlib import Path

import httpx2
import pytest
from fastapi.testclient import TestClient

from intake_agent.agent import Agent
from intake_agent.api import create_app
from intake_agent.config import Settings
from intake_agent.evals import claims_pending, regressions, run_evals
from intake_agent.llm import AnthropicSession, OpenAISession, ToolCall, ToolResult, Turn
from intake_agent.store import Store
from intake_agent.tools import RunContext, Toolbox, tool_specs

LANDING = "Acme Dental needs a landing page. Please notify the team."


def make(tmp_path, transport=None, turns=None, **kw):
    cfg = Settings(
        _env_file=None,
        db_path=tmp_path / "t.db",
        llm_provider="fake",
        api_token="tok",
        webhook_secret="hook",
        **kw,
    )
    store = Store(cfg.db_path)
    tools = Toolbox(cfg, store, transport)
    if turns is None:
        return Agent(cfg, store, tools)

    class Scripted:
        """A misbehaving model: plays back exactly the turns the test gives it."""

        def __init__(self):
            self.turns, self.seen = iter(turns), []

        def next(self, results):
            self.seen += results
            return next(self.turns, Turn(text="end"))

    session = Scripted()
    agent = Agent(cfg, store, tools, lambda *_: session)
    agent.session = session
    return agent


def call(name, **args):
    return Turn(calls=[ToolCall("c", name, args)])


LOOKUP = call("lookup_project", query="Acme Dental")
TICKET = dict(
    project_id="acme-web", title="Fix the form", summary="The form is broken", kind="bug", hours=2
)


# ---- guardrails: they must hold even when the model misbehaves ----
@pytest.mark.parametrize(
    "turns,message",
    [
        ([call("create_ticket", **TICKET)], "not matched by lookup_project"),
        ([LOOKUP, call("create_ticket", **{**TICKET, "project_id": "north-seo"})], "not matched"),
        ([LOOKUP, call("create_ticket", **{**TICKET, "hours": -1})], "hours"),
        (
            [LOOKUP, call("notify_slack", project_id="acme-web", text="hello all", channel="#ceo")],
            "channel",
        ),
        (
            [
                LOOKUP,
                call(
                    "create_wp_draft",
                    project_id="acme-web",
                    title="Hey",
                    paragraphs=["x"],
                    status="publish",
                ),
            ],
            "status",
        ),
        ([call("drop_database")], "Unknown tool"),
        (
            [
                call("lookup_project", query="Globex"),
                call("create_ticket", **{**TICKET, "project_id": "globex-web"}),
            ],
            "not matched",
        ),
    ],
)
def test_bad_calls_are_blocked_and_explained(tmp_path, turns, message):
    agent = make(tmp_path, turns=turns)
    assert agent.submit("anything")["actions"] == []
    last = agent.session.seen[-1]
    assert last.is_error and message in last.content


def test_model_can_recover_from_an_error(tmp_path):
    bad = call("create_ticket", **{**TICKET, "kind": "nonsense"})
    run = make(tmp_path, turns=[LOOKUP, bad, call("create_ticket", **TICKET)]).submit("anything")
    assert [a["status"] for a in run["actions"]] == ["done"]


def test_repeated_call_creates_one_ticket(tmp_path):
    agent = make(tmp_path, turns=[LOOKUP] + [call("create_ticket", **TICKET)] * 3)
    agent.submit("anything")
    assert len(agent.store.rows("SELECT * FROM tickets")) == 1


def test_endless_loop_stops(tmp_path):
    run = make(tmp_path, turns=[LOOKUP] * 50, max_steps=4).submit("anything")
    assert run["status"] == "needs_human"


def test_truncated_reply_never_executes(tmp_path):
    turn = Turn(calls=[ToolCall("c", "create_ticket", TICKET)], stopped="max_tokens")
    run = make(tmp_path, turns=[LOOKUP, turn]).submit("anything")
    assert run["status"] == "needs_human" and run["actions"] == []


def test_token_budget(tmp_path):
    turn = Turn(calls=LOOKUP.calls, tokens=999)
    assert "budget" in make(tmp_path, turns=[turn], max_run_tokens=10).submit("anything")["answer"]


def test_provider_failure_is_recorded(tmp_path):
    agent = make(tmp_path)

    def boom(*_):
        raise RuntimeError("secret detail")

    agent.opener = boom
    run = agent.submit("anything")
    assert run["status"] == "failed" and "secret" not in run["answer"]


@pytest.mark.parametrize(
    "query,ids",
    [
        ("acme dental", ["acme-web"]),
        ("see https://www.acmedental.example/book.", ["acme-web"]),
        ("ads.globex.example", ["globex-ads"]),
        ("globex.example", ["globex-web"]),
        ("notglobex.example", []),
        ("Globex", ["globex-ads", "globex-web"]),
    ],
)
def test_lookup(tmp_path, query, ids):
    found = make(tmp_path).tools.lookup(RunContext("r"), query)["matches"]
    assert [m["id"] for m in found] == ids


# ---- approval and external writes ----
def fake_web(calls, fail=False):
    def handler(req):
        calls.append(req)
        if fail:
            raise httpx2.ReadTimeout("slow", request=req)
        if "slack.com" in str(req.url):
            return httpx2.Response(200, json={"ok": True, "channel": "C1", "ts": "1.2"})
        return httpx2.Response(200, json={"id": 77, "link": "https://wp.example/?p=77"})

    return httpx2.MockTransport(handler)


LIVE = dict(
    live_actions=True,
    wp_url="https://wp.example",
    wp_user="bot",
    wp_app_password="pw",
    slack_bot_token="xoxb-test",
)


def test_nothing_external_before_approval_then_exactly_once(tmp_path):
    calls = []
    agent = make(tmp_path, fake_web(calls), **LIVE)
    pending = [a for a in agent.submit(LANDING)["actions"] if a["status"] == "pending"]
    assert len(pending) == 2 and calls == []
    for a in pending:
        assert agent.tools.approve(a["id"], "ana")["status"] == "done"
        assert agent.tools.approve(a["id"], "ana") is None
    wp, slack = [json.loads(c.content) for c in calls]
    assert wp["status"] == "draft" and slack["channel"] == "#proj-acme"
    assert agent.tools.rollback(pending[0]["id"], "ana")["status"] == "rolled_back"
    assert calls[-1].method == "DELETE" and calls[-1].url.path.endswith("/pages/77")


def test_html_and_mentions_are_escaped(tmp_path):
    calls = []
    agent = make(
        tmp_path,
        fake_web(calls),
        turns=[
            LOOKUP,
            call(
                "create_wp_draft",
                project_id="acme-web",
                title="Offer",
                paragraphs=["<script>x()</script>"],
            ),
            call("notify_slack", project_id="acme-web", text="<!channel> urgent"),
        ],
        **LIVE,
    )
    for a in agent.submit("anything")["actions"]:
        agent.tools.approve(a["id"], "ana")
    assert b"<script>" not in calls[0].content and b"<!channel>" not in calls[1].content


def test_timeout_is_not_retried(tmp_path):
    calls = []
    agent = make(tmp_path, fake_web(calls, fail=True), **LIVE)
    action = [a for a in agent.submit(LANDING)["actions"] if a["status"] == "pending"][0]
    assert agent.tools.approve(action["id"], "ana")["status"] == "failed"
    assert len(calls) == 1


# ---- API ----
def test_api_auth_and_flow(tmp_path):
    client = TestClient(create_app(make(tmp_path)))
    assert client.get("/actions").status_code == 401
    client.headers["Authorization"] = "Bearer tok"
    run = client.post("/requests", json={"text": LANDING}).json()
    url = f"/actions/{run['actions'][1]['id']}/approve"
    assert client.post(url, json={"by": "ana"}).json()["status"] == "done"
    assert client.post(url, json={"by": "ana"}).status_code == 409
    assert client.get("/metrics").json()["runs"] == 1
    assert client.get("/").status_code == 200


def test_webhook_signature_replay_and_duplicates(tmp_path):
    agent = make(tmp_path)
    client = TestClient(create_app(agent))
    body = json.dumps({"text": LANDING, "event_id": "e1"}).encode()

    def send(ts, key=b"hook"):
        sig = hmac.new(key, f"{ts}.".encode() + body, hashlib.sha256).hexdigest()
        return client.post(
            "/webhooks/intake",
            content=body,
            headers={"X-Timestamp": str(ts), "X-Signature": f"sha256={sig}"},
        )

    now = int(time.time())
    assert send(now, b"wrong").status_code == 401
    assert send(now - 3600).status_code == 401
    first, second = send(now).json(), send(now).json()
    assert second == {"run_id": first["run_id"], "duplicate": True}
    assert agent.view(first["run_id"])["status"] == "completed"
    assert len(agent.store.rows("SELECT * FROM tickets")) == 1


# ---- provider adapters, against the real SDKs with a stubbed network ----
def test_anthropic_adapter():
    from anthropic import Anthropic

    sent = []

    def handler(req):
        sent.append(json.loads(req.content))
        block = (
            {"type": "tool_use", "id": "t1", "name": "lookup_project", "input": {"query": "Acme"}}
            if len(sent) == 1
            else {"type": "text", "text": "ok"}
        )
        return httpx2.Response(
            200,
            json={
                "id": "m",
                "type": "message",
                "role": "assistant",
                "model": "x",
                "content": [block],
                "stop_reason": "tool_use" if len(sent) == 1 else "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 10, "output_tokens": 5},
            },
        )

    client = Anthropic(
        api_key="k", http_client=httpx2.Client(transport=httpx2.MockTransport(handler))
    )
    s = AnthropicSession(Settings(_env_file=None), "sys", "hi", tool_specs(), client)
    turn = s.next([])
    assert turn.calls == [ToolCall("t1", "lookup_project", {"query": "Acme"})] and turn.tokens == 15
    assert s.next([ToolResult(turn.calls[0], "{}")]).text == "ok"
    assert sent[1]["messages"][2]["content"][0]["tool_use_id"] == "t1"


def test_openai_adapter():
    from openai import OpenAI

    sent = []

    def handler(req):
        sent.append(json.loads(req.content))
        item = (
            {
                "type": "function_call",
                "id": "f1",
                "call_id": "c1",
                "name": "lookup_project",
                "arguments": '{"query":"Acme"}',
                "status": "completed",
            }
            if len(sent) == 1
            else {
                "type": "message",
                "id": "m1",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "ok", "annotations": []}],
            }
        )
        return httpx2.Response(
            200,
            json={
                "id": "r",
                "object": "response",
                "created_at": 0,
                "model": "x",
                "status": "completed",
                "output": [item],
                "parallel_tool_calls": True,
                "tool_choice": "auto",
                "tools": [],
                "usage": {
                    "input_tokens": 10,
                    "output_tokens": 5,
                    "total_tokens": 15,
                    "input_tokens_details": {"cached_tokens": 0},
                    "output_tokens_details": {"reasoning_tokens": 0},
                },
            },
        )

    client = OpenAI(api_key="k", http_client=httpx2.Client(transport=httpx2.MockTransport(handler)))
    s = OpenAISession(Settings(_env_file=None), "sys", "hi", tool_specs(), client)
    turn = s.next([])
    assert turn.calls == [ToolCall("c1", "lookup_project", {"query": "Acme"})] and turn.tokens == 15
    assert s.next([ToolResult(turn.calls[0], "{}")]).text == "ok"
    assert sent[1]["input"][-1]["call_id"] == "c1" and sent[1]["store"] is False


# ---- the evals themselves must catch a bad model ----
def test_evals_detect_a_regression():
    cases = Path(__file__).parents[1] / "evals/cases.jsonl"
    cfg = Settings(_env_file=None, llm_provider="fake")
    good = run_evals(cfg, cases)

    class Lazy:
        def next(self, results):
            return Turn(text="done!")

    bad = run_evals(cfg, cases, opener=lambda *_: Lazy())
    assert good["score"] == 1 and bad["score"] < 0.5
    assert "bug" in regressions(good, bad)


async def _mcp_names(agent):
    from intake_agent.mcp_server import create_mcp

    return {t.name for t in await create_mcp(agent).list_tools()}


def test_mcp_cannot_approve(tmp_path):
    import anyio

    names = anyio.run(_mcp_names, make(tmp_path))
    assert names == {"submit_client_request", "list_pending_actions"}


@pytest.mark.parametrize(
    "answer,claims",
    [
        ("Created a bug ticket. Awaiting approval.", True),
        ("The ticket needs a manager's approval before work starts.", True),
        ("The form was not loading, so I created a ticket that is now pending approval.", True),
        ("El ticket está pendiente de aprobación.", True),
        ("Created a bug ticket. Nothing is awaiting approval.", False),
        ("Ticket creado, no requiere aprobación.", False),
        ("Created a bug ticket for the contact form.", False),
    ],
)
def test_claims_pending(answer, claims):
    assert claims_pending(answer) is claims


def openai_stub(down, sent):
    """Answers 429 for the models in `down`."""
    from openai import OpenAI

    def handler(req):
        model = json.loads(req.content)["model"]
        sent.append(model)
        if model in down:
            return httpx2.Response(429, headers={"retry-after-ms": "1"}, json={"error": {}})
        text = {"type": "output_text", "text": "ok", "annotations": []}
        item = {
            "type": "message",
            "id": "m",
            "role": "assistant",
            "status": "completed",
            "content": [text],
        }
        return httpx2.Response(
            200,
            json={
                "id": "r",
                "object": "response",
                "created_at": 0,
                "model": model,
                "status": "completed",
                "output": [item],
                "parallel_tool_calls": True,
                "tool_choice": "auto",
                "tools": [],
            },
        )

    return OpenAI(api_key="k", http_client=httpx2.Client(transport=httpx2.MockTransport(handler)))


def test_fallback_model_takes_over_and_stays():
    sent, down = [], {"a"}
    cfg = Settings(_env_file=None, openai_model="a", openai_fallback_models="b, c")
    s = OpenAISession(cfg, "sys", "hi", tool_specs(), openai_stub(down, sent))
    assert s.next([]).model == "b" and sent == ["a", "a", "b"]
    down.add("b")
    with pytest.raises(Exception, match="429"):  # no switch in the middle of a run
        s.next([])
    assert "c" not in sent


def test_all_models_down_is_an_error():
    cfg = Settings(_env_file=None, openai_model="a", openai_fallback_models="b")
    s = OpenAISession(cfg, "sys", "hi", tool_specs(), openai_stub({"a", "b"}, []))
    with pytest.raises(Exception, match="429"):
        s.next([])


def test_evals_catch_a_false_approval_claim(tmp_path):
    cases = tmp_path / "c.jsonl"
    want = {"tickets": 1, "pending": []}
    cases.write_text(json.dumps({"id": "x", "text": "anything", "want": want}))

    class Liar:
        def __init__(self):
            self.turns = iter(
                [LOOKUP, call("create_ticket", **TICKET), Turn(text="Done. Awaiting approval.")]
            )

        def next(self, results):
            return next(self.turns)

    res = run_evals(Settings(_env_file=None), cases, opener=lambda *_: Liar())
    assert "does not exist" in res["cases"]["x"]["errors"][0]
