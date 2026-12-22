# Intake Agent

Turns a messy client request into a ticket, a WordPress draft and a Slack message. The agent proposes; a person approves anything that leaves the building.

```
request (API / signed webhook / CLI / MCP)
   └─> agent loop ──> validated tool call ──> ticket           runs directly up to 16 h
        Claude, GPT       guardrails     └──> approval queue ──> WordPress draft, Slack, large tickets
        or offline fake                            └─ approve / reject / rollback, all logged
```

**Status:** working MVP with sample clients. It has not run in production.

## Run it (no API key needed)

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run intake demo      # full flow in the terminal
uv run pytest -q        # tests
uv run intake eval      # evals
uv run intake serve     # http://127.0.0.1:8000 (the token is printed in the log)
```

Without uv: `python -m venv .venv`, activate it, `pip install .`, then `intake demo`.
With Docker: `docker compose up --build`.

The default model is an offline fake: keyword rules that exercise the pipeline. It says nothing about LLM quality.

## Use a real model

```bash
cp .env.example .env    # set LLM_PROVIDER and the matching key
uv run intake eval --repeat 3 --save evals/baseline-real.json
```

Free alternative: any OpenAI-compatible Responses API, such as OpenRouter or Ollama. Set `LLM_PROVIDER=openai`, `OPENAI_MODEL` and `OPENAI_BASE_URL`, and add `--env-file .env` after `uv run`.

If the first model is saturated, the agent moves to the next one in `OPENAI_FALLBACK_MODELS`. It never switches in the middle of a run, and evals ignore the fallback so that results stay comparable.

Hosted models may cost money. Model IDs change quickly: check the provider's page before pinning one.

## Prove that a change is better

Copy `src/intake_agent/prompt.md`, edit the copy, and compare:

```bash
uv run intake eval --repeat 3 --prompt candidate.md --compare evals/baseline-real.json
```

The command fails if any case got worse or the score is below 90%. Cases live in `evals/cases.jsonl` and grade the resulting state (project, ticket type, queued actions). One check reads the answer: it must not claim a pending approval that does not exist. The saved file keeps every answer for review. When something fails in real use, add it as a case.

## What stops a wrong or unsafe action

| Risk | Control (in code, not in the prompt) |
|---|---|
| Invalid arguments | Strict Pydantic schemas; the error goes back to the model so it can fix the call |
| Wrong client | Writes only to a project that matched unambiguously in this run |
| Prompt injection | Slack channel comes from project data; WordPress status is always `draft`; HTML and mentions are escaped |
| Unwanted external write | Human approval, and the exact arguments reviewed are the ones executed |
| Duplicates | Unique action per run, atomic approval, webhook `event_id` |
| Loops and cost | Step limit and token budget, then `needs_human` |
| Timeout on a write | Marked `failed` and never retried automatically, since it may have gone through |
| Regret | `rollback`: draft to trash, message deleted, ticket cancelled |

LLM calls retry 429, 5xx and connection errors through the official SDKs, then fall back to another model if one is configured.

## Connect WordPress and Slack

1. Set `WP_URL` (a **staging** site), `WP_USER`, `WP_APP_PASSWORD` (Users > Profile > Application Passwords) and `SLACK_BOT_TOKEN` (scope `chat:write`, bot invited to the channel).
2. Edit `src/intake_agent/projects.json` with your clients.
3. Set `LIVE_ACTIONS=true` and restart. To go back, set it to `false`.

## MCP

Lets Claude or any MCP client submit requests and see the queue. Approving is deliberately not exposed.

```json
{"mcpServers": {"intake": {"command": "uv", "args": ["--directory", "/path/to/intake-agent", "run", "intake", "mcp"]}}}
```

## Webhook

`POST /webhooks/intake` with `{"text": "...", "event_id": "..."}`, `X-Timestamp` (Unix seconds) and `X-Signature: sha256=HMAC_SHA256(WEBHOOK_SECRET, "{timestamp}.{raw body}")`. Requires `WEBHOOK_SECRET`.

## Known limits

- One shared API token; the approver's name is self-declared. Add SSO before a team uses it.
- Webhook jobs run in-process. A crash mid-run leaves it as `running` or `executing` for a person to check.
- SQLite and one instance. One WordPress site for all projects.
- Requests are stored in plain text; there is no retention policy yet.

## How it grows

1. **Pilot:** real model, staging WordPress, 3 to 5 users. Measure minutes per request before and after, and the rejection rate.
2. **Team:** SSO, Postgres, a job queue, secrets in a manager, traces in OpenTelemetry.
3. **More tools:** Figma (read) and Google Workspace, each with its own schema, approval rule and eval cases.
