import hashlib
import hmac
import json
import logging
import secrets
import time
from typing import Annotated, Any, Literal

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, ValidationError

from .agent import Agent, build
from .config import HERE


class Intake(BaseModel):
    text: str = Field(min_length=5, max_length=8000)
    event_id: str | None = Field(default=None, max_length=100)


class Decision(BaseModel):
    by: str = Field(min_length=2, max_length=80)


def create_app(agent: Agent | None = None) -> FastAPI:
    agent = agent or build()
    cfg, store, tools = agent.cfg, agent.store, agent.tools
    token = cfg.api_token.get_secret_value() if cfg.api_token else secrets.token_urlsafe(24)
    if not cfg.api_token:
        logging.getLogger("uvicorn.error").warning(
            "API_TOKEN not set. Token for this run: %s", token
        )

    def auth(authorization: Annotated[str, Header()] = "") -> None:
        if not hmac.compare_digest(authorization.encode(), f"Bearer {token}".encode()):
            raise HTTPException(401, "Invalid token")

    app = FastAPI(title="Intake Agent")
    guard = [Depends(auth)]

    @app.get("/", include_in_schema=False)
    def home() -> FileResponse:
        return FileResponse(HERE / "ui.html")

    @app.get("/health")
    def health() -> dict[str, str]:
        store.rows("SELECT 1")
        return {"status": "ok", "provider": cfg.llm_provider}

    @app.post("/requests", dependencies=guard)
    def submit(body: Intake) -> dict[str, Any]:
        return agent.submit(body.text, body.event_id)

    @app.get("/runs/{run_id}", dependencies=guard)
    def run(run_id: str) -> dict[str, Any]:
        if not store.rows("SELECT 1 FROM runs WHERE id=?", run_id):
            raise HTTPException(404, "Run not found")
        return agent.view(run_id)

    @app.get("/runs/{run_id}/events", dependencies=guard)
    def events(run_id: str) -> list[dict[str, Any]]:
        return store.rows("SELECT * FROM events WHERE run_id=? ORDER BY id", run_id)

    @app.get("/actions", dependencies=guard)
    def actions() -> list[dict[str, Any]]:
        rows = store.rows("SELECT * FROM actions ORDER BY rowid DESC LIMIT 50")
        return [
            {**r, "args": json.loads(r["args"]), "result": json.loads(r["result"])} for r in rows
        ]

    @app.post("/actions/{action_id}/{verb}", dependencies=guard)
    def decide(
        action_id: str, verb: Literal["approve", "reject", "rollback"], body: Decision
    ) -> dict[str, Any]:
        action = getattr(tools, verb)(action_id, body.by)
        if action is None:
            raise HTTPException(409, "Not found, or already decided")
        return {"id": action["id"], "status": action["status"]}

    @app.get("/metrics", dependencies=guard)
    def metrics() -> dict[str, Any]:
        return store.metrics()

    @app.post("/webhooks/intake", status_code=202)
    async def webhook(
        request: Request,
        jobs: BackgroundTasks,
        x_timestamp: Annotated[str, Header()] = "",
        x_signature: Annotated[str, Header()] = "",
    ) -> dict[str, Any]:
        """Signature: sha256=HMAC(secret, "{timestamp}.{raw body}")."""
        if not cfg.webhook_secret:
            raise HTTPException(503, "Webhook disabled: set WEBHOOK_SECRET")
        raw = await request.body()
        key = cfg.webhook_secret.get_secret_value().encode()
        want = (
            "sha256=" + hmac.new(key, x_timestamp.encode() + b"." + raw, hashlib.sha256).hexdigest()
        )
        if not hmac.compare_digest(want.encode(), x_signature.encode()):
            raise HTTPException(401, "Bad signature")
        if not x_timestamp.isdecimal() or abs(time.time() - int(x_timestamp)) > 300:
            raise HTTPException(401, "Stale timestamp")
        try:
            body = Intake.model_validate_json(raw)
        except ValidationError as e:
            raise HTTPException(422, "Expected {text, event_id}") from e
        run_id, created = store.create_run(body.text, cfg.llm_provider, body.event_id)
        if created:
            jobs.add_task(agent.process, run_id, body.text)
        return {"run_id": run_id, "duplicate": not created}

    return app
