from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

HERE = Path(__file__).parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", env_ignore_empty=True)

    # "fake" is a deterministic offline stand-in: no key, no cost.
    llm_provider: Literal["fake", "anthropic", "openai"] = "fake"
    anthropic_api_key: SecretStr | None = None
    anthropic_model: str = "claude-sonnet-5-6"
    openai_api_key: SecretStr | None = None
    openai_model: str = "gpt-6.2-sol"
    openai_fallback_models: str = ""  # comma-separated, tried in order when the first is down

    db_path: Path = Path("data/intake.db")
    prompt_path: Path = HERE / "prompt.md"
    projects_path: Path = HERE / "projects.json"

    api_token: SecretStr | None = None  # unset: a random one is printed at startup
    webhook_secret: SecretStr | None = None  # unset: the webhook is disabled

    # Hard limits per run
    max_steps: int = 8
    max_run_tokens: int = 60_000
    ticket_approval_hours: float = 16

    # External writes are simulated until this is true
    live_actions: bool = False
    wp_url: str | None = None
    wp_user: str | None = None
    wp_app_password: SecretStr | None = None
    slack_bot_token: SecretStr | None = None
