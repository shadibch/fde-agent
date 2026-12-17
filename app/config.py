"""Typed settings loaded from environment variables / .env (pydantic-settings)."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # LLM
    anthropic_api_key: str = ""
    llm_model: str = "claude-sonnet-5-5"
    llm_max_tokens: int = 1024
    llm_max_concurrency: int = 10  # semaphore: max parallel LLM calls per process
    agent_max_turns: int = 6  # safety cap on the tool-use loop
    timezone: str = "Asia/Qatar"

    # WhatsApp Cloud API (Meta)
    whatsapp_verify_token: str = ""
    whatsapp_app_secret: str = ""
    whatsapp_access_token: str = ""
    whatsapp_phone_number_id: str = ""
    whatsapp_api_version: str = "v21.0"

    # The customer's own system (e.g. clinic / booking API)
    backend_api_url: str = "http://localhost:8080"
    backend_api_token: str = ""

    # RAG (empty DATABASE_URL disables it)
    database_url: str = ""
    voyage_api_key: str = ""
    embedding_model: str = "voyage-multilingual-2"  # 1024 dims, good for Arabic
    rag_top_k: int = 4

    tool_timeout_seconds: float = 15.0


@lru_cache
def get_settings() -> Settings:
    return Settings()
