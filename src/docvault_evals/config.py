"""Settings, read from environment variables (or a local `.env`)."""

from __future__ import annotations

from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    anthropic_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    # Local models through Ollama: free, and what the live eval workflow runs in CI.
    ollama_url: str = "http://localhost:11434"
    provider_timeout_s: float = 300.0

    corpus_dir: Path = ROOT / "data" / "corpus"
    golden_path: Path = ROOT / "data" / "golden" / "v1.jsonl"
    runs_dir: Path = ROOT / ".runs"

    # DocVault RAG over HTTP (the `http` target).
    docvault_rag_url: str = "http://localhost:8100"
    docvault_rag_api_key: SecretStr | None = None

    # OpenTelemetry: OTLP/HTTP endpoint, e.g. Phoenix at http://localhost:6006/v1/traces.
    otel_exporter_otlp_traces_endpoint: str | None = None
    otel_service_name: str = "docvault-evals"
    phoenix_url: str = "http://localhost:6006"
    phoenix_project: str = "docvault-evals"
    # For a Phoenix with auth enabled: sent on OTLP export and annotation calls.
    phoenix_api_key: SecretStr | None = None
