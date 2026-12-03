"""Configuration and LLM construction.

Everything provider-specific lives here. The rest of the application only ever
asks for "a chat model" and never knows or cares which vendor is behind it.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load .env into os.environ so provider SDKs (which read ANTHROPIC_API_KEY /
# OPENAI_API_KEY directly) can find the credentials. The agent itself never
# reads these values -- see the note in the README about secret handling.
load_dotenv(PROJECT_ROOT / ".env")


class Settings(BaseSettings):
    """Runtime settings, all overridable from the environment or a .env file."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- LLM -------------------------------------------------------------
    # Default is a local Ollama model: no API key, no account, no cost.
    llm_provider: str = "ollama"
    llm_model: str = "qwen2.5-coder:7b"
    llm_temperature: float = 0.0

    # Ollama-only. Ollama defaults to a 4096-token context window, which the
    # Coder's prompt (plan + full file contents) blows past easily -- and when
    # it does, Ollama silently truncates the *start* of the prompt, so the
    # model loses its instructions and returns confident nonsense. Raising this
    # is not a tuning nicety; without it the agent quietly breaks.
    ollama_num_ctx: int = 16384
    # Hard cap on tokens generated per call. The request timeout below does NOT
    # stop a model that has degenerated into a repeating loop: tokens keep
    # streaming, so the connection is never idle. Observed in practice -- a
    # Coder call ran for 20+ minutes. This cap is what actually ends it.
    ollama_num_predict: int = 6144
    ollama_base_url: str = "http://localhost:11434"
    # A hard ceiling on one generation. Without it, a model that degenerates
    # into a repeating loop hangs the graph forever instead of failing.
    ollama_request_timeout: float = 300.0

    # --- Workspace -------------------------------------------------------
    # The ONLY directory the agent is allowed to read from or write to.
    workspace_dir: Path = PROJECT_ROOT / "workspace" / "target_repo"

    # --- Limits ----------------------------------------------------------
    # Repair rounds (debugger or reviewer sending the Coder back) before the
    # graph gives up and reports. Bounds cost and guarantees termination.
    max_iterations: int = 3
    max_relevant_files: int = 6
    test_timeout_seconds: int = 120
    # Character budget for file contents in one Coder/Debugger prompt. Files
    # past the budget are shown as an outline instead of in full. ~4 chars per
    # token, so 40k chars fits comfortably inside OLLAMA_NUM_CTX=16384.
    max_context_chars: int = 40_000
    # Character budget for the structural repo map given to Planner/Analyst.
    repo_map_chars: int = 12_000

    # --- Behaviour -------------------------------------------------------
    # Implement a multi-step plan one step per LLM call instead of all at once.
    # Smaller, focused generations are far more reliable for complex changes.
    coder_step_by_step: bool = True
    # LLM code review once tests pass; can send the Coder back for fixes.
    enable_review: bool = True

    # --- Observability ---------------------------------------------------
    log_level: str = "INFO"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


class ProviderNotReadyError(RuntimeError):
    """The configured provider cannot be used yet. Message says how to fix it."""


class MissingCredentialsError(ProviderNotReadyError):
    """The configured provider has no API key in the environment."""


# The one place in the codebase that is allowed to know provider names.
# Used only to produce a helpful error before we make a doomed API call.
_PROVIDER_KEY_ENV = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "google_genai": "GOOGLE_API_KEY",
    "groq": "GROQ_API_KEY",
    "mistralai": "MISTRAL_API_KEY",
}


def _check_ollama_ready() -> None:
    """Confirm the local Ollama server is up and the model is pulled."""
    import httpx

    settings = get_settings()
    url = settings.ollama_base_url.rstrip("/")
    try:
        response = httpx.get(f"{url}/api/tags", timeout=5.0)
        response.raise_for_status()
    except Exception as exc:
        raise ProviderNotReadyError(
            f"Cannot reach the Ollama server at {url} ({exc.__class__.__name__}).\n"
            "Start it with:  ollama serve"
        ) from exc

    installed = {m["name"] for m in response.json().get("models", [])}
    wanted = settings.llm_model
    # "llama3.2" and "llama3.2:latest" are the same model to Ollama.
    if wanted not in installed and f"{wanted}:latest" not in installed:
        available = ", ".join(sorted(installed)) or "(none)"
        raise ProviderNotReadyError(
            f"Ollama model {wanted!r} is not installed.\n"
            f"Pull it with:  ollama pull {wanted}\n"
            f"Installed models: {available}"
        )


def check_provider_ready() -> None:
    """Raise early and clearly rather than 40 lines deep inside a node."""
    settings = get_settings()
    provider = settings.llm_provider.lower()

    if provider == "ollama":
        _check_ollama_ready()
        return

    env_var = _PROVIDER_KEY_ENV.get(provider)
    if env_var and not os.getenv(env_var):
        raise MissingCredentialsError(
            f"{env_var} is not set, but LLM_PROVIDER={settings.llm_provider}.\n"
            f"Copy .env.example to .env and fill in your key, or export {env_var}."
        )


def _provider_kwargs() -> dict:
    """Provider-specific knobs, confined to this module by design."""
    settings = get_settings()
    if settings.llm_provider.lower() == "ollama":
        return {
            "num_ctx": settings.ollama_num_ctx,
            "num_predict": settings.ollama_num_predict,
            "base_url": settings.ollama_base_url,
            "client_kwargs": {"timeout": settings.ollama_request_timeout},
        }
    return {}


@lru_cache(maxsize=1)
def get_llm() -> BaseChatModel:
    """Build the chat model described by the environment.

    ``init_chat_model`` is LangChain's provider-agnostic factory, so switching
    from Anthropic to OpenAI (or anything else it supports) is a .env change,
    not a code change.
    """
    settings = get_settings()
    check_provider_ready()
    logging.getLogger(__name__).info(
        "LLM: provider=%s model=%s temperature=%s",
        settings.llm_provider,
        settings.llm_model,
        settings.llm_temperature,
    )
    return init_chat_model(
        settings.llm_model,
        model_provider=settings.llm_provider,
        temperature=settings.llm_temperature,
        **_provider_kwargs(),
    )
