"""
AI Travel Concierge – Backend Configuration
Centralized settings using Pydantic for validation and .env loading.
"""

from pydantic_settings import BaseSettings
from functools import lru_cache
import os


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # API Keys
    gemini_api_key: str = ""

    # Server
    backend_port: int = 8000
    backend_host: str = "0.0.0.0"

    # Database
    database_url: str = "sqlite+aiosqlite:///./travel_concierge.db"

    # LLM
    llm_model: str = "gemini-2.0-flash"
    llm_temperature: float = 0.7
    llm_max_tokens: int = 4096
    llm_max_history_messages: int = 12
    llm_max_message_chars: int = 3000
    llm_max_rag_context_chars: int = 8000
    llm_max_input_chars: int = 18000
    llm_rag_top_k: int = 3
    llm_rate_limit_retries: int = 1
    llm_rate_limit_retry_delays: str = "2,5"

    # ChromaDB
    chroma_persist_dir: str = "./chroma_data"

    # CORS
    cors_origins: list[str] = [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]

    # Logging
    log_level: str = "INFO"

    # Uploads
    upload_dir: str = "./uploads"
    max_upload_size_mb: int = 10

    model_config = {
        "env_file": os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".env"),
        "env_file_encoding": "utf-8",
        "extra": "ignore",
    }


@lru_cache()
def get_settings() -> Settings:
    """Get cached application settings."""
    return Settings()
