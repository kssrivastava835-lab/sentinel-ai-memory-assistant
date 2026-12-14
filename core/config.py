from functools import lru_cache
from typing import Literal
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    openai_api_key: SecretStr = Field(..., description="OpenAI API key")
    llm_model: str = Field(default="gpt-4.1-mini")
    llm_temperature: float = Field(default=0.0, ge=0.0, le=1.0)
    llm_timeout_seconds: float = Field(default=30.0, ge=5.0, le=120.0)
    llm_max_retries: int = Field(default=2, ge=0, le=5)

    # Security & cost ceilings
    max_input_chars: int = Field(default=2000, ge=100, le=16000)
    max_context_tokens: int = Field(default=3000, ge=500, le=32000)
    max_output_tokens: int = Field(default=600, ge=64, le=4096)
    recursion_limit: int = Field(default=10, ge=4, le=50)

    # Per-user rate limiting
    rate_limit_requests: int = Field(default=15, ge=1, le=500)
    rate_limit_window_seconds: int = Field(default=60, ge=1, le=3600)

    # Long-term memory ceilings
    max_memories_per_user: int = Field(default=50, ge=5, le=1000)
    max_memory_chars: int = Field(default=300, ge=50, le=1000)

    # Rolling conversation summarization ceilings
    summary_trigger_messages: int = Field(default=8, ge=4, le=100)
    summary_keep_recent: int = Field(default=4, ge=2, le=50)
    max_summary_chars: int = Field(default=1200, ge=200, le=4000)

    # RAG sandbox & retrieval ceilings
    rag_workspace_dir: str = Field(default="docs")
    rag_max_file_bytes: int = Field(default=524288, ge=1024, le=5242880)
    rag_chunk_size: int = Field(default=500, ge=100, le=2000)
    rag_chunk_overlap: int = Field(default=80, ge=0, le=400)
    rag_top_k: int = Field(default=3, ge=1, le=10)
    max_rag_chunks_per_user: int = Field(default=200, ge=10, le=2000)

    # Persistence & database pooling
    storage_backend: Literal["memory", "postgres"] = Field(default="memory")
    postgres_uri: SecretStr | None = Field(default=None)
    postgres_pool_min_size: int = Field(default=1, ge=1, le=20)
    postgres_pool_max_size: int = Field(default=10, ge=1, le=50)
    postgres_connect_timeout: float = Field(default=10.0, ge=2.0, le=60.0)
    strict_msgpack: bool = Field(default=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
