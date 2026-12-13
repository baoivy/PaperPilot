from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="PAPERPILOT_", env_file=".env", extra="ignore")

    data_dir: Path = Path("./data")
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "paper_chunks_ollama_qwen3_0_6b"
    embedding_provider: Literal["ollama", "sentence_transformers", "hashing"] = "ollama"
    embedding_model: str = "qwen3-embedding:0.6b"
    embedding_base_url: str = "http://localhost:11434"
    embedding_batch_size: int = Field(default=8, ge=1)
    embedding_timeout_seconds: float = Field(default=120.0, gt=0)
    embedding_query_instruction: str = "Given a web search query, retrieve relevant passages that answer the query"
    reranker_model: str = "Qwen/Qwen3-Reranker-0.6B"
    reranker_enabled: bool = True
    reranker_batch_size: int = Field(default=4, ge=1)
    reranker_top_n: int = Field(default=20, ge=1)
    reranker_max_length: int = Field(default=1024, ge=1)
    llm_provider: str = "ollama"
    llm_base_url: str = "http://localhost:11434/v1"
    llm_api_key: str = ""
    llm_model: str = "qwen3.5:9b"
    planner_timeout_seconds: float = Field(default=60, gt=0)
    max_iterations: int = 3
    min_evidence: int = 2
    allow_model_downloads: bool = True
    dense_weight: float = 0.55
    top_k: int = 8
    max_discovered_papers: int = 5
    discovery_results_per_query: int = 5
    discovery_timeout_seconds: float = 8.0
    memory_db_path: Path | None = None


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    return settings
