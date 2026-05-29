from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    OLLAMA_LM_URL: str = "http://192.168.50.46:11434"
    OLLAMA_EMBED_URL: str = "http://192.168.50.46:11435"
    EMBED_MODEL: str = "nomic-embed-text"
    LM_MODEL: str = "qwen2.5:7b"
    RERANK_MODEL: str = ""  # falls back to LM_MODEL when empty
    RERANK_ENABLED: bool = False  # opt-in: LLM-rerank live CLI/web queries
    RERANK_CANDIDATES: int = 20  # candidate pool to rerank down to TOP_K
    EXTRACT_MODEL: str = "qwen3:8b"   # stronger model for offline fact extraction
    EXTRACT_URL: str = ""             # falls back to OLLAMA_LM_URL
    EXTRACT_CONCURRENCY: int = 3      # bounded so the single-GPU box is not overloaded
    ROUTER_ENABLED: bool = True       # route structured queries to the fact store
    FACTS_DB: str = "data/facts/facts.db"  # SQLite fact store path

    QDRANT_URL: str = "http://localhost:6333"
    QDRANT_COLLECTION: str = "wellspring"

    SITE_DIR: str = "data/site"
    CHUNK_SIZE_TOKENS: int = 500
    CHUNK_OVERLAP_TOKENS: int = 50
    TOP_K: int = 6

    EMBED_DIM: int = 768


settings = Settings()
