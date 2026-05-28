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

    QDRANT_URL: str = "http://localhost:6333"
    QDRANT_COLLECTION: str = "wellspring"

    SITE_DIR: str = "data/site"
    CHUNK_SIZE_TOKENS: int = 500
    CHUNK_OVERLAP_TOKENS: int = 50
    TOP_K: int = 6

    EMBED_DIM: int = 768


settings = Settings()
