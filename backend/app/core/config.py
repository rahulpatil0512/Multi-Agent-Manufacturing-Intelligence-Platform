"""
Core configuration module.
Reads all settings from environment variables.
Uses Pydantic for validation so missing required vars fail early with clear messages.
"""

from functools import lru_cache
from typing import List, Optional
from pydantic_settings import BaseSettings
from pydantic import Field, field_validator


class Settings(BaseSettings):
    """
    All application settings loaded from environment variables.
    Pydantic will raise a clear error if a required variable is missing.
    """

    # --- Application ---
    app_env: str = Field(default="development", alias="APP_ENV")
    app_host: str = Field(default="0.0.0.0", alias="APP_HOST")
    app_port: int = Field(default=8000, alias="APP_PORT")
    debug: bool = Field(default=False, alias="DEBUG")
    secret_key: str = Field(default="change-me-in-production", alias="SECRET_KEY")

    # --- Database ---
    database_url: str = Field(
        default="postgresql+asyncpg://manufacturing_user:manufacturing_pass@localhost:5432/manufacturing_ai",
        alias="DATABASE_URL"
    )
    postgres_host: str = Field(default="localhost", alias="POSTGRES_HOST")
    postgres_port: int = Field(default=5432, alias="POSTGRES_PORT")
    postgres_db: str = Field(default="manufacturing_ai", alias="POSTGRES_DB")
    postgres_user: str = Field(default="manufacturing_user", alias="POSTGRES_USER")
    postgres_password: str = Field(default="manufacturing_pass", alias="POSTGRES_PASSWORD")

    # --- Redis ---
    redis_url: str = Field(default="redis://localhost:6379/0", alias="REDIS_URL")
    redis_host: str = Field(default="localhost", alias="REDIS_HOST")
    redis_port: int = Field(default=6379, alias="REDIS_PORT")

    # --- Qdrant ---
    qdrant_host: str = Field(default="localhost", alias="QDRANT_HOST")
    qdrant_port: int = Field(default=6333, alias="QDRANT_PORT")
    qdrant_collection_name: str = Field(
        default="manufacturing_knowledge", alias="QDRANT_COLLECTION_NAME"
    )

    # --- LLM API Keys (all optional — system degrades gracefully) ---
    anthropic_api_key: Optional[str] = Field(default=None, alias="ANTHROPIC_API_KEY")
    openai_api_key: Optional[str] = Field(default=None, alias="OPENAI_API_KEY")
    gemini_api_key: Optional[str] = Field(default=None, alias="GEMINI_API_KEY")
    groq_api_key: Optional[str] = Field(default=None, alias="GROQ_API_KEY")

    # --- LLM Model Configuration ---
    coordinator_model: str = Field(default="claude-sonnet-4-20250514", alias="COORDINATOR_MODEL")
    coordinator_provider: str = Field(default="anthropic", alias="COORDINATOR_PROVIDER")

    ticket_agent_model: str = Field(default="gpt-4.1-mini", alias="TICKET_AGENT_MODEL")
    ticket_agent_provider: str = Field(default="openai", alias="TICKET_AGENT_PROVIDER")

    knowledge_agent_model: str = Field(default="gemini-2.0-flash", alias="KNOWLEDGE_AGENT_MODEL")
    knowledge_agent_provider: str = Field(default="gemini", alias="KNOWLEDGE_AGENT_PROVIDER")

    communication_agent_model: str = Field(
        default="claude-haiku-4-5", alias="COMMUNICATION_AGENT_MODEL"
    )
    communication_agent_provider: str = Field(
        default="anthropic", alias="COMMUNICATION_AGENT_PROVIDER"
    )

    fast_classification_model: str = Field(
        default="llama-3.1-8b-instant", alias="FAST_CLASSIFICATION_MODEL"
    )
    fast_classification_provider: str = Field(
        default="groq", alias="FAST_CLASSIFICATION_PROVIDER"
    )

    # --- Fallback LLM ---
    fallback_provider: str = Field(default="groq", alias="FALLBACK_PROVIDER")
    fallback_model: str = Field(default="llama-3.1-8b-instant", alias="FALLBACK_MODEL")

    # --- ML Model Paths ---
    failure_predictor_path: str = Field(
        default="models/failure_predictor.pkl", alias="FAILURE_PREDICTOR_PATH"
    )
    failure_type_model_path: str = Field(
        default="models/failure_type_classifier.pkl", alias="FAILURE_TYPE_MODEL_PATH"
    )
    anomaly_detector_path: str = Field(
        default="models/anomaly_detector.pkl", alias="ANOMALY_DETECTOR_PATH"
    )
    scaler_path: str = Field(default="models/feature_scaler.pkl", alias="SCALER_PATH")
    label_encoder_path: str = Field(
        default="models/label_encoder.pkl", alias="LABEL_ENCODER_PATH"
    )

    # --- Embeddings ---
    embedding_model: str = Field(default="all-MiniLM-L6-v2", alias="EMBEDDING_MODEL")

    # --- CORS ---
    allowed_origins: str = Field(
        default="http://localhost:3000,http://localhost:5173", alias="ALLOWED_ORIGINS"
    )

    # --- Logging ---
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    log_format: str = Field(default="json", alias="LOG_FORMAT")


    @field_validator("anthropic_api_key", "openai_api_key", "gemini_api_key", "groq_api_key", mode="before")
    @classmethod
    def empty_str_to_none(cls, v):
        """Treat empty or placeholder API keys as None so fallback logic works."""
        if not isinstance(v, str):
            return v
        if v.strip() == "":
            return None
        placeholders = ("sk-ant-your", "sk-your", "your-", "gsk_your", "your_key")
        if any(v.startswith(p) for p in placeholders):
            return None
        return v

    @property
    def cors_origins(self) -> List[str]:
        """Parse comma-separated CORS origins into a list."""
        return [origin.strip() for origin in self.allowed_origins.split(",")]

    def get_available_providers(self) -> List[str]:
        """Return list of LLM providers that have API keys configured."""
        available = []
        if self.anthropic_api_key:
            available.append("anthropic")
        if self.openai_api_key:
            available.append("openai")
        if self.gemini_api_key:
            available.append("gemini")
        if self.groq_api_key:
            available.append("groq")
        return available

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        # Allow extra fields so old env files don't break new versions
        extra = "ignore"


@lru_cache()
def get_settings() -> Settings:
    """
    Returns cached settings instance.
    Using lru_cache means .env is only read once at startup.
    """
    return Settings()


# Convenient module-level access
settings = get_settings()
