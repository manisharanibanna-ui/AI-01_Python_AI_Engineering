"""Application configuration loaded from environment variables."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Store application settings with safe default values."""

    app_name: str = "AI Engineering Lab"
    api_base_url: str = "https://example.com"
    api_timeout: float = 10.0
    max_retries: int = 3
    api_key: str | None = None

    model_config = SettingsConfigDict(
        env_prefix="AI_LAB_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


def get_settings() -> Settings:
    """Create and return an application settings instance."""
    return Settings()
