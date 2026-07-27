from pathlib import Path
from tempfile import gettempdir

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration loaded from environment variables or `.env`."""

    # Values below can be overridden with matching environment variables.
    google_api_key: str = ""
    gemini_model: str = "gemini-3.1-flash-lite"
    # Uploads are temporary because this MVP intentionally has no persistent
    # storage. The OS temp directory is writable in local/sandboxed runtimes.
    upload_dir: Path = Path(gettempdir()) / "complaint-assistant" / "uploads"
    max_revisions: int = 2

    # Pydantic Settings also reads a local .env file during development.
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


# A shared, validated settings object imported throughout the application.
settings = Settings()
