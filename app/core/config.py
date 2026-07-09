import os
from pathlib import Path
from typing import Literal
from pydantic_settings import BaseSettings, SettingsConfigDict
from dotenv import load_dotenv

# Calculate absolute path to the .env file located at the project root
BASE_DIR = Path(__file__).resolve().parent.parent.parent
ENV_FILE = BASE_DIR / ".env"

# Explicitly load environment variables from the .env file and override any system-level environment variables
if ENV_FILE.exists():
    load_dotenv(dotenv_path=str(ENV_FILE), override=True)

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(ENV_FILE),
        env_file_encoding="utf-8",
        extra="ignore"
    )

    # API Keys
    GEMINI_API_KEY: str = ""
    OPENAI_API_KEY: str = ""
    GROQ_API_KEY: str = ""

    # Configurations
    LLM_PROVIDER: Literal["gemini", "openai", "groq"] = "gemini"
    GROQ_MODEL: str = "llama-3.1-8b-instant"
    DATABASE_URL: str = "sqlite:///./learning_assistant.db"
    LOG_LEVEL: str = "INFO"

    # Server Settings
    HOST: str = "127.0.0.1"
    PORT: int = 8000

settings = Settings()
