"""Configuration loader — reads YAML configs and environment variables."""

from pathlib import Path
from functools import lru_cache
import yaml
from dotenv import load_dotenv
from pydantic_settings import BaseSettings
from pydantic import Field

load_dotenv()
BASE_DIR = Path(__file__).resolve().parent.parent.parent
CONFIG_DIR = BASE_DIR / "configs"


class Settings(BaseSettings):
    """Application settings from environment variables."""
    anthropic_api_key: str = Field(default="", alias="ANTHROPIC_API_KEY")
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    llm_provider: str = Field(default="anthropic", alias="LLM_PROVIDER")
    chroma_persist_dir: str = Field(default="./data/chroma_db", alias="CHROMA_PERSIST_DIR")
    redis_host: str = Field(default="localhost", alias="REDIS_HOST")
    redis_port: int = Field(default=6379, alias="REDIS_PORT")
    sf_username: str = Field(default="", alias="SF_USERNAME")
    sf_password: str = Field(default="", alias="SF_PASSWORD")
    sf_security_token: str = Field(default="", alias="SF_SECURITY_TOKEN")
    sf_domain: str = Field(default="test", alias="SF_DOMAIN")
    mlflow_tracking_uri: str = Field(default="http://localhost:5000", alias="MLFLOW_TRACKING_URI")
    app_env: str = Field(default="development", alias="APP_ENV")
    model_dir: str = Field(default="./models", alias="MODEL_DIR")
    data_dir: str = Field(default="./data", alias="DATA_DIR")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    class Config:
        env_file = ".env"
        extra = "ignore"


@lru_cache()
def get_settings() -> Settings:
    return Settings()


def load_yaml(name: str) -> dict:
    path = CONFIG_DIR / f"{name}.yaml"
    with open(path) as f:
        return yaml.safe_load(f)


def get_model_config() -> dict:
    return load_yaml("model_config")


def get_app_config() -> dict:
    return load_yaml("app_config")
