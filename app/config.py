"""Application settings. Any field can be overridden by an environment variable."""

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # Relative paths resolve against the working directory: run from the project root.
    DATABASE_URL: str = "sqlite+aiosqlite:///./fraud_audit.db"
    MODEL_PATH: str = "artifacts/xgb_fraud_model.joblib"
    METADATA_PATH: str = "artifacts/model_metadata.json"
