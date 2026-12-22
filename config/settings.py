from datetime import date, timedelta
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Database
    database_url: str = "postgresql://riskstream:riskstream@localhost:5432/riskstream"

    # Redis
    redis_url: str = "redis://localhost:6379/0"

    # Data generation
    random_seed: int = 42
    default_transaction_count: int = 500_000
    default_batch_size: int = 10_000

    # Date range (ISO strings so they're env-overridable)
    date_range_start: str = (date.today() - timedelta(days=90)).isoformat()
    date_range_end: str = date.today().isoformat()

    # Feature pipeline
    features_output_dir: str = "data/features"
    redis_key_ttl_seconds: int = 8 * 24 * 3600  # 8 days (7-day window + 1-day buffer)

    # MLflow
    mlflow_tracking_uri: str = "http://localhost:5001"
    mlflow_experiment_name: str = "riskstream-fraud-detection"
    model_name: str = "riskstream-fraud-detector"

    # Serving — best F1 on the validation split (models/training/evaluation.json)
    fraud_threshold: float = 0.84

    # Monitoring
    psi_drift_threshold: float = 0.2
    psi_window_hours: int = 24
    baseline_path: str = "data/monitoring/baseline.json"
    api_base_url: str = "http://localhost:8000"

    # Public deployment. The defaults suit local use; docker-compose.prod.yml sets all three.
    rate_limit_per_minute: int = 0  # per client on /predict, 0 = off
    admin_token: str = ""  # required in X-Admin-Token on /admin/* when set
    public_demo: bool = False  # no admin buttons, and drift never starts a retrain


settings = Settings()
