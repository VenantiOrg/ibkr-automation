"""
Configuration management for the trading agent.
"""
import os
from pathlib import Path
from typing import Literal
import yaml
from pydantic import Field
from pydantic_settings import BaseSettings


class GeminiConfig(BaseSettings):
    """Gemini API configuration."""
    api_key: str = Field(default="", alias="GEMINI_API_KEY")
    model: str = "gemini-2.0-flash"


class ScraperConfig(BaseSettings):
    """Twitter scraper configuration."""
    target_account: str = "vulturetrades"
    poll_interval_seconds: int = 45
    cookies_file: str = "config/cookies.json"


class IBKRConfig(BaseSettings):
    """Interactive Brokers configuration."""
    host: str = "127.0.0.1"
    port: int = 7497  # 7497=TWS Paper, 7496=TWS Live
    client_id: int = 1
    paper_trading: bool = True


class RiskConfig(BaseSettings):
    """Risk management configuration."""
    max_position_size_usd: float = 500.0
    daily_loss_limit_usd: float = 1000.0
    max_open_positions: int = 5
    duplicate_signal_window_minutes: int = 60


class TradingConfig(BaseSettings):
    """Trade execution configuration."""
    auto_execute: bool = False
    default_quantity: int = 1
    order_type: Literal["MKT", "LMT"] = "MKT"


class NotificationsConfig(BaseSettings):
    """Notification configuration."""
    enabled: bool = True
    type: Literal["desktop", "telegram", "discord"] = "desktop"
    telegram_token: str = ""
    telegram_chat_id: str = ""
    discord_webhook: str = ""


class LoggingConfig(BaseSettings):
    """Logging configuration."""
    level: str = "INFO"
    file: str = "logs/trading.log"
    max_size_mb: int = 10
    backup_count: int = 5


class Settings(BaseSettings):
    """Main application settings."""
    gemini: GeminiConfig = Field(default_factory=GeminiConfig)
    scraper: ScraperConfig = Field(default_factory=ScraperConfig)
    ibkr: IBKRConfig = Field(default_factory=IBKRConfig)
    risk: RiskConfig = Field(default_factory=RiskConfig)
    trading: TradingConfig = Field(default_factory=TradingConfig)
    notifications: NotificationsConfig = Field(default_factory=NotificationsConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    
    @classmethod
    def from_yaml(cls, path: str | Path) -> "Settings":
        """Load settings from YAML file."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Settings file not found: {path}")
        
        with open(path) as f:
            data = yaml.safe_load(f)
        
        # Replace environment variable placeholders
        data = cls._resolve_env_vars(data)
        
        return cls(**data)
    
    @classmethod
    def _resolve_env_vars(cls, data: dict) -> dict:
        """Recursively resolve ${VAR} placeholders."""
        if isinstance(data, dict):
            return {k: cls._resolve_env_vars(v) for k, v in data.items()}
        elif isinstance(data, list):
            return [cls._resolve_env_vars(v) for v in data]
        elif isinstance(data, str) and data.startswith("${") and data.endswith("}"):
            env_var = data[2:-1]
            return os.getenv(env_var, "")
        return data


def load_settings(settings_path: str | Path = None) -> Settings:
    """Load settings from file or use defaults."""
    if settings_path is None:
        # Try default locations
        for path in ["config/settings.yaml", "settings.yaml"]:
            if Path(path).exists():
                settings_path = path
                break
    
    if settings_path and Path(settings_path).exists():
        return Settings.from_yaml(settings_path)
    
    # Return defaults
    return Settings()


# Global settings instance (lazy loaded)
_settings: Settings | None = None


def get_settings() -> Settings:
    """Get the global settings instance."""
    global _settings
    if _settings is None:
        _settings = load_settings()
    return _settings
