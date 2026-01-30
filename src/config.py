"""
Configuration management for the trading agent.
"""
import os
from pathlib import Path
from typing import Literal, Optional, List
import yaml
from pydantic import Field, ConfigDict
from pydantic_settings import BaseSettings


class GeminiConfig(BaseSettings):
    """Gemini API configuration."""
    model_config = ConfigDict(extra='ignore')
    
    api_key: str = Field(default="", alias="GEMINI_API_KEY")
    model: str = "gemini-2.5-flash"


class DeepSeekConfig(BaseSettings):
    """DeepSeek API configuration."""
    model_config = ConfigDict(extra='ignore')
    
    api_key: str = ""
    model: str = "deepseek-chat"
    base_url: str = "https://api.deepseek.com"


class ScraperAccountConfig(BaseSettings):
    """Single Twitter account configuration."""
    model_config = ConfigDict(extra='ignore')
    
    username: str
    enabled: bool = True
    trust_score: float = 0.8
    cookies_file: str = "config/cookies.json"


class ScraperConfig(BaseSettings):
    """Twitter scraper configuration."""
    model_config = ConfigDict(extra='ignore')
    
    target_account: str = "vulturetrades"
    poll_interval_seconds: int = 45
    cookies_file: str = "config/cookies.json"
    accounts: List[ScraperAccountConfig] = Field(default_factory=list)


class IBKRConfig(BaseSettings):
    """Interactive Brokers configuration."""
    model_config = ConfigDict(extra='ignore')
    
    host: str = "127.0.0.1"
    port: int = 4001  # 7497=TWS Paper, 7496=TWS Live, 4001=IBGateway
    client_id: int = 1
    paper_trading: bool = True


class RiskConfig(BaseSettings):
    """Risk management configuration."""
    model_config = ConfigDict(extra='ignore')
    
    max_position_size_usd: float = 500.0
    daily_loss_limit_usd: float = 1000.0
    max_open_positions: int = 5
    duplicate_signal_window_minutes: int = 60
    stop_loss_pct: float = 0.50
    take_profit_pct: float = 2.00


class TradingConfig(BaseSettings):
    """Trade execution configuration."""
    model_config = ConfigDict(extra='ignore')
    
    auto_execute: bool = False
    default_quantity: int = 1
    order_type: Literal["MKT", "LMT"] = "MKT"
    require_market_open: bool = True


class NotificationsConfig(BaseSettings):
    """Notification configuration."""
    model_config = ConfigDict(extra='ignore')
    
    enabled: bool = True
    type: Literal["desktop", "telegram", "discord"] = "desktop"
    telegram_token: str = ""
    telegram_chat_id: str = ""
    discord_webhook: str = ""


class FinnhubConfig(BaseSettings):
    """Finnhub real-time data configuration."""
    model_config = ConfigDict(extra='ignore')
    
    api_key: str = ""
    default_symbols: List[str] = Field(default_factory=lambda: ["AAPL", "TSLA"])
    price_change_threshold: float = 0.01
    use_ai_trading: bool = True
    ai_check_interval: int = 30


class AIStockTraderConfig(BaseSettings):
    """AI Stock Trading configuration."""
    model_config = ConfigDict(extra='ignore')
    
    enabled: bool = True
    total_budget: float = 300.0         # Maximum total investment ($)
    max_per_trade: float = 30.0         # Maximum per stock purchase ($)
    analysis_interval: int = 3600       # Analyze every hour (seconds)
    min_confidence: int = 65            # Minimum confidence to execute trade
    stop_loss_pct: float = -10.0        # Stop-loss threshold (%)
    take_profit_pct: float = 20.0       # Take-profit threshold (%)


class LoggingConfig(BaseSettings):
    """Logging configuration."""
    model_config = ConfigDict(extra='ignore')
    
    level: str = "INFO"
    file: str = "logs/trading.log"
    max_size_mb: int = 10
    backup_count: int = 5


class Settings(BaseSettings):
    """Main application settings."""
    model_config = ConfigDict(extra='ignore')
    
    gemini: GeminiConfig = Field(default_factory=GeminiConfig)
    deepseek: DeepSeekConfig = Field(default_factory=DeepSeekConfig)
    scraper: ScraperConfig = Field(default_factory=ScraperConfig)
    ibkr: IBKRConfig = Field(default_factory=IBKRConfig)
    risk: RiskConfig = Field(default_factory=RiskConfig)
    trading: TradingConfig = Field(default_factory=TradingConfig)
    notifications: NotificationsConfig = Field(default_factory=NotificationsConfig)
    finnhub: FinnhubConfig = Field(default_factory=FinnhubConfig)
    ai_stock_trader: AIStockTraderConfig = Field(default_factory=AIStockTraderConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    ai_provider: Literal["gemini", "deepseek"] = "gemini"
    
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
    """Load settings from file or use defaults and store in global."""
    global _settings
    
    if settings_path is None:
        # Try default locations
        for path in ["config/settings.yaml", "settings.yaml"]:
            if Path(path).exists():
                settings_path = path
                break
    
    if settings_path and Path(settings_path).exists():
        _settings = Settings.from_yaml(settings_path)
    else:
        # Return defaults
        _settings = Settings()
    
    return _settings


# Global settings instance (lazy loaded)
_settings: Settings | None = None


def get_settings() -> Settings:
    """Get the global settings instance."""
    global _settings
    if _settings is None:
        _settings = load_settings()
    return _settings
