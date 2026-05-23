"""
Configuration Management for YouTube Virality Predictor

Uses pydantic-settings for environment variable parsing and validation.
All configuration is centralized here for easy management.
"""

from pydantic_settings import BaseSettings
from pydantic import Field
from typing import Literal
from pathlib import Path


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # YouTube API
    youtube_api_key: str = Field(
        default="",
        description="YouTube Data API v3 key"
    )
    
    # Database
    database_url: str = Field(
        default="sqlite:///./data/youtube_data.db",
        description="Database connection URL"
    )
    
    # Model Configuration
    default_model: Literal["random_forest", "gradient_boosting", "lstm"] = Field(
        default="gradient_boosting",
        description="Default ML model for predictions"
    )
    
    # Data Collection Settings
    collection_interval_hours: int = Field(
        default=6,
        description="Hours between data collection runs"
    )
    observation_window_hours: int = Field(
        default=72,
        description="Total observation window in hours"
    )
    early_window_hours: int = Field(
        default=24,
        description="Early window for initial metrics"
    )
    
    # Virality Labeling
    viral_percentile_threshold: int = Field(
        default=90,
        ge=50, le=99,
        description="Percentile threshold for viral classification"
    )
    viral_growth_rate_multiplier: float = Field(
        default=2.0,
        ge=1.0,
        description="Multiplier above average for viral classification"
    )
    
    # API Configuration
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000)
    debug: bool = Field(default=False)
    
    # Logging
    log_level: str = Field(default="INFO")
    
    # Paths
    @property
    def project_root(self) -> Path:
        """Get project root directory."""
        return Path(__file__).parent.parent
    
    @property
    def models_dir(self) -> Path:
        """Get models directory."""
        return self.project_root / "models"
    
    @property
    def data_dir(self) -> Path:
        """Get data directory."""
        return self.project_root / "data"
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False


# Global settings instance
settings = Settings()
