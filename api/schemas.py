"""
Pydantic Schemas for API Request/Response Validation.

Defines the data models for the FastAPI endpoints.
"""

from typing import Dict, List, Optional, Any
from pydantic import BaseModel, Field, validator
import re


class PredictionRequest(BaseModel):
    """Request model for /predict endpoint."""
    
    video_url: Optional[str] = Field(
        None,
        description="YouTube video URL (e.g., https://youtube.com/watch?v=...)"
    )
    video_id: Optional[str] = Field(
        None,
        description="YouTube video ID (11 characters)"
    )
    model: Optional[str] = Field(
        None,
        description="Model to use for prediction (e.g., 'random_forest', 'gradient_boosting')"
    )
    
    @validator('video_id')
    def validate_video_id(cls, v):
        if v and not re.match(r'^[a-zA-Z0-9_-]{11}$', v):
            raise ValueError('Invalid video ID format')
        return v
    
    @validator('video_url')
    def validate_video_url(cls, v):
        if v and 'youtube' not in v.lower() and 'youtu.be' not in v.lower():
            raise ValueError('Must be a valid YouTube URL')
        return v
    
    def get_video_identifier(self) -> str:
        """Get video URL or ID for processing."""
        return self.video_url or self.video_id
    
    class Config:
        json_schema_extra = {
            "example": {
                "video_url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
            }
        }


class FeatureBreakdown(BaseModel):
    """Feature breakdown in prediction response."""
    
    view_growth_rate: float = Field(description="Views per hour")
    like_velocity: float = Field(description="Likes per hour")
    comment_velocity: float = Field(description="Comments per hour")
    engagement_ratio: float = Field(description="(likes + comments) / views")
    view_acceleration: float = Field(description="Rate of change in view growth")
    engagement_acceleration: float = Field(description="Rate of change in engagement")
    early_view_growth: float = Field(description="Growth in first 24 hours")
    peak_velocity: float = Field(description="Maximum growth rate observed")
    mean_sentiment: float = Field(description="Average comment sentiment (-1 to 1)")
    sentiment_positivity_ratio: float = Field(description="Ratio of positive comments")
    
    class Config:
        json_schema_extra = {
            "example": {
                "view_growth_rate": 1250.5,
                "like_velocity": 45.2,
                "comment_velocity": 12.8,
                "engagement_ratio": 0.045,
                "view_acceleration": 15.3,
                "engagement_acceleration": 0.0012,
                "early_view_growth": 980.2,
                "peak_velocity": 2100.0,
                "mean_sentiment": 0.45,
                "sentiment_positivity_ratio": 0.72
            }
        }


class VideoMetadata(BaseModel):
    """Video metadata in prediction response."""
    
    video_id: str
    title: str
    channel_title: str
    published_at: Optional[str] = None
    duration_seconds: Optional[int] = None
    
    class Config:
        json_schema_extra = {
            "example": {
                "video_id": "dQw4w9WgXcQ",
                "title": "Sample Video Title",
                "channel_title": "Sample Channel",
                "published_at": "2024-01-15T12:00:00Z",
                "duration_seconds": 213
            }
        }


class EngagementSnapshot(BaseModel):
    """Single engagement data point."""
    
    timestamp: str
    hours_since_publish: float
    view_count: int
    like_count: int
    comment_count: int


class PredictionResponse(BaseModel):
    """Response model for /predict endpoint."""
    
    video_id: str = Field(description="YouTube video ID")
    viral_probability: float = Field(
        ge=0, le=1,
        description="Probability of video going viral (0-1)"
    )
    classification: str = Field(
        description="Viral or Non-Viral classification"
    )
    confidence: float = Field(
        ge=0, le=1,
        description="Model confidence in prediction"
    )
    model_used: str = Field(description="Name of ML model used")
    
    video_metadata: Optional[VideoMetadata] = None
    features: Optional[Dict[str, float]] = Field(
        None,
        description="Extracted feature values"
    )
    feature_importance: Optional[Dict[str, float]] = Field(
        None,
        description="Feature importance rankings"
    )
    engagement_history: Optional[List[EngagementSnapshot]] = Field(
        None,
        description="Engagement data points over time"
    )
    
    class Config:
        json_schema_extra = {
            "example": {
                "video_id": "dQw4w9WgXcQ",
                "viral_probability": 0.85,
                "classification": "Viral",
                "confidence": 0.92,
                "model_used": "gradient_boosting",
                "video_metadata": {
                    "video_id": "dQw4w9WgXcQ",
                    "title": "Sample Video",
                    "channel_title": "Sample Channel"
                },
                "features": {
                    "view_growth_rate": 1250.5,
                    "engagement_ratio": 0.045
                }
            }
        }


class HealthResponse(BaseModel):
    """Response model for /health endpoint."""
    
    status: str = Field(description="API status")
    model_loaded: bool = Field(description="Whether ML model is loaded")
    models_available: List[str] = Field(
        description="List of available models"
    )
    database_connected: bool = Field(description="Database connection status")
    youtube_api_configured: bool = Field(
        description="Whether YouTube API is configured"
    )
    
    class Config:
        json_schema_extra = {
            "example": {
                "status": "healthy",
                "model_loaded": True,
                "models_available": ["random_forest", "gradient_boosting"],
                "database_connected": True,
                "youtube_api_configured": True
            }
        }


class TrainRequest(BaseModel):
    """Request model for /train endpoint."""
    
    generate_synthetic: bool = Field(
        default=True,
        description="Generate synthetic data if database is empty"
    )
    num_videos: int = Field(
        default=100,
        ge=10, le=1000,
        description="Number of synthetic videos to generate"
    )
    tune_hyperparams: bool = Field(
        default=False,
        description="Perform hyperparameter tuning"
    )


class TrainResponse(BaseModel):
    """Response model for /train endpoint."""
    
    status: str
    models_trained: List[str]
    training_results: Dict[str, Any]
    message: str


class ErrorResponse(BaseModel):
    """Standard error response."""
    
    error: str
    detail: Optional[str] = None
    
    class Config:
        json_schema_extra = {
            "example": {
                "error": "Video not found",
                "detail": "The requested video ID does not exist or is private"
            }
        }
