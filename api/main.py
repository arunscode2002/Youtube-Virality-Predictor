"""
FastAPI Backend for YouTube Virality Predictor.

Provides REST API endpoints for:
- Video virality prediction
- System health checks
- Model training triggers
- Engagement history retrieval
"""

import asyncio
from pathlib import Path
from typing import Optional
from contextlib import asynccontextmanager
from datetime import datetime

from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from fastapi.middleware.cors import CORSMiddleware

from config.settings import settings
from utils.helpers import get_logger, extract_video_id, calculate_hours_since
from api.schemas import (
    PredictionRequest,
    PredictionResponse,
    HealthResponse,
    TrainRequest,
    TrainResponse,
    ErrorResponse,
    VideoMetadata,
    EngagementSnapshot
)
from api.youtube_client import (
    get_youtube_client,
    YouTubeAPIError,
    VideoNotFoundError
)
from data.database import db_manager, init_database
from data.collector import DataCollector
from features.extractor import FeatureExtractor
from features.sentiment import analyze_video_sentiment
from ml.train import TrainingPipeline, train_models


logger = get_logger(__name__)


# Global instances
youtube_client = None
training_pipeline = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    global youtube_client, training_pipeline
    
    logger.info("Starting YouTube Virality Predictor API...")
    
    # Initialize database
    init_database()
    
    # Initialize YouTube client
    youtube_client = get_youtube_client()
    
    # Load trained models
    training_pipeline = TrainingPipeline()
    load_results = training_pipeline.load_all_models()
    
    loaded_count = sum(1 for v in load_results.values() if v)
    logger.info(f"Loaded {loaded_count} models")
    
    yield
    
    logger.info("Shutting down API...")


# Create FastAPI app
app = FastAPI(
    title="YouTube Virality Predictor API",
    description="""
    Predicts whether a YouTube video will go viral based on 
    early engagement growth patterns using machine learning.
    
    ## Features
    - **Prediction**: Get viral probability for any YouTube video
    - **Feature Analysis**: View extracted engagement features
    - **Model Training**: Train on new data
    
    ## Models
    - Random Forest
    - Gradient Boosting
    - LSTM (Neural Network)
    """,
    version="1.0.0",
    lifespan=lifespan
)


# Add CORS middleware for dashboard access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==================== Health Endpoint ====================

@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["System"],
    summary="Check API health status"
)
async def health_check():
    """
    Get the current health status of the API.
    
    Returns information about:
    - Overall API status
    - Loaded ML models
    - Database connection
    - YouTube API configuration
    """
    models_available = []
    model_loaded = False
    
    if training_pipeline:
        for name, model in training_pipeline.models.items():
            if model.is_trained:
                models_available.append(name)
                model_loaded = True
    
    return HealthResponse(
        status="healthy",
        model_loaded=model_loaded,
        models_available=models_available,
        database_connected=True,  # Would add actual check
        youtube_api_configured=youtube_client.is_configured if youtube_client else False
    )


# ==================== Prediction Endpoint ====================

@app.post(
    "/predict",
    response_model=PredictionResponse,
    responses={
        400: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
        500: {"model": ErrorResponse}
    },
    tags=["Prediction"],
    summary="Predict virality of a YouTube video"
)
async def predict_virality(request: PredictionRequest):
    """
    Predict whether a YouTube video will go viral.
    
    Accepts either a YouTube video URL or video ID.
    
    Returns:
    - **viral_probability**: Probability from 0 to 1
    - **classification**: "Viral" or "Non-Viral"
    - **confidence**: Model confidence in prediction
    - **features**: Extracted engagement features
    - **feature_importance**: Which features matter most
    """
    # Validate input
    video_identifier = request.get_video_identifier()
    if not video_identifier:
        raise HTTPException(
            status_code=400,
            detail="Either video_url or video_id must be provided"
        )
    
    video_id = extract_video_id(video_identifier)
    if not video_id:
        raise HTTPException(
            status_code=400,
            detail="Invalid YouTube video URL or ID"
        )
    
    try:
        # Fetch video data
        video_data = youtube_client.get_full_video_data(video_id)
        statistics = video_data['statistics']
        comments = video_data.get('comments', [])
        
        # Calculate time since publish for accurate features
        published_at_str = video_data.get('published_at')
        if published_at_str:
            try:
                # Handle 'Z' if present for fromisoformat compatibility in older python
                # But Python 3.11+ handles Z fine. Just in case:
                published_at_str = published_at_str.replace('Z', '+00:00')
                published_at = datetime.fromisoformat(published_at_str)
                hours_since_publish = calculate_hours_since(published_at)
            except ValueError:
                logger.warning(f"Could not parse publish date: {published_at_str}")
                hours_since_publish = 0
        else:
            hours_since_publish = 0

        # Create engagement snapshot for feature extraction
        current_snapshot = {
            'video_id': video_id,
            'view_count': int(statistics.get('view_count', 0)),
            'like_count': int(statistics.get('like_count', 0)),
            'comment_count': int(statistics.get('comment_count', 0)),
            'hours_since_publish': hours_since_publish,
            'timestamp': statistics.get('timestamp', datetime.now().isoformat())
        }
        
        # Check if we have historical data
        historical = await db_manager.get_engagement_history(video_id)
        
        if historical:
            snapshots = historical + [current_snapshot]
        else:
            # If no history, assume video started at 0 views at time 0
            if hours_since_publish > 0:
                start_snapshot = {
                    'video_id': video_id,
                    'view_count': 0,
                    'like_count': 0,
                    'comment_count': 0,
                    'hours_since_publish': 0,
                    'timestamp': published_at_str
                }
                snapshots = [start_snapshot, current_snapshot]
            else:
                snapshots = [current_snapshot]
        
        # Extract features
        feature_extractor = FeatureExtractor()
        features = feature_extractor.extract_features(snapshots, comments)
        features_array = feature_extractor.extract_features_for_model(snapshots, comments)
        
        # Make prediction
        if not training_pipeline or not any(m.is_trained for m in training_pipeline.models.values()):
            # No trained model - return based on heuristics
            logger.warning("No trained model available, using heuristic prediction")
            engagement_ratio = features.get('engagement_ratio', 0)
            viral_prob = min(1.0, engagement_ratio * 10)  # Simple heuristic
            classification = "Viral" if viral_prob > 0.5 else "Non-Viral"
            confidence = 0.5
            model_used = "heuristic"
            feature_importance = {}
        else:
            prediction, viral_prob, confidence, model_used = training_pipeline.predict(
                features_array,
                model_name=request.model
            )
            classification = "Viral" if prediction == 1 else "Non-Viral"
            
            # Get feature importance
            try:
                model = training_pipeline.models[model_used]
                feature_importance = model.get_feature_importance()
            except Exception:
                feature_importance = {}
        
        # Build response
        response = PredictionResponse(
            video_id=video_id,
            viral_probability=round(viral_prob, 4),
            classification=classification,
            confidence=round(confidence, 4),
            model_used=model_used,
            video_metadata=VideoMetadata(
                video_id=video_id,
                title=video_data.get('title', ''),
                channel_title=video_data.get('channel_title', ''),
                published_at=video_data.get('published_at'),
                duration_seconds=video_data.get('duration_seconds')
            ),
            features=features,
            feature_importance=feature_importance,
            engagement_history=[
                EngagementSnapshot(
                    timestamp=s.get('timestamp', ''),
                    hours_since_publish=s.get('hours_since_publish', 0) or 0,
                    view_count=s['view_count'],
                    like_count=s['like_count'],
                    comment_count=s['comment_count']
                )
                for s in snapshots[-10:]  # Last 10 snapshots
            ]
        )
        
        # Store prediction in database (async)
        asyncio.create_task(
            db_manager.save_prediction(
                video_id=video_id,
                viral_probability=viral_prob,
                classification=classification,
                model_used=model_used,
                features=features
            )
        )
        
        return response
        
    except VideoNotFoundError:
        raise HTTPException(
            status_code=404,
            detail="Video not found or is private/deleted"
        )
    except YouTubeAPIError as e:
        logger.error(f"YouTube API error: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"YouTube API error: {str(e)}"
        )
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )


# ==================== Training Endpoint ====================

@app.post(
    "/train",
    response_model=TrainResponse,
    tags=["Training"],
    summary="Train ML models"
)
async def train_model(request: TrainRequest):
    """
    Trigger model training.
    
    Can optionally generate synthetic training data if database is empty.
    """
    try:
        results = await train_models(
            generate_synthetic=request.generate_synthetic,
            num_synthetic_videos=request.num_videos
        )
        
        # Reload models
        global training_pipeline
        training_pipeline = TrainingPipeline()
        training_pipeline.load_all_models()
        
        models_trained = [
            name for name, result in results.items()
            if 'error' not in result
        ]
        
        return TrainResponse(
            status="success",
            models_trained=models_trained,
            training_results=results,
            message=f"Successfully trained {len(models_trained)} models"
        )
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Training failed: {str(e)}"
        )


# ==================== History Endpoint ====================

@app.get(
    "/history/{video_id}",
    tags=["Data"],
    summary="Get engagement history for a video"
)
async def get_video_history(video_id: str):
    """Get stored engagement history and predictions for a video."""
    
    video = await db_manager.get_video(video_id)
    if not video:
        raise HTTPException(status_code=404, detail="Video not found in database")
    
    snapshots = await db_manager.get_engagement_history(video_id)
    predictions = await db_manager.get_prediction_history(video_id)
    
    return {
        "video": video,
        "engagement_history": snapshots,
        "prediction_history": predictions
    }


# ==================== Dashboard Routes ====================

# Get dashboard directory
DASHBOARD_DIR = settings.project_root / "dashboard"


@app.get("/", tags=["Dashboard"])
async def serve_dashboard():
    """Redirect to the dashboard served via /static/."""
    return RedirectResponse(url="/static/index.html")


# Mount static files if dashboard exists
if DASHBOARD_DIR.exists():
    app.mount(
        "/static",
        StaticFiles(directory=str(DASHBOARD_DIR)),
        name="static"
    )


# ==================== Entry Point ====================

if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.debug
    )
