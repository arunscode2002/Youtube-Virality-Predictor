"""
Model Training Pipeline for YouTube Virality Prediction.

Orchestrates the training of all models, prepares training data,
and handles model comparison and selection.
"""

import asyncio
from typing import Dict, List, Optional, Any, Tuple
import numpy as np
from pathlib import Path

from config.settings import settings
from utils.helpers import get_logger
from data.database import db_manager, init_database
from data.collector import generate_demo_data
from features.extractor import FeatureExtractor, extract_video_features
from features.labeler import ViralityLabeler, LabelingMethod
from ml.random_forest import RandomForestModel
from ml.gradient_boosting import GradientBoostingModel
from ml.lstm_model import LSTMModel, TENSORFLOW_AVAILABLE


logger = get_logger(__name__)


class TrainingPipeline:
    """
    Complete training pipeline for virality prediction models.
    
    Handles:
    - Data preparation from database
    - Feature extraction
    - Label generation
    - Model training for all model types
    - Model comparison and selection
    """
    
    def __init__(self):
        """Initialize the training pipeline."""
        self.feature_extractor = FeatureExtractor()
        self.labeler = ViralityLabeler(method=LabelingMethod.MULTI_CRITERIA)
        
        self.models = {
            'random_forest': RandomForestModel(),
            'gradient_boosting': GradientBoostingModel()
        }
        
        if TENSORFLOW_AVAILABLE:
            self.models['lstm'] = LSTMModel()
        else:
            logger.warning("LSTM model disabled - TensorFlow not available")
    
    async def prepare_training_data(
        self,
        min_snapshots: int = 2
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Prepare training data from database.
        
        Args:
            min_snapshots: Minimum snapshots required per video
            
        Returns:
            Tuple of (X features, y labels, video_ids)
        """
        logger.info("Preparing training data from database...")
        
        # Get all labeled videos
        labeled_videos = await db_manager.get_labeled_videos()
        
        if not labeled_videos:
            logger.warning("No labeled videos found in database")
            return np.array([]), np.array([]), []
        
        X_list = []
        y_list = []
        video_ids = []
        
        for video in labeled_videos:
            video_id = video['video_id']
            
            # Get engagement history
            snapshots = list(await db_manager.get_engagement_history(video_id))
            
            # Inject zero-history start node if needed
            if len(snapshots) == 1 and video.get('published_at'):
                start_snapshot = {
                    'video_id': video_id,
                    'view_count': 0,
                    'like_count': 0,
                    'comment_count': 0,
                    'hours_since_publish': 0,
                    'timestamp': video['published_at']
                }
                snapshots = [start_snapshot] + snapshots
            
            if len(snapshots) < min_snapshots:
                continue
            
            # Get comments for sentiment
            comments = await db_manager.get_video_comments(video_id)
            
            # Extract features
            features = self.feature_extractor.extract_features_for_model(
                snapshots, comments
            )
            
            X_list.append(features)
            y_list.append(video['is_viral'])
            video_ids.append(video_id)
        
        if not X_list:
            return np.array([]), np.array([]), []
        
        X = np.array(X_list)
        y = np.array(y_list)
        
        logger.info(f"Prepared {len(y)} samples: {np.sum(y)} viral, {np.sum(~y.astype(bool))} non-viral")
        
        return X, y, video_ids
    
    async def train_all_models(
        self,
        X: Optional[np.ndarray] = None,
        y: Optional[np.ndarray] = None,
        tune_hyperparams: bool = False
    ) -> Dict[str, Dict[str, Any]]:
        """
        Train all available models.
        
        Args:
            X: Feature matrix (optional, will load from DB if None)
            y: Labels (optional)
            tune_hyperparams: Whether to perform hyperparameter tuning
            
        Returns:
            Dictionary mapping model names to training results
        """
        # Prepare data if not provided
        if X is None or y is None:
            X, y, _ = await self.prepare_training_data()
        
        if len(X) == 0:
            logger.error("No training data available")
            return {}
        
        results = {}
        
        # Train each model
        for name, model in self.models.items():
            logger.info(f"Training {name}...")
            
            try:
                if name == 'lstm':
                    result = model.train(X, y)
                else:
                    result = model.train(
                        X, y,
                        tune_hyperparams=tune_hyperparams
                    )
                
                results[name] = result
                logger.info(f"{name} trained successfully")
                
            except Exception as e:
                logger.error(f"Failed to train {name}: {e}")
                results[name] = {'error': str(e)}
        
        return results
    
    def save_all_models(self) -> Dict[str, Path]:
        """
        Save all trained models to disk.
        
        Returns:
            Dictionary mapping model names to save paths
        """
        saved = {}
        
        for name, model in self.models.items():
            if model.is_trained:
                try:
                    path = model.save()
                    saved[name] = path
                    logger.info(f"Saved {name} to {path}")
                except Exception as e:
                    logger.error(f"Failed to save {name}: {e}")
        
        return saved
    
    def load_all_models(self) -> Dict[str, bool]:
        """
        Load all models from disk.
        
        Returns:
            Dictionary mapping model names to load success
        """
        loaded = {}
        
        model_classes = {
            'random_forest': RandomForestModel,
            'gradient_boosting': GradientBoostingModel,
        }
        
        if TENSORFLOW_AVAILABLE:
            model_classes['lstm'] = LSTMModel
        
        for name, cls in model_classes.items():
            try:
                self.models[name] = cls.load()
                loaded[name] = True
                logger.info(f"Loaded {name}")
            except Exception as e:
                logger.warning(f"Could not load {name}: {e}")
                loaded[name] = False
                self.models[name] = cls()
        
        return loaded
    
    def get_best_model(
        self,
        metric: str = 'cv_f1_mean'
    ) -> Tuple[str, Any]:
        """
        Get the best performing model based on a metric.
        
        Args:
            metric: Metric to compare (from training results)
            
        Returns:
            Tuple of (model_name, model_instance)
        """
        best_name = settings.default_model
        
        # Check if default model is trained
        if best_name in self.models and self.models[best_name].is_trained:
            return best_name, self.models[best_name]
        
        # Fall back to any trained model
        for name, model in self.models.items():
            if model.is_trained:
                return name, model
        
        raise ValueError("No trained models available")
    
    def predict(
        self,
        features: np.ndarray,
        model_name: Optional[str] = None
    ) -> Tuple[int, float, float, str]:
        """
        Make a prediction using the specified or best model.
        
        Args:
            features: 1D feature array for one sample
            model_name: Specific model to use (or best if None)
            
        Returns:
            Tuple of (prediction, viral_probability, confidence, model_used)
        """
        if model_name and model_name in self.models:
            model = self.models[model_name]
            name = model_name
        else:
            name, model = self.get_best_model()
        
        if not model.is_trained:
            raise ValueError(f"Model {name} is not trained")
        
        prediction, viral_prob, confidence = model.predict_single(features)
        
        return prediction, viral_prob, confidence, name


# Convenience functions

async def train_models(
    generate_synthetic: bool = True,
    num_synthetic_videos: int = 100
) -> Dict[str, Any]:
    """
    Train all models with optional synthetic data generation.
    
    Args:
        generate_synthetic: Whether to generate demo data if DB is empty
        num_synthetic_videos: Number of synthetic videos to generate
        
    Returns:
        Training results for all models
    """
    # Initialize database
    init_database()
    
    # Check if we have data
    video_count = await db_manager.get_video_count()
    
    if video_count == 0 and generate_synthetic:
        logger.info("No videos in database, generating synthetic data...")
        await generate_demo_data(num_synthetic_videos)
    
    # Train models
    pipeline = TrainingPipeline()
    results = await pipeline.train_all_models()
    
    # Save models
    pipeline.save_all_models()
    
    return results


def get_trained_pipeline() -> TrainingPipeline:
    """
    Get a training pipeline with loaded models.
    
    Returns:
        TrainingPipeline with loaded models (if available)
    """
    pipeline = TrainingPipeline()
    pipeline.load_all_models()
    return pipeline


if __name__ == "__main__":
    # Run training when script is executed directly
    results = asyncio.run(train_models(generate_synthetic=True, num_synthetic_videos=100))
    print("\nTraining Results:")
    for name, result in results.items():
        print(f"\n{name}:")
        for key, value in result.items():
            print(f"  {key}: {value}")
