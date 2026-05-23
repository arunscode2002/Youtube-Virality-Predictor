"""
Gradient Boosting Model for YouTube Virality Prediction.

Gradient Boosting builds trees sequentially, each correcting
errors from previous trees. This often results in better
accuracy than Random Forest.

PROS:
- Often achieves highest accuracy on tabular data
- Handles feature interactions well
- Built-in regularization against overfitting
- Good probability calibration

CONS:
- Slower training than Random Forest
- More hyperparameters to tune
- Less interpretable than simpler models
- Sequential training (can't parallelize tree building)
"""

from typing import Dict, List, Optional, Any, Tuple
import numpy as np
import joblib
from pathlib import Path
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from imblearn.over_sampling import SMOTE

from config.settings import settings
from utils.helpers import get_logger
from features.extractor import FeatureExtractor


logger = get_logger(__name__)


class GradientBoostingModel:
    """
    Gradient Boosting classifier for virality prediction.
    
    Uses sklearn's GradientBoostingClassifier with careful
    hyperparameter tuning for best performance.
    """
    
    MODEL_NAME = "gradient_boosting"
    
    # Default hyperparameters (tuned for typical viral prediction)
    DEFAULT_PARAMS = {
        'n_estimators': 100,
        'learning_rate': 0.1,
        'max_depth': 5,
        'min_samples_split': 5,
        'min_samples_leaf': 2,
        'subsample': 0.8,
        'max_features': 'sqrt',
        'random_state': 42
    }
    
    # Grid for hyperparameter tuning
    PARAM_GRID = {
        'n_estimators': [50, 100, 200],
        'learning_rate': [0.05, 0.1, 0.2],
        'max_depth': [3, 5, 7],
        'min_samples_split': [2, 5, 10],
        'subsample': [0.7, 0.8, 0.9]
    }
    
    def __init__(self, params: Optional[Dict[str, Any]] = None):
        """
        Initialize the Gradient Boosting model.
        
        Args:
            params: Custom hyperparameters (merged with defaults)
        """
        self.params = {**self.DEFAULT_PARAMS, **(params or {})}
        self.model = GradientBoostingClassifier(**self.params)
        self.scaler = StandardScaler()
        self.feature_names = FeatureExtractor.FEATURE_NAMES
        self.is_trained = False
        self.calibrated_model = None
    
    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        use_smote: bool = True,
        tune_hyperparams: bool = False,
        calibrate: bool = True
    ) -> Dict[str, float]:
        """
        Train the Gradient Boosting model.
        
        Args:
            X: Feature matrix (n_samples, n_features)
            y: Labels (n_samples,)
            use_smote: Apply SMOTE for class imbalance
            tune_hyperparams: Perform grid search for best params
            calibrate: Apply probability calibration
            
        Returns:
            Dictionary with training metrics
        """
        logger.info(f"Training Gradient Boosting on {len(y)} samples")
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Handle class imbalance with SMOTE
        if use_smote and len(np.unique(y)) > 1:
            min_class_count = min(np.bincount(y.astype(int)))
            if min_class_count >= 6:
                try:
                    smote = SMOTE(random_state=42, k_neighbors=min(5, min_class_count - 1))
                    X_scaled, y = smote.fit_resample(X_scaled, y)
                    logger.info(f"Applied SMOTE: {len(y)} samples after resampling")
                except Exception as e:
                    logger.warning(f"SMOTE failed: {e}")
        
        # Hyperparameter tuning
        if tune_hyperparams:
            logger.info("Performing hyperparameter grid search...")
            grid_search = GridSearchCV(
                self.model,
                self.PARAM_GRID,
                cv=5,
                scoring='f1',
                n_jobs=-1,
                verbose=0
            )
            grid_search.fit(X_scaled, y)
            self.model = grid_search.best_estimator_
            logger.info(f"Best params: {grid_search.best_params_}")
        else:
            self.model.fit(X_scaled, y)
        
        # Probability calibration (improves probability estimates)
        if calibrate and len(y) >= 10:
            try:
                self.calibrated_model = CalibratedClassifierCV(
                    self.model,
                    method='isotonic',
                    cv='prefit'
                )
                # Use a subset for calibration to avoid overfitting
                self.calibrated_model.fit(X_scaled, y)
                logger.info("Applied probability calibration")
            except Exception as e:
                logger.warning(f"Calibration failed: {e}")
                self.calibrated_model = None
        
        self.is_trained = True
        
        # Calculate cross-validation scores
        cv_scores = cross_val_score(self.model, X_scaled, y, cv=5, scoring='f1')
        
        return {
            'model': self.MODEL_NAME,
            'n_samples': len(y),
            'n_features': X.shape[1],
            'cv_f1_mean': float(np.mean(cv_scores)),
            'cv_f1_std': float(np.std(cv_scores)),
            'calibrated': self.calibrated_model is not None
        }
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict viral/non-viral labels.
        
        Args:
            X: Feature matrix
            
        Returns:
            Array of predictions (0 or 1)
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")
        
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict probability of being viral.
        
        Uses calibrated model if available for better probability estimates.
        
        Args:
            X: Feature matrix
            
        Returns:
            Array of probabilities for each class
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")
        
        X_scaled = self.scaler.transform(X)
        
        # Use calibrated model if available
        if self.calibrated_model is not None:
            return self.calibrated_model.predict_proba(X_scaled)
        
        return self.model.predict_proba(X_scaled)
    
    def predict_single(self, features: np.ndarray) -> Tuple[int, float, float]:
        """
        Predict for a single sample with probability.
        
        Args:
            features: 1D feature array for one sample
            
        Returns:
            Tuple of (prediction, viral_probability, confidence)
        """
        X = features.reshape(1, -1)
        
        prediction = self.predict(X)[0]
        probas = self.predict_proba(X)[0]
        
        viral_prob = probas[1] if len(probas) > 1 else probas[0]
        confidence = max(probas)
        
        return int(prediction), float(viral_prob), float(confidence)
    
    def get_feature_importance(self) -> Dict[str, float]:
        """
        Get feature importance rankings.
        
        Returns:
            Dictionary mapping feature names to importance scores
        """
        if not self.is_trained:
            raise ValueError("Model must be trained to get feature importance")
        
        importances = self.model.feature_importances_
        
        return {
            name: float(importance)
            for name, importance in zip(self.feature_names, importances)
        }
    
    def get_top_features(self, n: int = 5) -> List[Tuple[str, float]]:
        """
        Get top N most important features.
        
        Args:
            n: Number of features to return
            
        Returns:
            List of (feature_name, importance) tuples, sorted descending
        """
        importances = self.get_feature_importance()
        sorted_features = sorted(
            importances.items(),
            key=lambda x: x[1],
            reverse=True
        )
        return sorted_features[:n]
    
    def get_staged_predictions(self, X: np.ndarray) -> np.ndarray:
        """
        Get predictions at each boosting stage.
        
        Useful for understanding model behavior and early stopping.
        
        Args:
            X: Feature matrix
            
        Returns:
            Array of shape (n_estimators, n_samples) with staged probabilities
        """
        if not self.is_trained:
            raise ValueError("Model must be trained first")
        
        X_scaled = self.scaler.transform(X)
        
        staged_probs = []
        for probs in self.model.staged_predict_proba(X_scaled):
            staged_probs.append(probs[:, 1] if probs.shape[1] > 1 else probs[:, 0])
        
        return np.array(staged_probs)
    
    def save(self, path: Optional[Path] = None) -> Path:
        """
        Save model to disk.
        
        Args:
            path: Save path (defaults to models directory)
            
        Returns:
            Path where model was saved
        """
        if path is None:
            path = settings.models_dir / f"{self.MODEL_NAME}.joblib"
        
        path.parent.mkdir(parents=True, exist_ok=True)
        
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'calibrated_model': self.calibrated_model,
            'params': self.params,
            'feature_names': self.feature_names,
            'is_trained': self.is_trained
        }
        
        joblib.dump(model_data, path)
        logger.info(f"Model saved to {path}")
        
        return path
    
    @classmethod
    def load(cls, path: Optional[Path] = None) -> 'GradientBoostingModel':
        """
        Load model from disk.
        
        Args:
            path: Load path (defaults to models directory)
            
        Returns:
            Loaded GradientBoostingModel instance
        """
        if path is None:
            path = settings.models_dir / f"{cls.MODEL_NAME}.joblib"
        
        model_data = joblib.load(path)
        
        instance = cls(params=model_data['params'])
        instance.model = model_data['model']
        instance.scaler = model_data['scaler']
        instance.calibrated_model = model_data.get('calibrated_model')
        instance.feature_names = model_data['feature_names']
        instance.is_trained = model_data['is_trained']
        
        logger.info(f"Model loaded from {path}")
        
        return instance
