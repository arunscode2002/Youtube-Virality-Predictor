"""
Random Forest Model for YouTube Virality Prediction.

Random Forest is an ensemble of decision trees that provides:
- Good accuracy on tabular data
- Feature importance rankings
- Resistance to overfitting
- Handle of mixed feature types without scaling

PROS:
- Interpretable through feature importances
- Works well with small to medium datasets
- Robust to outliers
- Fast training and inference

CONS:
- May miss complex temporal patterns
- Less accurate than boosting on structured data
- Memory-intensive for large forests
"""

from typing import Dict, List, Optional, Any, Tuple
import numpy as np
import joblib
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

from config.settings import settings
from utils.helpers import get_logger
from features.extractor import FeatureExtractor


logger = get_logger(__name__)


class RandomForestModel:
    """
    Random Forest classifier for virality prediction.
    
    Provides methods for training, prediction, and model persistence.
    """
    
    MODEL_NAME = "random_forest"
    
    # Default hyperparameters
    DEFAULT_PARAMS = {
        'n_estimators': 100,
        'max_depth': 10,
        'min_samples_split': 5,
        'min_samples_leaf': 2,
        'max_features': 'sqrt',
        'class_weight': 'balanced',  # Handle class imbalance
        'random_state': 42,
        'n_jobs': -1  # Use all cores
    }
    
    # Grid for hyperparameter tuning
    PARAM_GRID = {
        'n_estimators': [50, 100, 200],
        'max_depth': [5, 10, 15, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }
    
    def __init__(self, params: Optional[Dict[str, Any]] = None):
        """
        Initialize the Random Forest model.
        
        Args:
            params: Custom hyperparameters (merged with defaults)
        """
        self.params = {**self.DEFAULT_PARAMS, **(params or {})}
        self.model = RandomForestClassifier(**self.params)
        self.scaler = StandardScaler()
        self.feature_names = FeatureExtractor.FEATURE_NAMES
        self.is_trained = False
    
    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        use_smote: bool = True,
        tune_hyperparams: bool = False
    ) -> Dict[str, float]:
        """
        Train the Random Forest model.
        
        Args:
            X: Feature matrix (n_samples, n_features)
            y: Labels (n_samples,)
            use_smote: Apply SMOTE for class imbalance
            tune_hyperparams: Perform grid search for best params
            
        Returns:
            Dictionary with training metrics
        """
        logger.info(f"Training Random Forest on {len(y)} samples")
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Handle class imbalance with SMOTE
        if use_smote and len(np.unique(y)) > 1:
            # Check if minority class has enough samples
            min_class_count = min(np.bincount(y.astype(int)))
            if min_class_count >= 6:  # SMOTE needs at least k_neighbors + 1
                try:
                    smote = SMOTE(random_state=42, k_neighbors=min(5, min_class_count - 1))
                    X_scaled, y = smote.fit_resample(X_scaled, y)
                    logger.info(f"Applied SMOTE: {len(y)} samples after resampling")
                except Exception as e:
                    logger.warning(f"SMOTE failed, using original data: {e}")
        
        # Hyperparameter tuning
        if tune_hyperparams:
            logger.info("Performing hyperparameter grid search...")
            grid_search = GridSearchCV(
                self.model,
                self.PARAM_GRID,
                cv=5,
                scoring='f1',
                n_jobs=-1
            )
            grid_search.fit(X_scaled, y)
            self.model = grid_search.best_estimator_
            logger.info(f"Best params: {grid_search.best_params_}")
        else:
            self.model.fit(X_scaled, y)
        
        self.is_trained = True
        
        # Calculate cross-validation scores
        cv_scores = cross_val_score(self.model, X_scaled, y, cv=5, scoring='f1')
        
        return {
            'model': self.MODEL_NAME,
            'n_samples': len(y),
            'n_features': X.shape[1],
            'cv_f1_mean': float(np.mean(cv_scores)),
            'cv_f1_std': float(np.std(cv_scores))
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
        
        Args:
            X: Feature matrix
            
        Returns:
            Array of probabilities for each class
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")
        
        X_scaled = self.scaler.transform(X)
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
        confidence = max(probas)  # Confidence is the max probability
        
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
            'params': self.params,
            'feature_names': self.feature_names,
            'is_trained': self.is_trained
        }
        
        joblib.dump(model_data, path)
        logger.info(f"Model saved to {path}")
        
        return path
    
    @classmethod
    def load(cls, path: Optional[Path] = None) -> 'RandomForestModel':
        """
        Load model from disk.
        
        Args:
            path: Load path (defaults to models directory)
            
        Returns:
            Loaded RandomForestModel instance
        """
        if path is None:
            path = settings.models_dir / f"{cls.MODEL_NAME}.joblib"
        
        model_data = joblib.load(path)
        
        instance = cls(params=model_data['params'])
        instance.model = model_data['model']
        instance.scaler = model_data['scaler']
        instance.feature_names = model_data['feature_names']
        instance.is_trained = model_data['is_trained']
        
        logger.info(f"Model loaded from {path}")
        
        return instance
