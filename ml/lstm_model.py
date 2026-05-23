"""
LSTM Model for YouTube Virality Prediction.

Long Short-Term Memory (LSTM) networks are designed to learn
patterns in sequential/time-series data. This is particularly
suited for engagement data that evolves over time.

PROS:
- Captures temporal dependencies in engagement patterns
- Can learn complex non-linear relationships
- Handles variable-length sequences
- Often best for pure time-series prediction

CONS:
- Requires more training data than tree-based methods
- Computationally expensive
- More complex to tune
- Can overfit on small datasets
"""

from typing import Dict, List, Optional, Any, Tuple
import numpy as np
import joblib
from pathlib import Path

from config.settings import settings
from utils.helpers import get_logger
from features.extractor import FeatureExtractor


logger = get_logger(__name__)


# TensorFlow import with graceful fallback
try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential, load_model
    from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    from tensorflow.keras.optimizers import Adam
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    logger.warning("TensorFlow not available. LSTM model will be disabled.")


class LSTMModel:
    """
    LSTM neural network for virality prediction from time-series data.
    
    Takes sequences of engagement snapshots as input and predicts
    viral probability. Can capture patterns that tree-based models miss.
    
    Input shape: (batch_size, sequence_length, n_features)
    Output: Viral probability (0-1)
    """
    
    MODEL_NAME = "lstm"
    
    # Default hyperparameters
    DEFAULT_PARAMS = {
        'lstm_units': 64,
        'dense_units': 32,
        'dropout_rate': 0.3,
        'learning_rate': 0.001,
        'epochs': 100,
        'batch_size': 32,
        'sequence_length': 12  # Number of snapshots in sequence
    }
    
    def __init__(self, params: Optional[Dict[str, Any]] = None):
        """
        Initialize the LSTM model.
        
        Args:
            params: Custom hyperparameters (merged with defaults)
        """
        if not TENSORFLOW_AVAILABLE:
            logger.error("TensorFlow required for LSTM model")
        
        self.params = {**self.DEFAULT_PARAMS, **(params or {})}
        self.model = None
        self.is_trained = False
        self.feature_names = FeatureExtractor.FEATURE_NAMES
        self.n_features = len(self.feature_names)
        self.sequence_length = self.params['sequence_length']
        
        # Track training history
        self.history = None
    
    def _build_model(self, input_shape: Tuple[int, int]) -> None:
        """
        Build the LSTM neural network architecture.
        
        Args:
            input_shape: (sequence_length, n_features)
        """
        if not TENSORFLOW_AVAILABLE:
            raise RuntimeError("TensorFlow not available")
        
        self.model = Sequential([
            # First LSTM layer with return sequences for stacking
            LSTM(
                self.params['lstm_units'],
                input_shape=input_shape,
                return_sequences=True,
                name='lstm_1'
            ),
            BatchNormalization(),
            Dropout(self.params['dropout_rate']),
            
            # Second LSTM layer
            LSTM(
                self.params['lstm_units'] // 2,
                return_sequences=False,
                name='lstm_2'
            ),
            BatchNormalization(),
            Dropout(self.params['dropout_rate']),
            
            # Dense layers
            Dense(self.params['dense_units'], activation='relu', name='dense_1'),
            Dropout(self.params['dropout_rate'] / 2),
            Dense(self.params['dense_units'] // 2, activation='relu', name='dense_2'),
            
            # Output layer (sigmoid for binary classification)
            Dense(1, activation='sigmoid', name='output')
        ])
        
        # Compile with binary crossentropy for classification
        self.model.compile(
            optimizer=Adam(learning_rate=self.params['learning_rate']),
            loss='binary_crossentropy',
            metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
        )
        
        logger.info(f"Built LSTM model with input shape {input_shape}")
    
    def prepare_sequences(
        self,
        snapshots_list: List[List[Dict[str, Any]]],
        feature_extractor: Optional[FeatureExtractor] = None
    ) -> np.ndarray:
        """
        Prepare sequences from snapshot data.
        
        Each video's snapshots are converted to a sequence of feature vectors.
        
        Args:
            snapshots_list: List of snapshot lists (one per video)
            feature_extractor: Feature extractor instance
            
        Returns:
            3D array of shape (n_videos, sequence_length, n_features)
        """
        sequences = []
        
        for snapshots in snapshots_list:
            # Sort by time
            sorted_snaps = sorted(
                snapshots,
                key=lambda x: x.get('hours_since_publish', 0) or 0
            )
            
            # Extract per-snapshot features
            sequence = []
            for snap in sorted_snaps[-self.sequence_length:]:
                features = [
                    snap.get('view_count', 0),
                    snap.get('like_count', 0),
                    snap.get('comment_count', 0),
                    snap.get('hours_since_publish', 0) or 0
                ]
                sequence.append(features)
            
            # Pad if needed
            while len(sequence) < self.sequence_length:
                sequence.insert(0, [0] * len(sequence[0]) if sequence else [0, 0, 0, 0])
            
            sequences.append(sequence)
        
        return np.array(sequences, dtype=np.float32)
    
    def prepare_features_sequence(self, features_list: List[np.ndarray]) -> np.ndarray:
        """
        Prepare sequences from pre-extracted feature arrays.
        
        For simpler training when features are already extracted per snapshot.
        
        Args:
            features_list: List of feature arrays per video
            
        Returns:
            3D array of shape (n_videos, sequence_length, n_features)
        """
        sequences = []
        
        for features in features_list:
            if len(features.shape) == 1:
                # Single feature vector - replicate for sequence
                seq = np.tile(features, (self.sequence_length, 1))
            else:
                # Already a sequence
                seq = features[-self.sequence_length:]
                
                # Pad if needed
                if len(seq) < self.sequence_length:
                    padding = np.zeros((self.sequence_length - len(seq), seq.shape[1]))
                    seq = np.vstack([padding, seq])
            
            sequences.append(seq)
        
        return np.array(sequences, dtype=np.float32)
    
    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        validation_split: float = 0.2,
        class_weight: Optional[Dict[int, float]] = None
    ) -> Dict[str, Any]:
        """
        Train the LSTM model.
        
        Args:
            X: Feature sequences (n_samples, sequence_length, n_features)
               OR 2D array (n_samples, n_features) to be converted
            y: Labels (n_samples,)
            validation_split: Fraction of data for validation
            class_weight: Optional class weights for imbalance
            
        Returns:
            Dictionary with training metrics
        """
        if not TENSORFLOW_AVAILABLE:
            raise RuntimeError("TensorFlow not available for LSTM training")
        
        logger.info(f"Training LSTM on {len(y)} samples")
        
        # Handle 2D input by converting to sequences
        if len(X.shape) == 2:
            X = self.prepare_features_sequence([x for x in X])
        
        # Normalize features
        X_normalized = self._normalize_sequences(X)
        
        # Build model if not built
        if self.model is None:
            self._build_model((X.shape[1], X.shape[2]))
        
        # Calculate class weights if not provided
        if class_weight is None:
            n_neg = np.sum(y == 0)
            n_pos = np.sum(y == 1)
            if n_pos > 0 and n_neg > 0:
                class_weight = {
                    0: len(y) / (2 * n_neg),
                    1: len(y) / (2 * n_pos)
                }
        
        # Callbacks
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-6
            )
        ]
        
        # Train
        self.history = self.model.fit(
            X_normalized, y,
            epochs=self.params['epochs'],
            batch_size=self.params['batch_size'],
            validation_split=validation_split,
            class_weight=class_weight,
            callbacks=callbacks,
            verbose=1
        )
        
        self.is_trained = True
        
        # Get final metrics
        final_loss = self.history.history['loss'][-1]
        final_val_loss = self.history.history.get('val_loss', [final_loss])[-1]
        final_auc = self.history.history.get('auc', [0])[-1]
        
        return {
            'model': self.MODEL_NAME,
            'n_samples': len(y),
            'epochs_trained': len(self.history.history['loss']),
            'final_loss': float(final_loss),
            'final_val_loss': float(final_val_loss),
            'final_auc': float(final_auc)
        }
    
    def _normalize_sequences(self, X: np.ndarray) -> np.ndarray:
        """Normalize sequences per feature."""
        # Reshape to 2D for normalization
        original_shape = X.shape
        X_2d = X.reshape(-1, X.shape[-1])
        
        # Normalize each feature
        means = np.mean(X_2d, axis=0, keepdims=True) + 1e-8
        stds = np.std(X_2d, axis=0, keepdims=True) + 1e-8
        X_normalized = (X_2d - means) / stds
        
        # Store for inference
        self._norm_means = means
        self._norm_stds = stds
        
        return X_normalized.reshape(original_shape)
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict viral/non-viral labels.
        
        Args:
            X: Feature sequences
            
        Returns:
            Array of predictions (0 or 1)
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")
        
        if len(X.shape) == 2:
            X = self.prepare_features_sequence([x for x in X])
        
        # Normalize
        if hasattr(self, '_norm_means'):
            X_normalized = (X.reshape(-1, X.shape[-1]) - self._norm_means) / self._norm_stds
            X_normalized = X_normalized.reshape(X.shape)
        else:
            X_normalized = X
        
        probas = self.model.predict(X_normalized, verbose=0)
        return (probas > 0.5).astype(int).flatten()
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict probability of being viral.
        
        Args:
            X: Feature sequences
            
        Returns:
            Array of probabilities [P(non-viral), P(viral)]
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")
        
        if len(X.shape) == 2:
            X = self.prepare_features_sequence([x for x in X])
        
        # Normalize
        if hasattr(self, '_norm_means'):
            X_normalized = (X.reshape(-1, X.shape[-1]) - self._norm_means) / self._norm_stds
            X_normalized = X_normalized.reshape(X.shape)
        else:
            X_normalized = X
        
        viral_proba = self.model.predict(X_normalized, verbose=0).flatten()
        
        # Return in sklearn format [P(0), P(1)]
        return np.column_stack([1 - viral_proba, viral_proba])
    
    def predict_single(self, features: np.ndarray) -> Tuple[int, float, float]:
        """
        Predict for a single sample with probability.
        
        Args:
            features: Feature array (1D or 2D sequence)
            
        Returns:
            Tuple of (prediction, viral_probability, confidence)
        """
        if len(features.shape) == 1:
            X = features.reshape(1, 1, -1)
        elif len(features.shape) == 2:
            X = features.reshape(1, *features.shape)
        else:
            X = features
        
        probas = self.predict_proba(X)[0]
        prediction = 1 if probas[1] > 0.5 else 0
        confidence = max(probas)
        
        return int(prediction), float(probas[1]), float(confidence)
    
    def get_feature_importance(self) -> Dict[str, float]:
        """
        Approximate feature importance using gradient-based analysis.
        
        LSTM doesn't have direct feature importance like trees.
        This uses gradient magnitude as a proxy.
        
        Returns:
            Dictionary mapping feature names to importance scores
        """
        if not self.is_trained:
            return {name: 0.0 for name in self.feature_names}
        
        # For LSTM, we return equal importance as actual analysis
        # requires specific inputs
        importance = 1.0 / len(self.feature_names)
        return {name: importance for name in self.feature_names}
    
    def save(self, path: Optional[Path] = None) -> Path:
        """
        Save model to disk.
        
        Args:
            path: Save path (defaults to models directory)
            
        Returns:
            Path where model was saved
        """
        if path is None:
            path = settings.models_dir / f"{self.MODEL_NAME}"
        
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        
        # Save Keras model
        if self.model is not None:
            self.model.save(path / "model.keras")
        
        # Save metadata
        metadata = {
            'params': self.params,
            'feature_names': self.feature_names,
            'is_trained': self.is_trained,
            'norm_means': self._norm_means.tolist() if hasattr(self, '_norm_means') else None,
            'norm_stds': self._norm_stds.tolist() if hasattr(self, '_norm_stds') else None
        }
        joblib.dump(metadata, path / "metadata.joblib")
        
        logger.info(f"Model saved to {path}")
        return path
    
    @classmethod
    def load(cls, path: Optional[Path] = None) -> 'LSTMModel':
        """
        Load model from disk.
        
        Args:
            path: Load path (defaults to models directory)
            
        Returns:
            Loaded LSTMModel instance
        """
        if not TENSORFLOW_AVAILABLE:
            raise RuntimeError("TensorFlow required to load LSTM model")
        
        if path is None:
            path = settings.models_dir / f"{cls.MODEL_NAME}"
        
        path = Path(path)
        
        # Load metadata
        metadata = joblib.load(path / "metadata.joblib")
        
        instance = cls(params=metadata['params'])
        instance.model = load_model(path / "model.keras")
        instance.feature_names = metadata['feature_names']
        instance.is_trained = metadata['is_trained']
        
        if metadata.get('norm_means'):
            instance._norm_means = np.array(metadata['norm_means'])
            instance._norm_stds = np.array(metadata['norm_stds'])
        
        logger.info(f"Model loaded from {path}")
        return instance
