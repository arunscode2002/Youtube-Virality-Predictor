"""
Feature Extraction for YouTube Virality Prediction.

Extracts temporal growth features from engagement time-series data.
These features capture the dynamics of video engagement over time,
which are critical for predicting viral potential.
"""

from typing import Dict, List, Optional, Any, Tuple
import numpy as np
from scipy import stats
from scipy.ndimage import gaussian_filter1d

from utils.helpers import get_logger, safe_divide
from features.sentiment import analyze_video_sentiment


logger = get_logger(__name__)


class FeatureExtractor:
    """
    Extracts features from YouTube video engagement data.
    
    Features are designed to capture viral characteristics:
    - Rapid early growth
    - High engagement acceleration
    - Positive audience sentiment
    - Strong engagement ratios
    
    All features are normalized where possible to enable
    comparison across videos of different scales.
    """
    
    # Feature names for documentation and model training
    FEATURE_NAMES = [
        'view_growth_rate',           # Views per hour
        'like_velocity',              # Likes per hour
        'comment_velocity',           # Comments per hour
        'engagement_ratio',           # (likes + comments) / views
        'view_acceleration',          # Change in growth rate per hour
        'like_acceleration',          # Change in like velocity per hour
        'engagement_acceleration',    # Change in engagement ratio
        'early_view_growth',          # Growth in first observation window
        'peak_velocity',              # Maximum velocity observed
        'peak_velocity_timing',       # When peak occurred (hours)
        'growth_consistency',         # Std dev of growth rate (lower = more consistent)
        'growth_curve_slope',         # Linear regression slope
        'growth_curve_r2',            # How well data fits linear model
        'mean_sentiment',             # Average comment sentiment
        'sentiment_positivity_ratio', # Ratio of positive comments
        'hours_observed',             # Total observation time
        'num_snapshots',              # Number of data points
    ]
    
    def __init__(self, early_window_hours: int = 24):
        """
        Initialize the feature extractor.
        
        Args:
            early_window_hours: Window for "early" metrics calculation
        """
        self.early_window_hours = early_window_hours
    
    def extract_features(
        self,
        snapshots: List[Dict[str, Any]],
        comments: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, float]:
        """
        Extract all features from engagement snapshots.
        
        Args:
            snapshots: List of engagement snapshot dictionaries,
                       ordered by timestamp (oldest first)
            comments: Optional list of comments for sentiment analysis
            
        Returns:
            Dictionary mapping feature names to values
        """
        if not snapshots or len(snapshots) < 2:
            logger.warning("Insufficient snapshots for feature extraction")
            return self._get_empty_features()
        
        # Sort by hours_since_publish to ensure order
        snapshots = sorted(
            snapshots,
            key=lambda x: x.get('hours_since_publish', 0) or 0
        )
        
        # Extract time-series arrays
        hours = np.array([
            s.get('hours_since_publish', 0) or 0 
            for s in snapshots
        ])
        views = np.array([s['view_count'] for s in snapshots])
        likes = np.array([s['like_count'] for s in snapshots])
        comments_count = np.array([s['comment_count'] for s in snapshots])
        
        # Calculate temporal differences
        delta_hours = np.diff(hours)
        delta_hours = np.where(delta_hours == 0, 1, delta_hours)  # Avoid division by zero
        
        delta_views = np.diff(views)
        delta_likes = np.diff(likes)
        delta_comments = np.diff(comments_count)
        
        # ==================== Growth Rates ====================
        view_growth_rates = delta_views / delta_hours  # Views per hour
        like_velocities = delta_likes / delta_hours    # Likes per hour
        comment_velocities = delta_comments / delta_hours
        
        # Average rates
        avg_view_growth = float(np.mean(view_growth_rates)) if len(view_growth_rates) > 0 else 0
        avg_like_velocity = float(np.mean(like_velocities)) if len(like_velocities) > 0 else 0
        avg_comment_velocity = float(np.mean(comment_velocities)) if len(comment_velocities) > 0 else 0
        
        # ==================== Engagement Ratio ====================
        # (likes + comments) / views - quality-independent of scale
        total_views = views[-1]
        total_likes = likes[-1]
        total_comments = comments_count[-1]
        
        engagement_ratio = safe_divide(
            total_likes + total_comments,
            total_views,
            default=0.0
        )
        
        # ==================== Accelerations ====================
        # Second derivative - rate of change of growth rate
        if len(view_growth_rates) > 1:
            view_acceleration = np.diff(view_growth_rates) / delta_hours[1:]
            avg_view_acceleration = float(np.mean(view_acceleration))
            
            like_acceleration = np.diff(like_velocities) / delta_hours[1:]
            avg_like_acceleration = float(np.mean(like_acceleration))
        else:
            avg_view_acceleration = 0
            avg_like_acceleration = 0
        
        # Engagement ratio change over time
        engagement_ratios = (likes + comments_count) / np.maximum(views, 1)
        if len(engagement_ratios) > 1:
            engagement_acceleration = float(np.mean(np.diff(engagement_ratios)))
        else:
            engagement_acceleration = 0
        
        # ==================== Early Window Metrics ====================
        early_mask = hours <= self.early_window_hours
        if np.sum(early_mask) >= 2:
            early_views = views[early_mask]
            early_view_growth = float((early_views[-1] - early_views[0]) / max(hours[early_mask][-1], 1))
        else:
            early_view_growth = avg_view_growth
        
        # ==================== Peak Detection ====================
        if len(view_growth_rates) > 0:
            # Smooth the growth rates to reduce noise
            if len(view_growth_rates) >= 3:
                smoothed_rates = gaussian_filter1d(view_growth_rates, sigma=1)
            else:
                smoothed_rates = view_growth_rates
            
            peak_velocity = float(np.max(smoothed_rates))
            peak_idx = int(np.argmax(smoothed_rates))
            peak_velocity_timing = float(hours[peak_idx + 1]) if peak_idx + 1 < len(hours) else 0
        else:
            peak_velocity = 0
            peak_velocity_timing = 0
        
        # ==================== Growth Consistency ====================
        # Lower std dev = more consistent growth (viral videos often spike)
        growth_consistency = float(np.std(view_growth_rates)) if len(view_growth_rates) > 0 else 0
        
        # ==================== Growth Curve Analysis ====================
        # Linear regression to understand overall trend
        if len(hours) >= 3:
            slope, intercept, r_value, p_value, std_err = stats.linregress(hours, views)
            growth_curve_slope = float(slope)
            growth_curve_r2 = float(r_value ** 2)
        else:
            growth_curve_slope = avg_view_growth
            growth_curve_r2 = 0
        
        # ==================== Sentiment Features ====================
        if comments:
            sentiment_metrics = analyze_video_sentiment(comments)
            mean_sentiment = sentiment_metrics['mean_sentiment']
            sentiment_positivity_ratio = sentiment_metrics['positive_ratio']
        else:
            mean_sentiment = 0
            sentiment_positivity_ratio = 0.5  # Neutral default
        
        # ==================== Compile Features ====================
        features = {
            'view_growth_rate': round(avg_view_growth, 4),
            'like_velocity': round(avg_like_velocity, 4),
            'comment_velocity': round(avg_comment_velocity, 4),
            'engagement_ratio': round(engagement_ratio, 6),
            'view_acceleration': round(avg_view_acceleration, 4),
            'like_acceleration': round(avg_like_acceleration, 4),
            'engagement_acceleration': round(engagement_acceleration, 8),
            'early_view_growth': round(early_view_growth, 4),
            'peak_velocity': round(peak_velocity, 4),
            'peak_velocity_timing': round(peak_velocity_timing, 2),
            'growth_consistency': round(growth_consistency, 4),
            'growth_curve_slope': round(growth_curve_slope, 4),
            'growth_curve_r2': round(growth_curve_r2, 4),
            'mean_sentiment': round(mean_sentiment, 4),
            'sentiment_positivity_ratio': round(sentiment_positivity_ratio, 4),
            'hours_observed': round(float(hours[-1] - hours[0]), 2),
            'num_snapshots': len(snapshots)
        }
        
        return features
    
    def _get_empty_features(self) -> Dict[str, float]:
        """Return empty feature dictionary with all zeros."""
        return {name: 0.0 for name in self.FEATURE_NAMES}
    
    def get_feature_importance_description(self) -> Dict[str, str]:
        """
        Get descriptions of each feature and why it matters for virality.
        
        Returns:
            Dictionary mapping feature names to descriptions
        """
        return {
            'view_growth_rate': (
                "Average views per hour over the observation period. "
                "Viral videos typically have much higher growth rates."
            ),
            'like_velocity': (
                "Average likes per hour. High like velocity indicates "
                "strong audience appreciation and engagement."
            ),
            'comment_velocity': (
                "Average comments per hour. High comment velocity shows "
                "the video generates discussion and deeper engagement."
            ),
            'engagement_ratio': (
                "Ratio of (likes + comments) / views. Measures engagement "
                "quality independent of total view count."
            ),
            'view_acceleration': (
                "Rate of change in view growth rate. Positive acceleration "
                "indicates viral momentum building over time."
            ),
            'like_acceleration': (
                "Rate of change in like velocity. Positive values suggest "
                "growing audience appreciation."
            ),
            'engagement_acceleration': (
                "Change in engagement ratio over time. Increasing engagement "
                "rate is a strong viral signal."
            ),
            'early_view_growth': (
                "View growth rate in the first 24 hours. Strong early "
                "performance is highly predictive of viral potential."
            ),
            'peak_velocity': (
                "Maximum growth rate observed. Viral videos often have "
                "distinct peaks as they get shared widely."
            ),
            'peak_velocity_timing': (
                "When the peak growth occurred (hours since publish). "
                "Earlier peaks may indicate stronger organic reach."
            ),
            'growth_consistency': (
                "Standard deviation of growth rate. Low consistency (high std) "
                "may indicate viral spikes vs steady growth."
            ),
            'growth_curve_slope': (
                "Linear regression slope of views over time. Higher slopes "
                "indicate faster overall growth trajectory."
            ),
            'growth_curve_r2': (
                "How well views fit a linear model. Lower R² suggests "
                "non-linear (potentially exponential) growth."
            ),
            'mean_sentiment': (
                "Average sentiment of comments (-1 to +1). Positive sentiment "
                "correlates with shareability and viral potential."
            ),
            'sentiment_positivity_ratio': (
                "Proportion of positive comments. Higher ratios indicate "
                "content that resonates positively with audience."
            ),
            'hours_observed': (
                "Total hours of data collection. Used for context and "
                "normalizing time-dependent features."
            ),
            'num_snapshots': (
                "Number of data points collected. More snapshots provide "
                "more reliable feature estimates."
            )
        }
    
    def extract_features_for_model(
        self,
        snapshots: List[Dict[str, Any]],
        comments: Optional[List[Dict[str, Any]]] = None
    ) -> np.ndarray:
        """
        Extract features as a numpy array for ML model input.
        
        Args:
            snapshots: List of engagement snapshot dictionaries
            comments: Optional list of comments
            
        Returns:
            1D numpy array of feature values in consistent order
        """
        features = self.extract_features(snapshots, comments)
        
        # Return in consistent order matching FEATURE_NAMES
        return np.array([features.get(name, 0.0) for name in self.FEATURE_NAMES])


# Module-level instance
feature_extractor = FeatureExtractor()


def extract_video_features(
    snapshots: List[Dict[str, Any]],
    comments: Optional[List[Dict[str, Any]]] = None
) -> Dict[str, float]:
    """
    Convenience function to extract features for a video.
    
    Args:
        snapshots: Engagement snapshot time series
        comments: Optional comments list
        
    Returns:
        Feature dictionary
    """
    return feature_extractor.extract_features(snapshots, comments)
