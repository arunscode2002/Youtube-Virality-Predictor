"""
Virality Labeling Strategy for YouTube Videos.

Provides configurable strategies for labeling videos as viral or non-viral
based on engagement patterns. These labels are used for supervised learning.
"""

from typing import Dict, List, Optional, Any, Tuple
from enum import Enum
import numpy as np

from utils.helpers import get_logger
from config.settings import settings
from features.extractor import extract_video_features


logger = get_logger(__name__)


class LabelingMethod(Enum):
    """Available labeling strategies."""
    PERCENTILE = "percentile"          # Top X% by metric
    THRESHOLD = "threshold"            # Absolute threshold
    ADAPTIVE_THRESHOLD = "adaptive"    # Threshold relative to category average
    MULTI_CRITERIA = "multi_criteria"  # Combination of multiple signals


class ViralityLabeler:
    """
    Labels videos as viral or non-viral based on engagement patterns.
    
    Supports multiple labeling strategies that can be configured
    based on the use case and available data.
    
    IMPORTANT: Labeling strategy significantly affects model performance.
    The definition of "viral" should align with business goals.
    """
    
    def __init__(
        self,
        method: LabelingMethod = LabelingMethod.PERCENTILE,
        percentile_threshold: int = None,
        growth_rate_multiplier: float = None
    ):
        """
        Initialize the labeler.
        
        Args:
            method: Labeling strategy to use
            percentile_threshold: Top X% considered viral (for percentile method)
            growth_rate_multiplier: X times above average (for threshold method)
        """
        self.method = method
        self.percentile_threshold = percentile_threshold or settings.viral_percentile_threshold
        self.growth_rate_multiplier = growth_rate_multiplier or settings.viral_growth_rate_multiplier
    
    def label_video(
        self,
        features: Dict[str, float],
        reference_data: Optional[Dict[str, float]] = None
    ) -> Tuple[bool, float, str]:
        """
        Label a single video based on its features.
        
        Args:
            features: Extracted features for the video
            reference_data: Reference statistics (e.g., percentiles, averages)
                           Required for percentile/adaptive methods
            
        Returns:
            Tuple of (is_viral, confidence, reason)
        """
        if self.method == LabelingMethod.PERCENTILE:
            return self._label_by_percentile(features, reference_data)
        elif self.method == LabelingMethod.THRESHOLD:
            return self._label_by_threshold(features)
        elif self.method == LabelingMethod.ADAPTIVE_THRESHOLD:
            return self._label_by_adaptive_threshold(features, reference_data)
        elif self.method == LabelingMethod.MULTI_CRITERIA:
            return self._label_by_multi_criteria(features, reference_data)
        else:
            raise ValueError(f"Unknown labeling method: {self.method}")
    
    def _label_by_percentile(
        self,
        features: Dict[str, float],
        reference_data: Optional[Dict[str, float]]
    ) -> Tuple[bool, float, str]:
        """
        Label based on percentile ranking.
        
        A video is viral if its engagement acceleration is in the
        top X percentile of all videos.
        """
        if reference_data is None:
            # Without reference data, use rough thresholds
            logger.warning("No reference data for percentile labeling, using defaults")
            return self._label_by_threshold(features)
        
        # Primary metric: view acceleration (captures viral growth pattern)
        acceleration = features.get('view_acceleration', 0)
        threshold = reference_data.get(f'acceleration_p{self.percentile_threshold}', 0)
        
        is_viral = acceleration >= threshold
        
        # Calculate confidence based on how far above/below threshold
        if threshold > 0:
            ratio = acceleration / threshold
            confidence = min(1.0, max(0.0, (ratio - 0.5) / 1.5))  # Scale 0.5-2.0 to 0-1
        else:
            confidence = 0.5
        
        reason = f"Acceleration {'above' if is_viral else 'below'} {self.percentile_threshold}th percentile"
        
        return is_viral, round(confidence, 3), reason
    
    def _label_by_threshold(
        self,
        features: Dict[str, float]
    ) -> Tuple[bool, float, str]:
        """
        Label based on absolute engagement thresholds.
        
        Uses engagement ratio and view growth rate.
        """
        # Define thresholds (these are rough estimates and should be tuned)
        VIEW_GROWTH_VIRAL = 1000  # 1000+ views/hour is high growth
        ENGAGEMENT_RATIO_VIRAL = 0.05  # 5%+ engagement is strong
        
        view_growth = features.get('view_growth_rate', 0)
        engagement_ratio = features.get('engagement_ratio', 0)
        
        # Score different aspects
        growth_score = min(1.0, view_growth / VIEW_GROWTH_VIRAL)
        engagement_score = min(1.0, engagement_ratio / ENGAGEMENT_RATIO_VIRAL)
        
        # Combined score
        combined_score = (growth_score * 0.6) + (engagement_score * 0.4)
        
        is_viral = combined_score >= 0.5
        confidence = combined_score
        
        reason = f"Growth score: {growth_score:.2f}, Engagement score: {engagement_score:.2f}"
        
        return is_viral, round(confidence, 3), reason
    
    def _label_by_adaptive_threshold(
        self,
        features: Dict[str, float],
        reference_data: Optional[Dict[str, float]]
    ) -> Tuple[bool, float, str]:
        """
        Label based on threshold relative to average.
        
        A video is viral if its growth rate is X times above
        the average for its category/timeframe.
        """
        if reference_data is None:
            return self._label_by_threshold(features)
        
        avg_growth = reference_data.get('avg_view_growth_rate', 100)
        video_growth = features.get('view_growth_rate', 0)
        
        threshold = avg_growth * self.growth_rate_multiplier
        is_viral = video_growth >= threshold
        
        # Confidence based on how much above threshold
        if threshold > 0:
            ratio = video_growth / threshold
            confidence = min(1.0, max(0.0, ratio / 2))
        else:
            confidence = 0.5
        
        reason = f"Growth rate {video_growth:.0f} vs threshold {threshold:.0f} ({self.growth_rate_multiplier}x avg)"
        
        return is_viral, round(confidence, 3), reason
    
    def _label_by_multi_criteria(
        self,
        features: Dict[str, float],
        reference_data: Optional[Dict[str, float]]
    ) -> Tuple[bool, float, str]:
        """
        Label using multiple criteria with weighted scoring.
        
        This is the most robust method, combining:
        - View growth rate
        - Engagement acceleration
        - Comment sentiment
        - Early performance
        """
        criteria_scores = []
        reasons = []
        
        # 1. View Growth Rate (weight: 0.3)
        view_growth = features.get('view_growth_rate', 0)
        if reference_data:
            avg_growth = reference_data.get('avg_view_growth_rate', 100)
            growth_score = min(1.0, view_growth / (avg_growth * 2)) if avg_growth > 0 else 0
        else:
            growth_score = min(1.0, view_growth / 1000)
        criteria_scores.append(('growth', growth_score, 0.3))
        reasons.append(f"Growth: {growth_score:.2f}")
        
        # 2. Engagement Acceleration (weight: 0.25)
        acceleration = features.get('view_acceleration', 0)
        acc_score = 1.0 if acceleration > 0 else 0.0  # Positive acceleration is key
        if acceleration > 0:
            acc_score = min(1.0, acceleration / 100)  # Scale to reasonable range
        criteria_scores.append(('acceleration', acc_score, 0.25))
        reasons.append(f"Accel: {acc_score:.2f}")
        
        # 3. Early Growth (weight: 0.25)
        early_growth = features.get('early_view_growth', 0)
        early_score = min(1.0, early_growth / 500)
        criteria_scores.append(('early', early_score, 0.25))
        reasons.append(f"Early: {early_score:.2f}")
        
        # 4. Sentiment (weight: 0.1)
        sentiment = features.get('mean_sentiment', 0)
        sentiment_score = (sentiment + 1) / 2  # Convert -1,1 to 0,1
        criteria_scores.append(('sentiment', sentiment_score, 0.1))
        reasons.append(f"Sent: {sentiment_score:.2f}")
        
        # 5. Engagement Ratio (weight: 0.1)
        engagement = features.get('engagement_ratio', 0)
        engagement_score = min(1.0, engagement / 0.05)  # 5% is high
        criteria_scores.append(('engagement', engagement_score, 0.1))
        reasons.append(f"Eng: {engagement_score:.2f}")
        
        # Calculate weighted sum
        total_score = sum(score * weight for _, score, weight in criteria_scores)
        
        is_viral = total_score >= 0.5
        confidence = total_score
        
        return is_viral, round(confidence, 3), " | ".join(reasons)
    
    def label_batch(
        self,
        video_features: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Label a batch of videos, computing reference statistics.
        
        Args:
            video_features: List of dicts with 'video_id' and 'features'
            
        Returns:
            List of dicts with video_id, is_viral, confidence, reason
        """
        if not video_features:
            return []
        
        # Compute reference statistics from the batch
        all_features = [vf['features'] for vf in video_features]
        reference_data = self._compute_reference_statistics(all_features)
        
        results = []
        for vf in video_features:
            is_viral, confidence, reason = self.label_video(
                vf['features'],
                reference_data
            )
            
            results.append({
                'video_id': vf['video_id'],
                'is_viral': is_viral,
                'confidence': confidence,
                'reason': reason,
                'labeling_method': self.method.value
            })
        
        viral_count = sum(1 for r in results if r['is_viral'])
        logger.info(f"Labeled {len(results)} videos: {viral_count} viral, {len(results) - viral_count} non-viral")
        
        return results
    
    def _compute_reference_statistics(
        self,
        features_list: List[Dict[str, float]]
    ) -> Dict[str, float]:
        """
        Compute reference statistics from a collection of videos.
        
        Args:
            features_list: List of feature dictionaries
            
        Returns:
            Dictionary of reference statistics
        """
        if not features_list:
            return {}
        
        # Extract key metrics
        growth_rates = [f.get('view_growth_rate', 0) for f in features_list]
        accelerations = [f.get('view_acceleration', 0) for f in features_list]
        engagement_ratios = [f.get('engagement_ratio', 0) for f in features_list]
        
        # Compute statistics
        stats = {
            'avg_view_growth_rate': float(np.mean(growth_rates)),
            'median_view_growth_rate': float(np.median(growth_rates)),
            'avg_acceleration': float(np.mean(accelerations)),
            'avg_engagement_ratio': float(np.mean(engagement_ratios)),
        }
        
        # Compute percentiles for acceleration
        for p in [75, 80, 85, 90, 95]:
            stats[f'acceleration_p{p}'] = float(np.percentile(accelerations, p))
            stats[f'growth_rate_p{p}'] = float(np.percentile(growth_rates, p))
        
        return stats


# Default labeler instance
labeler = ViralityLabeler(method=LabelingMethod.MULTI_CRITERIA)


def label_video(
    features: Dict[str, float],
    method: str = "multi_criteria"
) -> Tuple[bool, float, str]:
    """
    Convenience function to label a single video.
    
    Args:
        features: Extracted video features
        method: Labeling method name
        
    Returns:
        Tuple of (is_viral, confidence, reason)
    """
    method_enum = LabelingMethod(method)
    lbl = ViralityLabeler(method=method_enum)
    return lbl.label_video(features)
