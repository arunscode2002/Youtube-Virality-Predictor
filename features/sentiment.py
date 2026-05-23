"""
Sentiment Analysis for YouTube Comments.

Uses VADER (Valence Aware Dictionary and sEntiment Reasoner) 
for analyzing sentiment in comments, which is well-suited
for social media text with emojis and slang.
"""

from typing import Dict, List, Optional, Any
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from utils.helpers import get_logger, clean_text


logger = get_logger(__name__)


class SentimentAnalyzer:
    """
    Analyzes sentiment of YouTube comments using VADER.
    
    VADER is specifically attuned to sentiments expressed in social media.
    It handles:
    - Punctuation emphasis (!!!)
    - Capitalization (AMAZING)
    - Degree modifiers (very, extremely)
    - Negation handling
    - Emoji sentiment
    
    Returns compound score from -1 (most negative) to +1 (most positive).
    """
    
    def __init__(self):
        """Initialize the VADER sentiment analyzer."""
        self.analyzer = SentimentIntensityAnalyzer()
        logger.info("SentimentAnalyzer initialized with VADER")
    
    def analyze_text(self, text: str) -> Dict[str, float]:
        """
        Analyze sentiment of a single text.
        
        Args:
            text: Text to analyze
            
        Returns:
            Dictionary with sentiment scores:
            - neg: Negative sentiment proportion (0-1)
            - neu: Neutral sentiment proportion (0-1) 
            - pos: Positive sentiment proportion (0-1)
            - compound: Overall sentiment (-1 to +1)
        """
        if not text:
            return {'neg': 0.0, 'neu': 1.0, 'pos': 0.0, 'compound': 0.0}
        
        # Clean text before analysis
        cleaned = clean_text(text)
        
        # Get sentiment scores
        scores = self.analyzer.polarity_scores(cleaned)
        
        return scores
    
    def get_compound_score(self, text: str) -> float:
        """
        Get just the compound sentiment score for a text.
        
        Args:
            text: Text to analyze
            
        Returns:
            Compound score from -1 (negative) to +1 (positive)
        """
        return self.analyze_text(text)['compound']
    
    def analyze_comments(
        self,
        comments: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Analyze sentiment for a list of comments.
        
        Args:
            comments: List of comment dictionaries with 'text' field
            
        Returns:
            Comments with added 'sentiment_score' field
        """
        analyzed = []
        
        for comment in comments:
            text = comment.get('text', '')
            sentiment = self.analyze_text(text)
            
            analyzed.append({
                **comment,
                'sentiment_score': sentiment['compound'],
                'sentiment_breakdown': {
                    'negative': sentiment['neg'],
                    'neutral': sentiment['neu'],
                    'positive': sentiment['pos']
                }
            })
        
        return analyzed
    
    def get_aggregated_sentiment(
        self,
        comments: List[Dict[str, Any]],
        weighted: bool = True
    ) -> Dict[str, float]:
        """
        Calculate aggregated sentiment metrics for a video's comments.
        
        Args:
            comments: List of comment dictionaries
            weighted: If True, weight by comment like count
            
        Returns:
            Dictionary with aggregated sentiment metrics:
            - mean_sentiment: Average compound score
            - weighted_sentiment: Like-weighted average (if weighted=True)
            - positive_ratio: Proportion of positive comments
            - negative_ratio: Proportion of negative comments
            - sentiment_variance: Variance in sentiment (polarization indicator)
        """
        if not comments:
            return {
                'mean_sentiment': 0.0,
                'weighted_sentiment': 0.0,
                'positive_ratio': 0.0,
                'negative_ratio': 0.0,
                'sentiment_variance': 0.0
            }
        
        # Analyze all comments
        analyzed = self.analyze_comments(comments)
        
        scores = [c['sentiment_score'] for c in analyzed]
        likes = [c.get('like_count', 0) + 1 for c in analyzed]  # +1 to avoid zero weights
        
        # Calculate metrics
        import numpy as np
        
        scores_array = np.array(scores)
        likes_array = np.array(likes)
        
        mean_sentiment = float(np.mean(scores_array))
        
        # Weighted average by likes
        if weighted:
            weighted_sentiment = float(np.average(scores_array, weights=likes_array))
        else:
            weighted_sentiment = mean_sentiment
        
        # Positive/negative ratios (using 0.05 as neutral threshold)
        positive_count = sum(1 for s in scores if s > 0.05)
        negative_count = sum(1 for s in scores if s < -0.05)
        total = len(scores)
        
        positive_ratio = positive_count / total
        negative_ratio = negative_count / total
        
        # Sentiment variance (high variance = polarizing content)
        sentiment_variance = float(np.var(scores_array))
        
        return {
            'mean_sentiment': round(mean_sentiment, 4),
            'weighted_sentiment': round(weighted_sentiment, 4),
            'positive_ratio': round(positive_ratio, 4),
            'negative_ratio': round(negative_ratio, 4),
            'sentiment_variance': round(sentiment_variance, 4),
            'num_comments_analyzed': total
        }
    
    def classify_sentiment(self, compound_score: float) -> str:
        """
        Classify a compound score into sentiment category.
        
        Args:
            compound_score: VADER compound score
            
        Returns:
            'positive', 'negative', or 'neutral'
        """
        if compound_score >= 0.05:
            return 'positive'
        elif compound_score <= -0.05:
            return 'negative'
        else:
            return 'neutral'


# Singleton instance
sentiment_analyzer = SentimentAnalyzer()


def analyze_video_sentiment(comments: List[Dict[str, Any]]) -> Dict[str, float]:
    """
    Convenience function to analyze video comment sentiment.
    
    Args:
        comments: List of comment dictionaries
        
    Returns:
        Aggregated sentiment metrics
    """
    return sentiment_analyzer.get_aggregated_sentiment(comments)
