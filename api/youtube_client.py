"""
YouTube API Client for the Virality Predictor.

Wraps the YouTube Data API v3 for fetching video metadata,
statistics, and comments with proper error handling and quota management.
"""

import os
from typing import Dict, List, Optional, Any
from datetime import datetime, timezone
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

from config.settings import settings
from utils.helpers import get_logger, extract_video_id, parse_iso_duration


logger = get_logger(__name__)


class YouTubeAPIError(Exception):
    """Custom exception for YouTube API errors."""
    pass


class VideoNotFoundError(YouTubeAPIError):
    """Raised when a video is not found or is private/deleted."""
    pass


class QuotaExceededError(YouTubeAPIError):
    """Raised when API quota is exceeded."""
    pass


class YouTubeClient:
    """
    Client for interacting with YouTube Data API v3.
    
    Handles authentication, request management, and error handling
    for fetching video data required for virality prediction.
    """
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize the YouTube client.
        
        Args:
            api_key: YouTube Data API v3 key. Falls back to env variable.
        """
        self.api_key = api_key or settings.youtube_api_key
        
        if not self.api_key:
            logger.warning(
                "No YouTube API key provided. "
                "Set YOUTUBE_API_KEY in environment or .env file."
            )
            self._youtube = None
        else:
            self._youtube = build(
                'youtube', 'v3',
                developerKey=self.api_key,
                cache_discovery=False
            )
        
        # Track quota usage (daily limit: 10,000 units)
        self._quota_used = 0
    
    @property
    def is_configured(self) -> bool:
        """Check if API client is properly configured."""
        return self._youtube is not None
    
    def _check_quota(self, cost: int = 1) -> None:
        """
        Check and track quota usage.
        
        Args:
            cost: Quota cost of the operation
            
        Raises:
            QuotaExceededError: If quota limit approached
        """
        self._quota_used += cost
        
        # Warn if approaching limit (10,000 daily)
        if self._quota_used > 9000:
            logger.warning(f"Approaching quota limit. Used: {self._quota_used}")
    
    def get_video_metadata(self, video_id: str) -> Dict[str, Any]:
        """
        Fetch video metadata including title, description, channel info.
        
        Args:
            video_id: YouTube video ID
            
        Returns:
            Dictionary containing video metadata
            
        Raises:
            VideoNotFoundError: If video doesn't exist or is private
            YouTubeAPIError: For other API errors
        """
        if not self.is_configured:
            raise YouTubeAPIError("YouTube API client not configured")
        
        try:
            self._check_quota(cost=1)  # snippet costs 1 unit
            
            response = self._youtube.videos().list(
                part='snippet,contentDetails',
                id=video_id
            ).execute()
            
            if not response.get('items'):
                raise VideoNotFoundError(f"Video not found: {video_id}")
            
            item = response['items'][0]
            snippet = item['snippet']
            content_details = item['contentDetails']
            
            return {
                'video_id': video_id,
                'title': snippet.get('title', ''),
                'description': snippet.get('description', ''),
                'channel_id': snippet.get('channelId', ''),
                'channel_title': snippet.get('channelTitle', ''),
                'published_at': snippet.get('publishedAt', ''),
                'tags': snippet.get('tags', []),
                'category_id': snippet.get('categoryId', ''),
                'duration_seconds': parse_iso_duration(
                    content_details.get('duration', '')
                ),
                'definition': content_details.get('definition', 'sd'),
                'fetched_at': datetime.now(timezone.utc).isoformat()
            }
            
        except HttpError as e:
            self._handle_http_error(e, video_id)
    
    def get_video_statistics(self, video_id: str) -> Dict[str, Any]:
        """
        Fetch video statistics (views, likes, comments).
        
        Args:
            video_id: YouTube video ID
            
        Returns:
            Dictionary containing video statistics with timestamp
            
        Raises:
            VideoNotFoundError: If video doesn't exist
            YouTubeAPIError: For other API errors
        """
        if not self.is_configured:
            raise YouTubeAPIError("YouTube API client not configured")
        
        try:
            self._check_quota(cost=1)  # statistics costs 1 unit
            
            response = self._youtube.videos().list(
                part='statistics',
                id=video_id
            ).execute()
            
            if not response.get('items'):
                raise VideoNotFoundError(f"Video not found: {video_id}")
            
            stats = response['items'][0].get('statistics', {})
            
            return {
                'video_id': video_id,
                'view_count': int(stats.get('viewCount', 0)),
                'like_count': int(stats.get('likeCount', 0)),
                'comment_count': int(stats.get('commentCount', 0)),
                'favorite_count': int(stats.get('favoriteCount', 0)),
                'timestamp': datetime.now(timezone.utc).isoformat()
            }
            
        except HttpError as e:
            self._handle_http_error(e, video_id)
    
    def get_video_comments(
        self,
        video_id: str,
        max_results: int = 100
    ) -> List[Dict[str, Any]]:
        """
        Fetch top-level comments for a video.
        
        Args:
            video_id: YouTube video ID
            max_results: Maximum number of comments to fetch (max 100 per request)
            
        Returns:
            List of comment dictionaries
            
        Raises:
            YouTubeAPIError: For API errors
        """
        if not self.is_configured:
            raise YouTubeAPIError("YouTube API client not configured")
        
        comments = []
        
        try:
            self._check_quota(cost=1)  # commentThreads costs 1 unit
            
            response = self._youtube.commentThreads().list(
                part='snippet',
                videoId=video_id,
                textFormat='plainText',
                order='relevance',
                maxResults=min(max_results, 100)
            ).execute()
            
            for item in response.get('items', []):
                snippet = item['snippet']['topLevelComment']['snippet']
                comments.append({
                    'comment_id': item['id'],
                    'video_id': video_id,
                    'text': snippet.get('textDisplay', ''),
                    'author': snippet.get('authorDisplayName', ''),
                    'like_count': int(snippet.get('likeCount', 0)),
                    'published_at': snippet.get('publishedAt', ''),
                    'fetched_at': datetime.now(timezone.utc).isoformat()
                })
            
            return comments
            
        except HttpError as e:
            # Comments might be disabled - handle gracefully
            if e.resp.status == 403:
                logger.warning(f"Comments disabled for video: {video_id}")
                return []
            self._handle_http_error(e, video_id)
    
    def get_full_video_data(self, video_url_or_id: str) -> Dict[str, Any]:
        """
        Fetch all available data for a video in one call.
        
        Combines metadata, statistics, and comments.
        
        Args:
            video_url_or_id: YouTube video URL or ID
            
        Returns:
            Complete video data dictionary
        """
        video_id = extract_video_id(video_url_or_id)
        
        if not video_id:
            raise YouTubeAPIError(f"Invalid video URL or ID: {video_url_or_id}")
        
        # Fetch all data
        metadata = self.get_video_metadata(video_id)
        statistics = self.get_video_statistics(video_id)
        comments = self.get_video_comments(video_id, max_results=50)
        
        return {
            **metadata,
            'statistics': statistics,
            'comments': comments,
            'comment_sample_size': len(comments)
        }
    
    def _handle_http_error(self, error: HttpError, video_id: str) -> None:
        """
        Handle HTTP errors from the YouTube API.
        
        Args:
            error: The HttpError exception
            video_id: The video ID that caused the error
            
        Raises:
            Appropriate custom exception based on error type
        """
        status = error.resp.status
        
        if status == 404:
            raise VideoNotFoundError(f"Video not found: {video_id}")
        elif status == 403:
            # Could be quota exceeded or forbidden content
            error_reason = error.error_details[0].get('reason', '') if error.error_details else ''
            
            if 'quotaExceeded' in str(error):
                raise QuotaExceededError("YouTube API quota exceeded")
            
            raise YouTubeAPIError(f"Access forbidden for video {video_id}: {error_reason}")
        else:
            logger.error(f"YouTube API error: {error}")
            raise YouTubeAPIError(f"API error ({status}): {error}")


# Create a mock client for testing without API key
class MockYouTubeClient:
    """
    Mock YouTube client for testing and demo purposes.
    
    Returns synthetic data that simulates real API responses.
    """
    
    def __init__(self):
        self.is_configured = True
        logger.info("Using MockYouTubeClient - no real API calls will be made")
    
    def get_video_metadata(self, video_id: str) -> Dict[str, Any]:
        """Return mock metadata."""
        return {
            'video_id': video_id,
            'title': f'Demo Video {video_id}',
            'description': 'This is a demo video for testing the virality predictor.',
            'channel_id': 'UC_demo_channel',
            'channel_title': 'Demo Channel',
            'published_at': '2024-01-01T00:00:00Z',
            'tags': ['demo', 'test', 'viral'],
            'category_id': '22',
            'duration_seconds': 300,
            'definition': 'hd',
            'fetched_at': datetime.now(timezone.utc).isoformat()
        }
    
    def get_video_statistics(self, video_id: str) -> Dict[str, Any]:
        """Return mock statistics."""
        import random
        base_views = random.randint(1000, 1000000)
        
        return {
            'video_id': video_id,
            'view_count': base_views,
            'like_count': int(base_views * random.uniform(0.02, 0.08)),
            'comment_count': int(base_views * random.uniform(0.001, 0.01)),
            'favorite_count': 0,
            'timestamp': datetime.now(timezone.utc).isoformat()
        }
    
    def get_video_comments(self, video_id: str, max_results: int = 100) -> List[Dict[str, Any]]:
        """Return mock comments."""
        sample_comments = [
            "This video is amazing! 🔥",
            "Can't believe how good this is",
            "Worst video ever, disliked",
            "Pretty average content tbh",
            "OMG this is going viral!!!",
            "First! Love this channel",
            "This changed my life, thank you",
            "Boring, stopped watching at 2 min",
            "The best video on YouTube right now",
            "Meh, seen better"
        ]
        
        import random
        num_comments = min(max_results, random.randint(5, 20))
        
        return [
            {
                'comment_id': f'comment_{i}',
                'video_id': video_id,
                'text': random.choice(sample_comments),
                'author': f'User{i}',
                'like_count': random.randint(0, 1000),
                'published_at': '2024-01-01T00:00:00Z',
                'fetched_at': datetime.now(timezone.utc).isoformat()
            }
            for i in range(num_comments)
        ]
    
    def get_full_video_data(self, video_url_or_id: str) -> Dict[str, Any]:
        """Return mock full video data."""
        video_id = extract_video_id(video_url_or_id) or video_url_or_id
        
        metadata = self.get_video_metadata(video_id)
        statistics = self.get_video_statistics(video_id)
        comments = self.get_video_comments(video_id)
        
        return {
            **metadata,
            'statistics': statistics,
            'comments': comments,
            'comment_sample_size': len(comments)
        }


def get_youtube_client() -> YouTubeClient:
    """
    Factory function to get appropriate YouTube client.
    
    Returns real client if API key is available, otherwise mock client.
    """
    client = YouTubeClient()
    
    if not client.is_configured:
        logger.warning("Falling back to MockYouTubeClient")
        return MockYouTubeClient()
    
    return client
