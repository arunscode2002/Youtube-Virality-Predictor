"""
Data Collector for YouTube Virality Predictor.

Handles scheduled data collection from YouTube API,
storing time-series engagement snapshots.
"""

import asyncio
from datetime import datetime, timezone
from typing import List, Optional, Dict, Any
from dateutil import parser as date_parser

from config.settings import settings
from utils.helpers import get_logger, calculate_hours_since
from api.youtube_client import get_youtube_client, YouTubeAPIError, VideoNotFoundError
from data.database import db_manager, init_database


logger = get_logger(__name__)


class DataCollector:
    """
    Collects and stores YouTube video engagement data over time.
    
    Handles:
    - Initial video ingestion
    - Periodic engagement snapshot collection
    - Comment fetching for sentiment analysis
    - Error handling for deleted/private videos
    """
    
    def __init__(self):
        """Initialize the data collector."""
        self.youtube = get_youtube_client()
        self.collection_interval = settings.collection_interval_hours * 3600  # Convert to seconds
    
    async def add_video(self, video_url_or_id: str) -> Dict[str, Any]:
        """
        Add a new video to track.
        
        Fetches initial metadata and first engagement snapshot.
        
        Args:
            video_url_or_id: YouTube video URL or ID
            
        Returns:
            Dictionary with video data and initial stats
        """
        logger.info(f"Adding video: {video_url_or_id}")
        
        try:
            # Fetch full video data from YouTube
            video_data = self.youtube.get_full_video_data(video_url_or_id)
            
            # Save video metadata
            await db_manager.save_video(video_data)
            
            # Calculate hours since publish
            hours_since_publish = None
            if video_data.get('published_at'):
                try:
                    publish_date = date_parser.parse(video_data['published_at'])
                    hours_since_publish = calculate_hours_since(publish_date)
                except Exception as e:
                    logger.warning(f"Could not parse publish date: {e}")
            
            # Save initial engagement snapshot
            await db_manager.save_engagement_snapshot(
                video_id=video_data['video_id'],
                statistics=video_data['statistics'],
                hours_since_publish=hours_since_publish
            )
            
            # Save comments for sentiment analysis
            if video_data.get('comments'):
                await db_manager.save_comments(video_data['comments'])
            
            logger.info(f"Successfully added video: {video_data['video_id']}")
            
            return video_data
            
        except VideoNotFoundError as e:
            logger.error(f"Video not found: {e}")
            raise
        except YouTubeAPIError as e:
            logger.error(f"YouTube API error: {e}")
            raise
    
    async def collect_snapshot(self, video_id: str) -> Optional[Dict[str, Any]]:
        """
        Collect a single engagement snapshot for a video.
        
        Args:
            video_id: The video ID to collect data for
            
        Returns:
            Statistics dictionary or None if failed
        """
        try:
            # Get current statistics
            statistics = self.youtube.get_video_statistics(video_id)
            
            # Get video metadata to calculate hours since publish
            video = await db_manager.get_video(video_id)
            hours_since_publish = None
            
            if video and video.get('published_at'):
                try:
                    publish_date = date_parser.parse(video['published_at'])
                    hours_since_publish = calculate_hours_since(publish_date)
                except Exception:
                    pass
            
            # Save snapshot
            await db_manager.save_engagement_snapshot(
                video_id=video_id,
                statistics=statistics,
                hours_since_publish=hours_since_publish
            )
            
            logger.debug(f"Collected snapshot for {video_id}: {statistics['view_count']} views")
            
            return statistics
            
        except VideoNotFoundError:
            logger.warning(f"Video {video_id} no longer available")
            # Could mark video as inactive here
            return None
        except YouTubeAPIError as e:
            logger.error(f"Failed to collect snapshot for {video_id}: {e}")
            return None
    
    async def collect_all_snapshots(self) -> Dict[str, int]:
        """
        Collect snapshots for all active videos.
        
        Returns:
            Dictionary with success and failure counts
        """
        videos = await db_manager.get_all_active_videos()
        
        success_count = 0
        failure_count = 0
        
        for video in videos:
            result = await self.collect_snapshot(video['video_id'])
            
            if result:
                success_count += 1
            else:
                failure_count += 1
            
            # Small delay between API calls to avoid rate limiting
            await asyncio.sleep(0.5)
        
        logger.info(
            f"Collection complete: {success_count} success, {failure_count} failed"
        )
        
        return {
            'success': success_count,
            'failure': failure_count,
            'total': len(videos)
        }
    
    async def run_collection_loop(self) -> None:
        """
        Run continuous collection loop.
        
        Collects snapshots at configured intervals until stopped.
        """
        logger.info(
            f"Starting collection loop "
            f"(interval: {settings.collection_interval_hours}h)"
        )
        
        while True:
            try:
                await self.collect_all_snapshots()
            except Exception as e:
                logger.error(f"Collection loop error: {e}")
            
            # Wait for next collection interval
            await asyncio.sleep(self.collection_interval)


class SyntheticDataGenerator:
    """
    Generates synthetic training data for demonstration purposes.
    
    Creates realistic engagement patterns for both viral and non-viral videos.
    """
    
    def __init__(self, num_videos: int = 100):
        """
        Initialize the generator.
        
        Args:
            num_videos: Number of synthetic videos to generate
        """
        self.num_videos = num_videos
    
    async def generate(self) -> Dict[str, Any]:
        """
        Generate synthetic dataset with realistic engagement patterns.
        
        Returns:
            Summary of generated data
        """
        import random
        import numpy as np
        
        logger.info(f"Generating {self.num_videos} synthetic videos...")
        
        # Ensure database is initialized
        init_database()
        
        viral_count = 0
        non_viral_count = 0
        
        for i in range(self.num_videos):
            video_id = f"synthetic_{i:05d}"
            
            # Determine if this video should be viral (20% chance)
            is_viral = random.random() < 0.20
            
            if is_viral:
                viral_count += 1
            else:
                non_viral_count += 1
            
            # Generate video metadata
            video_data = {
                'video_id': video_id,
                'title': f"{'Viral' if is_viral else 'Regular'} Video {i}",
                'description': 'Synthetic video for testing',
                'channel_id': f'channel_{random.randint(1, 50)}',
                'channel_title': f'Channel {random.randint(1, 50)}',
                'published_at': datetime.now(timezone.utc).isoformat(),
                'tags': ['synthetic', 'test'],
                'category_id': str(random.randint(1, 30)),
                'duration_seconds': random.randint(60, 1800),
                'definition': 'hd'
            }
            
            await db_manager.save_video(video_data)
            
            # Generate engagement time series (12 snapshots over 72 hours)
            base_views = random.randint(100, 10000) if not is_viral else random.randint(10000, 100000)
            
            for hour in range(0, 73, 6):  # Every 6 hours for 72 hours
                if is_viral:
                    # Viral pattern: exponential growth with high acceleration
                    multiplier = np.exp(hour / 24)  # Exponential growth
                    noise = random.uniform(0.9, 1.3)
                else:
                    # Non-viral pattern: linear or logarithmic growth
                    multiplier = 1 + (hour / 72) * random.uniform(0.5, 2)
                    noise = random.uniform(0.8, 1.2)
                
                views = int(base_views * multiplier * noise)
                likes = int(views * random.uniform(0.02, 0.08))
                comments = int(views * random.uniform(0.001, 0.02))
                
                await db_manager.save_engagement_snapshot(
                    video_id=video_id,
                    statistics={
                        'view_count': views,
                        'like_count': likes,
                        'comment_count': comments,
                        'timestamp': datetime.now(timezone.utc).isoformat()
                    },
                    hours_since_publish=hour
                )
            
            # Generate synthetic comments
            sample_viral_comments = [
                "OMG this is AMAZING! 🔥🔥🔥",
                "Best video I've seen this year!",
                "This deserves more views!",
                "Absolutely incredible content!",
                "Mind blown! 🤯 Sharing this everywhere!"
            ]
            
            sample_non_viral_comments = [
                "Pretty good video",
                "Not bad",
                "Could have been better",
                "Average content",
                "Meh, seen similar stuff before"
            ]
            
            comments = [
                {
                    'comment_id': f'{video_id}_comment_{j}',
                    'video_id': video_id,
                    'text': random.choice(sample_viral_comments if is_viral else sample_non_viral_comments),
                    'author': f'User{j}',
                    'like_count': random.randint(0, 500) if is_viral else random.randint(0, 50),
                    'published_at': datetime.now(timezone.utc).isoformat(),
                    'fetched_at': datetime.now(timezone.utc).isoformat()
                }
                for j in range(random.randint(5, 20))
            ]
            
            await db_manager.save_comments(comments)
            
            # Save label
            await db_manager.save_label(
                video_id=video_id,
                is_viral=is_viral,
                labeling_method='synthetic',
                confidence=1.0
            )
        
        logger.info(
            f"Generated {self.num_videos} videos: "
            f"{viral_count} viral, {non_viral_count} non-viral"
        )
        
        return {
            'total_videos': self.num_videos,
            'viral_videos': viral_count,
            'non_viral_videos': non_viral_count
        }


# Convenience function to generate demo data
async def generate_demo_data(num_videos: int = 100) -> Dict[str, Any]:
    """Generate synthetic demo data for testing."""
    generator = SyntheticDataGenerator(num_videos)
    return await generator.generate()


if __name__ == "__main__":
    # Run data generation when script is executed directly
    asyncio.run(generate_demo_data(100))
