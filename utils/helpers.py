"""
Utility helper functions for the YouTube Virality Predictor.

Contains common functions used across the application.
"""

import re
import logging
from datetime import datetime, timezone
from typing import Optional, Tuple


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)


def get_logger(name: str) -> logging.Logger:
    """Get a configured logger instance."""
    return logging.getLogger(name)


def extract_video_id(url_or_id: str) -> Optional[str]:
    """
    Extract YouTube video ID from various URL formats or return ID directly.
    
    Supports:
    - Standard: https://www.youtube.com/watch?v=VIDEO_ID
    - Short: https://youtu.be/VIDEO_ID
    - Embed: https://www.youtube.com/embed/VIDEO_ID
    - Direct ID: VIDEO_ID (11 characters)
    
    Args:
        url_or_id: YouTube URL or video ID
        
    Returns:
        Extracted video ID or None if invalid
    """
    if not url_or_id:
        return None
    
    # Clean input
    url_or_id = url_or_id.strip()
    
    # Direct ID check (YouTube IDs are 11 characters, alphanumeric with - and _)
    if re.match(r'^[a-zA-Z0-9_-]{11}$', url_or_id):
        return url_or_id
    
    # URL patterns
    patterns = [
        # Standard URL: youtube.com/watch?v=VIDEO_ID
        r'(?:https?://)?(?:www\.)?youtube\.com/watch\?v=([a-zA-Z0-9_-]{11})',
        # Short URL: youtu.be/VIDEO_ID
        r'(?:https?://)?youtu\.be/([a-zA-Z0-9_-]{11})',
        # Embed URL: youtube.com/embed/VIDEO_ID
        r'(?:https?://)?(?:www\.)?youtube\.com/embed/([a-zA-Z0-9_-]{11})',
        # Shorts URL: youtube.com/shorts/VIDEO_ID
        r'(?:https?://)?(?:www\.)?youtube\.com/shorts/([a-zA-Z0-9_-]{11})',
    ]
    
    for pattern in patterns:
        match = re.search(pattern, url_or_id)
        if match:
            return match.group(1)
    
    return None


def parse_iso_duration(duration: str) -> int:
    """
    Parse ISO 8601 duration format to seconds.
    
    Args:
        duration: ISO 8601 duration string (e.g., 'PT4M13S')
        
    Returns:
        Duration in seconds
    """
    if not duration:
        return 0
    
    # Match pattern like PT4M13S or PT1H2M3S
    pattern = r'PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?'
    match = re.match(pattern, duration)
    
    if not match:
        return 0
    
    hours = int(match.group(1) or 0)
    minutes = int(match.group(2) or 0)
    seconds = int(match.group(3) or 0)
    
    return hours * 3600 + minutes * 60 + seconds


def get_current_utc_timestamp() -> datetime:
    """Get current UTC timestamp."""
    return datetime.now(timezone.utc)


def calculate_hours_since(timestamp: datetime) -> float:
    """
    Calculate hours elapsed since a given timestamp.
    
    Args:
        timestamp: Past datetime (should be timezone-aware)
        
    Returns:
        Hours elapsed as float
    """
    now = get_current_utc_timestamp()
    
    # Handle naive datetime by assuming UTC
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=timezone.utc)
    
    delta = now - timestamp
    return delta.total_seconds() / 3600


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """
    Safely divide two numbers, returning default if denominator is zero.
    
    Args:
        numerator: The numerator
        denominator: The denominator
        default: Value to return if division by zero
        
    Returns:
        Result of division or default value
    """
    if denominator == 0:
        return default
    return numerator / denominator


def format_number(number: int) -> str:
    """
    Format large numbers with K, M, B suffixes.
    
    Args:
        number: Number to format
        
    Returns:
        Formatted string (e.g., '1.5M', '234K')
    """
    if number >= 1_000_000_000:
        return f"{number / 1_000_000_000:.1f}B"
    elif number >= 1_000_000:
        return f"{number / 1_000_000:.1f}M"
    elif number >= 1_000:
        return f"{number / 1_000:.1f}K"
    return str(number)


def validate_percentage(value: float) -> Tuple[bool, float]:
    """
    Validate and clamp a percentage value between 0 and 100.
    
    Args:
        value: Value to validate
        
    Returns:
        Tuple of (is_valid, clamped_value)
    """
    is_valid = 0 <= value <= 100
    clamped = max(0, min(100, value))
    return is_valid, clamped


def clean_text(text: str) -> str:
    """
    Clean text for sentiment analysis.
    
    Removes URLs, extra whitespace, and normalizes text.
    
    Args:
        text: Raw text to clean
        
    Returns:
        Cleaned text
    """
    if not text:
        return ""
    
    # Remove URLs
    text = re.sub(r'http\S+|www\.\S+', '', text)
    
    # Remove extra whitespace
    text = ' '.join(text.split())
    
    # Remove special characters but keep basic punctuation
    text = re.sub(r'[^\w\s\'\",!?.-]', '', text)
    
    return text.strip()
