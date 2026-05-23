"""
Database Schema and Management for YouTube Virality Predictor.

Uses SQLite with async support via aiosqlite.
Stores video metadata, time-series engagement data, and comments.
"""

import sqlite3
import aiosqlite
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Any
from contextlib import asynccontextmanager

from config.settings import settings
from utils.helpers import get_logger


logger = get_logger(__name__)


# Database path
DB_PATH = settings.data_dir / "youtube_data.db"


def get_db_path() -> Path:
    """Get database file path, creating directory if needed."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return DB_PATH


# SQL Schema Definitions
SCHEMA = """
-- Videos table: stores video metadata
CREATE TABLE IF NOT EXISTS videos (
    video_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    description TEXT,
    channel_id TEXT,
    channel_title TEXT,
    published_at TEXT,
    tags TEXT,  -- JSON array
    category_id TEXT,
    duration_seconds INTEGER,
    definition TEXT,
    first_fetched_at TEXT NOT NULL,
    last_updated_at TEXT NOT NULL,
    is_active INTEGER DEFAULT 1
);

-- Engagement snapshots: time-series engagement data
CREATE TABLE IF NOT EXISTS engagement_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id TEXT NOT NULL,
    view_count INTEGER NOT NULL,
    like_count INTEGER NOT NULL,
    comment_count INTEGER NOT NULL,
    timestamp TEXT NOT NULL,
    hours_since_publish REAL,
    FOREIGN KEY (video_id) REFERENCES videos(video_id)
);

-- Index for efficient time-series queries
CREATE INDEX IF NOT EXISTS idx_snapshots_video_time 
ON engagement_snapshots(video_id, timestamp);

-- Comments table: stores comment text for sentiment analysis
CREATE TABLE IF NOT EXISTS comments (
    comment_id TEXT PRIMARY KEY,
    video_id TEXT NOT NULL,
    text TEXT NOT NULL,
    author TEXT,
    like_count INTEGER DEFAULT 0,
    published_at TEXT,
    fetched_at TEXT NOT NULL,
    sentiment_score REAL,  -- VADER compound score
    FOREIGN KEY (video_id) REFERENCES videos(video_id)
);

-- Index for video comments lookup
CREATE INDEX IF NOT EXISTS idx_comments_video 
ON comments(video_id);

-- Predictions table: stores prediction history
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id TEXT NOT NULL,
    viral_probability REAL NOT NULL,
    classification TEXT NOT NULL,
    model_used TEXT NOT NULL,
    features TEXT,  -- JSON object
    predicted_at TEXT NOT NULL,
    FOREIGN KEY (video_id) REFERENCES videos(video_id)
);

-- Labels table: stores virality labels for training
CREATE TABLE IF NOT EXISTS labels (
    video_id TEXT PRIMARY KEY,
    is_viral INTEGER NOT NULL,
    labeling_method TEXT NOT NULL,
    confidence REAL,
    labeled_at TEXT NOT NULL,
    FOREIGN KEY (video_id) REFERENCES videos(video_id)
);
"""


def init_database() -> None:
    """Initialize database with schema (synchronous version)."""
    db_path = get_db_path()
    
    logger.info(f"Initializing database at: {db_path}")
    
    conn = sqlite3.connect(str(db_path))
    try:
        conn.executescript(SCHEMA)
        conn.commit()
        logger.info("Database schema created successfully")
    finally:
        conn.close()


async def init_database_async() -> None:
    """Initialize database with schema (async version)."""
    db_path = get_db_path()
    
    logger.info(f"Initializing database at: {db_path}")
    
    async with aiosqlite.connect(str(db_path)) as db:
        await db.executescript(SCHEMA)
        await db.commit()
        logger.info("Database schema created successfully")


@asynccontextmanager
async def get_db_connection():
    """Async context manager for database connections."""
    db_path = get_db_path()
    async with aiosqlite.connect(str(db_path)) as db:
        db.row_factory = aiosqlite.Row
        yield db


class DatabaseManager:
    """
    Manager class for database operations.
    
    Provides async methods for CRUD operations on all tables.
    """
    
    def __init__(self):
        """Initialize the database manager."""
        self.db_path = get_db_path()
    
    async def ensure_initialized(self) -> None:
        """Ensure database is initialized with schema."""
        await init_database_async()
    
    # ==================== Videos ====================
    
    async def save_video(self, video_data: Dict[str, Any]) -> None:
        """
        Save or update video metadata.
        
        Args:
            video_data: Dictionary containing video metadata
        """
        import json
        
        now = datetime.now(timezone.utc).isoformat()
        tags_json = json.dumps(video_data.get('tags', []))
        
        async with get_db_connection() as db:
            await db.execute("""
                INSERT INTO videos (
                    video_id, title, description, channel_id, channel_title,
                    published_at, tags, category_id, duration_seconds, definition,
                    first_fetched_at, last_updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(video_id) DO UPDATE SET
                    title = excluded.title,
                    description = excluded.description,
                    last_updated_at = excluded.last_updated_at
            """, (
                video_data['video_id'],
                video_data.get('title', ''),
                video_data.get('description', ''),
                video_data.get('channel_id', ''),
                video_data.get('channel_title', ''),
                video_data.get('published_at', ''),
                tags_json,
                video_data.get('category_id', ''),
                video_data.get('duration_seconds', 0),
                video_data.get('definition', 'sd'),
                now,
                now
            ))
            await db.commit()
    
    async def get_video(self, video_id: str) -> Optional[Dict[str, Any]]:
        """Get video metadata by ID."""
        async with get_db_connection() as db:
            cursor = await db.execute(
                "SELECT * FROM videos WHERE video_id = ?",
                (video_id,)
            )
            row = await cursor.fetchone()
            
            if row:
                return dict(row)
            return None
    
    async def get_all_active_videos(self) -> List[Dict[str, Any]]:
        """Get all active videos (for data collection)."""
        async with get_db_connection() as db:
            cursor = await db.execute(
                "SELECT * FROM videos WHERE is_active = 1"
            )
            rows = await cursor.fetchall()
            return [dict(row) for row in rows]
    
    # ==================== Engagement Snapshots ====================
    
    async def save_engagement_snapshot(
        self,
        video_id: str,
        statistics: Dict[str, Any],
        hours_since_publish: Optional[float] = None
    ) -> None:
        """
        Save an engagement snapshot for a video.
        
        Args:
            video_id: The video ID
            statistics: Dictionary with view_count, like_count, comment_count
            hours_since_publish: Hours since video was published
        """
        async with get_db_connection() as db:
            await db.execute("""
                INSERT INTO engagement_snapshots (
                    video_id, view_count, like_count, comment_count,
                    timestamp, hours_since_publish
                ) VALUES (?, ?, ?, ?, ?, ?)
            """, (
                video_id,
                statistics['view_count'],
                statistics['like_count'],
                statistics['comment_count'],
                statistics.get('timestamp', datetime.now(timezone.utc).isoformat()),
                hours_since_publish
            ))
            await db.commit()
    
    async def get_engagement_history(
        self,
        video_id: str,
        limit: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Get engagement history for a video, ordered by time.
        
        Args:
            video_id: The video ID
            limit: Maximum number of snapshots to return
            
        Returns:
            List of engagement snapshots ordered by timestamp
        """
        query = """
            SELECT * FROM engagement_snapshots 
            WHERE video_id = ? 
            ORDER BY timestamp ASC
        """
        
        if limit:
            query += f" LIMIT {limit}"
        
        async with get_db_connection() as db:
            cursor = await db.execute(query, (video_id,))
            rows = await cursor.fetchall()
            return [dict(row) for row in rows]
    
    async def get_latest_snapshot(self, video_id: str) -> Optional[Dict[str, Any]]:
        """Get the most recent engagement snapshot for a video."""
        async with get_db_connection() as db:
            cursor = await db.execute("""
                SELECT * FROM engagement_snapshots 
                WHERE video_id = ? 
                ORDER BY timestamp DESC 
                LIMIT 1
            """, (video_id,))
            row = await cursor.fetchone()
            
            if row:
                return dict(row)
            return None
    
    # ==================== Comments ====================
    
    async def save_comments(self, comments: List[Dict[str, Any]]) -> None:
        """
        Save multiple comments (bulk insert).
        
        Args:
            comments: List of comment dictionaries
        """
        if not comments:
            return
        
        async with get_db_connection() as db:
            await db.executemany("""
                INSERT OR REPLACE INTO comments (
                    comment_id, video_id, text, author,
                    like_count, published_at, fetched_at, sentiment_score
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, [
                (
                    c['comment_id'],
                    c['video_id'],
                    c['text'],
                    c.get('author', ''),
                    c.get('like_count', 0),
                    c.get('published_at', ''),
                    c.get('fetched_at', datetime.now(timezone.utc).isoformat()),
                    c.get('sentiment_score')
                )
                for c in comments
            ])
            await db.commit()
    
    async def get_video_comments(self, video_id: str) -> List[Dict[str, Any]]:
        """Get all comments for a video."""
        async with get_db_connection() as db:
            cursor = await db.execute(
                "SELECT * FROM comments WHERE video_id = ?",
                (video_id,)
            )
            rows = await cursor.fetchall()
            return [dict(row) for row in rows]
    
    # ==================== Predictions ====================
    
    async def save_prediction(
        self,
        video_id: str,
        viral_probability: float,
        classification: str,
        model_used: str,
        features: Optional[Dict[str, Any]] = None
    ) -> None:
        """Save a prediction result."""
        import json
        
        async with get_db_connection() as db:
            await db.execute("""
                INSERT INTO predictions (
                    video_id, viral_probability, classification,
                    model_used, features, predicted_at
                ) VALUES (?, ?, ?, ?, ?, ?)
            """, (
                video_id,
                viral_probability,
                classification,
                model_used,
                json.dumps(features) if features else None,
                datetime.now(timezone.utc).isoformat()
            ))
            await db.commit()
    
    async def get_prediction_history(
        self,
        video_id: str
    ) -> List[Dict[str, Any]]:
        """Get prediction history for a video."""
        async with get_db_connection() as db:
            cursor = await db.execute("""
                SELECT * FROM predictions 
                WHERE video_id = ? 
                ORDER BY predicted_at DESC
            """, (video_id,))
            rows = await cursor.fetchall()
            return [dict(row) for row in rows]
    
    # ==================== Labels ====================
    
    async def save_label(
        self,
        video_id: str,
        is_viral: bool,
        labeling_method: str,
        confidence: Optional[float] = None
    ) -> None:
        """Save or update a virality label for a video."""
        async with get_db_connection() as db:
            await db.execute("""
                INSERT INTO labels (
                    video_id, is_viral, labeling_method, confidence, labeled_at
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(video_id) DO UPDATE SET
                    is_viral = excluded.is_viral,
                    labeling_method = excluded.labeling_method,
                    confidence = excluded.confidence,
                    labeled_at = excluded.labeled_at
            """, (
                video_id,
                1 if is_viral else 0,
                labeling_method,
                confidence,
                datetime.now(timezone.utc).isoformat()
            ))
            await db.commit()
    
    async def get_labeled_videos(self) -> List[Dict[str, Any]]:
        """Get all labeled videos for training."""
        async with get_db_connection() as db:
            cursor = await db.execute("""
                SELECT v.*, l.is_viral, l.labeling_method, l.confidence
                FROM videos v
                JOIN labels l ON v.video_id = l.video_id
            """)
            rows = await cursor.fetchall()
            return [dict(row) for row in rows]
    
    # ==================== Analytics ====================
    
    async def get_video_count(self) -> int:
        """Get total number of videos in database."""
        async with get_db_connection() as db:
            cursor = await db.execute("SELECT COUNT(*) FROM videos")
            row = await cursor.fetchone()
            return row[0] if row else 0
    
    async def get_snapshot_count(self, video_id: Optional[str] = None) -> int:
        """Get number of engagement snapshots."""
        async with get_db_connection() as db:
            if video_id:
                cursor = await db.execute(
                    "SELECT COUNT(*) FROM engagement_snapshots WHERE video_id = ?",
                    (video_id,)
                )
            else:
                cursor = await db.execute(
                    "SELECT COUNT(*) FROM engagement_snapshots"
                )
            row = await cursor.fetchone()
            return row[0] if row else 0


# Global database manager instance
db_manager = DatabaseManager()


# Initialize database on module import (sync version for simplicity)
if __name__ == "__main__":
    init_database()
