import asyncio
import os
import sys
from config.settings import settings
from api.youtube_client import get_youtube_client, QuotaExceededError
from data.collector import DataCollector
from data.database import db_manager, DB_PATH
from features.labeler import labeler
from features.extractor import FeatureExtractor
from ml.train import train_models

async def main():
    if DB_PATH.exists():
        os.remove(DB_PATH)
        print(f"Removed old db at {DB_PATH}")

    await db_manager.ensure_initialized()
    client = get_youtube_client()
    collector = DataCollector()
    
    if hasattr(client, 'is_mock') and client.is_mock:
        print("Warning: Currently using MockYouTubeClient! Set a valid YOUTUBE_API_KEY in .env to use real API.")
        return

    queries = [
        "vlog", "gameplay", "news", "music", "tutorial", "review", 
        "reaction", "comedy", "sports highlights", "tech review", 
        "cooking recipe", "travel vlog", "podcast", "animation", 
        "documentary", "unboxing", "fitness", "makeup tutorial", 
        "diy craft", "car review", "finance tips", "movie trailer", 
        "live stream clip", "funny animals", "magic trick"
    ]
    
    video_ids = set()
    out_youtube = client._youtube
    
    print("Searching YouTube for diverse real videos...")
    for q in queries:
        if len(video_ids) >= 1000:
            break
        try:
            res = out_youtube.search().list(part="id", q=q, maxResults=50, type="video", order="viewCount").execute()
            for item in res.get('items', []):
                video_ids.add(item['id']['videoId'])
        except Exception as e:
            print(f"Search failed for query '{q}': {e}")
            
    video_ids = list(video_ids)[:1000]
    print(f"Collected {len(video_ids)} unique video IDs from search.")
    
    success_count = 0
    print("Fetching full data (metadata, stats, comments) for each video...")
    for i, vid in enumerate(video_ids):
        try:
            await collector.add_video(vid)
            success_count += 1
            if success_count % 50 == 0:
                print(f"Successfully processed {success_count}/{len(video_ids)} videos...")
        except QuotaExceededError:
            print("YouTube API Quota Exceeded! Stopping collection early.")
            break
        except Exception as e:
            # Skip videos with disabled comments or other issues
            pass
            
    print(f"Successfully fully collected data for {success_count} real videos.")
    
    if success_count == 0:
        print("No videos collected. Exiting.")
        return

    print("Labeling real videos based on engagement metrics...")
    active_videos = await db_manager.get_all_active_videos()
    extractor = FeatureExtractor()
    features_list = []
    
    for v in active_videos:
        vid = v['video_id']
        snapshots = await db_manager.get_engagement_history(vid)
        comments = await db_manager.get_video_comments(vid)
        if len(snapshots) < 2:
            continue
        feat = extractor.extract_features_for_model(snapshots, comments)
        feat_dict = dict(zip(extractor.get_feature_names(), feat))
        features_list.append({"video_id": vid, "features": feat_dict})
    
    labels = labeler.label_batch(features_list)
    for lbl in labels:
        await db_manager.save_label(
            lbl['video_id'],
            lbl['is_viral'],
            lbl['labeling_method'],
            lbl['confidence']
        )
    
    print("Training models on real data...")
    results = await train_models(generate_synthetic=False)
    for name, res in results.items():
        print(f"\n{name}:")
        if isinstance(res, dict):
            for k, v in res.items():
                print(f"  {k}: {v}")
        else:
            print(f"  {res}")
    
    print("Finished training models with real data.")

if __name__ == '__main__':
    asyncio.run(main())
