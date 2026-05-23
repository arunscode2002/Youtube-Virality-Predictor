import asyncio
from data.database import db_manager
from features.labeler import labeler
from features.extractor import FeatureExtractor
from ml.train import train_models

async def main():
    await db_manager.ensure_initialized()
    active_videos = await db_manager.get_all_active_videos()
    print(f"Found {len(active_videos)} active videos in DB.")
    
    extractor = FeatureExtractor()
    features_list = []
    
    for v in active_videos:
        vid = v['video_id']
        snapshots = list(await db_manager.get_engagement_history(vid))
        comments = await db_manager.get_video_comments(vid)
        
        if len(snapshots) == 1 and v.get('published_at'):
            start_snapshot = {
                'video_id': vid,
                'view_count': 0,
                'like_count': 0,
                'comment_count': 0,
                'hours_since_publish': 0,
                'timestamp': v['published_at']
            }
            snapshots = [start_snapshot] + snapshots
            
        if len(snapshots) < 2:
            continue
        feat = extractor.extract_features_for_model(snapshots, comments)
        feat_dict = dict(zip(extractor.FEATURE_NAMES, feat))
        features_list.append({"video_id": vid, "features": feat_dict})
    
    print(f"Extracted features for {len(features_list)} videos with >= 2 snapshots.")
    
    if len(features_list) > 0:
        labels = labeler.label_batch(features_list)
        for lbl in labels:
            await db_manager.save_label(
                lbl['video_id'],
                lbl['is_viral'],
                lbl['labeling_method'],
                lbl['confidence']
            )
        print(f"Saved {len(labels)} labels.")
    else:
        print("No videos with enough snapshots to label.")
    
    print("Training models on available data...")
    results = await train_models(generate_synthetic=False)
    for name, res in results.items():
        print(f"\n{name}:")
        if isinstance(res, dict):
            for k, v in res.items():
                print(f"  {k}: {v}")
        else:
            print(f"  {res}")

if __name__ == '__main__':
    asyncio.run(main())
