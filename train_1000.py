import asyncio
import os
from pathlib import Path

# Important: set up imports correctly
from ml.train import train_models
from data.database import DB_PATH

async def main():
    if DB_PATH.exists():
        os.remove(DB_PATH)
        print(f"Removed existing db at {DB_PATH}")
    
    print("Starting generation and training of 1000 videos...")
    results = await train_models(generate_synthetic=True, num_synthetic_videos=1000)
    print("\nTraining Results:")
    for name, result in results.items():
        print(f"\n{name}:")
        if isinstance(result, dict):
            for key, value in result.items():
                print(f"  {key}: {value}")
        else:
            print(f"  {result}")

if __name__ == "__main__":
    asyncio.run(main())
