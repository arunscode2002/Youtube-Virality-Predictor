import base64
import zlib
import urllib.request
import os

diagrams = {
    "usecase_diagram": """flowchart LR
    User([User])
    Admin([System Administrator])

    subgraph "YouTube Virality Predictor System"
        direction TB
        UC1([Submit a Video URL for analysis])
        UC2([View Viral Probability and Classifications])
        UC3([View Chart visualizations for Engagement])
        UC4([Switch between different ML models])
        UC5([Trigger model retraining])
        UC6([Check system health and loaded models])
    end

    User --> UC1
    User --> UC2
    User --> UC3
    User --> UC4

    Admin --> UC5
    Admin --> UC6
""",
    "er_diagram": """erDiagram
    VIDEO ||--o{ ENGAGEMENT_SNAPSHOT : "has"
    VIDEO ||--o{ PREDICTION : "logs"
    VIDEO ||--o{ COMMENT : "contains"

    VIDEO {
        string video_id PK
        string title
        string channel_title
        datetime published_at
        int duration_seconds
    }

    ENGAGEMENT_SNAPSHOT {
        int snapshot_id PK
        string video_id FK
        datetime timestamp
        float hours_since_publish
        int view_count
        int like_count
        int comment_count
    }

    PREDICTION {
        int prediction_id PK
        string video_id FK
        datetime timestamp
        float viral_probability
        string classification
        string model_used
    }

    COMMENT {
        string comment_id PK
        string video_id FK
        string text
        datetime timestamp
        float mean_sentiment
        float positivity_ratio
    }
"""
}

def generate_kroki_url(diagram_type, diagram_text):
    data = diagram_text.encode('utf-8')
    compressed = zlib.compress(data, 9)
    encoded = base64.urlsafe_b64encode(compressed).decode('ascii')
    return f"https://kroki.io/{diagram_type}/png/{encoded}"

def main():
    for name, code in diagrams.items():
        url = generate_kroki_url('mermaid', code)
        print(f"Downloading {name}.png...")
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req) as response, open(f"{name}.png", 'wb') as out_file:
                out_file.write(response.read())
            print(f"Saved {name}.png successfully!")
        except Exception as e:
            print(f"Failed to generate {name}.png: {e}")

if __name__ == "__main__":
    main()
