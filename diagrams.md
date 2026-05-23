# YouTube Virality Predictor - System Diagrams

Here are the Use Case and Entity-Relationship (ER) diagrams designed based on the project's technical architecture and backend configuration. You can visualize these by pasting them into [Mermaid Live Editor](https://mermaid.live/), or use them directly in Markdown viewers that support Mermaid.

## 1. Use Case Diagram

```mermaid
flowchart LR
    %% Actors
    User([User])
    Admin([System Administrator])

    %% System Boundary
    subgraph "YouTube Virality Predictor System"
        direction TB
        UC1([Submit a Video URL for analysis])
        UC2([View Viral Probability and Classifications])
        UC3([View Chart visualizations for Engagement] )
        UC4([Switch between different ML models])
        UC5([Trigger model retraining])
        UC6([Check system health and loaded models])
    end

    %% Relationships
    User --> UC1
    User --> UC2
    User --> UC3
    User --> UC4

    Admin --> UC5
    Admin --> UC6
```

## 2. Entity-Relationship (ER) Diagram

```mermaid
erDiagram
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
```
