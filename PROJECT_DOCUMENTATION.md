# YouTube Virality Predictor - Comprehensive System Documentation

## Table of Contents
1. [Executive Summary](#1-executive-summary)
2. [System Architecture](#2-system-architecture)
3. [Component Deep Dive](#3-component-deep-dive)
4. [Detailed Execution Flow](#4-detailed-execution-flow-the-life-of-a-request)
5. [Setup and Usage](#5-setup-and-usage)
6. [Directory Structure](#6-directory-structure)

## 1. Executive Summary

The **YouTube Virality Predictor** is an advanced machine learning system designed to predict the future viral potential of YouTube videos based on their early engagement patterns. Unlike traditional metrics that rely solely on view counts, this system analyzes the *derivatives* of engagement—velocity, acceleration, and specific ratios—to distinguish between linear organic growth and exponential viral growth.

The system provides a real-time dashboard and API that allows creators and analysts to input a video URL and receive a probability score (0-100%) of that video going viral, along with a breakdown of *why* (view acceleration, sentiment, etc.).

---

## 2. System Architecture

The application is built on a modern, decoupled architecture:

### High-Level Data Flow

1.  **Input**: User submits a YouTube URL via Dashboard or API.
2.  **Data Acquisition**: System fetches real-time metadata (views, likes, comments) from YouTube Data API v3.
3.  **History Enrichment**: System checks its internal SQLite database for historical snapshots of this video to reconstruct its growth curve.
    *   *Self-Correction*: If no history exists, it synthetically assumes "Zero state" at upload time to allow immediate velocity calculations.
4.  **Feature Engineering**: Raw data is transformed into 17 temporal features (e.g., `view_acceleration`, `engagement_ratio`).
5.  **Inference**: A trained Ensemble Model (Gradient Boosting / Random Forest) evaluates the feature vector.
6.  **Persistence**: The prediction and current snapshot are saved to the database for future learning.
7.  **Output**: JSON response to API / Visual update on Dashboard.

### Technology Stack

*   **Backend**: Python 3.12, FastAPI (Async REST API)
*   **Machine Learning**: scikit-learn (RF/GBM), TensorFlow (LSTM), NumPy, Pandas
*   **Database**: SQLite with `aiosqlite` for async I/O
*   **Frontend**: Vanilla JavaScript (ES6+), CSS3 (Glassmorphism), Chart.js
*   **Infrastructure**: Docker, Docker Compose

---

## 3. Component Deep Dive

### 3.1. Data Layer (`data/`)

The data layer handles storage and retrieval of time-series engagement data.

*   **Database Schema (`database.py`)**:
    *   `videos`: Stores static metadata (Title, Channel, Publish Date).
    *   `engagement_snapshots`: Time-series data points. Each row is a snapshot of `views`, `likes`, `comments` at a specific `timestamp`.
    *   `predictions`: Log of every prediction made, used for future model retraining.
*   **Collector (`collector.py`)**:
    *   Runs background tasks to fetch updates for tracked videos.
    *   **Synthetic Data Generator**: Crucial for the "Cold Start" problem. It generates realistic viral and non-viral growth curves using mathematical functions (exponential for viral, linear/logarithmic for non-viral) with added noise to train the models before real data is accumulated.

### 3.2. Feature Engineering (`features/extractor.py`)

This is the system's "Brain". It transforms raw numbers into predictive signals.

**Key features extracted:**

| Feature | Formula / Logic | Significance |
| :--- | :--- | :--- |
| **View Velocity** | $ \frac{\Delta Views}{\Delta Time} $ | How fast is it growing right now? |
| **View Acceleration** | $ \frac{\Delta Velocity}{\Delta Time} $ | Is the growth speeding up? (The hallmark of virality) |
| **Engagement Ratio** | $ \frac{Likes + Comments}{Views} $ | High ratio = high quality, algorithm-friendly content. |
| **Early View Growth** | Growth in first 24h | Strongest predictor of long-term success. |
| **Sentiment Score** | VADER Analysis of comments | Positive sentiment drives organic sharing. |
| **Growth Consistency** | StdDev of velocity | Viral videos often have volatile "spikes" rather than smooth linear growth. |

**The "Zero History" Logic**:
When a new video is added, we only have one data point (Current). You cannot calculate velocity with one point. The `main.py` logic solves this by injecting a virtual point: `{views:0, time:publish_date}`. This allows the extractor to calculate the *average velocity since upload* immediately.

### 3.3. Machine Learning Engine (`ml/`)

The system uses an ensemble approach, capable of switching models dynamically.

*   **Training Pipeline (`train.py`)**:
    1.  Loads data (Real + Synthetic).
    2.  Preprocesses: handles `NaN`s, scales features (StandardScaler).
    3.  SMOTE (Synthetic Minority Over-sampling Technique): Balances the dataset since "Viral" videos are rare (minority class).
    4.  Trains multiple models:
        *   **Random Forest**: Good baseline, interpretable.
        *   **Gradient Boosting**: (Default) High accuracy, detects non-linear patterns.
        *   **LSTM**: (Optional) sequence-based deep learning.
    5.  Evaluates and saves the best performer.

### 3.4. Backend API (`api/main.py`)

Built with FastAPI for high performance.

*   **`POST /predict`**:
    *   Accepts `video_url`.
    *   Orchestrates the entire flow: `YouTube Client` -> `DB` -> `Extractor` -> `Model` -> `Response`.
    *   Returns detailed confidence scores and feature importance.
*   **`GET /history/{id}`**: Returns the full growth chart data for the frontend.
*   **`POST /train`**: Administrative endpoint to trigger retraining.

### 3.5. Frontend Dashboard (`dashboard/`)

A single-page application (SPA) that interacts with the API.

*   **Visualization**: Uses `Chart.js` to render the "Engagement History" (Views/Likes/Comments over time) and "Feature Importance" graphs.
*   **Viral Meter**: A custom CSS/SVG animation that fills up based on the `viral_probability` score.
*   **Real-time Feedback**: Polling `checkHealth()` to ensure the API and Models are ready.

---

## 4. Detailed Execution Flow (The "Life of a Request")

This section details exactly what happens step-by-step when a user interacts with the system.

### 4.1. The Prediction Workflow (`POST /predict`)

When a user clicks "Predict" on the dashboard, the following chain of events occurs:

1.  **Incoming Request**:
    *   Frontend sends a JSON payload: `{"video_url": "https://..."}` to `api/main.py`.
2.  **Input Validation**:
    *   The `extract_video_id` utility parses the URL to get the 11-character YouTube ID (e.g., `dQw4w9WgXcQ`).
3.  **Real-Time Data Fetch**:
    *   The system calls `youtube_client.get_full_video_data(id)`.
    *   It fetches **current** views, likes, comment count, and the top 20 comments.
4.  **Temporal Context Construction** (Crucial Step):
    *   The system calculates `hours_since_publish` = `Now - PublishDate`.
    *   It queries the `engagement_snapshots` table for any *past* data points we have collected.
    *   **The "Cold Start" Fix**: If this is a new video with *no* history in our DB, the system creates a "Virtual Zero Point": `{views: 0, time: 0}`.
    *   It combines [Virtual Zero, History, Current Live Stats] into a single time-series array.
5.  **Feature Extraction** (`features/extractor.py`):
    *   The array is passed to `FeatureExtractor`.
    *   It calculates derivatives:
        *   $Velocity = (Views_{now} - Views_{prev}) / \Delta Time$
        *   $Acceleration = (Velocity_{now} - Velocity_{prev}) / \Delta Time$
    *   It analyzes sentiment of the fetched comments using VADER.
6.  **Model Inference**:
    *   The extracted feature vector (array of 17 floats) is passed to the loaded `TrainingPipeline`.
    *   The active model (e.g., GradientBoosting) predicts probabilities.
7.  **Result Persistance**:
    *   The system asynchronously saves this prediction and the current stats to the DB, effectively "monitoring" the video for future requests.
8.  **Response**:
    *   API returns the probability, classification (Viral/Non-Viral), and the calculated feature values to the frontend.

#### Sequence Diagram

```mermaid
sequenceDiagram
    participant User
    participant API as FastAPI Backend
    participant YT as YouTube API
    participant DB as SQLite DB
    participant FE as Feature Extractor
    participant ML as ML Model

    User->>API: POST /predict (url)
    API->>API: Extract Video ID
    API->>YT: Get Live Stats & Comments
    YT-->>API: Returns {views, likes, published_at...}
    
    API->>DB: Get Historical Snapshots
    DB-->>API: Returns [Time: T-10, Views: 500]
    
    API->>API: Merge History + Live Data
    Note over API: If no history, inject {t:0, views:0}
    
    API->>FE: Extract Features (Time Series)
    FE-->>API: Returns {acceleration: 5.2, sentiment: 0.8...}
    
    API->>ML: Predict(Features)
    ML-->>API: Returns {prob: 0.85, class: "Viral"}
    
    API->>DB: Save Prediction (Async)
    API-->>User: JSON Response
```

### 4.2. The Training Workflow (Background)

How does the system get smarter?

1.  **Data Collection**:
    *   The `DataCollector` runs periodically (e.g., every 6 hours).
    *   It updates the stats for all videos in the database, building up valid history curves.
2.  **Synthetic Bootstrapping**:
    *   If the database is empty, `data/collector.py` generates "Synthetic" videos using mathematical formulas:
        *   **Viral**: $Views = Base * e^{kt}$ (Exponential Growth)
        *   **Non-Viral**: $Views = Base * kt + C$ (Linear Growth)
    *   This allows the model to learn the *concept* of viral growth patterns even before real data is amassed.
3.  **Pipeline Training**:
    *   `ml/train.py` loads all data.
    *   It applies **SMOTE** (Synthetic Minority Over-sampling Technique) because viral videos are rare (imbalanced classes).
    *   It trains specific classifiers (Random Forest, Gradient Boosting).
    *   It selects the best one based on F1-Score evaluation.

---

## 5. Setup and Usage

### Prerequisites
*   Docker & Docker Compose (Recommended)
*   **OR** Python 3.10+ and Node.js (for local dev)
*   YouTube Data API Key (Get from Google Cloud Console)

### Installation (Docker)

1.  **Clone & Configure**:
    ```bash
    git clone <repo>
    cd project
    cp .env.example .env
    # Edit .env and paste your YOUTUBE_API_KEY
    ```

2.  **Run**:
    ```bash
    docker-compose up --build
    ```

3.  **Access**:
    *   Dashboard: `http://localhost:8000`
    *   API Docs: `http://localhost:8000/docs`

### Manual Installation (Local)

1.  **Virtual Env**:
    ```bash
    python -m venv venv
    source venv/bin/activate  # or venv\Scripts\activate on Windows
    pip install -r requirements.txt
    ```

2.  **Train Initial Models**:
    ```bash
    # Generates synthetic data and trains models
    python -m ml.train
    ```

3.  **Start Server**:
    ```bash
    uvicorn api.main:app --reload
    ```

---

## 6. Directory Structure

```
.
├── api/                # REST API Endpoints
│   ├── main.py         # Application Entry Point
│   └── schemas.py      # Pydantic Data Models
├── config/             # Environment Configuration
├── data/               # Database & Collection Logic
│   ├── database.py     # SQLite Async Wrapper
│   └── collector.py    # Synthetic Data Gen & Fetcher
├── features/           # Feature Engineering
│   └── extractor.py    # The Math/Logic Core
├── ml/                 # Machine Learning Models
│   ├── train.py        # Training Pipeline
│   └── *.py            # Model Definitions
├── dashboard/          # Frontend Web App
│   ├── index.html
│   └── app.js
└── docker-compose.yml  # Container Orchestration
```
