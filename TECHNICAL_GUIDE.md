# YouTube Virality Predictor - Technical Guide

**Version:** 1.0.0  
**Date:** 2025-12-17  
**Author:** Antigravity (Google DeepMind)

---

## 📖 Table of Contents

1. [Introduction](#introduction)
2. [System Architecture](#system-architecture)
3. [Component Deep Dive](#component-deep-dive)
    - [Data Layer](#data-layer)
    - [Feature Engineering Engine](#feature-engineering-engine)
    - [Machine Learning Layer](#machine-learning-layer)
    - [Backend API](#backend-api)
    - [Frontend Dashboard](#frontend-dashboard)
4. [Implementation Details & Logic](#implementation-details--logic)
    - [The "Zero History" Problem & Solution](#the-zero-history-problem--solution)
    - [Real-time Model Switching](#real-time-model-switching)
5. [Setup & Installation Guide](#setup--installation-guide)
6. [API Reference](#api-reference)
7. [Troubleshooting](#troubleshooting)

---

## 1. Introduction

The **YouTube Virality Predictor** is an end-to-end machine learning system designed to estimate the probability of a video going viral based on its early engagement metrics. Unlike simple view counters, this system analyzes the *rate of change* (first and second derivatives) of views, likes, and comments to detect exponential growth patterns characteristic of viral content.

The system is built as a modular Python application with a FastAPI backend and a modern HTML/JS dashboard.

---

## 2. System Architecture

The system follows a layered architecture pattern:

```mermaid
graph TD
    Client[Web Dashboard] <--> API[FastAPI Backend]
    API <--> ML[ML Inference Engine]
    API <--> DB[(SQLite Database)]
    API <--> YT[YouTube Data API]
    
    subgraph "Machine Learning Layer"
        ML --> FE[Feature Extractor]
        ML --> RF[Random Forest]
        ML --> GB[Gradient Boosting]
        ML --> LSTM[LSTM Network]
    end
    
    subgraph "Data Layer"
        DB --> Collector[Data Collector]
        YT --> Collector
    end
```

### Key Technologies
- **Backend:** Python 3.12, FastAPI, Uvicorn
- **ML/Data:** scikit-learn, TensorFlow, JavaScript (VaderSentiment), Pandas, NumPy
- **Database:** SQLite (async via `aiosqlite`)
- **Frontend:** HTML5, CSS3 (Glassmorphism), Vanilla JS, Chart.js

---

## 3. Component Deep Dive

### Data Layer
- **`data/database.py`**: Manages the SQLite connection. It uses `aiosqlite` for non-blocking database operations, essential for high-performance async APIs.
    - **Tables**: `videos` (metadata), `engagement_snapshots` (time-series data), `predictions` (log), `comments` (text data).
- **`data/collector.py`**: A scheduled job that fetches updated statistics for tracked videos. It includes a `SyntheticDataGenerator` to bootstrap the model execution when no real data exists.

### Feature Engineering Engine
- **`features/extractor.py`**: The core logic. It converts raw time-series data into 17 predictive features.
    - **Growth Rates**: $ \frac{\Delta Views}{\Delta Time} $
    - **Acceleration**: $ \frac{\Delta GrowthRate}{\Delta Time} $ (Key for viral detection)
    - **Engagement Ratio**: $ \frac{Likes + Comments}{Views} $
- **`features/sentiment.py`**: Uses VADER (Valence Aware Dictionary and sEntiment Reasoner) to analyze comment sentiment, producing `mean_sentiment` and `positivity_ratio` metrics.

### Machine Learning Layer
- **Models**:
    - **Random Forest**: Robust, interpretable baseline.
    - **Gradient Boosting**: High-accuracy tree ensemble (Default).
    - **LSTM**: Deep learning model for sequence data (requires TensorFlow).
- **Pipeline (`ml/train.py`)**: Handles data loading, preprocessing (StandardScaler), handling class imbalance (SMOTE), and cross-validation grid search.

### Backend API
- **`api/main.py`**: The entry point.
- **Endpoints**:
    - `POST /predict`: Orchestrates the prediction flow.
    - `GET /health`: Reports system status and loaded models.
    - `POST /train`: Triggers model retraining.
- **Schemas (`api/schemas.py`)**: Strict typing using Pydantic ensures data validation.

### Frontend Dashboard
- **`dashboard/index.html`**: A single-page application (SPA) layout.
- **`dashboard/app.js`**: Handles API communication, chart rendering, and state management.
- **Dynamic Elements**:
    - **Viral Meter**: Animated SVG gauge.
    - **Model Selector**: Real-time switching between algorithms.
    - **Charts**: Interactive View/Like/Comment history and Feature Importance bars.

---

## 4. Implementation Details & Logic

### The "Zero History" Problem & Solution
**Problem**: When predicting for a video for the first time, we only have *one* data point (the current state). Calculating a growth rate requires *two* points ($ \frac{v_2 - v_1}{t_2 - t_1} $). Initial implementation returned all zeros.

**Solution**:
We implemented a logical assumption: **Every video starts at 0 views at its publish time.**
1.  **Parse Publish Date**: We extract `published_at` from the YouTube API.
2.  **Calculate Time Delta**: We compute `hours_since_publish = now - published_at`.
3.  **Inject Start Node**: If the video has no history, we synthetically insert a snapshot `{views: 0, time: 0}`.
4.  **Result**: The Feature Extractor now sees two points (Start -> Current), allowing it to calculate the *average growth rate* since upload, providing meaningful predictions instantly.

### Real-time Model Switching
**Goal**: Allow users to compare how Random Forest vs. Gradient Boosting evaluate the same video.
**Implementation**:
1.  **Frontend**: Added a `<select>` dropdown populated via the `/health` endpoint which lists available models.
2.  **Request**: `POST /predict` now accepts an optional `model` parameter: `{"video_id": "...", "model": "random_forest"}`.
3.  **Backend Logic**: The `TrainingPipeline.predict` method checks for this named argument. If present, it bypasses the "best model" selection logic and uses the requested classifier.

---

## 5. Setup & Installation Guide

### Prerequisites
- Python 3.10 or higher (3.12 recommended)
- Google Cloud Console Account (for YouTube Data API Key)

### Step-by-Step
1.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```
    *Note: If you encounter TensorFlow issues on Windows, ensure you have the Microsoft Visual C++ Redistributable installed.*

2.  **Environment Setup**:
    Create a `.env` file in the root directory:
    ```ini
    YOUTUBE_API_KEY=your_api_key_here
    LOG_LEVEL=INFO
    DEFAULT_MODEL=gradient_boosting
    ```

3.  **Train Initial Models**:
    Since the database is empty initially, generate synthetic data to train the models:
    ```bash
    python -m ml.train
    ```
    This will create `.joblib` files in the `models/` directory.

4.  **Run the Server**:
    ```bash
    uvicorn api.main:app --reload
    ```

5.  **Access Dashboard**:
    Open `http://127.0.0.1:8000` in your browser.

---

## 6. API Reference

### Predict Virality
`POST /predict`

**Payload:**
```json
{
  "video_url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
  "model": "gradient_boosting" // Optional
}
```

**Response:**
```json
{
  "video_id": "dQw4w9WgXcQ",
  "viral_probability": 0.85,
  "classification": "Viral",
  "confidence": 0.92,
  "features": { ... },
  "engagement_history": [ ... ]
}
```

---

## 7. Troubleshooting

### "Zero Results" or 0% Probability
**Cause**: The video might be new to the system, and the helper failed to parse the publish date, preventing the "Zero History" fix from working.
**Fix**: Ensure the video is public and the YouTube API Key is valid. Check logs for "Could not parse publish date".

### "No Models Loaded" in Dashboard
**Cause**: The `.joblib` model files are missing or the API failed to load them on startup.
**Fix**: 
1. Run `python -m ml.train` to regenerate model files.
2. Restart the server.
3. Check `http://127.0.0.1:8000/health` to verify model status.

### Usage Limits
**Issue**: `HttpError 403 ... 'quotaExceeded'`
**Cause**: YouTube Data API has a daily quota (10,000 units).
**Fix**: Apply for a higher quota or wait for reset (Midnight Pacific Time). The system caches results in SQLite to minimize API calls.
