# YouTube Virality Predictor

🎬 **Predict whether a YouTube video will go viral based on early engagement growth patterns using machine learning.**

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-green.svg)](https://fastapi.tiangolo.com/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Overview

This system predicts YouTube video virality by analyzing **temporal engagement patterns** rather than static metrics. It captures how views, likes, and comments grow over time, extracting features like:

- **Growth rates** and **velocities**
- **Engagement acceleration** (2nd derivative)
- **Comment sentiment analysis**
- **Early peak detection**

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    YouTube Virality Predictor                   │
├─────────────────────────────────────────────────────────────────┤
│  YouTube API  →  Database  →  Features  →  ML Models  →  API   │
│       ↓              ↓            ↓            ↓          ↓     │
│   Metadata     SQLite DB     Temporal     RF / GB     FastAPI   │
│   Statistics   Snapshots     Growth       LSTM        REST      │
│   Comments     History       Sentiment                Dashboard │
└─────────────────────────────────────────────────────────────────┘
```

## 🚀 Quick Start

### 1. Clone and Setup

```bash
cd "Youtube Virality Predictor"

# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
# Copy environment template
copy .env.example .env

# Edit .env and add your YouTube API key
# YOUTUBE_API_KEY=your_key_here
```

### 3. Train Models (Optional - uses synthetic data if needed)

```bash
python -m ml.train
```

### 4. Start the Server

```bash
uvicorn api.main:app --reload
```

### 5. Open Dashboard

Navigate to: **http://127.0.0.1:8000**

API docs: **http://127.0.0.1:8000/docs**

## 📁 Project Structure

```
Youtube Virality Predictor/
├── api/
│   ├── main.py              # FastAPI application
│   ├── youtube_client.py    # YouTube API wrapper
│   └── schemas.py           # Pydantic models
├── config/
│   └── settings.py          # Configuration management
├── data/
│   ├── database.py          # SQLite database
│   └── collector.py         # Data collection
├── features/
│   ├── extractor.py         # Feature extraction
│   ├── sentiment.py         # VADER sentiment analysis
│   └── labeler.py           # Virality labeling
├── ml/
│   ├── random_forest.py     # Random Forest model
│   ├── gradient_boosting.py # Gradient Boosting model
│   ├── lstm_model.py        # LSTM neural network
│   ├── train.py             # Training pipeline
│   └── evaluate.py          # Model evaluation
├── models/                   # Saved model files
├── dashboard/
│   ├── index.html           # Web UI
│   ├── styles.css           # Styling
│   └── app.js               # Frontend logic
├── utils/
│   └── helpers.py           # Utility functions
├── .env.example             # Environment template
├── requirements.txt         # Dependencies
├── Dockerfile               # Docker configuration
└── docker-compose.yml       # Docker Compose
```

## 🔌 API Endpoints

### `POST /predict`
Predict virality for a YouTube video.

**Request:**
```json
{
  "video_url": "https://youtube.com/watch?v=dQw4w9WgXcQ"
}
```

**Response:**
```json
{
  "video_id": "dQw4w9WgXcQ",
  "viral_probability": 0.85,
  "classification": "Viral",
  "confidence": 0.92,
  "model_used": "gradient_boosting",
  "features": {
    "view_growth_rate": 1250.5,
    "engagement_ratio": 0.045,
    ...
  }
}
```

### `GET /health`
Check API status and loaded models.

### `POST /train`
Trigger model training.

### `GET /history/{video_id}`
Get engagement history for a tracked video.

## 📊 Features Extracted

| Feature | Description | Why It Matters |
|---------|-------------|----------------|
| `view_growth_rate` | Views per hour | Measures content spread velocity |
| `like_velocity` | Likes per hour | Audience appreciation rate |
| `comment_velocity` | Comments per hour | Engagement depth |
| `engagement_ratio` | (likes + comments) / views | Quality signal |
| `view_acceleration` | Change in growth rate | Detects exponential growth |
| `mean_sentiment` | Average comment sentiment | Predicts shareability |
| `peak_velocity` | Maximum growth rate | Viral spike detection |
| `early_view_growth` | First 24-hour growth | Initial momentum |

## 🤖 ML Models

### Random Forest
- **Pros:** Interpretable, fast, handles mixed features
- **Cons:** May miss temporal patterns

### Gradient Boosting (Default)
- **Pros:** Often highest accuracy, good probability calibration
- **Cons:** Slower training

### LSTM (Neural Network)
- **Pros:** Captures temporal dependencies
- **Cons:** Needs more data, computationally expensive

## 🐳 Docker Deployment

```bash
# Build and run
docker-compose up --build

# Access at http://localhost:8000
```

## 📈 Evaluation Metrics

The system evaluates models using:
- **Accuracy** - Overall correctness
- **Precision** - Of predicted viral, how many were correct
- **Recall** - Of actual viral, how many were caught
- **F1-Score** - Balance of precision and recall
- **ROC-AUC** - Discrimination ability

## ⚙️ Configuration

All settings are managed via environment variables:

| Variable | Description | Default |
|----------|-------------|---------|
| `YOUTUBE_API_KEY` | YouTube Data API v3 key | Required |
| `DEFAULT_MODEL` | Default prediction model | `gradient_boosting` |
| `VIRAL_PERCENTILE_THRESHOLD` | Top X% considered viral | `90` |
| `COLLECTION_INTERVAL_HOURS` | Data collection frequency | `6` |

## 🔒 Security

- API keys stored in environment variables
- No hardcoded secrets
- Input validation on all endpoints
- CORS configured for dashboard access

## 📝 License

MIT License - see LICENSE file for details.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

---

Built with ❤️ using FastAPI, scikit-learn, TensorFlow, and Chart.js
