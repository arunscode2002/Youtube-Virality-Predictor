# YouTube Virality Predictor — Comprehensive Viva Report

> **Purpose**: This document is designed so that someone with **zero prior knowledge** can fully understand the project and confidently answer any viva question about it.

---

## Table of Contents

1. [What is this Project?](#1-what-is-this-project)
2. [Why was this Built?](#2-why-was-this-built)
3. [Technology Stack](#3-technology-stack)
4. [System Architecture](#4-system-architecture)
5. [Project Structure — File by File](#5-project-structure--file-by-file)
6. [Data Layer — How Data is Stored & Collected](#6-data-layer--how-data-is-stored--collected)
7. [Feature Engineering — The Brain of the System](#7-feature-engineering--the-brain-of-the-system)
8. [Machine Learning Models](#8-machine-learning-models)
9. [The Prediction Flow — Step by Step](#9-the-prediction-flow--step-by-step)
10. [The Training Flow](#10-the-training-flow)
11. [Frontend Dashboard](#11-frontend-dashboard)
12. [API Endpoints](#12-api-endpoints)
13. [Key Design Decisions & Problems Solved](#13-key-design-decisions--problems-solved)
14. [Evaluation Metrics Used](#14-evaluation-metrics-used)
15. [Deployment (Docker)](#15-deployment-docker)
16. [Most Probable Viva Questions & Answers](#16-most-probable-viva-questions--answers)

---

## 1. What is this Project?

The **YouTube Virality Predictor** is a full-stack machine learning application that **predicts whether a YouTube video will go viral** based on its early engagement signals.

**In simple terms**: You paste a YouTube video link → the system fetches its current stats (views, likes, comments) → runs them through trained ML models → tells you the probability (0–100%) of the video going viral.

### What makes it different from just looking at view count?
Instead of relying on a single number like "this video has 1 million views", this system analyzes the **rate of change** — *how fast* the views are growing, *how fast* that growth is accelerating, and *how* the audience is reacting (through sentiment of comments). These **dynamic patterns** are what distinguish viral explosive growth from steady organic growth.

---

## 2. Why was this Built?

**Problem Statement**: Content creators, marketers, and analysts need to identify viral content early — ideally within the first few hours of a video's upload. Raw view counts are misleading because a video from a large channel may have millions of views without being "viral" relative to their normal performance.

**Objective**: Build a system that:
- Analyzes **temporal engagement patterns** (growth over time, not just totals)
- Uses **machine learning** to classify Viral vs Non-Viral
- Provides a **real-time web dashboard** and **REST API**
- Handles the **cold-start problem** (works even on a brand-new video with no history)
- Is fully deployable via **Docker**

---

## 3. Technology Stack

| Layer | Technology | Why it was chosen |
|:---|:---|:---|
| **Backend Framework** | Python 3.12, FastAPI, Uvicorn | FastAPI is async-native, extremely fast, and auto-generates API docs |
| **ML / Data Science** | scikit-learn, TensorFlow/Keras, NumPy, Pandas, SciPy | Industry standard for ML; scikit-learn for tree models, TensorFlow for LSTM |
| **Class Imbalance** | imbalanced-learn (SMOTE) | Viral videos are rare (~20%); SMOTE oversamples the minority class |
| **Sentiment Analysis** | VADER (vaderSentiment) | Built specifically for social media text — handles emojis, caps, slang |
| **Database** | SQLite + aiosqlite | Lightweight, file-based, no server needed; aiosqlite for async operations |
| **YouTube Data** | google-api-python-client | Official Google library for YouTube Data API v3 |
| **Frontend** | HTML5, CSS3, Vanilla JavaScript, Chart.js | No framework needed for a single-page dashboard; Chart.js for graphs |
| **Configuration** | pydantic-settings, python-dotenv | Type-safe config from `.env` files |
| **Model Persistence** | joblib | Fast serialization of scikit-learn models to `.joblib` files |
| **Containerization** | Docker, Docker Compose | One-command deployment |

---

## 4. System Architecture

### High-Level Data Flow

```
User → Dashboard/API → FastAPI Backend → YouTube API (live stats)
                                       → SQLite DB (history)
                                       → Feature Extractor (17 features)
                                       → ML Model (prediction)
                                       → Response (probability + classification)
```

### Detailed Flow

```
┌───────────────┐      ┌──────────────┐      ┌──────────────────┐
│   Dashboard   │─────▶│   FastAPI     │─────▶│  YouTube API v3  │
│  (HTML/JS)    │◀─────│   Backend    │◀─────│  (Live Stats)    │
└───────────────┘      │              │      └──────────────────┘
                       │              │
                       │              │      ┌──────────────────┐
                       │              │─────▶│   SQLite DB      │
                       │              │◀─────│  (History)       │
                       │              │      └──────────────────┘
                       │              │
                       │              │      ┌──────────────────┐
                       │              │─────▶│Feature Extractor │
                       │              │◀─────│(17 features)     │
                       │              │      └──────────────────┘
                       │              │
                       │              │      ┌──────────────────┐
                       │              │─────▶│    ML Model      │
                       │              │◀─────│(RF/GB/LSTM)      │
                       └──────────────┘      └──────────────────┘
```

---

## 5. Project Structure — File by File

```
Youtube Virality Predictor/
│
├── api/                         # REST API layer
│   ├── main.py                  # FastAPI app — all endpoints (/predict, /health, /train, /history)
│   ├── youtube_client.py        # Wrapper around YouTube Data API v3
│   └── schemas.py               # Pydantic request/response models (type validation)
│
├── config/
│   └── settings.py              # Centralized config via pydantic-settings (reads .env)
│
├── data/                        # Data storage & collection
│   ├── database.py              # SQLite schema + async CRUD operations (5 tables)
│   ├── collector.py             # Data collector + SyntheticDataGenerator
│   └── youtube_data.db          # The SQLite database file
│
├── features/                    # Feature engineering
│   ├── extractor.py             # The core — extracts 17 temporal features from time-series
│   ├── sentiment.py             # VADER sentiment analysis for comments
│   └── labeler.py               # 4 strategies to label videos as Viral/Non-Viral
│
├── ml/                          # Machine learning
│   ├── random_forest.py         # Random Forest classifier wrapper
│   ├── gradient_boosting.py     # Gradient Boosting classifier wrapper (default model)
│   ├── lstm_model.py            # LSTM neural network (optional, needs TensorFlow)
│   ├── train.py                 # Training pipeline — orchestrates everything
│   └── evaluate.py              # Evaluation metrics, plots (confusion matrix, ROC, etc.)
│
├── models/                      # Saved trained model files
│   ├── random_forest.joblib     # Serialized Random Forest
│   └── gradient_boosting.joblib # Serialized Gradient Boosting
│
├── dashboard/                   # Frontend web app
│   ├── index.html               # SPA layout
│   ├── styles.css               # CSS with glassmorphism design
│   └── app.js                   # API calls, Chart.js rendering, state management
│
├── utils/
│   └── helpers.py               # Utility functions (URL parsing, logging, math helpers)
│
├── tests/                       # Unit tests
├── .env / .env.example          # Environment variables
├── requirements.txt             # Python dependencies
├── Dockerfile                   # Container image definition
└── docker-compose.yml           # Multi-service orchestration
```

---

## 6. Data Layer — How Data is Stored & Collected

### Database Schema (SQLite — 5 Tables)

| Table | Purpose | Key Columns |
|:---|:---|:---|
| `videos` | Static metadata per video | `video_id`, `title`, `channel_title`, `published_at` |
| `engagement_snapshots` | Time-series engagement data | `video_id`, `view_count`, `like_count`, `comment_count`, `hours_since_publish` |
| `comments` | Comment text for sentiment analysis | `video_id`, `text`, `author`, `like_count`, `sentiment_score` |
| `predictions` | Log of every prediction made | `video_id`, `viral_probability`, `classification`, `model_used` |
| `labels` | Virality ground truth for training | `video_id`, `is_viral`, `labeling_method`, `confidence` |

### Data Collection

The system collects data in two ways:

**1. Real-time from YouTube API** (`data/collector.py` → `DataCollector` class)
- Fetches live stats (views, likes, comments) and the top 20 comments
- Stores periodic "snapshots" every 6 hours to build a growth curve over time
- Each snapshot captures the exact stats at that moment

**2. Synthetic Data Generation** (`data/collector.py` → `SyntheticDataGenerator` class)
- Solves the **cold-start problem** — you can't train ML models without data
- Generates 100 fake videos (20% viral, 80% non-viral)
- **Viral pattern**: Views grow **exponentially** → `views = base × e^(hour/24)`
- **Non-viral pattern**: Views grow **linearly** → `views = base × (1 + hour/72 × k)`
- Also generates fake comments with appropriate sentiment (positive for viral, neutral for non-viral)
- Each video gets 13 snapshots over 72 hours (every 6 hours)

---

## 7. Feature Engineering — The Brain of the System

### Why Features, Not Raw Numbers?

Raw view counts are poor predictors. A video with 500K views could be viral for a small channel or underperforming for a large one. Instead, we extract **17 derived features** that capture the *dynamics* of growth.

### The 17 Features (`features/extractor.py`)

| # | Feature | Formula / Logic | Why It Matters |
|:--|:---|:---|:---|
| 1 | `view_growth_rate` | Δviews / Δtime (views per hour) | How fast is it growing? |
| 2 | `like_velocity` | Δlikes / Δtime | Audience appreciation speed |
| 3 | `comment_velocity` | Δcomments / Δtime | Discussion rate = algorithmic "heat" |
| 4 | `engagement_ratio` | (likes + comments) / views | Quality of engagement, independent of scale |
| 5 | `view_acceleration` | Δ(growth rate) / Δtime — 2nd derivative | **The hallmark of virality** — is growth speeding up? |
| 6 | `like_acceleration` | Δ(like velocity) / Δtime | Growing audience appreciation |
| 7 | `engagement_acceleration` | Change in engagement ratio over time | Increasing engagement is a strong signal |
| 8 | `early_view_growth` | Growth rate in first 24 hours | **Strongest predictor** of long-term virality |
| 9 | `peak_velocity` | Maximum growth rate observed (smoothed with Gaussian filter) | Detects viral "spikes" |
| 10 | `peak_velocity_timing` | When the peak occurred (hours since publish) | Earlier peaks → stronger organic reach |
| 11 | `growth_consistency` | Std deviation of growth rate | Viral videos have volatile/spiky growth |
| 12 | `growth_curve_slope` | Linear regression slope of views vs time | Overall growth trajectory |
| 13 | `growth_curve_r2` | R² of linear fit | Low R² = non-linear (potentially exponential) growth |
| 14 | `mean_sentiment` | Average VADER compound score of comments (-1 to +1) | Positive sentiment drives sharing |
| 15 | `sentiment_positivity_ratio` | Proportion of positive comments (compound > 0.05) | Content resonance indicator |
| 16 | `hours_observed` | Total observation window | Context for time-dependent features |
| 17 | `num_snapshots` | Number of data points collected | More data = more reliable features |

### Sentiment Analysis (`features/sentiment.py`)

Uses **VADER** (Valence Aware Dictionary and sEntiment Reasoner):
- Designed specifically for **social media text**
- Handles emojis (🔥😍), capitalization (AMAZING), punctuation (!!!), slang
- Returns a **compound score** from -1 (very negative) to +1 (very positive)
- Threshold: compound > 0.05 = positive, < -0.05 = negative, in between = neutral
- Also supports **weighted sentiment** — comments with more likes carry more weight

### Virality Labeling (`features/labeler.py`)

The system supports **4 labeling strategies** for defining what "viral" means:

| Method | Logic |
|:---|:---|
| **Percentile** | Top X% by view acceleration (default: top 10%) |
| **Threshold** | Absolute thresholds (e.g., 1000+ views/hour AND 5%+ engagement) |
| **Adaptive** | X times above the average growth rate for the dataset |
| **Multi-Criteria** (default) | Weighted combination: Growth (30%) + Acceleration (25%) + Early Growth (25%) + Sentiment (10%) + Engagement (10%) |

---

## 8. Machine Learning Models

### Model 1: Random Forest Classifier (`ml/random_forest.py`)

**What it is**: An ensemble of 100 decision trees that vote on the outcome.

**How it works**:
1. Each tree is trained on a random subset of data (with replacement — **bagging**)
2. Each split in a tree considers only √n features (**feature randomization**)
3. Final prediction = majority vote of all trees

**Hyperparameters**: 100 trees, max depth 10, min 5 samples to split, balanced class weights

**Pros**: Fast, interpretable (feature importances), resistant to overfitting, handles mixed features
**Cons**: May miss complex temporal patterns, less accurate than boosting on structured data

---

### Model 2: Gradient Boosting Classifier (`ml/gradient_boosting.py`) — DEFAULT

**What it is**: An ensemble of 100 trees built **sequentially** — each tree corrects the errors of the previous one.

**How it works**:
1. Train a weak tree on the data
2. Calculate the **residual errors** (where it was wrong)
3. Train the next tree specifically on those errors
4. Repeat 100 times, with a **learning rate of 0.1** to prevent overfitting
5. Final prediction = weighted sum of all trees

**Hyperparameters**: 100 estimators, learning rate 0.1, max depth 5, subsample 80%

**Extra feature**: Uses **probability calibration** (isotonic regression) to make the outputted probability scores more reliable.

**Pros**: Often highest accuracy on tabular data, handles feature interactions, good probability calibration
**Cons**: Slower training, more hyperparameters, sequential (can't parallelize)

---

### Model 3: LSTM Neural Network (`ml/lstm_model.py`) — OPTIONAL

**What it is**: A deep learning model (Long Short-Term Memory) designed for **sequential/time-series data**.

**How it works**:
1. Takes a **sequence** of snapshots (not just aggregated features)
2. Layer 1: LSTM with 64 units (learns temporal dependencies)
3. Layer 2: LSTM with 32 units (deeper patterns)
4. Dense layers: 32 → 16 → 1 (sigmoid output)
5. Uses **BatchNormalization** and **Dropout (0.3)** to prevent overfitting
6. Trained with **binary cross-entropy** loss and **Adam** optimizer
7. **EarlyStopping** after 10 epochs of no improvement

**Pros**: Captures temporal dependencies that tree models miss
**Cons**: Needs much more data, computationally expensive, requires TensorFlow

---

### Common Training Features (shared by all models)

1. **Feature Scaling**: `StandardScaler` — normalizes features to zero mean, unit variance
2. **SMOTE** (Synthetic Minority Over-sampling Technique): Since viral videos are rare (~20%), SMOTE creates synthetic examples of the minority class to balance training
3. **Cross-Validation**: 5-fold CV to evaluate model performance
4. **Hyperparameter Tuning**: Optional GridSearchCV for optimal parameters
5. **Model Selection**: The pipeline trains both RF and GB, then selects the best based on **F1-Score**

---

## 9. The Prediction Flow — Step by Step

When a user clicks "Predict" on the dashboard with a YouTube URL:

```
Step 1: Frontend sends POST /predict { "video_url": "https://youtube.com/watch?v=..." }

Step 2: Backend extracts the 11-character Video ID (e.g., "dQw4w9WgXcQ")

Step 3: YouTube API call — fetches LIVE stats (current views, likes, comments, top 20 comments)

Step 4: Calculate hours_since_publish = Now - Published_At

Step 5: Check SQLite for historical snapshots of this video

Step 6: *** CRITICAL — "Zero History" Fix ***
        If no history exists → inject a virtual starting point: {views: 0, time: 0}
        This allows velocity calculation with just one real data point

Step 7: Merge: [Virtual Zero (optional)] + [Historical Snapshots] + [Current Live Stats]

Step 8: Feature Extraction — pass the time-series through FeatureExtractor → 17 features

Step 9: Model Inference — feed the 17-feature vector to the active model (default: Gradient Boosting)
        Output: probability (0.0 – 1.0)

Step 10: Classification: probability > 0.5 → "Viral", else → "Non-Viral"
         Confidence = max(P(viral), P(non-viral))

Step 11: Save prediction + current stats to database (async)

Step 12: Return JSON response to frontend
```

---

## 10. The Training Flow

```
Step 1: Check if database has any videos
        If empty → Generate 100 synthetic videos (20 viral + 80 non-viral)

Step 2: For each video in DB:
        - Fetch engagement snapshots (time-series)
        - Fetch comments
        - Extract 17 features → feature vector
        - Get virality label

Step 3: Assemble feature matrix X (n_videos × 17) and label vector y (n_videos)

Step 4: Scale features using StandardScaler

Step 5: Apply SMOTE to balance classes

Step 6: Train Random Forest + Gradient Boosting (+ LSTM if TensorFlow available)

Step 7: Evaluate each model with 5-fold Cross-Validation (F1-Score)

Step 8: Select best model → save to models/ directory as .joblib files

Step 9: Models are loaded on server startup
```

---

## 11. Frontend Dashboard

A **single-page application** built with vanilla HTML/JS/CSS:

- **Input**: Text field to paste YouTube URL
- **Model Selector**: Dropdown to choose between Random Forest / Gradient Boosting
- **Viral Meter**: Animated gauge that fills based on probability
- **Charts** (via Chart.js):
  - Engagement History chart (views/likes/comments over time)
  - Feature Importance bar chart (which features contributed most)
- **Health Check**: Polls `/health` endpoint to show API status and loaded models
- **Design**: Glassmorphism CSS (modern frosted-glass aesthetic)

---

## 12. API Endpoints

| Method | Endpoint | Description |
|:---|:---|:---|
| `POST` | `/predict` | Predict virality for a YouTube video URL |
| `GET` | `/health` | Check API status, loaded models, DB connection |
| `POST` | `/train` | Trigger model retraining (can generate synthetic data) |
| `GET` | `/history/{video_id}` | Get engagement history + past predictions |
| `GET` | `/` | Serve the dashboard HTML page |
| `GET` | `/docs` | Auto-generated Swagger/OpenAPI documentation |

---

## 13. Key Design Decisions & Problems Solved

### Problem 1: The "Zero History" Problem
**Issue**: When predicting for a new video, we have only ONE data point. You need at least TWO points to calculate a rate (velocity = Δ/Δt).

**Solution**: Inject a virtual starting point `{views: 0, hours: 0}` at the video's publish time. This allows calculating the *average growth rate since upload* immediately.

### Problem 2: Cold Start — No Training Data
**Issue**: ML models need training data, but a fresh system has no watched videos.

**Solution**: The `SyntheticDataGenerator` creates 100 fake video growth curves using mathematical functions (exponential for viral, linear for non-viral) with random noise for realism.

### Problem 3: Class Imbalance — Viral Videos are Rare
**Issue**: In reality, only ~5–10% of videos go viral. Models trained on imbalanced data will just predict "non-viral" for everything and still be 90% "accurate".

**Solution**: **SMOTE** (Synthetic Minority Over-sampling Technique) generates synthetic examples of the minority class (viral) to balance the dataset before training.

### Problem 4: Real-time Model Switching
**Issue**: Users want to compare how different models evaluate the same video.

**Solution**: The `/predict` endpoint accepts an optional `model` parameter. The `TrainingPipeline.predict()` method dynamically routes to the requested model instead of always using the "best" one.

---

## 14. Evaluation Metrics Used

| Metric | What It Measures | Formula |
|:---|:---|:---|
| **Accuracy** | Overall correctness | (TP + TN) / Total |
| **Precision** | Of predicted viral, how many were real | TP / (TP + FP) |
| **Recall** | Of actual viral, how many were caught | TP / (TP + FN) |
| **F1-Score** | Balance of precision and recall | 2 × (P × R) / (P + R) |
| **ROC-AUC** | Discrimination ability across all thresholds | Area under ROC curve |

The system uses **F1-Score** as the primary metric for model selection because it balances precision and recall — crucial when dealing with imbalanced classes.

**Visualizations generated** (via `ml/evaluate.py`):
- Confusion Matrix heatmap
- ROC Curve
- Precision-Recall Curve
- Feature Importance bar chart
- Model Comparison chart

---

## 15. Deployment (Docker)

```bash
# Build and run everything with one command
docker-compose up --build

# Access at http://localhost:8000
```

The Docker setup:
- Uses Python 3.12 base image
- Installs all requirements
- Exposes port 8000
- Runs Uvicorn server

---

## 16. Most Probable Viva Questions & Answers

### General / Overview

---

**Q1. What is the objective of this project?**

To predict whether a YouTube video will go viral by analyzing its early engagement patterns (views, likes, comments over time) using machine learning. The system outputs a probability score (0–100%) and a Viral/Non-Viral classification.

---

**Q2. What makes a video "viral" in your system?**

We define virality using a **multi-criteria weighted approach**: View Growth Rate (30% weight) + View Acceleration (25%) + Early 24h Growth (25%) + Comment Sentiment (10%) + Engagement Ratio (10%). If the combined weighted score exceeds 0.5, the video is labeled viral. We chose this over a simple view-count threshold because "viral" is about the *rate and pattern* of growth, not just the total number.

---

**Q3. Why did you use temporal features instead of just using the view count?**

Raw view counts are misleading due to **channel size bias**. A video with 500K views could be viral for a small creator or disappointing for a large one. Temporal features like **growth rate**, **acceleration**, and **engagement ratio** capture the *dynamics* of how engagement evolves — which is what actually distinguishes viral growth (exponential) from normal growth (linear).

---

**Q4. What is the technology stack used?**

Python 3.12 (Backend), FastAPI (REST API), scikit-learn (Random Forest, Gradient Boosting), TensorFlow/Keras (LSTM), SQLite with aiosqlite (async database), VADER (sentiment analysis), Chart.js (frontend graphs), and Docker for deployment.

---

### Data & Features

---

**Q5. Where does the data come from?**

Two sources: (1) **Real-time** — fetched from YouTube Data API v3 (views, likes, comments, publish date). (2) **Synthetic** — generated mathematically to solve the cold-start problem. Viral videos are simulated with exponential growth (`base × e^(t/24)`) and non-viral with linear growth.

---

**Q6. How many features does the system extract? Name the most important ones.**

17 features. The most critical are:
1. **View Acceleration** (2nd derivative of views) — the hallmark of virality
2. **Early View Growth** (first 24h performance) — strongest single predictor
3. **Engagement Ratio** ((likes + comments) / views) — quality signal
4. **Peak Velocity** — maximum observed growth rate
5. **Mean Sentiment** — positive comments drive sharing

---

**Q7. What is VADER and why was it chosen for sentiment analysis?**

VADER (Valence Aware Dictionary and sEntiment Reasoner) is a rule-based sentiment analysis tool specifically designed for **social media text**. It was chosen because YouTube comments contain emojis, slang, capitalization, and informal language that general NLP tools handle poorly. VADER correctly interprets "AMAZING!!!🔥" as very positive.

---

**Q8. How do you handle the cold-start problem?**

Two ways: (1) **Synthetic Data Generation** — creates 100 fake video growth curves with realistic patterns for initial model training. (2) **Zero History Fix** — when predicting for a brand-new video with no stored history, we inject a virtual data point `{views: 0, time: publish_time}` to enable velocity calculations from just one real observation.

---

**Q9. What is the "Zero History" problem and how did you solve it?**

**Problem**: Calculating velocity requires two points (v = Δd/Δt). For a new video, we only have one snapshot (current stats). Without two points, all rate-based features would be zero.

**Solution**: We logically assume every video starts at 0 views when published. So we inject a synthetic point `{views: 0, hours_since_publish: 0}`. Now the Feature Extractor sees two points — the start and current — and can compute the *average growth rate since upload*.

---

**Q10. Explain the database schema.**

5 tables: (1) `videos` — static metadata (title, channel, publish date). (2) `engagement_snapshots` — time-series data points (views, likes, comments at each timestamp). (3) `comments` — comment text for sentiment analysis. (4) `predictions` — log of every prediction for audit trail. (5) `labels` — ground truth virality labels for training data.

---

### Machine Learning

---

**Q11. What ML models are used and which one is the default?**

Three models: (1) **Random Forest** — ensemble of 100 decision trees. (2) **Gradient Boosting** — sequential tree ensemble that corrects previous errors (DEFAULT). (3) **LSTM** — deep learning for time-series (optional, needs TensorFlow). Gradient Boosting is default because it typically achieves the highest accuracy on tabular/structured data.

---

**Q12. What is the difference between Random Forest and Gradient Boosting?**

| Aspect | Random Forest | Gradient Boosting |
|:---|:---|:---|
| **Tree building** | Parallel (independent trees) | Sequential (each tree fixes previous errors) |
| **Technique** | Bagging (bootstrap aggregating) | Boosting (weighted sequential learning) |
| **Overfitting** | Resistant (due to random subsets) | Needs regularization (learning rate, depth limits) |
| **Speed** | Faster training (parallelizable) | Slower (sequential) |
| **Accuracy** | Good | Often better on structured data |
| **Interpretability** | High (clean feature importances) | Moderate |

---

**Q13. What is SMOTE and why is it needed?**

SMOTE = Synthetic Minority Over-sampling Technique. Viral videos are rare (~20% in our data). Without SMOTE, the model would learn to always predict "non-viral" and still achieve 80% accuracy — but catch zero actual viral videos. SMOTE creates **synthetic examples** of the minority class (viral) by interpolating between existing minority samples, **balancing** the dataset so the model learns to detect both classes equally.

---

**Q14. What is cross-validation and how is it used here?**

5-fold cross-validation: Split data into 5 parts. Train on 4, test on 1. Repeat 5 times (each part serves as test once). Average the F1-scores. This gives a more reliable estimate of model performance than a single train-test split, and helps detect overfitting.

---

**Q15. Why was F1-Score chosen as the primary evaluation metric instead of accuracy?**

Because the dataset is **imbalanced** (more non-viral than viral videos). A model predicting "non-viral" for everything would have ~80% accuracy but 0% recall for viral videos — completely useless. F1-Score is the **harmonic mean** of precision and recall, so it penalizes models that sacrifice one for the other. A high F1-Score means the model both catches most viral videos (recall) AND doesn't produce too many false alarms (precision).

---

**Q16. Explain the LSTM model architecture.**

```
Input: (batch, 12 timesteps, n_features)
  ↓
LSTM Layer 1: 64 units, return_sequences=True
  ↓
BatchNormalization
  ↓
Dropout (0.3)
  ↓
LSTM Layer 2: 32 units, return_sequences=False
  ↓
BatchNormalization
  ↓
Dropout (0.3)
  ↓
Dense: 32 units, ReLU
  ↓
Dropout (0.15)
  ↓
Dense: 16 units, ReLU
  ↓
Dense: 1 unit, Sigmoid → Output: probability (0 to 1)
```

Loss: Binary Cross-Entropy. Optimizer: Adam (lr=0.001). EarlyStopping after 10 epochs of no improvement.

---

**Q17. What is probability calibration and why does Gradient Boosting use it?**

Probability calibration (using **isotonic regression** here) adjusts the model's raw probability outputs to be more accurate reflections of reality. For example, if the model says "0.8 probability viral", after calibration, approximately 80% of such predictions should truly be viral. Gradient Boosting can have slightly inaccurate probability estimates, so calibration via `CalibratedClassifierCV` improves them.

---

**Q18. How is feature importance determined?**

For tree-based models (RF, GB): Feature importance = the **total reduction in impurity** (Gini or entropy) brought by that feature across all trees and all splits. Features that lead to larger, more frequent reductions are more important.

For LSTM: Direct feature importance isn't available. The system returns equal importance as a placeholder (gradient-based analysis would be needed for proper importance).

---

### API & Frontend

---

**Q19. What is FastAPI and why was it used?**

FastAPI is a modern Python web framework for building REST APIs. It was chosen because: (1) **Async support** — handles concurrent requests without blocking. (2) **Auto-generated docs** — Swagger UI at `/docs`. (3) **Type validation** — Pydantic models validate all input/output. (4) **Very fast** — one of the fastest Python frameworks (comparable to Node.js).

---

**Q20. What are the main API endpoints?**

- `POST /predict` — Takes a video URL, returns viral probability, classification, features, and confidence
- `GET /health` — System status, loaded models, DB connectivity
- `POST /train` — Triggers model retraining
- `GET /history/{video_id}` — Returns stored engagement history and past predictions

---

**Q21. How does the frontend dashboard work?**

It's a single-page app (SPA) using vanilla JavaScript. On load, it checks `/health` to verify the API is running. The user pastes a URL and clicks "Predict". JavaScript sends a `POST /predict` request, then renders the response: a **Viral Meter** (animated gauge), an **Engagement History** chart (Chart.js line graph), and a **Feature Importance** bar chart. Users can switch models via a dropdown populated by the `/health` response.

---

### Advanced / Deep Questions

---

**Q22. What is view acceleration and why is it the "hallmark of virality"?**

View acceleration is the **second derivative** of views with respect to time: `Δ(growth_rate) / Δtime`. Normal videos grow at a constant rate (linear) → acceleration ≈ 0. Viral videos grow faster and faster (exponential) → acceleration > 0. This is the mathematical signature that distinguishes explosive viral growth from steady organic growth.

---

**Q23. Why do you use engagement ratio instead of just view count?**

Engagement ratio = (likes + comments) / views. A video with 10M views but only 1K likes (ratio = 0.01%) might be clickbait — people watch but don't engage. A video with 100K views and 10K likes (ratio = 10%) has deep audience resonance. The ratio is **scale-independent** — it works equally well for small and large channels. High engagement ratios also signal to YouTube's recommendation algorithm, making them a leading indicator of virality.

---

**Q24. How does the system handle class imbalance? Explain all techniques used.**

Three complementary techniques:
1. **SMOTE** — creates synthetic minority class samples by interpolating between existing viral video feature vectors
2. **Balanced class weights** (in Random Forest) — tells the algorithm to penalize misclassifying the minority class more heavily
3. **Class weights in LSTM** — `{0: N/(2×n_neg), 1: N/(2×n_pos)}` — inversely proportional to class frequency

---

**Q25. What is StandardScaler and why is it needed?**

StandardScaler transforms each feature to have mean=0 and standard deviation=1 using: `z = (x - μ) / σ`. It's needed because features have vastly different scales — view_growth_rate might be in thousands while engagement_ratio is ~0.05. Without scaling, features with larger magnitudes would dominate the model's learning. The scaler is **fit on training data** and the same transformation is **applied to new data** during prediction.

---

**Q26. How does the labeling system work? What is the multi-criteria method?**

The multi-criteria method computes a weighted score from 5 criteria:
- **View Growth Rate** (weight: 0.30) — speed of growth
- **View Acceleration** (weight: 0.25) — is growth accelerating?
- **Early 24h Growth** (weight: 0.25) — initial momentum
- **Sentiment** (weight: 0.10) — positive comments
- **Engagement Ratio** (weight: 0.10) — audience quality

Each criterion is normalized to 0–1, then the weighted sum is computed. If total ≥ 0.5, the video is labeled viral. This approach is more robust than any single metric.

---

**Q27. What is the Gaussian filter used in peak detection?**

When detecting the peak velocity, raw growth rates can be noisy (random fluctuations). The `gaussian_filter1d(rates, sigma=1)` applies a **Gaussian smoothing** — a weighted average where nearby values contribute more. This removes noise while preserving the real peaks. Without smoothing, a random fluctuation could be mistaken for a viral spike.

---

**Q28. What is aiosqlite and why use it instead of regular sqlite3?**

`aiosqlite` is an async wrapper around Python's `sqlite3`. Since FastAPI is async-native, using blocking database calls would freeze the entire server during DB operations. `aiosqlite` runs SQLite operations in a **separate thread** while allowing the main event loop to continue handling other requests. This is crucial for a production API handling multiple concurrent users.

---

**Q29. How does the synthetic data generator create realistic data?**

For each video, it generates 13 snapshots over 72 hours (every 6h):
- **Viral (20%)**: `views = base_views × e^(hour/24) × noise` — exponential curve with random noise (0.9–1.3x)
- **Non-viral (80%)**: `views = base_views × (1 + hour/72 × k) × noise` — linear growth with random noise (0.8–1.2x)
- Likes = views × random(2%–8%)
- Comments = views × random(0.1%–2%)
- Viral comments sampled from enthusiastic examples ("OMG AMAZING! 🔥🔥🔥")
- Non-viral comments sampled from neutral examples ("Pretty good video")

---

**Q30. What is GridSearchCV?**

GridSearchCV performs **exhaustive hyperparameter search**. It defines a grid of parameter combinations (e.g., n_estimators=[50,100,200] × max_depth=[3,5,7] × ...), trains the model with each combination using cross-validation, and selects the best one based on F1-Score. In this project, it's used optionally for fine-tuning Random Forest and Gradient Boosting.

---

**Q31. What happens if TensorFlow is not installed?**

The LSTM model gracefully falls back to disabled. The `ml/lstm_model.py` has a try/except block: if `import tensorflow` fails, it sets `TENSORFLOW_AVAILABLE = False`. The `TrainingPipeline` checks this flag and simply skips LSTM training. The system works perfectly fine with just Random Forest and Gradient Boosting.

---

**Q32. How is the model saved and loaded?**

Tree models (RF, GB) are serialized using **joblib** — a library optimized for large NumPy arrays. Each `.joblib` file stores the model object, scaler, feature names, calibration model (for GB), and training status. The LSTM saves as a `.keras` file (TensorFlow format) + a separate `metadata.joblib` for normalization parameters. On server startup, `load_all_models()` loads all available `.joblib` files from the `models/` directory.

---

**Q33. What is CORS and why is it configured in this project?**

CORS (Cross-Origin Resource Sharing) is a browser security mechanism that prevents web pages from making requests to different domains. Since the dashboard (served from the same server) needs to call the API endpoints, CORS middleware is configured with `allow_origins=["*"]` to permit requests from any origin. This is necessary for the dashboard's JavaScript to communicate with the FastAPI backend.

---

**Q34. How does the system improve over time (continuous learning)?**

1. Every prediction is **stored in the database** with the video ID, probability, and model used
2. The data collector continues to fetch **updated stats** for tracked videos
3. Later, you can verify if a prediction was correct (did the video actually go viral?)
4. The `/train` endpoint can be called to **retrain** models on accumulated real data
5. This creates a **human-in-the-loop** feedback cycle that continuously improves accuracy

---

**Q35. What is Docker and why is it used here?**

Docker packages the entire application (code, dependencies, runtime) into a **container** — a portable, isolated environment. Benefits: (1) **Reproducibility** — works the same everywhere. (2) **No dependency conflicts** — Python, TensorFlow, etc. are isolated. (3) **Easy deployment** — one command (`docker-compose up`) sets everything up. (4) **Scalability** — can be deployed to cloud platforms directly.

---

**Q36. What is Pydantic and how is it used?**

Pydantic provides **data validation** using Python type hints. In this project: (1) `api/schemas.py` defines request/response models that automatically validate incoming JSON (e.g., ensuring `video_url` is present). (2) `config/settings.py` uses `pydantic-settings` to parse and validate environment variables with type safety — if `VIRAL_PERCENTILE_THRESHOLD` is set to "abc" instead of an integer, it throws a clear error at startup.

---

**Q37. What is the engagement ratio and why is it important?**

Engagement Ratio = (likes + comments) / views. It measures **how deeply the audience interacts** with the content. A high ratio (e.g., 5%+) means viewers don't just watch passively — they actively engage. This is important because: (1) YouTube's recommendation algorithm favors high-engagement videos. (2) High engagement leads to more sharing. (3) It's **scale-independent** — works for both small and large channels.

---

**Q38. How does the linear regression R² feature help predict virality?**

The R² (coefficient of determination) measures how well a linear model fits the view-time data. High R² (close to 1) = views grow linearly (steady, non-viral). Low R² (close to 0) = growth is **non-linear** — potentially exponential. This is counterintuitive: a *lower* R² can actually be a positive signal for virality because viral growth curves are exponential, not linear.

---

**Q39. What are the limitations of this project?**

1. **Synthetic data bias** — models trained on synthetic data may not capture all real-world patterns
2. **YouTube API quota** — limited to 10,000 units/day; heavy use can exhaust the quota
3. **Channel size not considered** — a video from a 100M subscriber channel is different from a 1K subscriber channel
4. **Binary classification only** — doesn't predict *how* viral (levels of virality)
5. **English-centric sentiment** — VADER works best for English comments
6. **Snapshot frequency** — 6-hour intervals may miss rapid changes in the first hour

---

**Q40. What future improvements could be made?**

1. Add **channel-level features** (subscriber count, average video performance) for context
2. Implement **thumbnail/title analysis** using computer vision and NLP
3. Use **attention mechanisms** instead of/with LSTM for better temporal modeling
4. Add **multi-level classification** (Non-Viral / Mildly Viral / Highly Viral)
5. Implement **real-time streaming** predictions with WebSockets
6. Add **A/B testing** framework to compare model versions in production
7. Support **multiple languages** for sentiment analysis

---

**Q41. What is the overall accuracy of the system?**

Performance depends on the dataset, but with synthetic data: Gradient Boosting typically achieves an F1-Score of **0.85–0.95** on cross-validation. Random Forest is slightly lower at **0.80–0.92**. These are strong scores, though real-world data would likely produce lower (but more meaningful) results as patterns are more complex and noisy.

---

**Q42. Why SQLite and not PostgreSQL or MongoDB?**

SQLite was chosen for its **simplicity**: (1) No separate database server needed — it's a single file. (2) Zero configuration. (3) Perfect for a final project / prototype. (4) Full SQL support with async capabilities via aiosqlite. For production at scale, PostgreSQL would be recommended, but for this scope, SQLite keeps the project self-contained and easy to demo.

---

**Q43. Explain the difference between velocity, acceleration, and jerk in this context.**

- **Velocity** (1st derivative): How fast views are growing right now (views/hour). Tells you the current speed.
- **Acceleration** (2nd derivative): How fast the velocity is changing. Positive acceleration = growth is speeding up (viral signal). Negative = growth is slowing down.
- **Jerk** (3rd derivative): Not used in this project, but would measure how fast acceleration is changing — useful for detecting the exact moment a video "takes off".

---

**Q44. What is the role of the `helpers.py` file?**

It contains utility functions used across the project:
- `extract_video_id(url)` — parses YouTube URLs of all formats to extract the 11-char ID
- `get_logger(name)` — creates configured loggers for each module
- `safe_divide(a, b)` — division with zero-protection (avoids crashes)
- `clean_text(text)` — normalizes text for sentiment analysis
- `calculate_hours_since(date)` — computes time delta from a date to now
- `parse_iso_duration(duration)` — converts YouTube's ISO 8601 duration format to seconds

---

**Q45. If asked to explain this project in 2 minutes, what would you say?**

*"This is a YouTube Virality Predictor — a full-stack machine learning system. You paste a YouTube video URL, and it tells you the probability of that video going viral.*

*The key insight is that viral videos show different growth patterns than normal videos. Instead of just looking at view counts, we analyze HOW views are growing — the velocity, acceleration, and engagement quality. We extract 17 features from the growth curve, analyze comment sentiment using VADER, and feed everything into a Gradient Boosting classifier.*

*The system has a FastAPI backend, SQLite database for storing engagement time-series, and a web dashboard with Chart.js visualizations. It handles the cold-start problem with synthetic data generation and can retrain models over time as real data accumulates.*

*The tech stack is Python, FastAPI, scikit-learn, TensorFlow (optional LSTM), and Docker for deployment. The primary evaluation metric is F1-Score because viral videos are rare (class imbalance), and we use SMOTE to handle that imbalance."*

---

> 💡 **Tip for Viva**: Always connect your answers back to the **core idea** — predicting virality through the *rate of change* of engagement, not just static numbers. This shows deep understanding.
