# Methodology: YouTube Virality Predictor

This document outlines the scientific and technical methodology used in the YouTube Virality Predictor project.

## 1. Overview

The core objective is to predict **future virality** based on **early engagement signals**. We treat this as a **binary classification problem** (Viral vs. Non-Viral), utilizing supervised machine learning on time-series data.

The system assumes that viral videos exhibit distinct growth patterns (e.g., exponential view acceleration, high engagement ratios) in their early hours compared to non-viral videos (linear or logarithmic growth).

## 2. Data Collection Pipeline

Data is the foundation of our predictive capability. We employ a dual-strategy for data acquisition:

### A. Real-time Tracking (YouTube API)
*   **Video Ingestion**: The system accepts YouTube URLs or IDs.
*   **Periodic Snapshots**: An automated collector fetches distinct "snapshots" of video statistics at configured intervals (default: every 6 hours).
*   **Data Points**:
    *   `view_count`
    *   `like_count`
    *   `comment_count`
    *   `timestamp`

### B. Synthetic Data Generation
To handle cold-start problems and train models without waiting months for data accumulation, we implemented a **Synthetic Data Generator** (`data/collector.py`).
*   **Viral Simulation**: Simulates viral growth using exponential functions with random noise.
*   **Non-Viral Simulation**: Simulates standard growth using linear or logarithmic functions.
*   **Noise Injection**: Adds realistic variance to views, likes, and sentiment to mimic organic behavior.

## 3. Feature Engineering

Raw stats (absolute view counts) are poor predictors on their own due to channel size bias. We extract **derived features** that capture the *dynamics* of growth.

### Temporal Growth Features
These features measure the speed and momentum of a video.

| Feature | Description | Why it matters |
| :--- | :--- | :--- |
| **View Velocity** | Views per hour (`Δviews / Δtime`). | Baseline speed of growth. |
| **View Acceleration** | Change in velocity (`Δvelocity / Δtime`). | Identifies if a video is "taking off" (positive acceleration). |
| **Growth Consistency** | Standard deviation of growth rate. | Viral videos often have volatile, explosive growth vs. steady linear growth. |
| **Early Window Growth** | Performance in the first 24 hours. | The most critical predictor for long-term virality. |

### Engagement Quality Features
These features measure how strongly the audience interacts with the content.

| Feature | Description | Why it matters |
| :--- | :--- | :--- |
| **Engagement Ratio** | `(Likes + Comments) / Views` | Quality of views. High ratios indicate content that resonates, triggering algorithms. |
| **Sentiment Score** | Average sentiment polarity (-1 to +1) of comments. | Positive/controversial sentiment drives sharing. |
| **Comment Velocity** | Comments per hour. | High discussion rates signal algorithmic "heat". |

## 4. Machine Learning Models

We utilize an ensemble of models to handle different aspects of the data.

### 1. Random Forest Classifier
*   **Role**: Robust baseline model.
*   **Strengths**: Handles non-linear relationships well, resilient to overfitting, provides excellent feature importance interpretability.
*   **Key Inputs**: Aggregated features (Avg velocity, Max acceleration, etc.).

### 2. Gradient Boosting (XGBoost/LightGBM style)
*   **Role**: High-performance classification.
*   **Strengths**: Often outperforms Random Forest by learning from previous trees' errors. Captures subtler patterns in the feature interactions.

### 3. LSTM (Long Short-Term Memory) Neural Network
*   **Role**: Time-series sequence analysis.
*   **Strengths**: Instead of aggregating data into averages, the LSTM looks at the *sequence* of snapshots $(t_1, t_2, t_3...)$. It can "remember" growth context over time.
*   **Status**: Optional (enabled if TensorFlow is available).

### Model Selection
The `TrainingPipeline` trains all available models and automatically selects the "Best Model" based on validation metrics (F1-Score), ensuring the system adapts to the best performing algorithm for the current dataset.

## 5. Prediction Workflow

When a user requests a prediction for a video:

1.  **Live Fetch**: We fetch the *current* real-time stats from YouTube.
2.  **History Fusion**: We combine current stats with any historical snapshots stored in our database.
    *   *If no history exists*: We assume a "zero-point" at the upload time to calculate initial velocity.
3.  **Feature Extraction**: The combined time-series is passed through the `FeatureExtractor` to generate the feature vector.
4.  **Inference**:
    *   The feature vector is fed into the currently active ML model.
    *   The model outputs a **Probability Score (0.0 - 1.0)**.
5.  **Classification**:
    *   `Probability > 0.5` → **Viral**
    *   `Probability ≤ 0.5` → **Non-Viral**

## 6. Continuous Improvement

The system is designed for "Human-in-the-loop" learning.
1.  **Prediction Storage**: Every prediction is saved to the database.
2.  **Outcome Verification**: Later, we can check if the video *actually* went viral.
3.  **Retraining**: This feedback loop allows the model to be retrained on its own past predictions, constantly improving accuracy.
