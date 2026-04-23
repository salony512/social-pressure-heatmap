# 🧠 Social Pressure Heatmap
### ML-based Behavioral Discomfort Detection System

> *"Quantifying human discomfort in public spaces using Computer Vision + Behavioral ML"*

---

## 📌 Problem Statement

People experience discomfort in public spaces due to crowd density, personal space violations, erratic movement patterns, and group dynamics — yet **no system has ever quantified "social discomfort" in real time**.

This project fills that gap.

---

## 🎯 What This System Does

Takes crowd behavioral signals as input and predicts a **Discomfort Score (0–100)** per zone, per frame — with explainability and actionable suggestions.

```
Input Signals  →  Feature Engineering  →  ML Model  →  Discomfort Score + Actions
────────────────────────────────────────────────────────────────────────────
• Crowd density        • Space violations          • RandomForest / GBM      • 0–100 Score
• People positions     • Motion entropy            • R² = 0.99               • Zone heatmap
• Movement vectors     • Group clustering          • MAE ≈ 2.6               • 🚨 Alerts
• Zone distribution    • Speed variance            • CV MAE ± 0.09           • Suggestions
```

---

## 🏗️ Project Structure

```
social_pressure_heatmap/
│
├── src/
│   ├── data_generator.py   # Synthetic crowd behavioral data (2000 frames)
│   ├── train.py            # ML pipeline: preprocessing → training → evaluation
│   └── inference.py        # Real-time prediction + action suggestions
│
├── models/
│   ├── best_model.pkl      # Saved RandomForest pipeline
│   ├── feature_names.json  # Feature registry
│   ├── metrics.json        # Evaluation metrics
│   └── shap_summary.csv    # Feature importance scores
│
├── outputs/
│   ├── model_evaluation.png      # Actual vs Predicted + Error distribution
│   ├── scenario_distribution.png # Discomfort by scenario (boxplot)
│   ├── zone_heatmap.png          # Zone-wise aggregate heatmap
│   └── shap_importance.png       # Feature importance bar chart
│
├── data/
│   └── crowd_behavioral_data.csv  # 2000 frame behavioral dataset
│
├── app.py          # Streamlit live dashboard
├── main.py         # Full pipeline runner
└── requirements.txt
```

---

## 🧠 ML Components

### Feature Engineering (22 features)
| Feature | Description |
|---|---|
| `personal_space_violations` | Pairs of people closer than personal space threshold |
| `avg_interpersonal_distance` | Mean nearest-neighbor distance |
| `direction_entropy` | Shannon entropy of movement directions |
| `speed_variance` | Variance in individual speeds |
| `n_groups` | Number of detected crowd clusters |
| `zone_imbalance` | Std dev of people count across 4 zones |
| `density_x_violations` | Interaction: density × space violations |
| `isolation_ratio` | Fraction of isolated individuals |
| `group_fragmentation` | Groups-to-people ratio |

### Models Trained
| Model | MAE | RMSE | R² |
|---|---|---|---|
| **RandomForest** ✅ | **2.63** | **3.32** | **0.9896** |
| GradientBoosting | 2.73 | 3.38 | 0.9892 |
| Ridge (baseline) | 4.74 | 6.19 | 0.9638 |

### 5-Fold Cross-Validation: MAE = 2.55 ± 0.09

---

## 🔥 WOW Factors

### 1. 🔍 Explainability
Feature importance (SHAP-ready) shows *why* discomfort is high — not just a black box score.

### 2. 🎯 Action Suggestions
System generates context-aware recommendations:
- *"🚨 Reduce crowd density — deploy staff to disperse clusters"*
- *"⚠️ Erratic movement detected — check for panic triggers"*
- *"📍 Redirect foot traffic to Zone B (least populated)"*

### 3. 📊 Zone-wise Heatmap
4-zone spatial breakdown with color-coded discomfort intensity.

### 4. 🔴 Live Simulation Mode
Streamlit dashboard with real-time frame-by-frame simulation.

---

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run full pipeline (data gen → train → inference demo)
python main.py

# 3. Launch interactive dashboard
streamlit run app.py
```

---

## 📊 Scenario Benchmarks

| Scenario | Avg Score | Severity |
|---|---|---|
| Isolated | ~18 | 🟢 Comfortable |
| Normal | ~35 | 🟢 Mild Tension |
| Crowded | ~65 | 🟠 High Discomfort |
| Chaotic | ~75 | 🔴 High Discomfort |
| Confrontational | ~85 | 🔴 Extreme Pressure |

---

## 🧩 Extending to Real CCTV

Replace `data_generator.py` output with:
1. **YOLOv8** detections → bounding boxes → centroids per frame
2. **DeepSORT** tracker → velocity vectors per person
3. **OpenCV optical flow** → direction entropy

Feed extracted features directly into the trained model.

---

## 📦 Tech Stack

- **Python 3.10+**
- **scikit-learn** — ML models, pipeline, evaluation
- **NumPy / SciPy** — numerical computing, spatial distances
- **Matplotlib / Seaborn** — visualization
- **Streamlit** — interactive dashboard
- *(Optional)* **SHAP** — model explainability
- *(Extension)* **OpenCV + YOLOv8** — real video input

---

## 👤 Resume Title

> **"Social Pressure Heatmap: ML-based Behavioral Discomfort Detection System"**
> *Computer Vision · Behavioral ML · Real-time Prediction · Explainable AI*

---

*Built with ❤️ to make public spaces more humane.*
