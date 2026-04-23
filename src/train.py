"""
Social Pressure Heatmap — ML Training Pipeline
Trains, evaluates, and saves the discomfort prediction model
"""

import os
import json
import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score
)
from sklearn.pipeline import Pipeline
from sklearn.inspection import permutation_importance
try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────────────────────────────────────
DATA_PATH   = "data/crowd_behavioral_data.csv"
MODEL_DIR   = "models"
OUTPUT_DIR  = "outputs"
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

FEATURE_COLS = [
    "n_people",
    "crowd_density",
    "avg_interpersonal_distance",
    "min_interpersonal_distance",
    "personal_space_violations",
    "avg_speed",
    "speed_variance",
    "direction_entropy",
    "n_groups",
    "largest_group_size",
    "isolated_people",
    "centroid_spread",
    "zone_imbalance",
    "zone_zone_a_count",
    "zone_zone_b_count",
    "zone_zone_c_count",
    "zone_zone_d_count",
]
TARGET_COL = "discomfort_score"


# ──────────────────────────────────────────────────────────────────────────────
# 1. Load & preprocess
# ──────────────────────────────────────────────────────────────────────────────
def load_and_prepare(path=DATA_PATH):
    df = pd.read_csv(path)
    print(f"📂 Loaded dataset: {df.shape}")

    # Encode scenario label
    le = LabelEncoder()
    df["scenario_enc"] = le.fit_transform(df["scenario"])

    # Engineered features
    df["density_x_violations"] = df["crowd_density"] * df["personal_space_violations"]
    df["speed_x_entropy"]      = df["avg_speed"] * df["direction_entropy"]
    df["isolation_ratio"]      = df["isolated_people"] / (df["n_people"] + 1)
    df["group_fragmentation"]  = df["n_groups"] / (df["n_people"] + 1)

    extra_feats = [
        "scenario_enc",
        "density_x_violations",
        "speed_x_entropy",
        "isolation_ratio",
        "group_fragmentation",
    ]
    all_feats = FEATURE_COLS + extra_feats

    # Drop rows with NaN
    df = df.dropna(subset=all_feats + [TARGET_COL])

    X = df[all_feats]
    y = df[TARGET_COL]
    return X, y, all_feats, le, df


# ──────────────────────────────────────────────────────────────────────────────
# 2. Train models
# ──────────────────────────────────────────────────────────────────────────────
def train_models(X_train, y_train):
    models = {
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=300, max_depth=5, learning_rate=0.08,
            subsample=0.85, random_state=42
        ),
        "RandomForest": RandomForestRegressor(
            n_estimators=200, max_depth=10, random_state=42, n_jobs=-1
        ),
        "Ridge": Ridge(alpha=10.0),
    }
    trained = {}
    for name, model in models.items():
        print(f"  Training {name}...")
        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("model", model),
        ])
        pipeline.fit(X_train, y_train)
        trained[name] = pipeline
    return trained


# ──────────────────────────────────────────────────────────────────────────────
# 3. Evaluate
# ──────────────────────────────────────────────────────────────────────────────
def evaluate_models(trained, X_test, y_test):
    results = {}
    for name, pipeline in trained.items():
        preds = pipeline.predict(X_test)
        results[name] = {
            "MAE":  round(mean_absolute_error(y_test, preds), 3),
            "RMSE": round(np.sqrt(mean_squared_error(y_test, preds)), 3),
            "R2":   round(r2_score(y_test, preds), 4),
            "preds": preds,
        }
        print(f"  {name:20s} | MAE={results[name]['MAE']:.2f} "
              f"| RMSE={results[name]['RMSE']:.2f} "
              f"| R²={results[name]['R2']:.4f}")
    return results


# ──────────────────────────────────────────────────────────────────────────────
# 4. SHAP Explainability
# ──────────────────────────────────────────────────────────────────────────────
def compute_shap(pipeline, X_test, feature_names, output_dir=OUTPUT_DIR):
    print("\n🔍 Computing feature importance...")
    scaler = pipeline.named_steps["scaler"]
    model  = pipeline.named_steps["model"]
    X_scaled = scaler.transform(X_test)
    X_scaled_df = pd.DataFrame(X_scaled, columns=feature_names)

    if HAS_SHAP:
        import shap as shap_lib
        explainer = shap_lib.TreeExplainer(model)
        shap_values = explainer.shap_values(X_scaled_df)
        mean_importance = np.abs(shap_values).mean(axis=0)
    elif hasattr(model, "feature_importances_"):
        mean_importance = model.feature_importances_
    else:
        mean_importance = np.ones(len(feature_names)) / len(feature_names)

    shap_df = pd.DataFrame({
        "feature": feature_names,
        "mean_abs_shap": mean_importance
    }).sort_values("mean_abs_shap", ascending=False)

    fig, ax = plt.subplots(figsize=(10, 7))
    top = shap_df.head(15)
    colors_bar = plt.cm.RdYlGn_r(np.linspace(0.1, 0.9, len(top)))
    ax.barh(top["feature"][::-1], top["mean_abs_shap"][::-1], color=colors_bar)
    ax.set_title("Feature Importance — Discomfort Prediction", fontsize=14, fontweight="bold")
    ax.set_xlabel("Importance Score")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/shap_importance.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✅ Feature importance plot saved → {output_dir}/shap_importance.png")
    shap_df.to_csv(f"{output_dir}/shap_values.csv", index=False)
    return shap_df


# ──────────────────────────────────────────────────────────────────────────────
# 5. Visualizations
# ──────────────────────────────────────────────────────────────────────────────
def plot_results(y_test, results, df, output_dir=OUTPUT_DIR):
    palette = {
        "GradientBoosting": "#e63946",
        "RandomForest":     "#457b9d",
        "Ridge":            "#2a9d8f",
    }

    # ── A. Actual vs Predicted (best model)
    best_name = min(results, key=lambda k: results[k]["RMSE"])
    best_preds = results[best_name]["preds"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Social Pressure Heatmap — Model Evaluation", fontsize=15, fontweight="bold")

    ax = axes[0]
    ax.scatter(y_test, best_preds, alpha=0.4, s=20,
               c=palette["GradientBoosting"], edgecolors="none")
    lo, hi = min(y_test.min(), best_preds.min()), max(y_test.max(), best_preds.max())
    ax.plot([lo, hi], [lo, hi], "k--", lw=1.5, label="Perfect fit")
    ax.set_xlabel("Actual Discomfort Score", fontsize=12)
    ax.set_ylabel("Predicted Discomfort Score", fontsize=12)
    ax.set_title(f"Actual vs Predicted ({best_name})\nR²={results[best_name]['R2']:.4f}", fontsize=11)
    ax.legend()

    # ── B. Error distribution
    ax = axes[1]
    errors = best_preds - y_test.values
    ax.hist(errors, bins=40, color=palette["GradientBoosting"], alpha=0.8, edgecolor="white")
    ax.axvline(0, color="black", linestyle="--", lw=1.5)
    ax.set_xlabel("Prediction Error", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title(f"Error Distribution\nMAE={results[best_name]['MAE']:.2f}", fontsize=11)

    plt.tight_layout()
    plt.savefig(f"{output_dir}/model_evaluation.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✅ Evaluation plot saved")

    # ── C. Discomfort by Scenario
    fig, ax = plt.subplots(figsize=(10, 5))
    scenario_order = ["isolated", "normal", "crowded", "chaotic", "confrontational"]
    colors = ["#52b788", "#95d5b2", "#f4a261", "#e76f51", "#e63946"]
    bp = ax.boxplot(
        [df[df["scenario"] == s]["discomfort_score"].values for s in scenario_order],
        labels=[s.title() for s in scenario_order],
        patch_artist=True,
        medianprops=dict(color="white", linewidth=2),
    )
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
    ax.set_title("Discomfort Score Distribution by Scenario", fontsize=14, fontweight="bold")
    ax.set_ylabel("Discomfort Score (0–100)", fontsize=12)
    ax.set_xlabel("Crowd Scenario", fontsize=12)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/scenario_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✅ Scenario distribution plot saved")

    # ── D. Zone heatmap (aggregate)
    zone_cols = ["zone_zone_a_count", "zone_zone_b_count",
                 "zone_zone_c_count", "zone_zone_d_count"]
    zone_names = ["Zone A\n(Top-Left)", "Zone B\n(Top-Right)",
                  "Zone C\n(Bot-Left)", "Zone D\n(Bot-Right)"]

    # Compute average discomfort per zone (approximate by weighting)
    high_df = df[df["discomfort_score"] > 60]
    zone_freq = [high_df[z].sum() for z in zone_cols]
    heatmap_data = np.array(zone_freq).reshape(2, 2)

    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(heatmap_data, cmap="RdYlGn_r", aspect="auto")
    plt.colorbar(im, ax=ax, label="High-Discomfort People Count")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Left", "Right"]); ax.set_yticklabels(["Top", "Bottom"])
    ax.set_title("Aggregate Zone Discomfort Heatmap\n(High-Score Frames)", fontsize=13, fontweight="bold")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{heatmap_data[i,j]:.0f}", ha="center", va="center",
                    fontsize=14, fontweight="bold", color="white")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/zone_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✅ Zone heatmap saved")

    return best_name


# ──────────────────────────────────────────────────────────────────────────────
# 6. Save artifacts
# ──────────────────────────────────────────────────────────────────────────────
def save_artifacts(pipeline, feature_names, metrics, shap_df, model_dir=MODEL_DIR):
    with open(f"{model_dir}/best_model.pkl", "wb") as f:
        pickle.dump(pipeline, f)
    with open(f"{model_dir}/feature_names.json", "w") as f:
        json.dump(feature_names, f)
    with open(f"{model_dir}/metrics.json", "w") as f:
        json.dump(metrics, f)
    shap_df.to_csv(f"{model_dir}/shap_summary.csv", index=False)
    print(f"\n💾 Artifacts saved → {model_dir}/")


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  Social Pressure Heatmap — ML Training Pipeline")
    print("=" * 60)

    # 1. Data
    print("\n📊 Loading & preparing data...")
    X, y, feature_names, le, df = load_and_prepare()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"   Train: {X_train.shape}, Test: {X_test.shape}")

    # 2. Train
    print("\n🤖 Training models...")
    trained = train_models(X_train, y_train)

    # 3. Evaluate
    print("\n📈 Evaluation results:")
    results = evaluate_models(trained, X_test, y_test)

    # 4. Pick best model
    best_name = min(results, key=lambda k: results[k]["RMSE"])
    best_pipeline = trained[best_name]
    best_metrics = {k: v for k, v in results[best_name].items() if k != "preds"}
    print(f"\n🏆 Best model: {best_name}")

    # 5. SHAP
    shap_df = compute_shap(best_pipeline, X_test, feature_names)
    print("\n🔎 Top 5 most influential features:")
    print(shap_df.head(5).to_string(index=False))

    # 6. Plots
    print("\n🎨 Generating plots...")
    plot_results(y_test, results, df)

    # 7. Save
    save_artifacts(best_pipeline, feature_names, best_metrics, shap_df)

    # 8. Cross-validation
    print("\n🔁 5-Fold Cross-Validation (best model on full data)...")
    cv_scores = cross_val_score(
        best_pipeline, X, y, cv=KFold(n_splits=5, shuffle=True, random_state=42),
        scoring="neg_mean_absolute_error", n_jobs=-1
    )
    print(f"   CV MAE: {-cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

    print("\n✅ Training complete! All outputs saved to outputs/ and models/")
    return best_pipeline, feature_names


if __name__ == "__main__":
    main()
