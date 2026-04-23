"""
Social Pressure Heatmap — Inference Engine
Real-time discomfort prediction + action suggestions
"""

import json
import pickle
import numpy as np
import pandas as pd
from dataclasses import dataclass, asdict
from typing import List, Dict, Optional


MODEL_PATH    = "models/best_model.pkl"
FEATURES_PATH = "models/feature_names.json"
SHAP_PATH     = "models/shap_summary.csv"


@dataclass
class DiscomfortReport:
    discomfort_score: float
    severity: str
    color: str
    dominant_zone: str
    action_suggestions: List[str]
    top_factors: List[Dict]
    zone_breakdown: Dict[str, int]
    frame_stats: Dict


SEVERITY_MAP = [
    (0,  20,  "Comfortable",       "#52b788"),
    (20, 40,  "Mild Tension",      "#95d5b2"),
    (40, 60,  "Moderate Pressure", "#f4a261"),
    (60, 80,  "High Discomfort",   "#e76f51"),
    (80, 101, "Extreme Pressure",  "#e63946"),
]


def get_severity(score: float):
    for lo, hi, label, color in SEVERITY_MAP:
        if lo <= score < hi:
            return label, color
    return "Extreme Pressure", "#e63946"


ACTION_RULES = [
    {
        "condition": lambda f: f["personal_space_violations"] > 5,
        "action": "🚨 Reduce crowd density — deploy staff to disperse clusters",
    },
    {
        "condition": lambda f: f["avg_interpersonal_distance"] < 80,
        "action": "📢 Activate zone-widening protocol — open adjacent areas",
    },
    {
        "condition": lambda f: f["avg_speed"] > 3.5,
        "action": "⚠️ Erratic movement detected — check for panic triggers",
    },
    {
        "condition": lambda f: f["direction_entropy"] > 2.0,
        "action": "🔀 Chaotic flow pattern — introduce directional signage",
    },
    {
        "condition": lambda f: f["isolated_people"] > 5,
        "action": "👥 Isolated individuals detected — security wellness check recommended",
    },
    {
        "condition": lambda f: f["zone_imbalance"] > 8,
        "action": "📍 Crowd imbalance across zones — redirect foot traffic to Zone {zone}",
    },
    {
        "condition": lambda f: f["largest_group_size"] > 15,
        "action": "🗣️ Large group congregation — monitor for confrontational behavior",
    },
    {
        "condition": lambda f: f["speed_variance"] > 10,
        "action": "📡 High speed variance — possible altercation; alert security",
    },
]


class DiscomfortPredictor:
    def __init__(self, model_path=MODEL_PATH, features_path=FEATURES_PATH,
                 shap_path=SHAP_PATH):
        with open(model_path, "rb") as f:
            self.model = pickle.load(f)
        with open(features_path, "r") as f:
            self.feature_names = json.load(f)
        try:
            self.shap_df = pd.read_csv(shap_path)
        except Exception:
            self.shap_df = None

    def predict(self, features: Dict) -> DiscomfortReport:
        """Predict discomfort score and generate full report."""
        # Build engineered features
        features["density_x_violations"] = (
            features.get("crowd_density", 0) * features.get("personal_space_violations", 0)
        )
        features["speed_x_entropy"] = (
            features.get("avg_speed", 0) * features.get("direction_entropy", 0)
        )
        features["isolation_ratio"] = (
            features.get("isolated_people", 0) / (features.get("n_people", 1) + 1)
        )
        features["group_fragmentation"] = (
            features.get("n_groups", 1) / (features.get("n_people", 1) + 1)
        )

        row = pd.DataFrame([{k: features.get(k, 0) for k in self.feature_names}])
        score = float(np.clip(self.model.predict(row)[0], 0, 100))

        severity, color = get_severity(score)

        # Zone counts and dominant zone
        zone_keys = {
            "Zone_A": "zone_zone_a_count",
            "Zone_B": "zone_zone_b_count",
            "Zone_C": "zone_zone_c_count",
            "Zone_D": "zone_zone_d_count",
        }
        zone_breakdown = {z: int(features.get(v, 0)) for z, v in zone_keys.items()}
        dominant_zone = max(zone_breakdown, key=zone_breakdown.get)

        # Action suggestions
        suggestions = []
        for rule in ACTION_RULES:
            try:
                if rule["condition"](features):
                    action = rule["action"]
                    if "{zone}" in action:
                        # suggest least populated zone
                        least = min(zone_breakdown, key=zone_breakdown.get)
                        action = action.replace("{zone}", least)
                    suggestions.append(action)
            except Exception:
                pass
        if not suggestions:
            suggestions = ["✅ No immediate action required — conditions normal"]

        # Top factors from SHAP
        top_factors = []
        if self.shap_df is not None:
            top5 = self.shap_df.head(5)
            for _, row_s in top5.iterrows():
                feat = row_s["feature"]
                top_factors.append({
                    "feature": feat,
                    "value": round(features.get(feat, 0), 3),
                    "importance": round(row_s["mean_abs_shap"], 4),
                })

        frame_stats = {
            "n_people": features.get("n_people", 0),
            "crowd_density": round(features.get("crowd_density", 0), 4),
            "avg_interpersonal_distance": round(features.get("avg_interpersonal_distance", 0), 2),
            "personal_space_violations": features.get("personal_space_violations", 0),
            "avg_speed": round(features.get("avg_speed", 0), 3),
            "direction_entropy": round(features.get("direction_entropy", 0), 3),
            "n_groups": features.get("n_groups", 0),
        }

        return DiscomfortReport(
            discomfort_score=round(score, 2),
            severity=severity,
            color=color,
            dominant_zone=dominant_zone,
            action_suggestions=suggestions[:3],  # top 3
            top_factors=top_factors,
            zone_breakdown=zone_breakdown,
            frame_stats=frame_stats,
        )

    def batch_predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Predict for a batch of frames."""
        results = []
        for _, row in df.iterrows():
            report = self.predict(row.to_dict())
            results.append({
                "discomfort_score": report.discomfort_score,
                "severity": report.severity,
                "dominant_zone": report.dominant_zone,
            })
        return pd.DataFrame(results)


def demo_predict():
    """Quick demo with sample inputs."""
    predictor = DiscomfortPredictor()

    scenarios = {
        "Calm afternoon": {
            "n_people": 8, "crowd_density": 0.62, "avg_interpersonal_distance": 180,
            "min_interpersonal_distance": 120, "personal_space_violations": 0,
            "avg_speed": 0.8, "speed_variance": 0.3, "direction_entropy": 1.1,
            "n_groups": 3, "largest_group_size": 3, "isolated_people": 2,
            "centroid_spread": 250, "zone_imbalance": 1.2,
            "zone_zone_a_count": 2, "zone_zone_b_count": 3,
            "zone_zone_c_count": 2, "zone_zone_d_count": 1,
            "scenario_enc": 2,
        },
        "Crowded corridor": {
            "n_people": 38, "crowd_density": 2.96, "avg_interpersonal_distance": 55,
            "min_interpersonal_distance": 22, "personal_space_violations": 12,
            "avg_speed": 2.5, "speed_variance": 4.2, "direction_entropy": 2.5,
            "n_groups": 4, "largest_group_size": 18, "isolated_people": 2,
            "centroid_spread": 95, "zone_imbalance": 14.5,
            "zone_zone_a_count": 5, "zone_zone_b_count": 22,
            "zone_zone_c_count": 4, "zone_zone_d_count": 7,
            "scenario_enc": 1,
        },
        "Confrontational group": {
            "n_people": 20, "crowd_density": 1.56, "avg_interpersonal_distance": 68,
            "min_interpersonal_distance": 30, "personal_space_violations": 8,
            "avg_speed": 4.8, "speed_variance": 12.5, "direction_entropy": 2.8,
            "n_groups": 2, "largest_group_size": 12, "isolated_people": 4,
            "centroid_spread": 180, "zone_imbalance": 10.2,
            "zone_zone_a_count": 11, "zone_zone_b_count": 3,
            "zone_zone_c_count": 4, "zone_zone_d_count": 2,
            "scenario_enc": 0,
        },
    }

    print("=" * 60)
    print("  Social Pressure Heatmap — Live Prediction Demo")
    print("=" * 60)

    for name, feats in scenarios.items():
        report = predictor.predict(feats)
        print(f"\n📍 Scenario: {name}")
        print(f"   Score:    {report.discomfort_score:.1f}/100")
        print(f"   Severity: {report.severity}")
        print(f"   Zone:     {report.dominant_zone}")
        print(f"   Actions:")
        for a in report.action_suggestions:
            print(f"     → {a}")


if __name__ == "__main__":
    demo_predict()
