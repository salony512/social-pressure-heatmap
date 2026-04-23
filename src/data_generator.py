"""
Social Pressure Heatmap — Synthetic Data Generator
Generates realistic crowd behavioral data with discomfort scores
"""

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
import random
import os

np.random.seed(42)
random.seed(42)

FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
ZONES = {
    "Zone_A": (0, 0, 640, 360),         # top-left
    "Zone_B": (640, 0, 1280, 360),       # top-right
    "Zone_C": (0, 360, 640, 720),        # bottom-left
    "Zone_D": (640, 360, 1280, 720),     # bottom-right
}


def assign_zone(x, y):
    for name, (x1, y1, x2, y2) in ZONES.items():
        if x1 <= x < x2 and y1 <= y < y2:
            return name
    return "Zone_A"


def generate_people(n_people, scenario="normal"):
    """Generate positions and velocities for n people under a given scenario."""
    if scenario == "crowded":
        # cluster people tightly
        cx, cy = random.uniform(300, 900), random.uniform(200, 500)
        positions = np.column_stack([
            np.clip(np.random.normal(cx, 60, n_people), 50, FRAME_WIDTH - 50),
            np.clip(np.random.normal(cy, 40, n_people), 50, FRAME_HEIGHT - 50),
        ])
        velocities = np.random.normal(0, 1.5, (n_people, 2))

    elif scenario == "isolated":
        # people spread out, low interaction
        positions = np.column_stack([
            np.random.uniform(100, FRAME_WIDTH - 100, n_people),
            np.random.uniform(100, FRAME_HEIGHT - 100, n_people),
        ])
        velocities = np.random.normal(0, 0.5, (n_people, 2))

    elif scenario == "chaotic":
        # random positions, high velocity / erratic movement
        positions = np.column_stack([
            np.random.uniform(50, FRAME_WIDTH - 50, n_people),
            np.random.uniform(50, FRAME_HEIGHT - 50, n_people),
        ])
        velocities = np.random.normal(0, 5.0, (n_people, 2))

    elif scenario == "confrontational":
        # two clusters facing each other
        half = n_people // 2
        pos1 = np.column_stack([
            np.random.normal(350, 50, half),
            np.random.normal(360, 50, half),
        ])
        pos2 = np.column_stack([
            np.random.normal(900, 50, n_people - half),
            np.random.normal(360, 50, n_people - half),
        ])
        positions = np.vstack([pos1, pos2])
        velocities = np.random.normal(0, 2.5, (n_people, 2))

    else:  # normal
        positions = np.column_stack([
            np.random.uniform(100, FRAME_WIDTH - 100, n_people),
            np.random.uniform(100, FRAME_HEIGHT - 100, n_people),
        ])
        velocities = np.random.normal(0, 1.0, (n_people, 2))

    positions = np.clip(positions, 0, [FRAME_WIDTH, FRAME_HEIGHT])
    return positions, velocities


def compute_features(positions, velocities, frame_id, scenario):
    """Compute behavioral features for a single frame."""
    n = len(positions)
    if n < 2:
        return None

    # Pairwise distances
    dists = cdist(positions, positions)
    np.fill_diagonal(dists, np.inf)

    min_dists = dists.min(axis=1)
    avg_min_dist = min_dists.mean()
    min_interpersonal_dist = min_dists.min()

    # Personal space violation (< 1.5m ~ 60 pixels at typical CCTV scale)
    PERSONAL_SPACE_PX = 80
    violations = (dists < PERSONAL_SPACE_PX).sum() // 2  # symmetric

    # Crowd density (people per unit area)
    area = FRAME_WIDTH * FRAME_HEIGHT
    crowd_density = n / area * 10000  # per 100x100 block

    # Motion randomness (entropy of velocity directions)
    angles = np.arctan2(velocities[:, 1], velocities[:, 0])
    speeds = np.linalg.norm(velocities, axis=1)
    avg_speed = speeds.mean()
    speed_variance = speeds.var()

    # Direction entropy
    hist, _ = np.histogram(angles, bins=8, range=(-np.pi, np.pi))
    hist = hist / (hist.sum() + 1e-9)
    direction_entropy = -np.sum(hist * np.log(hist + 1e-9))

    # Group detection (simple: clusters of people within 120px)
    CLUSTER_DIST = 120
    visited = [False] * n
    groups = []
    for i in range(n):
        if not visited[i]:
            group = [i]
            visited[i] = True
            for j in range(n):
                if not visited[j] and dists[i, j] < CLUSTER_DIST:
                    group.append(j)
                    visited[j] = True
            groups.append(group)

    n_groups = len(groups)
    largest_group = max(len(g) for g in groups)
    isolated_people = sum(1 for g in groups if len(g) == 1)

    # Centroid spread
    centroid = positions.mean(axis=0)
    spread = np.sqrt(((positions - centroid) ** 2).sum(axis=1)).mean()

    # Zone-wise density
    zone_counts = {z: 0 for z in ZONES}
    for x, y in positions:
        z = assign_zone(x, y)
        zone_counts[z] += 1
    zone_imbalance = np.std(list(zone_counts.values()))

    # --- Discomfort Score (engineered ground truth) ---
    score = 0.0
    score += min(violations * 4.0, 30)                  # space violations (max 30)
    score += min((1 / (avg_min_dist + 1)) * 500, 20)    # closeness (max 20)
    score += min(avg_speed * 2.5, 15)                   # erratic movement (max 15)
    score += min(direction_entropy * 3, 10)             # chaotic directions (max 10)
    score += min(speed_variance * 1.5, 10)              # speed inconsistency (max 10)
    score += min(zone_imbalance * 0.5, 10)              # uneven distribution (max 10)
    score += min(isolated_people * 0.5, 5)              # isolated people tension (max 5)

    # Scenario bias (mimics ground truth labeling)
    scenario_bias = {
        "normal": 0,
        "isolated": -5,
        "crowded": 15,
        "chaotic": 20,
        "confrontational": 25,
    }
    score += scenario_bias.get(scenario, 0)
    score = float(np.clip(score + np.random.normal(0, 3), 0, 100))

    # Dominant zone
    dominant_zone = max(zone_counts, key=zone_counts.get)

    return {
        "frame_id": frame_id,
        "scenario": scenario,
        "n_people": n,
        "crowd_density": round(crowd_density, 4),
        "avg_interpersonal_distance": round(avg_min_dist, 2),
        "min_interpersonal_distance": round(min_interpersonal_dist, 2),
        "personal_space_violations": violations,
        "avg_speed": round(avg_speed, 4),
        "speed_variance": round(speed_variance, 4),
        "direction_entropy": round(direction_entropy, 4),
        "n_groups": n_groups,
        "largest_group_size": largest_group,
        "isolated_people": isolated_people,
        "centroid_spread": round(spread, 2),
        "zone_imbalance": round(zone_imbalance, 2),
        "dominant_zone": dominant_zone,
        **{f"zone_{z.lower()}_count": zone_counts[z] for z in ZONES},
        "discomfort_score": round(score, 2),
    }


def generate_dataset(n_frames=2000, output_path="data/crowd_behavioral_data.csv"):
    """Generate full dataset across scenarios."""
    scenarios = ["normal", "isolated", "crowded", "chaotic", "confrontational"]
    weights = [0.30, 0.20, 0.25, 0.15, 0.10]

    records = []
    for frame_id in range(n_frames):
        scenario = random.choices(scenarios, weights=weights)[0]
        n_people = {
            "normal": random.randint(5, 20),
            "isolated": random.randint(2, 8),
            "crowded": random.randint(20, 50),
            "chaotic": random.randint(10, 30),
            "confrontational": random.randint(10, 24),
        }[scenario]

        positions, velocities = generate_people(n_people, scenario)
        feats = compute_features(positions, velocities, frame_id, scenario)
        if feats:
            records.append(feats)

        if frame_id % 500 == 0:
            print(f"  Generated frame {frame_id}/{n_frames}")

    df = pd.DataFrame(records)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"\n✅ Dataset saved → {output_path}")
    print(f"   Shape: {df.shape}")
    print(f"   Discomfort Score — mean: {df['discomfort_score'].mean():.1f}, "
          f"min: {df['discomfort_score'].min():.1f}, max: {df['discomfort_score'].max():.1f}")
    return df


if __name__ == "__main__":
    df = generate_dataset(n_frames=2000, output_path="data/crowd_behavioral_data.csv")
    print(df.head())
