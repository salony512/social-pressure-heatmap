"""
Social Pressure Heatmap — Main Runner
Runs the full pipeline: data generation → training → inference demo
"""

import os
import sys

sys.path.insert(0, "src")

def run_pipeline():
    print("=" * 65)
    print("   🧠 SOCIAL PRESSURE HEATMAP")
    print("   ML-based Behavioral Discomfort Detection System")
    print("=" * 65)

    # ── Step 1: Generate data
    print("\n[1/3] 📊 Generating synthetic crowd behavioral data...")
    from src.data_generator import generate_dataset
    df = generate_dataset(n_frames=2000, output_path="data/crowd_behavioral_data.csv")

    # ── Step 2: Train models
    print("\n[2/3] 🤖 Training ML models...")
    from src.train import main as train_main
    train_main()

    # ── Step 3: Demo inference
    print("\n[3/3] 🎯 Running inference demo...")
    from src.inference import demo_predict
    demo_predict()

    print("\n" + "=" * 65)
    print("  ✅ Pipeline complete!")
    print("  Launch dashboard: streamlit run app.py")
    print("=" * 65)


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    run_pipeline()
