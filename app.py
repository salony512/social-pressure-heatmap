"""
Social Pressure Heatmap — Streamlit Dashboard
Real-time crowd discomfort monitoring and prediction
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import time, random, json, pickle, os, sys

sys.path.insert(0, os.path.dirname(__file__))
from src.inference import DiscomfortPredictor, get_severity

# ─────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Social Pressure Heatmap",
    page_icon="🧠",
    layout="wide",
)

PALETTE = {
    "bg":      "#0d1117",
    "card":    "#161b22",
    "accent":  "#e63946",
    "green":   "#52b788",
    "yellow":  "#f4a261",
    "border":  "#30363d",
    "text":    "#c9d1d9",
}

st.markdown(f"""
<style>
    html, body, [data-testid="stAppViewContainer"] {{
        background: {PALETTE['bg']}; color: {PALETTE['text']};
        font-family: 'JetBrains Mono', monospace;
    }}
    .main-header {{
        background: linear-gradient(135deg, #0d1117 0%, #1a1f2e 50%, #0d1117 100%);
        border: 1px solid {PALETTE['accent']};
        border-radius: 12px; padding: 24px 32px; margin-bottom: 24px;
        display: flex; align-items: center; gap: 16px;
    }}
    .metric-card {{
        background: {PALETTE['card']}; border: 1px solid {PALETTE['border']};
        border-radius: 10px; padding: 18px 20px; text-align: center;
    }}
    .score-badge {{
        font-size: 3.5rem; font-weight: 900; letter-spacing: -2px;
        line-height: 1;
    }}
    .severity-label {{
        font-size: 1rem; letter-spacing: 2px; text-transform: uppercase;
        margin-top: 4px; font-weight: 600;
    }}
    .action-card {{
        background: #1c2128; border-left: 4px solid {PALETTE['accent']};
        border-radius: 0 8px 8px 0; padding: 12px 16px;
        margin: 6px 0; font-size: 0.88rem;
    }}
    .factor-row {{
        display: flex; justify-content: space-between; align-items: center;
        padding: 8px 0; border-bottom: 1px solid {PALETTE['border']};
        font-size: 0.85rem;
    }}
    h1, h2, h3 {{color: {PALETTE['text']};}}
    [data-testid="stSidebar"] {{background: {PALETTE['card']} !important;}}
    .stSlider > div > div > div > div {{background: {PALETTE['accent']};}}
    .stButton button {{
        background: {PALETTE['accent']}; color: white; border: none;
        border-radius: 8px; padding: 10px 24px; font-weight: 700;
        font-size: 0.9rem; letter-spacing: 1px;
    }}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────
@st.cache_resource
def load_predictor():
    try:
        return DiscomfortPredictor()
    except Exception as e:
        st.error(f"Model not found. Run `python src/train.py` first. Error: {e}")
        return None


def draw_crowd_map(zone_counts, discomfort_score, n_people):
    """Draw a 2x2 zone heatmap with people dots."""
    fig, ax = plt.subplots(figsize=(6, 4))
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#0d1117")

    zones = {
        "Zone A": (0, 0.5, 0.5, 0.5, zone_counts.get("Zone_A", 0)),
        "Zone B": (0.5, 0.5, 0.5, 0.5, zone_counts.get("Zone_B", 0)),
        "Zone C": (0, 0, 0.5, 0.5, zone_counts.get("Zone_C", 0)),
        "Zone D": (0.5, 0, 0.5, 0.5, zone_counts.get("Zone_D", 0)),
    }
    max_count = max(v[4] for v in zones.values()) + 1

    for label, (x, y, w, h, count) in zones.items():
        intensity = count / max_count
        r = min(0.2 + intensity * 0.8, 1.0)
        g = max(0.7 - intensity * 0.7, 0.1)
        b = 0.1
        rect = patches.FancyBboxPatch(
            (x + 0.01, y + 0.01), w - 0.02, h - 0.02,
            boxstyle="round,pad=0.01",
            linewidth=1, edgecolor="#30363d",
            facecolor=(r, g, b, 0.8)
        )
        ax.add_patch(rect)

        # Random dots for people
        np.random.seed(int(count * 7))
        if count > 0:
            dots_x = np.random.uniform(x + 0.05, x + w - 0.05, count)
            dots_y = np.random.uniform(y + 0.05, y + h - 0.05, count)
            ax.scatter(dots_x, dots_y, s=30, c="white", alpha=0.7, zorder=5)

        ax.text(x + w/2, y + h/2, f"{label}\n{count} people",
                ha="center", va="center", fontsize=9,
                color="white", fontweight="bold", zorder=6)

    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title(f"Zone Map  |  Score: {discomfort_score:.0f}/100",
                 color="white", fontsize=11, fontweight="bold", pad=10)
    plt.tight_layout()
    return fig


def score_gauge(score, color):
    """Draw a semicircle gauge."""
    fig, ax = plt.subplots(figsize=(4, 2.5), subplot_kw=dict(polar=False))
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#0d1117")

    theta = np.linspace(np.pi, 0, 200)
    r_outer, r_inner = 1.0, 0.65
    # Background arc
    ax.fill_between(
        np.cos(theta) * r_outer, np.sin(theta) * r_outer,
        np.cos(theta) * r_inner, alpha=0.15, color="gray"
    )
    # Fill arc proportional to score
    fill_end = np.pi - (score / 100) * np.pi
    theta_fill = np.linspace(np.pi, fill_end, 200)
    ax.fill_between(
        np.cos(theta_fill) * r_outer, np.sin(theta_fill) * r_outer,
        np.cos(theta_fill) * r_inner, alpha=0.95, color=color
    )
    ax.text(0, 0.15, f"{score:.0f}", ha="center", va="center",
            fontsize=28, fontweight="black", color="white")
    ax.text(0, -0.2, "/100", ha="center", va="center",
            fontsize=11, color="#888")

    ax.set_xlim(-1.2, 1.2); ax.set_ylim(-0.3, 1.1)
    ax.axis("off")
    plt.tight_layout(pad=0)
    return fig


def simulate_frame(scenario):
    """Simulate feature values for a given scenario preset."""
    presets = {
        "🟢 Calm": dict(
            n_people=8, crowd_density=0.62, avg_interpersonal_distance=180,
            min_interpersonal_distance=120, personal_space_violations=0,
            avg_speed=0.8, speed_variance=0.3, direction_entropy=1.1,
            n_groups=3, largest_group_size=3, isolated_people=2,
            centroid_spread=250, zone_imbalance=1.2,
            zone_zone_a_count=2, zone_zone_b_count=3,
            zone_zone_c_count=2, zone_zone_d_count=1, scenario_enc=2,
        ),
        "🟡 Busy": dict(
            n_people=22, crowd_density=1.72, avg_interpersonal_distance=100,
            min_interpersonal_distance=55, personal_space_violations=4,
            avg_speed=1.8, speed_variance=2.0, direction_entropy=1.9,
            n_groups=6, largest_group_size=8, isolated_people=4,
            centroid_spread=160, zone_imbalance=5.5,
            zone_zone_a_count=7, zone_zone_b_count=5,
            zone_zone_c_count=6, zone_zone_d_count=4, scenario_enc=3,
        ),
        "🟠 Crowded": dict(
            n_people=38, crowd_density=2.96, avg_interpersonal_distance=55,
            min_interpersonal_distance=22, personal_space_violations=12,
            avg_speed=2.5, speed_variance=4.2, direction_entropy=2.5,
            n_groups=4, largest_group_size=18, isolated_people=2,
            centroid_spread=95, zone_imbalance=14.5,
            zone_zone_a_count=5, zone_zone_b_count=22,
            zone_zone_c_count=4, zone_zone_d_count=7, scenario_enc=1,
        ),
        "🔴 Confrontation": dict(
            n_people=20, crowd_density=1.56, avg_interpersonal_distance=68,
            min_interpersonal_distance=30, personal_space_violations=8,
            avg_speed=4.8, speed_variance=12.5, direction_entropy=2.8,
            n_groups=2, largest_group_size=12, isolated_people=4,
            centroid_spread=180, zone_imbalance=10.2,
            zone_zone_a_count=11, zone_zone_b_count=3,
            zone_zone_c_count=4, zone_zone_d_count=2, scenario_enc=0,
        ),
    }
    feats = presets.get(scenario, presets["🟢 Calm"]).copy()
    # Add slight random noise for "live" feel
    feats["n_people"] += random.randint(-2, 2)
    feats["personal_space_violations"] = max(0, feats["personal_space_violations"] + random.randint(-1, 1))
    feats["avg_speed"] = max(0, feats["avg_speed"] + random.uniform(-0.3, 0.3))
    return feats


# ─────────────────────────────────────────────────────────────────
# LAYOUT
# ─────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
  <span style="font-size:2.5rem;">🧠</span>
  <div>
    <div style="font-size:1.6rem; font-weight:900; color:#e63946; letter-spacing:-1px;">
      Social Pressure Heatmap
    </div>
    <div style="font-size:0.8rem; color:#888; letter-spacing:2px; text-transform:uppercase;">
      ML-based Behavioral Discomfort Detection System
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

predictor = load_predictor()

# ── Sidebar
with st.sidebar:
    st.markdown("### ⚙️ Control Panel")
    scenario = st.selectbox(
        "Scenario Preset",
        ["🟢 Calm", "🟡 Busy", "🟠 Crowded", "🔴 Confrontation"],
        index=1,
    )
    st.markdown("---")
    st.markdown("### 🎛️ Manual Inputs")
    n_people     = st.slider("Number of People", 2, 60, 15)
    prox_viol    = st.slider("Space Violations", 0, 20, 3)
    avg_speed    = st.slider("Avg Speed (px/frame)", 0.0, 8.0, 1.5, 0.1)
    entropy      = st.slider("Direction Entropy", 0.0, 3.0, 1.5, 0.1)
    use_manual   = st.checkbox("Use manual inputs instead of preset")
    st.markdown("---")
    live_mode    = st.checkbox("🔴 Live Simulation Mode", value=False)
    refresh_rate = st.slider("Refresh Rate (sec)", 1, 5, 2) if live_mode else 2

# ─────────────────────────────────────────────────────────────────
# Main area
# ─────────────────────────────────────────────────────────────────
placeholder = st.empty()

def render(feats_override=None):
    feats = feats_override or simulate_frame(scenario)
    if use_manual and not feats_override:
        feats["n_people"] = n_people
        feats["personal_space_violations"] = prox_viol
        feats["avg_speed"] = avg_speed
        feats["direction_entropy"] = entropy

    if predictor is None:
        st.warning("Model not loaded. Please train first.")
        return

    report = predictor.predict(feats)
    zone_data = {
        "Zone_A": feats.get("zone_zone_a_count", 0),
        "Zone_B": feats.get("zone_zone_b_count", 0),
        "Zone_C": feats.get("zone_zone_c_count", 0),
        "Zone_D": feats.get("zone_zone_d_count", 0),
    }

    with placeholder.container():
        c1, c2, c3 = st.columns([1.2, 2, 1.5])

        # ── Score gauge
        with c1:
            st.markdown("#### Discomfort Score")
            gauge_fig = score_gauge(report.discomfort_score, report.color)
            st.pyplot(gauge_fig, use_container_width=True)
            plt.close()
            st.markdown(
                f'<div class="severity-label" style="color:{report.color}; text-align:center;">'
                f'{report.severity}</div>',
                unsafe_allow_html=True,
            )
            st.markdown(f"""
            <div class="metric-card" style="margin-top:12px; text-align:left;">
                <div style="font-size:0.75rem; color:#888; margin-bottom:8px;">FRAME STATS</div>
                <div>👥 {report.frame_stats['n_people']} people</div>
                <div>⚠️ {report.frame_stats['personal_space_violations']} violations</div>
                <div>💨 Speed: {report.frame_stats['avg_speed']:.1f}</div>
                <div>🔀 Entropy: {report.frame_stats['direction_entropy']:.2f}</div>
                <div>🏘️ Groups: {report.frame_stats['n_groups']}</div>
            </div>
            """, unsafe_allow_html=True)

        # ── Zone map
        with c2:
            st.markdown("#### Zone Discomfort Map")
            map_fig = draw_crowd_map(zone_data, report.discomfort_score, feats.get("n_people", 0))
            st.pyplot(map_fig, use_container_width=True)
            plt.close()

        # ── Actions & SHAP
        with c3:
            st.markdown("#### ⚡ Action Suggestions")
            for action in report.action_suggestions:
                st.markdown(f'<div class="action-card">{action}</div>', unsafe_allow_html=True)

            st.markdown("#### 🔍 Top Factors (SHAP)")
            for factor in report.top_factors:
                bar_w = min(int(factor["importance"] * 400), 100)
                st.markdown(f"""
                <div class="factor-row">
                  <span style="color:#aaa;">{factor['feature']}</span>
                  <div style="display:flex; align-items:center; gap:8px;">
                    <div style="width:{bar_w}px; height:6px; background:{report.color}; border-radius:3px;"></div>
                    <span style="color:#e63946; font-weight:700;">{factor['value']}</span>
                  </div>
                </div>
                """, unsafe_allow_html=True)

        # ── History chart (session state)
        if "history" not in st.session_state:
            st.session_state.history = []
        st.session_state.history.append(report.discomfort_score)
        if len(st.session_state.history) > 40:
            st.session_state.history = st.session_state.history[-40:]

        st.markdown("#### 📈 Score History")
        hist_data = pd.DataFrame({"Discomfort Score": st.session_state.history})
        st.line_chart(hist_data, height=130)

        st.markdown(
            f'<div style="text-align:right; color:#444; font-size:0.7rem; margin-top:4px;">'
            f'Updated: {time.strftime("%H:%M:%S")} | Dominant Zone: {report.dominant_zone}</div>',
            unsafe_allow_html=True,
        )


if live_mode:
    while True:
        render()
        time.sleep(refresh_rate)
        st.rerun()
else:
    render()
    if st.button("🔄 Simulate Next Frame"):
        render()
