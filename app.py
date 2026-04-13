# -*- coding: utf-8 -*-
"""
Created on Mon Apr 13 18:59:20 2026

@author: tanma
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.cm as cm
import warnings
warnings.filterwarnings("ignore")

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import cross_val_score, KFold
from sklearn.cluster import KMeans

# ─── PAGE CONFIG ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="⚡ GreenGrid AI",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── CUSTOM CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;600;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Syne', sans-serif;
}

/* Dark green-black theme */
.stApp {
    background: #080f0a;
    color: #d4f5dc;
}

[data-testid="stSidebar"] {
    background: #0c1a0f !important;
    border-right: 1px solid #1a4025;
}

[data-testid="stSidebar"] * {
    color: #a8e6b8 !important;
}

h1, h2, h3 {
    font-family: 'Syne', sans-serif !important;
    font-weight: 800 !important;
    color: #4dff91 !important;
    letter-spacing: -0.02em;
}

.metric-card {
    background: linear-gradient(135deg, #0d2016 0%, #122b1c 100%);
    border: 1px solid #1e4d2e;
    border-radius: 12px;
    padding: 20px 24px;
    margin-bottom: 12px;
    position: relative;
    overflow: hidden;
}

.metric-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, #4dff91, #00d4aa);
}

.metric-label {
    font-family: 'Space Mono', monospace;
    font-size: 11px;
    color: #5a9e72;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    margin-bottom: 6px;
}

.metric-value {
    font-size: 28px;
    font-weight: 800;
    color: #4dff91;
    line-height: 1.1;
}

.metric-sub {
    font-family: 'Space Mono', monospace;
    font-size: 11px;
    color: #3d7a52;
    margin-top: 4px;
}

.status-badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 20px;
    font-family: 'Space Mono', monospace;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.05em;
}

.status-surplus { background: #0a2e14; color: #4dff91; border: 1px solid #4dff91; }
.status-ontrack { background: #1a2e0a; color: #a8ff4d; border: 1px solid #a8ff4d; }
.status-atrisk   { background: #2e1f0a; color: #ffb84d; border: 1px solid #ffb84d; }
.status-critical { background: #2e0a0a; color: #ff4d4d; border: 1px solid #ff4d4d; }

.section-header {
    font-family: 'Space Mono', monospace;
    font-size: 11px;
    color: #3d7a52;
    text-transform: uppercase;
    letter-spacing: 0.15em;
    border-bottom: 1px solid #1a4025;
    padding-bottom: 8px;
    margin-bottom: 16px;
    margin-top: 32px;
}

/* Streamlit elements */
div[data-testid="stMetric"] {
    background: #0d2016;
    border: 1px solid #1e4d2e;
    border-radius: 10px;
    padding: 16px;
}

div[data-testid="stMetric"] label {
    color: #5a9e72 !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 11px !important;
}

div[data-testid="stMetric"] div {
    color: #4dff91 !important;
    font-weight: 800 !important;
}

.stSelectbox > div > div {
    background: #0d2016 !important;
    border-color: #1e4d2e !important;
    color: #d4f5dc !important;
}

.stButton > button {
    background: linear-gradient(135deg, #4dff91, #00d4aa) !important;
    color: #080f0a !important;
    font-family: 'Space Mono', monospace !important;
    font-weight: 700 !important;
    letter-spacing: 0.05em;
    border: none !important;
    border-radius: 8px !important;
}

.stDataFrame {
    background: #0d2016 !important;
}

.plot-container {
    background: #0d2016;
    border: 1px solid #1a4025;
    border-radius: 12px;
    padding: 16px;
    margin-top: 8px;
}

.hero-title {
    font-size: 52px;
    font-weight: 800;
    font-family: 'Syne', sans-serif;
    color: #4dff91;
    letter-spacing: -0.03em;
    line-height: 1;
}

.hero-sub {
    font-family: 'Space Mono', monospace;
    color: #3d7a52;
    font-size: 13px;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-top: 8px;
}

div[data-testid="stTabs"] button {
    font-family: 'Space Mono', monospace !important;
    font-size: 12px !important;
    color: #5a9e72 !important;
}

div[data-testid="stTabs"] button[aria-selected="true"] {
    color: #4dff91 !important;
    border-bottom-color: #4dff91 !important;
}

.stSlider > div > div > div {
    background: #4dff91 !important;
}

</style>
""", unsafe_allow_html=True)

# ─── MATPLOTLIB STYLE ────────────────────────────────────────────────────────
plt.rcParams.update({
    'figure.facecolor': '#0d2016',
    'axes.facecolor': '#080f0a',
    'axes.edgecolor': '#1e4d2e',
    'axes.labelcolor': '#5a9e72',
    'xtick.color': '#3d7a52',
    'ytick.color': '#3d7a52',
    'text.color': '#d4f5dc',
    'grid.color': '#1a4025',
    'grid.alpha': 0.5,
    'font.family': 'monospace',
})

ACCENT = '#4dff91'
ACCENT2 = '#00d4aa'
WARN = '#ffb84d'
DANGER = '#ff4d4d'
CMAP = ['#4dff91','#00d4aa','#00b4d8','#7b61ff','#ffb84d','#ff4d4d']

# ─── DATA LOADING & MODEL ─────────────────────────────────────────────────────

@st.cache_data
def load_data(file):
    df = pd.read_excel(file)
    df.columns = df.columns.str.strip()
    df["co2_avoided"] = df["total_renewable_capacity"] * 0.82
    df["solar_jobs"] = df["solar_capacity"] * 12
    df["wind_jobs"] = df["wind_capacity"] * 5
    return df

@st.cache_resource
def train_models(df):
    features = [
        "population", "energy_consumption",
        "mean_temp_celsius", "annual_rainfall_mm",
        "temp_deviation", "cooling_demand_proxy",
        "solar_capacity", "wind_capacity", "hydro_capacity",
        "total_renewable_capacity",
        "yoy_consumption_growth_pct", "yoy_capacity_growth_pct",
        "rolling_avg_3yr", "solar_irradiance", "wind_speed"
    ]
    leaky = ["supply_gap","self_sufficiency_ratio","renewable_penetration_pct",
             "fossil_dependency_ratio","co2_avoided_tonnes"]
    features = [f for f in features if f not in leaky]

    X_train = df[df["year"] <= 2022][features]
    y_train = df[df["year"] <= 2022]["peak_demand(mw)"]
    X_test  = df[df["year"] > 2022][features]
    y_test  = df[df["year"] > 2022]["peak_demand(mw)"]

    lr = Pipeline([('scaler', StandardScaler()), ('lr', LinearRegression())])
    lr.fit(X_train, y_train)

    rf = RandomForestRegressor(n_estimators=200, random_state=42)
    rf.fit(X_train, y_train)

    y_pred_lr = lr.predict(X_test)
    y_pred_rf = rf.predict(X_test)

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    X = df[features]
    y = df["peak_demand(mw)"]
    cv_scores = cross_val_score(rf, X, y, cv=kf, scoring='r2')

    importance = pd.Series(rf.feature_importances_, index=features).sort_values(ascending=False)

    return rf, lr, features, X_test, y_test, y_pred_rf, y_pred_lr, cv_scores, importance

@st.cache_data
def run_clustering(_df):
    cluster_features = _df[[
        "solar_irradiance","wind_speed","solar_capacity",
        "wind_capacity","total_renewable_capacity","energy_consumption"
    ]]
    scaler = StandardScaler()
    scaled = scaler.fit_transform(cluster_features)
    kmeans = KMeans(n_clusters=4, random_state=42)
    df2 = _df.copy()
    df2["cluster"] = kmeans.fit_predict(scaled)
    cluster_means = df2.groupby("cluster")["total_renewable_capacity"].mean()
    sorted_clusters = cluster_means.sort_values().index.tolist()
    label_map = {
        sorted_clusters[0]: "Low Resource / Low Infrastructure",
        sorted_clusters[1]: "High Potential (Underutilized)",
        sorted_clusters[2]: "Growing Renewable States",
        sorted_clusters[3]: "Renewable Leaders"
    }
    df2["cluster_label"] = df2["cluster"].map(label_map)
    return df2

def smape(y_true, y_pred):
    return 100 * np.mean(2 * np.abs(y_pred - y_true) / (np.abs(y_true) + np.abs(y_pred)))

def classify_status(row):
    r = row["self_sufficiency_ratio"]
    if r > 0.6: return "Surplus"
    elif r > 0.4: return "On Track"
    elif r > 0.2: return "At Risk"
    else: return "Critical"

def forecast_future(df, rf, features):
    future_years = [2025,2026,2027,2028,2029,2030]
    future_data = []
    for state in df["state"].unique():
        state_df = df[df["state"] == state].sort_values("year")
        last_row = state_df.iloc[-1].copy()
        for i, year in enumerate(future_years):
            new_row = last_row.copy()
            new_row["year"] = year
            new_row["population"] *= (1.01 ** (i+1))
            new_row["energy_consumption"] *= (1.03 ** (i+1))
            new_row["total_renewable_capacity"] *= (1.02 ** (i+1))
            new_row["rolling_avg_3yr"] = new_row["energy_consumption"]
            new_row["yoy_consumption_growth_pct"] = 3.0
            new_row["yoy_capacity_growth_pct"] = 2.0
            future_data.append(new_row)
    future_df = pd.DataFrame(future_data)
    future_df["predicted_peak_demand"] = rf.predict(future_df[features])
    future_df["future_supply_gap"] = future_df["predicted_peak_demand"] - future_df["total_renewable_capacity"]
    def future_status(gap):
        if gap < 0: return "Surplus"
        elif gap < 500: return "On Track"
        elif gap < 2000: return "At Risk"
        else: return "Critical"
    future_df["future_status"] = future_df["future_supply_gap"].apply(future_status)
    return future_df

STATUS_COLOR = {
    "Surplus": "#4dff91",
    "On Track": "#a8ff4d",
    "At Risk": "#ffb84d",
    "Critical": "#ff4d4d"
}

STATUS_CLASS = {
    "Surplus": "status-surplus",
    "On Track": "status-ontrack",
    "At Risk": "status-atrisk",
    "Critical": "status-critical"
}

# ─── SIDEBAR ─────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown('<div class="hero-title">⚡ GreenGrid</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Renewable Energy AI Dashboard</div>', unsafe_allow_html=True)
    st.markdown("---")

    uploaded = st.file_uploader("Upload enriched_data.xlsx", type=["xlsx"])

    if uploaded:
        st.success("✓ Data loaded")
    else:
        st.info("Upload your Excel data to begin")

    st.markdown("---")
    st.markdown('<p class="metric-label">Navigation</p>', unsafe_allow_html=True)
    page = st.radio("", [
        "🏠 Overview",
        "🤖 Model Performance",
        "🗺️ State Clustering",
        "🔮 Future Forecast",
        "🧪 Scenario Analysis",
        "🌱 Sustainability"
    ], label_visibility="collapsed")

# ─── MAIN CONTENT ─────────────────────────────────────────────────────────────

if not uploaded:
    st.markdown("""
    <div style="text-align:center; padding: 80px 40px;">
        <div style="font-size:72px">⚡</div>
        <div class="hero-title" style="font-size:40px">GreenGrid AI</div>
        <div class="hero-sub" style="margin-top:12px">India Renewable Energy Intelligence Platform</div>
        <div style="color:#3d7a52; margin-top:24px; font-family: 'Space Mono', monospace; font-size:13px">
            Upload <strong style="color:#4dff91">enriched_data.xlsx</strong> in the sidebar to unlock all insights
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

df = load_data(uploaded)
rf, lr, features, X_test, y_test, y_pred_rf, y_pred_lr, cv_scores, importance = train_models(df)
df_clust = run_clustering(df)
df["status"] = df.apply(classify_status, axis=1)

# ═══════════════════════════════════════════════════════════════════
# PAGE: OVERVIEW
# ═══════════════════════════════════════════════════════════════════
if page == "🏠 Overview":
    st.markdown('<div class="hero-title">Overview</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">India Renewable Energy — Dataset Snapshot</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-header">Key Statistics</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Total States", df["state"].nunique())
    with c2:
        st.metric("Years Covered", f"{int(df['year'].min())}–{int(df['year'].max())}")
    with c3:
        st.metric("Avg Renewable Cap (MW)", f"{df['total_renewable_capacity'].mean():,.0f}")
    with c4:
        st.metric("Avg Peak Demand (MW)", f"{df['peak_demand(mw)'].mean():,.0f}")

    st.markdown('<div class="section-header">Renewable Capacity Trend</div>', unsafe_allow_html=True)
    yearly = df.groupby("year")[["solar_capacity","wind_capacity","hydro_capacity"]].mean().reset_index()
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.stackplot(yearly["year"],
                 yearly["solar_capacity"], yearly["wind_capacity"], yearly["hydro_capacity"],
                 labels=["Solar","Wind","Hydro"],
                 colors=["#4dff91","#00d4aa","#00b4d8"], alpha=0.85)
    ax.set_xlabel("Year"); ax.set_ylabel("Avg Capacity (MW)")
    ax.legend(loc="upper left", framealpha=0.1)
    ax.grid(True, alpha=0.3)
    ax.set_title("Average Renewable Capacity Mix Over Years", color="#4dff91", fontsize=13)
    st.pyplot(fig)
    plt.close()

    st.markdown('<div class="section-header">Current State Classifications</div>', unsafe_allow_html=True)
    latest = df.sort_values("year").groupby("state").last().reset_index()
    status_counts = latest["status"].value_counts()

    col_a, col_b = st.columns([1, 2])
    with col_a:
        for status, count in status_counts.items():
            sc = STATUS_CLASS.get(status, "")
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">{status}</div>
                <div class="metric-value">{count}</div>
                <div class="metric-sub">states</div>
            </div>
            """, unsafe_allow_html=True)

    with col_b:
        fig2, ax2 = plt.subplots(figsize=(6,5))
        colors_pie = [STATUS_COLOR.get(s, "#aaa") for s in status_counts.index]
        wedges, texts, autotexts = ax2.pie(
            status_counts.values, labels=status_counts.index,
            colors=colors_pie, autopct='%1.0f%%',
            pctdistance=0.75, startangle=90,
            wedgeprops=dict(width=0.6, edgecolor='#080f0a', linewidth=2)
        )
        for t in texts: t.set_color('#a8e6b8')
        for a in autotexts: a.set_color('#080f0a'); a.set_fontweight('bold')
        ax2.set_title("State Energy Status Distribution", color="#4dff91")
        st.pyplot(fig2)
        plt.close()

    st.markdown('<div class="section-header">Top 10 Self-Sufficient States</div>', unsafe_allow_html=True)
    top10 = df.sort_values("self_sufficiency_ratio", ascending=False).drop_duplicates("state").head(10)
    fig3, ax3 = plt.subplots(figsize=(10, 4))
    bars = ax3.barh(top10["state"], top10["self_sufficiency_ratio"],
                    color=ACCENT, alpha=0.85, height=0.6)
    ax3.set_xlabel("Self-Sufficiency Ratio")
    ax3.invert_yaxis()
    ax3.grid(True, axis='x', alpha=0.3)
    ax3.set_title("Top 10 Self-Sufficient States", color="#4dff91")
    st.pyplot(fig3)
    plt.close()

# ═══════════════════════════════════════════════════════════════════
# PAGE: MODEL PERFORMANCE
# ═══════════════════════════════════════════════════════════════════
elif page == "🤖 Model Performance":
    st.markdown('<div class="hero-title">Model Performance</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Linear Regression vs Random Forest — Peak Demand Prediction</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-header">Test Set Metrics</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    metrics = [
        ("R² Score (RF)", f"{r2_score(y_test, y_pred_rf):.4f}"),
        ("MAE (RF)", f"{mean_absolute_error(y_test, y_pred_rf):,.1f} MW"),
        ("RMSE (RF)", f"{np.sqrt(mean_squared_error(y_test, y_pred_rf)):,.1f} MW"),
        ("SMAPE (RF)", f"{smape(y_test.values, y_pred_rf):.2f}%"),
    ]
    for col, (lbl, val) in zip([c1,c2,c3,c4], metrics):
        with col:
            st.metric(lbl, val)

    c5, c6, c7, c8 = st.columns(4)
    metrics2 = [
        ("R² Score (LR)", f"{r2_score(y_test, y_pred_lr):.4f}"),
        ("MAE (LR)", f"{mean_absolute_error(y_test, y_pred_lr):,.1f} MW"),
        ("RMSE (LR)", f"{np.sqrt(mean_squared_error(y_test, y_pred_lr)):,.1f} MW"),
        ("CV Mean R²", f"{cv_scores.mean():.4f}"),
    ]
    for col, (lbl, val) in zip([c5,c6,c7,c8], metrics2):
        with col:
            st.metric(lbl, val)

    st.markdown('<div class="section-header">Actual vs Predicted</div>', unsafe_allow_html=True)
    col_l, col_r = st.columns(2)
    with col_l:
        fig, ax = plt.subplots(figsize=(6,5))
        ax.scatter(y_test, y_pred_rf, alpha=0.6, color=ACCENT, s=40, label="RF")
        mn, mx = min(y_test.min(), y_pred_rf.min()), max(y_test.max(), y_pred_rf.max())
        ax.plot([mn,mx],[mn,mx],'--', color=ACCENT2, linewidth=1.5, label="Perfect fit")
        ax.set_xlabel("Actual Peak Demand (MW)")
        ax.set_ylabel("Predicted")
        ax.set_title("Random Forest", color=ACCENT)
        ax.legend(framealpha=0.1)
        ax.grid(True, alpha=0.3)
        st.pyplot(fig); plt.close()

    with col_r:
        fig, ax = plt.subplots(figsize=(6,5))
        ax.scatter(y_test, y_pred_lr, alpha=0.6, color=WARN, s=40, label="LR")
        ax.plot([mn,mx],[mn,mx],'--', color=ACCENT2, linewidth=1.5, label="Perfect fit")
        ax.set_xlabel("Actual Peak Demand (MW)")
        ax.set_ylabel("Predicted")
        ax.set_title("Linear Regression", color=WARN)
        ax.legend(framealpha=0.1)
        ax.grid(True, alpha=0.3)
        st.pyplot(fig); plt.close()

    st.markdown('<div class="section-header">Feature Importance (Random Forest)</div>', unsafe_allow_html=True)
    top_n = st.slider("Show top N features", 5, len(importance), 10)
    top_imp = importance.head(top_n)
    fig, ax = plt.subplots(figsize=(10, top_n * 0.5 + 1))
    colors_imp = [ACCENT if i == 0 else ACCENT2 if i < 3 else "#1e7a45" for i in range(len(top_imp))]
    ax.barh(top_imp.index[::-1], top_imp.values[::-1], color=colors_imp[::-1], height=0.6)
    ax.set_xlabel("Importance Score")
    ax.set_title(f"Top {top_n} Feature Importances", color=ACCENT)
    ax.grid(True, axis='x', alpha=0.3)
    st.pyplot(fig); plt.close()

    st.markdown('<div class="section-header">Cross-Validation R² Scores (5-Fold)</div>', unsafe_allow_html=True)
    fig, ax = plt.subplots(figsize=(8, 3))
    bars = ax.bar([f"Fold {i+1}" for i in range(len(cv_scores))], cv_scores,
                  color=[ACCENT if s == cv_scores.max() else "#1e7a45" for s in cv_scores], width=0.5)
    ax.axhline(cv_scores.mean(), color=ACCENT2, linestyle='--', linewidth=1.5, label=f"Mean: {cv_scores.mean():.4f}")
    ax.set_ylabel("R² Score"); ax.set_ylim(0, 1.05)
    ax.legend(framealpha=0.1)
    ax.set_title("Cross-Validation Results", color=ACCENT)
    ax.grid(True, axis='y', alpha=0.3)
    st.pyplot(fig); plt.close()

# ═══════════════════════════════════════════════════════════════════
# PAGE: STATE CLUSTERING
# ═══════════════════════════════════════════════════════════════════
elif page == "🗺️ State Clustering":
    st.markdown('<div class="hero-title">State Clustering</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">K-Means Clustering — 4 Energy Archetypes</div>', unsafe_allow_html=True)

    cluster_colors = {
        "Renewable Leaders": ACCENT,
        "Growing Renewable States": ACCENT2,
        "High Potential (Underutilized)": WARN,
        "Low Resource / Low Infrastructure": DANGER
    }

    st.markdown('<div class="section-header">Cluster Profiles</div>', unsafe_allow_html=True)
    cluster_summary = df_clust.groupby("cluster_label")[[
        "solar_irradiance","solar_capacity","wind_speed",
        "wind_capacity","total_renewable_capacity"
    ]].mean().round(2)

    cols = st.columns(4)
    for i, (label, row) in enumerate(cluster_summary.iterrows()):
        with cols[i % 4]:
            color = cluster_colors.get(label, ACCENT)
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label" style="color:{color}">Cluster</div>
                <div style="font-size:14px; font-weight:700; color:{color}; margin-bottom:8px">{label}</div>
                <div class="metric-sub">Solar Cap: {row['solar_capacity']:,.0f} MW</div>
                <div class="metric-sub">Wind Cap: {row['wind_capacity']:,.0f} MW</div>
                <div class="metric-sub">Total Renewable: {row['total_renewable_capacity']:,.0f} MW</div>
                <div class="metric-sub">Solar Irradiance: {row['solar_irradiance']:.1f}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown('<div class="section-header">States per Cluster</div>', unsafe_allow_html=True)
    state_clusters = df_clust.groupby("state")["cluster_label"].first().reset_index()
    state_clusters = state_clusters.sort_values("cluster_label")
    st.dataframe(
        state_clusters.rename(columns={"state":"State","cluster_label":"Cluster"}),
        use_container_width=True, hide_index=True
    )

    st.markdown('<div class="section-header">Cluster Comparison — Solar vs Wind</div>', unsafe_allow_html=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    for label, grp in df_clust.groupby("cluster_label"):
        color = cluster_colors.get(label, "#aaa")
        ax.scatter(grp["solar_capacity"], grp["wind_capacity"],
                   label=label, color=color, alpha=0.7, s=60)
    ax.set_xlabel("Solar Capacity (MW)")
    ax.set_ylabel("Wind Capacity (MW)")
    ax.set_title("Solar vs Wind Capacity by Cluster", color=ACCENT)
    ax.legend(framealpha=0.05, fontsize=9)
    ax.grid(True, alpha=0.3)
    st.pyplot(fig); plt.close()

# ═══════════════════════════════════════════════════════════════════
# PAGE: FUTURE FORECAST
# ═══════════════════════════════════════════════════════════════════
elif page == "🔮 Future Forecast":
    st.markdown('<div class="hero-title">Future Forecast</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">2025–2030 Demand & Supply Gap Projections</div>', unsafe_allow_html=True)

    future_df = forecast_future(df, rf, features)

    st.markdown('<div class="section-header">Select State</div>', unsafe_allow_html=True)
    selected_state = st.selectbox("State", sorted(future_df["state"].unique()))
    state_future = future_df[future_df["state"] == selected_state]

    c1, c2, c3 = st.columns(3)
    with c1:
        peak_2030 = state_future[state_future["year"]==2030]["predicted_peak_demand"].values
        st.metric("Predicted Peak 2030", f"{peak_2030[0]:,.0f} MW" if len(peak_2030) else "N/A")
    with c2:
        gap_2030 = state_future[state_future["year"]==2030]["future_supply_gap"].values
        st.metric("Supply Gap 2030", f"{gap_2030[0]:,.0f} MW" if len(gap_2030) else "N/A")
    with c3:
        status_2030 = state_future[state_future["year"]==2030]["future_status"].values
        st.metric("2030 Status", status_2030[0] if len(status_2030) else "N/A")

    st.markdown('<div class="section-header">Demand vs Capacity Trend</div>', unsafe_allow_html=True)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(state_future["year"], state_future["predicted_peak_demand"],
            color=DANGER, linewidth=2.5, marker='o', markersize=5, label="Predicted Peak Demand")
    ax.plot(state_future["year"], state_future["total_renewable_capacity"],
            color=ACCENT, linewidth=2.5, marker='s', markersize=5, label="Renewable Capacity")
    ax.fill_between(state_future["year"],
                    state_future["total_renewable_capacity"],
                    state_future["predicted_peak_demand"],
                    alpha=0.15, color=WARN, label="Supply Gap")
    ax.set_xlabel("Year"); ax.set_ylabel("MW")
    ax.legend(framealpha=0.1)
    ax.grid(True, alpha=0.3)
    ax.set_title(f"{selected_state} — 2025–2030 Forecast", color=ACCENT)
    st.pyplot(fig); plt.close()

    st.markdown('<div class="section-header">All States — 2030 Status</div>', unsafe_allow_html=True)
    status_2030_all = future_df[future_df["year"]==2030][["state","future_status","future_supply_gap","predicted_peak_demand"]]
    status_2030_all = status_2030_all.sort_values("future_supply_gap", ascending=False)
    st.dataframe(
        status_2030_all.rename(columns={
            "state":"State","future_status":"Status",
            "future_supply_gap":"Supply Gap (MW)","predicted_peak_demand":"Peak Demand (MW)"
        }).style.format({"Supply Gap (MW)":"{:,.0f}","Peak Demand (MW)":"{:,.0f)"}),
        use_container_width=True, hide_index=True
    )

# ═══════════════════════════════════════════════════════════════════
# PAGE: SCENARIO ANALYSIS
# ═══════════════════════════════════════════════════════════════════
elif page == "🧪 Scenario Analysis":
    st.markdown('<div class="hero-title">Scenario Analysis</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Simulate Policy Interventions on Supply Gap</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-header">Configure Scenario</div>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    with col1:
        rajasthan_solar_mult = st.slider("Rajasthan Solar Capacity ×", 1.0, 5.0, 2.0, 0.1)
    with col2:
        tn_wind_mult = st.slider("Tamil Nadu Wind Capacity ×", 1.0, 3.0, 1.2, 0.1)
    with col3:
        hydro_mult = st.slider("National Hydro Capacity ×", 0.5, 1.5, 0.8, 0.05)

    if st.button("▶ Run Scenario"):
        scenario = df.copy()
        scenario.loc[scenario["state"] == "Rajasthan", "solar_capacity"] *= rajasthan_solar_mult
        scenario.loc[scenario["state"] == "Tamil Nadu", "wind_capacity"] *= tn_wind_mult
        scenario["hydro_capacity"] *= hydro_mult
        scenario["total_renewable_capacity"] = (
            scenario["solar_capacity"] + scenario["wind_capacity"] + scenario["hydro_capacity"]
        )
        scenario["new_supply_gap"] = scenario["peak_demand(mw)"] - scenario["total_renewable_capacity"]

        comparison = df[["state","supply_gap"]].copy()
        comparison["new_gap"] = scenario["new_supply_gap"].values
        comparison["improvement"] = comparison["supply_gap"] - comparison["new_gap"]

        top_improvements = comparison.sort_values("improvement", ascending=False).head(10)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown('<div class="section-header">Top 10 Improved States</div>', unsafe_allow_html=True)
            fig, ax = plt.subplots(figsize=(7, 4))
            colors_bar = [ACCENT if v > 0 else DANGER for v in top_improvements["improvement"]]
            ax.barh(top_improvements["state"], top_improvements["improvement"],
                    color=colors_bar, height=0.6)
            ax.axvline(0, color="#aaa", linewidth=0.8)
            ax.set_xlabel("Gap Improvement (MW)")
            ax.set_title("Supply Gap Improvement", color=ACCENT)
            ax.invert_yaxis()
            ax.grid(True, axis='x', alpha=0.3)
            st.pyplot(fig); plt.close()

        with c2:
            st.markdown('<div class="section-header">Before vs After</div>', unsafe_allow_html=True)
            sample = comparison.head(15)
            fig, ax = plt.subplots(figsize=(7, 4))
            x = np.arange(len(sample))
            w = 0.35
            ax.bar(x - w/2, sample["supply_gap"], w, label="Before", color=DANGER, alpha=0.8)
            ax.bar(x + w/2, sample["new_gap"], w, label="After", color=ACCENT, alpha=0.8)
            ax.set_xticks(x)
            ax.set_xticklabels(sample["state"], rotation=45, ha='right', fontsize=8)
            ax.set_ylabel("Supply Gap (MW)")
            ax.legend(framealpha=0.1)
            ax.grid(True, axis='y', alpha=0.3)
            ax.set_title("Supply Gap: Before vs After Scenario", color=ACCENT)
            st.pyplot(fig); plt.close()

        def sc_status(gap):
            if gap < 0: return "Surplus"
            elif gap < 500: return "On Track"
            elif gap < 2000: return "At Risk"
            else: return "Critical"

        scenario["status"] = scenario["new_supply_gap"].apply(sc_status)
        sc_dist = scenario.drop_duplicates("state")["status"].value_counts()

        st.markdown('<div class="section-header">Scenario Status Distribution</div>', unsafe_allow_html=True)
        c3, c4 = st.columns([1,2])
        with c3:
            for s, cnt in sc_dist.items():
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">{s}</div>
                    <div class="metric-value">{cnt}</div>
                    <div class="metric-sub">states</div>
                </div>
                """, unsafe_allow_html=True)
        with c4:
            fig, ax = plt.subplots(figsize=(5,4))
            colors_sc = [STATUS_COLOR.get(s, "#aaa") for s in sc_dist.index]
            ax.pie(sc_dist.values, labels=sc_dist.index, colors=colors_sc,
                   autopct='%1.0f%%', startangle=90,
                   wedgeprops=dict(width=0.55, edgecolor='#080f0a', linewidth=2))
            ax.set_title("After Scenario", color=ACCENT)
            st.pyplot(fig); plt.close()
    else:
        st.info("👆 Adjust sliders and click **Run Scenario** to simulate policy changes.")

# ═══════════════════════════════════════════════════════════════════
# PAGE: SUSTAINABILITY
# ═══════════════════════════════════════════════════════════════════
elif page == "🌱 Sustainability":
    st.markdown('<div class="hero-title">Sustainability</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">CO₂ Avoided · Jobs Created · Solar Efficiency</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-header">Impact Summary</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Total CO₂ Avoided</div>
            <div class="metric-value">{df['co2_avoided'].sum():,.0f}</div>
            <div class="metric-sub">tonnes estimated</div>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Solar Jobs Created</div>
            <div class="metric-value">{int(df['solar_jobs'].sum()):,}</div>
            <div class="metric-sub">12 jobs / MW solar</div>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Wind Jobs Created</div>
            <div class="metric-value">{int(df['wind_jobs'].sum()):,}</div>
            <div class="metric-sub">5 jobs / MW wind</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="section-header">CO₂ Avoided by State</div>', unsafe_allow_html=True)
    co2_state = df.groupby("state")["co2_avoided"].sum().sort_values(ascending=False).head(15)
    fig, ax = plt.subplots(figsize=(10, 4))
    bar_colors = [ACCENT if i == 0 else ACCENT2 if i < 5 else "#1e7a45" for i in range(len(co2_state))]
    ax.bar(co2_state.index, co2_state.values, color=bar_colors, width=0.6)
    ax.set_ylabel("CO₂ Avoided (tonnes)")
    plt.xticks(rotation=45, ha='right')
    ax.set_title("Top 15 States — CO₂ Avoided", color=ACCENT)
    ax.grid(True, axis='y', alpha=0.3)
    st.pyplot(fig); plt.close()

    st.markdown('<div class="section-header">Top Solar Efficient States</div>', unsafe_allow_html=True)
    df_eff = df.copy()
    df_eff["solar_efficiency"] = df_eff["solar_capacity"] / df_eff["solar_irradiance"]
    top_solar = df_eff.sort_values("solar_efficiency", ascending=False).drop_duplicates("state").head(10)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.barh(top_solar["state"], top_solar["solar_efficiency"],
            color=ACCENT2, height=0.6)
    ax.set_xlabel("Solar Efficiency (MW per irradiance unit)")
    ax.invert_yaxis()
    ax.set_title("Top 10 Solar Efficient States", color=ACCENT)
    ax.grid(True, axis='x', alpha=0.3)
    st.pyplot(fig); plt.close()

    st.markdown('<div class="section-header">Supply Gap — Highest Risk States</div>', unsafe_allow_html=True)
    high_gap = df.sort_values("supply_gap", ascending=False).drop_duplicates("state").head(10)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(high_gap["state"], high_gap["supply_gap"], color=DANGER, width=0.6, alpha=0.85)
    plt.xticks(rotation=45, ha='right')
    ax.set_ylabel("Supply Gap (MW)")
    ax.set_title("Top 10 States with Highest Supply Gap", color=DANGER)
    ax.grid(True, axis='y', alpha=0.3)
    st.pyplot(fig); plt.close()