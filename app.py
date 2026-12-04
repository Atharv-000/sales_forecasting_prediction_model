import glob
import os
from datetime import datetime, timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# -----------------------------------------------------------------------------
# Page Config & Custom Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="RetailPulse AI · Sales & Traffic Forecasting",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1280px;
    }

    /* Hero Banner */
    .hero-card {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.14) 0%, rgba(15, 23, 42, 0.92) 55%, rgba(56, 189, 248, 0.12) 100%);
        border: 1px solid rgba(16, 185, 129, 0.28);
        border-radius: 16px;
        padding: 1.6rem 2rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.25);
    }
    .hero-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        background: rgba(16, 185, 129, 0.16);
        color: #34D399;
        border: 1px solid rgba(16, 185, 129, 0.35);
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        margin-bottom: 0.65rem;
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 800;
        color: #F8FAFC;
        margin: 0 0 0.35rem 0;
        letter-spacing: -0.02em;
    }
    .hero-subtitle {
        color: #94A3B8;
        font-size: 0.98rem;
        margin: 0;
        line-height: 1.5;
    }

    /* KPI Cards */
    .kpi-card {
        background: linear-gradient(180deg, rgba(30, 41, 59, 0.75) 0%, rgba(15, 23, 42, 0.9) 100%);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 14px;
        padding: 1.15rem 1.3rem;
        transition: transform 0.18s ease, border-color 0.18s ease;
    }
    .kpi-card:hover {
        transform: translateY(-2px);
        border-color: rgba(16, 185, 129, 0.45);
    }
    .kpi-label {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #94A3B8;
        margin-bottom: 0.35rem;
    }
    .kpi-value {
        font-size: 1.75rem;
        font-weight: 800;
        color: #F8FAFC;
        line-height: 1.15;
    }
    .kpi-delta {
        font-size: 0.8rem;
        font-weight: 500;
        margin-top: 0.35rem;
    }
    .delta-pos { color: #34D399; }
    .delta-neg { color: #F87171; }
    .delta-neu { color: #38BDF8; }

    /* Store Profile Pill */
    .store-pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin: 0.5rem 0 1rem 0;
    }
    .store-pill {
        background: rgba(30, 41, 59, 0.85);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 8px;
        padding: 0.35rem 0.75rem;
        font-size: 0.82rem;
        color: #CBD5E1;
    }
    .store-pill strong {
        color: #F8FAFC;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
        background: rgba(15, 23, 42, 0.6);
        padding: 0.35rem;
        border-radius: 12px;
        border: 1px solid rgba(148, 163, 184, 0.12);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 0.55rem 1.1rem;
        font-weight: 600;
        color: #94A3B8;
    }
    .stTabs [aria-selected="true"] {
        background: rgba(16, 185, 129, 0.16) !important;
        color: #34D399 !important;
    }

    /* Sidebar status */
    .status-box {
        background: rgba(16, 185, 129, 0.1);
        border: 1px solid rgba(16, 185, 129, 0.3);
        border-radius: 10px;
        padding: 0.75rem 0.9rem;
        font-size: 0.85rem;
        color: #D1FAE5;
        margin-bottom: 1rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)

STORE_META_COLS = [
    "StoreType",
    "Assortment",
    "CompetitionDistance",
    "CompetitionOpenSinceMonth",
    "CompetitionOpenSinceYear",
    "Promo2",
    "Promo2SinceWeek",
    "Promo2SinceYear",
    "PromoInterval",
]


# -----------------------------------------------------------------------------
# Cached Loaders & Feature Engineering
# -----------------------------------------------------------------------------
def discover_latest_rf_model(models_dir: Path, prefix: str = "rf_sales_customers"):
    exts = [".pkl", ".joblib", ".pickle", ".sav"]
    candidates = []
    for ex in exts:
        candidates += glob.glob(str(models_dir / f"{prefix}{ex}"))
        candidates += glob.glob(str(models_dir / f"{prefix}_*{ex}"))
    candidates = sorted(set(candidates), key=lambda p: os.path.getmtime(p))
    return Path(candidates[-1]) if candidates else None


@st.cache_resource(show_spinner="Loading forecasting pipeline...")
def load_rf_model(model_path_str: str):
    return joblib.load(model_path_str)


@st.cache_data(show_spinner=False)
def load_store_data():
    path = Path("store.csv")
    if path.exists():
        return pd.read_csv(path)
    return None


@st.cache_data(show_spinner=False)
def load_sample_test_data(limit: int = 500):
    path = Path("test.csv")
    if path.exists():
        return pd.read_csv(path).head(limit)
    return None


def prepare_data(df: pd.DataFrame, store_df: pd.DataFrame | None, preserve_cols: list[str] | None = None) -> pd.DataFrame:
    df = df.copy()
    if store_df is not None and "Store" in df.columns:
        preserve = set(preserve_cols or [])
        cols_to_drop = [c for c in STORE_META_COLS if c in df.columns and c not in preserve]
        if cols_to_drop:
            df = df.drop(columns=cols_to_drop)
        store_subset_cols = ["Store"] + [c for c in STORE_META_COLS if c not in preserve and c in store_df.columns]
        df = df.merge(store_df[store_subset_cols], on="Store", how="left")

    df["Date"] = pd.to_datetime(df["Date"])
    if "StateHoliday" not in df.columns:
        df["StateHoliday"] = "0"
    else:
        df["StateHoliday"] = df["StateHoliday"].fillna("0").astype(str)
    return df


def feature_engineering_for_ml(df: pd.DataFrame, max_dist: float = 0) -> pd.DataFrame:
    df = df.copy()
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Day"] = df["Date"].dt.day
    df["WeekDay"] = df["Date"].dt.weekday
    df["DayOfWeek"] = df["Date"].dt.dayofweek + 1
    df["WeekOfYear"] = df["Date"].dt.isocalendar().week.astype(int)
    df["IsWeekend"] = (df["WeekDay"] >= 5).astype(int)
    df["IsWeekday"] = 1 - df["IsWeekend"]

    df["Is_BOM"] = (df["Day"] <= 3).astype(int)
    df["Is_EOM"] = (df["Day"] >= df["Date"].dt.days_in_month - 2).astype(int)
    df["Is_MOM"] = ((df["Day"] > 3) & (df["Day"] < df["Date"].dt.days_in_month - 2)).astype(int)

    if "CompetitionDistance" in df.columns:
        df["CompetitionDistance"] = pd.to_numeric(df["CompetitionDistance"], errors="coerce").fillna(max_dist + 1)
    else:
        df["CompetitionDistance"] = max_dist + 1

    defaults = {
        "StoreType": "a",
        "Assortment": "a",
        "Promo": 0,
        "Promo2": 0,
        "Promo2SinceWeek": 0,
        "Promo2SinceYear": 0,
        "PromoInterval": "",
        "CompetitionOpenSinceMonth": 0,
        "CompetitionOpenSinceYear": 0,
        "SchoolHoliday": 0,
        "Open": 1,
        "StateHoliday": "0",
    }
    for col, val in defaults.items():
        if col not in df.columns:
            df[col] = val
        else:
            if isinstance(val, (int, float)):
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(val)
            else:
                df[col] = df[col].fillna(val).astype(str)

    return df


def align_features_for_model(X: pd.DataFrame, model) -> pd.DataFrame:
    if hasattr(model, "feature_names_in_"):
        expected = list(model.feature_names_in_)
        for feat in expected:
            if feat not in X.columns:
                if feat in ["StoreType", "Assortment", "PromoInterval"]:
                    X[feat] = "a" if feat != "PromoInterval" else ""
                elif feat == "StateHoliday":
                    X[feat] = "0"
                else:
                    X[feat] = 0
        X = X[expected]
    return X


def predict_rf(pipe, X: pd.DataFrame):
    X_aligned = align_features_for_model(X.copy(), pipe)
    preds = pipe.predict(X_aligned)
    if isinstance(preds, np.ndarray) and preds.ndim == 2 and preds.shape[1] >= 2:
        sales = np.maximum(0, preds[:, 0])
        customers = np.maximum(0, preds[:, 1])
    else:
        sales = np.maximum(0, np.ravel(preds))
        customers = np.zeros_like(sales)

    if "Open" in X_aligned.columns:
        closed_mask = X_aligned["Open"].values == 0
        sales = np.where(closed_mask, 0.0, sales)
        customers = np.where(closed_mask, 0.0, customers)
    return sales, customers


def render_kpi_card(label: str, value: str, delta: str = "", delta_class: str = "delta-neu"):
    delta_html = f'<div class="kpi-delta {delta_class}">{delta}</div>' if delta else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


# -----------------------------------------------------------------------------
# Load Data & Auto-Load Model
# -----------------------------------------------------------------------------
store_df = load_store_data()
max_comp_dist = (
    int(store_df["CompetitionDistance"].max(skipna=True))
    if store_df is not None and "CompetitionDistance" in store_df.columns
    else 1000
)

default_model_path = discover_latest_rf_model(MODELS_DIR)
active_model = None
active_model_name = "None"

if default_model_path is not None:
    active_model = load_rf_model(str(default_model_path))
    active_model_name = default_model_path.name

# -----------------------------------------------------------------------------
# Sidebar
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ Model Engine")
    if active_model is not None:
        st.markdown(
            f"""
            <div class="status-box">
                <strong>● Active Pipeline</strong><br/>
                RandomForest Multi-Output<br/>
                <span style="color:#94A3B8;font-size:0.78rem;">{active_model_name}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.error("No default `.pkl` model found in `./models`.")

    with st.expander("Upload custom model (.pkl / .joblib)", expanded=False):
        uploaded_model = st.file_uploader(
            "Replace active pipeline",
            type=["pkl", "joblib"],
            help="Upload a scikit-learn pipeline predicting [Sales, Customers].",
        )
        if uploaded_model is not None:
            save_to = MODELS_DIR / f"custom_{datetime.now().strftime('%Y%m%d%H%M%S')}_{uploaded_model.name}"
            with open(save_to, "wb") as f:
                f.write(uploaded_model.read())
            try:
                active_model = load_rf_model(str(save_to))
                active_model_name = save_to.name
                st.success(f"Loaded `{save_to.name}`")
            except Exception as exc:
                st.error(f"Failed to load model: {exc}")

    st.markdown("---")
    st.markdown("### 📊 Dataset Status")
    if store_df is not None:
        st.caption(f"Store metadata loaded: **{len(store_df):,}** stores")
    else:
        st.caption("No `store.csv` found; using defaults.")

    sample_exists = Path("test.csv").exists()
    if sample_exists:
        st.caption("Sample test dataset: **Available (`test.csv`)**")

    st.markdown("---")
    st.caption("Built with Scikit-Learn, Plotly & Streamlit")

# -----------------------------------------------------------------------------
# Hero Header
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-badge">● Live ML Forecasting Engine</div>
        <h1 class="hero-title">RetailPulse AI · Sales &amp; Customer Forecaster</h1>
        <p class="hero-subtitle">
            Multi-output Random Forest time-series forecasting with store metadata enrichment,
            promotion uplift simulation, and interactive horizon analytics.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

if active_model is None:
    st.warning("Please upload a trained `.pkl` or `.joblib` model in the sidebar to begin forecasting.")
    st.stop()

# -----------------------------------------------------------------------------
# Main Tabs
# -----------------------------------------------------------------------------
tab_single, tab_batch, tab_insights = st.tabs(
    ["🎯 Single Store & Horizon", "📂 Batch CSV Forecast", "🧠 Model & Store Insights"]
)

# =============================================================================
# TAB 1: Single Store & Multi-Day Horizon Forecast
# =============================================================================
with tab_single:
    col_ctrl, col_viz = st.columns([1, 2.1], gap="large")

    with col_ctrl:
        st.markdown("#### Store & Scenario Controls")
        max_store_id = int(store_df["Store"].max()) if store_df is not None else 1115
        store_id = st.number_input("Store ID", min_value=1, max_value=max_store_id, value=1, step=1)

        store_info = None
        if store_df is not None:
            match = store_df[store_df["Store"] == store_id]
            if not match.empty:
                store_info = match.iloc[0]

        default_dist = (
            float(store_info["CompetitionDistance"])
            if store_info is not None and pd.notna(store_info["CompetitionDistance"])
            else 1000.0
        )

        date_input = st.date_input("Forecast Start Date", value=datetime(2015, 9, 17).date())
        horizon_days = st.select_slider("Forecast Horizon (days)", options=[7, 14, 21, 30], value=14)

        c1, c2 = st.columns(2)
        with c1:
            open_flag = st.selectbox("Store Open", options=[1, 0], format_func=lambda x: "Open (1)" if x == 1 else "Closed (0)")
            school_holiday = st.selectbox("School Holiday", options=[0, 1], format_func=lambda x: "Yes (1)" if x == 1 else "No (0)")
        with c2:
            promo = st.selectbox("Active Promo", options=[1, 0], format_func=lambda x: "Promo On (1)" if x == 1 else "No Promo (0)")
            state_holiday = st.selectbox(
                "State Holiday",
                options=["0", "a", "b", "c"],
                format_func=lambda x: {"0": "None (0)", "a": "Public (a)", "b": "Easter (b)", "c": "Christmas (c)"}[x],
            )

        comp_dist = st.number_input(
            "Competition Distance (m)",
            min_value=0.0,
            value=default_dist,
            step=50.0,
            help="Auto-populated from store.csv; adjust to simulate new competitor entry.",
        )

    # Build single-day + promo-counterfactual + multi-day horizon DataFrame
    with col_viz:
        if store_info is not None:
            st.markdown(
                f"""
                <div class="store-pill-row">
                    <div class="store-pill">Store <strong>#{store_id}</strong></div>
                    <div class="store-pill">Type: <strong>{store_info.get('StoreType', 'a').upper()}</strong></div>
                    <div class="store-pill">Assortment: <strong>{store_info.get('Assortment', 'a').upper()}</strong></div>
                    <div class="store-pill">Promo2: <strong>{'Active' if store_info.get('Promo2', 0) == 1 else 'Inactive'}</strong></div>
                    <div class="store-pill">Competitor: <strong>{int(comp_dist):,} m</strong></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Predict target date (selected promo) and counterfactual (opposite promo)
        base_row = {
            "Store": store_id,
            "Date": pd.to_datetime(date_input),
            "Open": open_flag,
            "Promo": promo,
            "SchoolHoliday": school_holiday,
            "StateHoliday": state_holiday,
            "CompetitionDistance": comp_dist,
        }
        promo_on_row = {**base_row, "Promo": 1}
        promo_off_row = {**base_row, "Promo": 0}

        df_eval = pd.DataFrame([base_row, promo_on_row, promo_off_row])
        df_eval_prep = prepare_data(df_eval, store_df, preserve_cols=["CompetitionDistance", "StateHoliday"])
        X_eval = feature_engineering_for_ml(df_eval_prep, max_dist=max_comp_dist)
        X_eval_model = X_eval.drop(columns=[c for c in ["Date"] if c in X_eval.columns])
        eval_sales, eval_cust = predict_rf(active_model, X_eval_model)

        pred_sales = eval_sales[0]
        pred_cust = eval_cust[0]
        avg_basket = (pred_sales / pred_cust) if pred_cust > 0 else 0.0
        promo_lift = eval_sales[1] - eval_sales[2]
        promo_lift_pct = ((promo_lift / eval_sales[2]) * 100) if eval_sales[2] > 0 else 0.0

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi_card(
                "Predicted Sales",
                f"${pred_sales:,.0f}",
                "Store closed" if open_flag == 0 else f"Date: {date_input}",
                "delta-neg" if open_flag == 0 else "delta-pos",
            )
        with k2:
            render_kpi_card(
                "Expected Customers",
                f"{pred_cust:,.0f}",
                "Daily foot traffic",
                "delta-neu",
            )
        with k3:
            render_kpi_card(
                "Avg Spend / Visit",
                f"${avg_basket:,.2f}",
                "Basket efficiency",
                "delta-neu",
            )
        with k4:
            render_kpi_card(
                "Promo Uplift",
                f"+${promo_lift:,.0f}" if promo_lift >= 0 else f"-${abs(promo_lift):,.0f}",
                f"{promo_lift_pct:+.1f}% with Promo=1",
                "delta-pos" if promo_lift >= 0 else "delta-neg",
            )

        # Multi-day horizon projection
        horizon_dates = [pd.to_datetime(date_input) + timedelta(days=i) for i in range(horizon_days)]
        horizon_rows = []
        for dt in horizon_dates:
            is_sunday = dt.weekday() == 6
            horizon_rows.append(
                {
                    "Store": store_id,
                    "Date": dt,
                    "Open": 0 if (is_sunday and open_flag == 1) else open_flag,
                    "Promo": promo,
                    "SchoolHoliday": school_holiday,
                    "StateHoliday": state_holiday,
                    "CompetitionDistance": comp_dist,
                }
            )
        df_h = pd.DataFrame(horizon_rows)
        df_h_prep = prepare_data(df_h, store_df, preserve_cols=["CompetitionDistance", "StateHoliday"])
        X_h = feature_engineering_for_ml(df_h_prep, max_dist=max_comp_dist)
        X_h_model = X_h.drop(columns=[c for c in ["Date"] if c in X_h.columns])
        h_sales, h_cust = predict_rf(active_model, X_h_model)

        df_h_prep["Predicted Sales"] = np.round(h_sales).astype(int)
        df_h_prep["Predicted Customers"] = np.round(h_cust).astype(int)

        fig_h = make_subplots(specs=[[{"secondary_y": True}]])
        fig_h.add_trace(
            go.Scatter(
                x=df_h_prep["Date"],
                y=df_h_prep["Predicted Sales"],
                name="Forecasted Sales ($)",
                mode="lines+markers",
                line=dict(color="#10B981", width=3),
                fill="tozeroy",
                fillcolor="rgba(16, 185, 129, 0.14)",
            ),
            secondary_y=False,
        )
        fig_h.add_trace(
            go.Scatter(
                x=df_h_prep["Date"],
                y=df_h_prep["Predicted Customers"],
                name="Expected Customers",
                mode="lines+markers",
                line=dict(color="#38BDF8", width=2.5, dash="dot"),
            ),
            secondary_y=True,
        )
        fig_h.update_layout(
            title=f"{horizon_days}-Day Projection for Store #{store_id} (Sundays closed)",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15, 23, 42, 0.45)",
            hovermode="x unified",
            height=360,
            margin=dict(l=10, r=10, t=45, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        fig_h.update_yaxes(title_text="Sales ($)", secondary_y=False, gridcolor="rgba(148,163,184,0.1)")
        fig_h.update_yaxes(title_text="Customers", secondary_y=True, showgrid=False)
        st.plotly_chart(fig_h, use_container_width=True)

# =============================================================================
# TAB 2: Batch CSV & Sample Forecast
# =============================================================================
with tab_batch:
    st.markdown("#### Batch Prediction & Portfolio Analytics")
    b_col1, b_col2 = st.columns([2, 1])
    with b_col1:
        uploaded_csv = st.file_uploader(
            "Upload CSV with `Date` and `Store` columns (Rossmann test format)",
            type=["csv"],
        )
    with b_col2:
        st.markdown("<div style='height: 1.7rem;'></div>", unsafe_allow_html=True)
        use_sample = st.button("⚡ Load Sample (`test.csv` · 500 rows)", use_container_width=True)

    if use_sample:
        st.session_state["batch_df"] = load_sample_test_data(500)
        st.session_state["batch_source"] = "Built-in test.csv (500 rows)"
    elif uploaded_csv is not None:
        st.session_state["batch_df"] = pd.read_csv(uploaded_csv)
        st.session_state["batch_source"] = uploaded_csv.name

    df_in = st.session_state.get("batch_df")
    if df_in is not None:
        if "Date" not in df_in.columns:
            st.error("Uploaded CSV must contain a `Date` column.")
        else:
            with st.spinner("Running batch inference..."):
                dfp = prepare_data(df_in, store_df)
                X_b = feature_engineering_for_ml(dfp, max_dist=max_comp_dist)
                X_b_model = X_b.drop(columns=[c for c in ["Date", "Id"] if c in X_b.columns])
                b_sales, b_cust = predict_rf(active_model, X_b_model)

                out = dfp.copy()
                out["Predicted_Sales"] = np.round(b_sales).astype(int)
                out["Predicted_Customers"] = np.round(b_cust).astype(int)

            total_sales = out["Predicted_Sales"].sum()
            total_cust = out["Predicted_Customers"].sum()
            avg_sales = out.loc[out["Predicted_Sales"] > 0, "Predicted_Sales"].mean()
            avg_sales = 0 if pd.isna(avg_sales) else avg_sales

            bk1, bk2, bk3, bk4 = st.columns(4)
            with bk1:
                render_kpi_card("Total Forecasted Sales", f"${total_sales:,.0f}", st.session_state.get("batch_source", ""))
            with bk2:
                render_kpi_card("Total Expected Customers", f"{total_cust:,.0f}", f"{len(out):,} store-day records")
            with bk3:
                render_kpi_card("Avg Open-Day Sales", f"${avg_sales:,.0f}", "Per store per day")
            with bk4:
                promo_avg = out.loc[out.get("Promo", 0) == 1, "Predicted_Sales"].mean() if "Promo" in out.columns else 0
                nopromo_avg = out.loc[out.get("Promo", 0) == 0, "Predicted_Sales"].mean() if "Promo" in out.columns else 0
                uplift = ((promo_avg - nopromo_avg) / nopromo_avg * 100) if nopromo_avg and not pd.isna(promo_avg) else 0
                render_kpi_card("Batch Promo Uplift", f"{uplift:+.1f}%", "Promo vs non-promo", "delta-pos" if uplift >= 0 else "delta-neg")

            st.markdown("<div style='height:0.75rem'></div>", unsafe_allow_html=True)
            ch1, ch2 = st.columns(2)
            with ch1:
                daily = out.groupby("Date", as_index=False)[["Predicted_Sales", "Predicted_Customers"]].sum()
                fig_daily = px.area(
                    daily,
                    x="Date",
                    y="Predicted_Sales",
                    title="Aggregate Daily Forecasted Sales",
                    template="plotly_dark",
                    color_discrete_sequence=["#10B981"],
                )
                fig_daily.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(15, 23, 42, 0.45)",
                    height=330,
                    margin=dict(l=10, r=10, t=40, b=10),
                )
                st.plotly_chart(fig_daily, use_container_width=True)

            with ch2:
                if "StoreType" in out.columns and "Promo" in out.columns:
                    grouped = (
                        out.groupby(["StoreType", "Promo"], as_index=False)["Predicted_Sales"]
                        .mean()
                        .assign(Promo=lambda d: d["Promo"].map({0: "No Promo", 1: "Promo Active"}))
                    )
                    fig_grp = px.bar(
                        grouped,
                        x="StoreType",
                        y="Predicted_Sales",
                        color="Promo",
                        barmode="group",
                        title="Avg Sales by Store Type & Promo",
                        template="plotly_dark",
                        color_discrete_map={"No Promo": "#475569", "Promo Active": "#38BDF8"},
                    )
                    fig_grp.update_layout(
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(15, 23, 42, 0.45)",
                        height=330,
                        margin=dict(l=10, r=10, t=40, b=10),
                    )
                    st.plotly_chart(fig_grp, use_container_width=True)

            st.markdown("##### Predictions Preview")
            st.dataframe(out.head(100), use_container_width=True, height=300)
            st.download_button(
                "⬇️ Download Full Predictions CSV",
                data=out.to_csv(index=False).encode("utf-8"),
                file_name="sales_forecast_predictions.csv",
                mime="text/csv",
                type="primary",
            )
    else:
        st.info("Upload a CSV file above or click **Load Sample (`test.csv` · 500 rows)** to preview batch forecasting and charts.")

# =============================================================================
# TAB 3: Model & Store Insights
# =============================================================================
with tab_insights:
    st.markdown("#### Feature Importance & Store Portfolio")
    i1, i2 = st.columns([1.2, 1], gap="large")

    with i1:
        try:
            pre = active_model.named_steps["preprocessor"]
            reg = active_model.named_steps["regressor"]
            feat_names = [
                n.replace("scaler__", "").replace("onehot__", "").replace("passthrough__", "")
                for n in pre.get_feature_names_out()
            ]
            imp_df = pd.DataFrame(
                {
                    "Feature": feat_names,
                    "Sales Importance": reg.estimators_[0].feature_importances_,
                    "Customers Importance": reg.estimators_[1].feature_importances_,
                }
            )
            imp_df = imp_df.sort_values("Sales Importance", ascending=True).tail(15)

            fig_imp = go.Figure()
            fig_imp.add_trace(
                go.Bar(
                    y=imp_df["Feature"],
                    x=imp_df["Sales Importance"],
                    name="Sales",
                    orientation="h",
                    marker_color="#10B981",
                )
            )
            fig_imp.add_trace(
                go.Bar(
                    y=imp_df["Feature"],
                    x=imp_df["Customers Importance"],
                    name="Customers",
                    orientation="h",
                    marker_color="#38BDF8",
                )
            )
            fig_imp.update_layout(
                title="Top 15 Feature Importances (Sales vs Customers)",
                barmode="group",
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(15, 23, 42, 0.45)",
                height=460,
                margin=dict(l=10, r=10, t=45, b=10),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_imp, use_container_width=True)
        except Exception as exc:
            st.info(f"Feature importance breakdown unavailable for this custom model ({exc}).")

    with i2:
        if store_df is not None:
            type_counts = store_df["StoreType"].value_counts().reset_index()
            type_counts.columns = ["StoreType", "Count"]
            fig_pie = px.pie(
                type_counts,
                names="StoreType",
                values="Count",
                hole=0.55,
                title="Store Network Breakdown by Type",
                template="plotly_dark",
                color_discrete_sequence=["#10B981", "#38BDF8", "#818CF8", "#F59E0B"],
            )
            fig_pie.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                height=280,
                margin=dict(l=10, r=10, t=45, b=10),
            )
            st.plotly_chart(fig_pie, use_container_width=True)

            st.markdown("##### Model Architecture Summary")
            st.markdown(
                """
                - **Estimator**: Multi-Output `RandomForestRegressor` (`n_estimators=50`, `max_depth=15`)
                - **Targets**: Simultaneous `Sales` ($) & `Customers` (count)
                - **Preprocessing**: `StandardScaler` on competition/promo tenure + `OneHotEncoder` on store/holiday categories
                - **Calendar Signals**: Day-of-week, Beginning/Middle/End of month (`Is_BOM`, `Is_MOM`, `Is_EOM`), weekend flags
                """
            )
