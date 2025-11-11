# Full Streamlit app with RF vs LSTM toggle
import streamlit as st
from pathlib import Path
import os, glob, joblib
import pandas as pd
import numpy as np
from datetime import datetime
st.set_page_config(page_title="Sales & Customers Predictor", layout="centered")
st.title("Sales & Customers Prediction App (RF & LSTM)")
from pathlib import Path
def discover_model(models_dir: Path, prefix="rf_sales_customers"):
    models_dir.mkdir(parents=True, exist_ok=True)
    exts = [".pkl", ".joblib", ".pickle", ".sav"]
    cand = []
    for ex in exts:
        cand += glob.glob(str(models_dir / f"{prefix}{ex}"))
        cand += glob.glob(str(models_dir / f"{prefix}_*{ex}"))
    cand += [str(p) for p in models_dir.iterdir() if "lstm" in p.name.lower() and p.is_file()]
    cand = sorted(set(cand), key=lambda p: os.path.getmtime(p)) if cand else []
    return Path(cand[-1]) if cand else None
models_dir = Path("models"); models_dir.mkdir(exist_ok=True)
st.sidebar.header("Model selection and upload")
model_type = st.sidebar.selectbox("Model type", ("RandomForest (sklearn pipeline)", "LSTM (Keras .h5)"))
auto_load = st.sidebar.button("Auto-load model from ./models")
model = None; model_path = None
if auto_load:
    if model_type.startswith("RandomForest"):
        model_path = discover_model(models_dir, prefix="rf_sales_customers")
        if model_path:
            model = joblib.load(model_path); st.sidebar.success(f"Loaded RF model: {model_path.name}")
    else:
        lstm_cand = [p for p in models_dir.iterdir() if p.suffix in (".h5", ".hdf5") and "lstm" in p.name.lower()]
        if lstm_cand:
            import tensorflow as tf
            model_path = lstm_cand[-1]; model = tf.keras.models.load_model(str(model_path)); st.sidebar.success(f"Loaded LSTM model: {model_path.name}")
if model is None:
    uploaded = st.sidebar.file_uploader("Upload model (.pkl for RF, .h5 for LSTM)", type=["pkl","joblib","h5","hdf5"])
    if uploaded:
        save_to = models_dir / f"uploaded_{datetime.now().strftime('%Y%m%d%H%M%S')}_{uploaded.name}"
        with open(save_to, "wb") as f: f.write(uploaded.read())
        st.sidebar.success(f"Saved uploaded model to {save_to.name}")
        try:
            if save_to.suffix in (".pkl", ".joblib"): model = joblib.load(save_to); model_path = save_to
            elif save_to.suffix in (".h5", ".hdf5"): import tensorflow as tf; model = tf.keras.models.load_model(str(save_to)); model_path = save_to
        except Exception as e: st.sidebar.error(f"Failed to load model: {e}")
st.sidebar.write("Model path: " + (str(model_path) if model_path else "No model"))
mode = st.radio("Input mode", ("Manual single prediction", "Upload CSV for batch prediction"))
store_df = None
if Path("store.csv").exists(): store_df = pd.read_csv("store.csv")
def prepare_data(df, store_df):
    df = df.copy()
    if store_df is not None and 'Store' in df.columns: df = df.merge(store_df, on='Store', how='left')
    df['Date'] = pd.to_datetime(df['Date']); df['StateHoliday'] = df.get('StateHoliday', 'o')
    return df
def feature_engineering_for_ml(df, max_dist=0):
    df = df.copy()
    # Date features
    df['Year'] = df['Date'].dt.year
    df['Month'] = df['Date'].dt.month
    df['Day'] = df['Date'].dt.day
    df['WeekDay'] = df['Date'].dt.weekday  # 0=Monday, 6=Sunday
    df['DayOfWeek'] = df['Date'].dt.dayofweek + 1  # 1=Monday, 7=Sunday (model expects 1-7)
    df['WeekOfYear'] = df['Date'].dt.isocalendar().week
    df['IsWeekend'] = df['WeekDay'].apply(lambda x: 1 if x>=5 else 0)
    df['IsWeekday'] = 1 - df['IsWeekend']  # Opposite of IsWeekend
    
    # Month position flags
    df['Is_BOM'] = (df['Day'] <= 3).astype(int)  # Beginning of month (days 1-3)
    df['Is_EOM'] = (df['Day'] >= df['Date'].dt.days_in_month - 2).astype(int)  # End of month (last 2 days)
    df['Is_MOM'] = ((df['Day'] > 3) & (df['Day'] < df['Date'].dt.days_in_month - 2)).astype(int)  # Middle of month
    
    # CompetitionDistance handling
    if 'CompetitionDistance' in df.columns:
        df['CompetitionDistance'] = df['CompetitionDistance'].fillna(max_dist+1)
    else:
        df['CompetitionDistance'] = max_dist+1
    
    # Fill missing store-related columns with defaults if not present after merge
    store_cols_defaults = {
        'StoreType': 'a',
        'Assortment': 'a',
        'Promo2': 0,
        'Promo2SinceWeek': 0,
        'Promo2SinceYear': 0,
        'PromoInterval': '',
        'CompetitionOpenSinceMonth': 0,
        'CompetitionOpenSinceYear': 0,
        'SchoolHoliday': 0
    }
    for col, default_val in store_cols_defaults.items():
        if col not in df.columns:
            df[col] = default_val
    
    # Ensure Open and StateHoliday exist
    if 'Open' not in df.columns:
        df['Open'] = 1
    if 'StateHoliday' not in df.columns:
        df['StateHoliday'] = 'o'
    
    return df
def align_features_for_model(X, model):
    """Align input DataFrame columns with model's expected features"""
    if hasattr(model, 'feature_names_in_'):
        expected_features = model.feature_names_in_
        # Add missing columns with default values
        for feat in expected_features:
            if feat not in X.columns:
                if feat in ['StoreType', 'Assortment', 'PromoInterval', 'StateHoliday']:
                    X[feat] = 'a' if feat != 'StateHoliday' else 'o'
                elif feat in ['Promo2', 'SchoolHoliday', 'IsWeekend', 'IsWeekday', 'Is_BOM', 'Is_MOM', 'Is_EOM']:
                    X[feat] = 0
                elif feat in ['CompetitionOpenSinceMonth', 'CompetitionOpenSinceYear', 'Promo2SinceWeek', 'Promo2SinceYear']:
                    X[feat] = 0
                else:
                    X[feat] = 0
        # Reorder columns to match model's expected order
        X = X[expected_features]
    return X

def predict_rf(pipe, X):
    # Align features before prediction
    X = align_features_for_model(X, pipe)
    preds = pipe.predict(X)
    if isinstance(preds, np.ndarray) and preds.ndim == 2 and preds.shape[1] >= 2:
        sales = preds[:,0]; customers = preds[:,1]
    else:
        sales = np.ravel(preds); customers = np.zeros_like(sales)
    return sales, customers
if mode == "Manual single prediction":
    st.subheader("Manual single prediction")
    with st.form("manual"):
        store_id = st.number_input("Store", min_value=1, value=1)
        date_input = st.date_input("Date")
        open_flag = st.selectbox("Open", [1,0])
        promo = st.selectbox("Promo", [0,1])
        comp_dist = st.number_input("CompetitionDistance", value=1000.0)
        submitted = st.form_submit_button("Predict")
    if submitted:
        row = pd.DataFrame([{"Store":store_id,"Date":pd.to_datetime(date_input),"Open":open_flag,"Promo":promo,"CompetitionDistance":comp_dist}])
        dfp = prepare_data(row, store_df)
        X = feature_engineering_for_ml(dfp, max_dist=1000)
        X_model = X.drop(columns=[c for c in ['Date'] if c in X.columns])
        if model is None: st.error("No model loaded.")
        else:
            if model_type.startswith("RandomForest"): sales, customers = predict_rf(model, X_model)
            else: sales = np.array([0]); customers = np.array([0])
            st.success(f"Predicted Sales: {int(sales[0])}, Customers: {int(customers[0])}")
else:
    st.subheader("Batch prediction (upload CSV)")
    uploaded = st.file_uploader("Upload test CSV", type=["csv"])
    if uploaded:
        df_in = pd.read_csv(uploaded)
        if 'Date' not in df_in.columns: st.error("CSV must contain 'Date' column")
        else:
            dfp = prepare_data(df_in, store_df)
            max_dist = int(store_df['CompetitionDistance'].max(skipna=True)) if store_df is not None and 'CompetitionDistance' in store_df.columns else 0
            X = feature_engineering_for_ml(dfp, max_dist=max_dist)
            X_model = X.drop(columns=[c for c in ['Date','Id'] if c in X.columns])
            if model is None: st.error("No model loaded - upload or auto-load one.")
            else:
                if model_type.startswith("RandomForest"):
                    sales, customers = predict_rf(model, X_model)
                    out = dfp.copy(); out['Sales'] = np.round(sales).astype(int); out['Customers'] = np.round(customers).astype(int)
                else:
                    out = dfp.copy(); out['Sales'] = 0; out['Customers'] = 0
                st.dataframe(out.head(20))
                st.download_button("Download predictions CSV", data=out.to_csv(index=False).encode(), file_name="predictions.csv", mime="text/csv")
