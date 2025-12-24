import os
import io
import time
import pandas as pd
import numpy as np
import streamlit as st
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


st.set_page_config(page_title="SeismoVision - Earthquake Prediction", layout="wide")


# -------------------------------
# Utilities
# -------------------------------
RANDOM_STATE = 42


@st.cache_data(show_spinner=False)
def load_dataset(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    return df


def get_feature_target(df: pd.DataFrame, target: str = "Magnitude"):
    features = [c for c in df.columns if c != target]
    X = df[features]
    y = df[target]
    return X, y, features


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray):
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    # Compute RMSE in a version-compatible way without relying on the 'squared' kwarg
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    return r2, mae, rmse


def train_models(X_train, y_train):
    models = {
        "Linear": LinearRegression(),
        "DecisionTree": DecisionTreeRegressor(random_state=RANDOM_STATE),
        "RandomForest": RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE),
        "SVR": SVR(kernel="rbf"),
    }
    fitted = {name: model.fit(X_train, y_train) for name, model in models.items()}
    return fitted


def train_pipelines():
    pipelines = {
        "Linear": Pipeline([("scaler", StandardScaler()), ("regressor", LinearRegression())]),
        "DecisionTree": Pipeline([("scaler", StandardScaler()), ("regressor", DecisionTreeRegressor(random_state=RANDOM_STATE))]),
        "RandomForest": Pipeline([("scaler", StandardScaler()), ("regressor", RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE))]),
        "SVR": Pipeline([("scaler", StandardScaler()), ("regressor", SVR(kernel="rbf"))]),
    }
    return pipelines


def plot_metric_bars(r2_scores, mae_scores, rmse_scores, title_suffix: str):
    models = list(r2_scores.keys())
    x = np.arange(len(models))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width, [r2_scores[m] for m in models], width, label="R²")
    ax.bar(x, [mae_scores[m] for m in models], width, label="MAE")
    ax.bar(x + width, [rmse_scores[m] for m in models], width, label="RMSE")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_xlabel("Models")
    ax.set_ylabel("Score")
    ax.set_title(f"Model Comparison {title_suffix}")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    st.pyplot(fig)


def render_header(base_dir: str):
    col1, col2 = st.columns([1, 2])
    with col1:
        img_path = os.path.join(base_dir, "Earthquake.pic.jpg")
        if os.path.exists(img_path):
            st.image(img_path, use_column_width=True)
    with col2:
        st.title("🛰️ SeismoVision: Earthquake Prediction")
        st.markdown(
            "Predict earthquake Magnitude using classic ML regressors."
        )
        st.caption("Tabs: Explore | Train | Compare | Predict")


def render_sidebar(dataset_default_path: str):
    st.sidebar.header("Settings")
    data_source = st.sidebar.radio("Data source", ["Use bundled dataset", "Upload CSV"], index=0)

    if data_source == "Upload CSV":
        uploaded = st.sidebar.file_uploader("Upload CSV with the expected columns", type=["csv"])
        data_path = uploaded if uploaded is not None else dataset_default_path
        if uploaded is None:
            st.sidebar.info("Using bundled dataset until a file is uploaded.")
    else:
        data_path = dataset_default_path

    st.sidebar.divider()
    st.sidebar.subheader("Train/Test Split")
    test_size = st.sidebar.slider("Test size", min_value=0.1, max_value=0.4, value=0.2, step=0.05)
    random_state = st.sidebar.number_input("Random state", value=RANDOM_STATE, step=1)

    st.sidebar.subheader("Model & Hyperparameters")
    model_choice = st.sidebar.selectbox("Model", ["Linear", "DecisionTree", "RandomForest", "SVR"], index=2)

    # Hyperparameters per model
    params = {}
    if model_choice == "DecisionTree":
        params["max_depth"] = st.sidebar.slider("max_depth", 1, 50, 10)
        params["min_samples_split"] = st.sidebar.slider("min_samples_split", 2, 20, 2)
    elif model_choice == "RandomForest":
        params["n_estimators"] = st.sidebar.slider("n_estimators", 50, 500, 200, step=50)
        params["max_depth"] = st.sidebar.slider("max_depth", 1, 50, 15)
        params["min_samples_split"] = st.sidebar.slider("min_samples_split", 2, 20, 2)
    elif model_choice == "SVR":
        params["C"] = st.sidebar.number_input("C", value=1.0, step=0.5)
        params["epsilon"] = st.sidebar.number_input("epsilon", value=0.1, step=0.1)
        params["kernel"] = st.sidebar.selectbox("kernel", ["rbf", "linear", "poly"], index=0)

    st.sidebar.divider()
    train_button = st.sidebar.button("Train Selected Model")

    return data_path, test_size, random_state, model_choice, params, train_button


def validate_columns(df: pd.DataFrame) -> bool:
    expected_cols = [
        "Latitude",
        "Longitude",
        "Depth_km",
        "Significance_Index",
        "Azimuthal_Gap",
        "RMS_Amplitude",
        "Num_Stations",
        "Min_Distance",
        "Tsunami_Flag",
        "Magnitude",
        "year",
        "month",
        "day",
        "hour",
    ]
    missing = [c for c in expected_cols if c not in df.columns]
    if missing:
        st.error(f"Dataset is missing required columns: {missing}")
        return False
    return True


def main():
    base_dir = os.path.dirname(__file__)
    default_csv = os.path.join(base_dir, "Earthquake_data.csv")

    data_path, test_size, random_state, model_choice, params, train_button = render_sidebar(default_csv)
    render_header(base_dir)

    # Load dataset
    if isinstance(data_path, str):
        if not os.path.exists(data_path):
            st.error("Bundled dataset not found. Please upload a CSV from the sidebar.")
            st.stop()
        df = load_dataset(data_path)
    else:
        df = pd.read_csv(data_path)

    if not validate_columns(df):
        st.stop()

    # Clean duplicates like notebook
    if df.duplicated().sum() > 0:
        df = df.drop_duplicates()

    # Prepare splits
    target = "Magnitude"
    X, y, features = get_feature_target(df, target)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    # Initialize session state containers
    if "trained_models" not in st.session_state:
        st.session_state.trained_models = {}
    if "trained_pipelines" not in st.session_state:
        st.session_state.trained_pipelines = {}
    if "last_metrics" not in st.session_state:
        st.session_state.last_metrics = {"non_pipeline": {}, "pipeline": {}}

    # Tabs similar to a medical insurance app flow
    tab_explore, tab_train, tab_compare, tab_predict = st.tabs(["Explore", "Train", "Compare", "Predict"])

    with tab_explore:
        st.subheader("Dataset Preview")
        st.write("Shape:", df.shape)
        st.dataframe(df.head(20), use_container_width=True)
        with st.expander("Data summary"):
            col1, col2 = st.columns(2)
            with col1:
                st.write("Dtypes")
                st.write(df.dtypes)
                st.write("Missing values")
                st.write(df.isnull().sum())
            with col2:
                st.write("Describe")
                st.write(df.describe().T)
        with st.expander("Correlation Heatmap"):
            fig, ax = plt.subplots(figsize=(8, 6))
            sns.heatmap(df.corr(numeric_only=True), cmap="coolwarm", ax=ax)
            st.pyplot(fig)

    with tab_train:
        st.subheader("Train Models")
        st.write("Selected Model:", model_choice)
        if train_button:
            with st.spinner("Training selected model (non-pipeline and pipeline)..."):
                # Non-pipeline single model training using selected hyperparameters
                if model_choice == "Linear":
                    model = LinearRegression()
                elif model_choice == "DecisionTree":
                    model = DecisionTreeRegressor(random_state=random_state, **params)
                elif model_choice == "RandomForest":
                    model = RandomForestRegressor(random_state=random_state, **params)
                else:
                    model = SVR(**params)

                model.fit(X_train, y_train)
                preds_np = model.predict(X_test)
                r2_np, mae_np, rmse_np = compute_metrics(y_test, preds_np)
                st.session_state.trained_models[model_choice] = model
                st.session_state.last_metrics["non_pipeline"][model_choice] = {
                    "r2": r2_np, "mae": mae_np, "rmse": rmse_np
                }

                # Pipeline version
                if model_choice == "Linear":
                    reg = LinearRegression()
                elif model_choice == "DecisionTree":
                    reg = DecisionTreeRegressor(random_state=random_state, **params)
                elif model_choice == "RandomForest":
                    reg = RandomForestRegressor(random_state=random_state, **params)
                else:
                    reg = SVR(**params)

                pipe = Pipeline([("scaler", StandardScaler()), ("regressor", reg)])
                pipe.fit(X_train, y_train)
                preds_p = pipe.predict(X_test)
                r2_p, mae_p, rmse_p = compute_metrics(y_test, preds_p)
                st.session_state.trained_pipelines[model_choice] = pipe
                st.session_state.last_metrics["pipeline"][model_choice] = {
                    "r2": r2_p, "mae": mae_p, "rmse": rmse_p
                }

            st.success("Training complete.")
            colm1, colm2 = st.columns(2)
            with colm1:
                st.metric("R² (non-pipeline)", f"{r2_np:.3f}")
                st.metric("MAE (non-pipeline)", f"{mae_np:.3f}")
                st.metric("RMSE (non-pipeline)", f"{rmse_np:.3f}")
            with colm2:
                st.metric("R² (pipeline)", f"{r2_p:.3f}")
                st.metric("MAE (pipeline)", f"{mae_p:.3f}")
                st.metric("RMSE (pipeline)", f"{rmse_p:.3f}")
        else:
            st.info("Use the sidebar to configure hyperparameters and click 'Train Selected Model'.")

        with st.expander("Train All Models (Quick Compare)"):
            if st.button("Train All"):
                with st.spinner("Training all models..."):
                    base_models = train_models(X_train, y_train)
                    r2_scores, mae_scores, rmse_scores = {}, {}, {}
                    for name, model in base_models.items():
                        preds = model.predict(X_test)
                        r2, mae, rmse = compute_metrics(y_test, preds)
                        r2_scores[name] = r2
                        mae_scores[name] = mae
                        rmse_scores[name] = rmse
                        st.session_state.trained_models[name] = model
                        st.session_state.last_metrics["non_pipeline"][name] = {"r2": r2, "mae": mae, "rmse": rmse}

                    pipes = train_pipelines()
                    r2_p_all, mae_p_all, rmse_p_all = {}, {}, {}
                    for name, pipe in pipes.items():
                        pipe.fit(X_train, y_train)
                        preds = pipe.predict(X_test)
                        r2, mae, rmse = compute_metrics(y_test, preds)
                        r2_p_all[name] = r2
                        mae_p_all[name] = mae
                        rmse_p_all[name] = rmse
                        st.session_state.trained_pipelines[name] = pipe
                        st.session_state.last_metrics["pipeline"][name] = {"r2": r2, "mae": mae, "rmse": rmse}
                st.success("All models trained.")
                plot_metric_bars(r2_scores, mae_scores, rmse_scores, "(Non-Pipeline)")
                plot_metric_bars(r2_p_all, mae_p_all, rmse_p_all, "(Pipeline)")

    with tab_compare:
        st.subheader("Compare Metrics")
        np_metrics = st.session_state.last_metrics.get("non_pipeline", {})
        p_metrics = st.session_state.last_metrics.get("pipeline", {})
        if not np_metrics and not p_metrics:
            st.info("No metrics yet. Train a model first.")
        else:
            models_list = sorted(set(list(np_metrics.keys()) + list(p_metrics.keys())))
            r2_np = {m: np_metrics.get(m, {}).get("r2", np.nan) for m in models_list}
            r2_p = {m: p_metrics.get(m, {}).get("r2", np.nan) for m in models_list}
            x = np.arange(len(models_list))
            width = 0.35
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.bar(x - width / 2, [r2_np[m] for m in models_list], width, label="Non-Pipeline")
            ax.bar(x + width / 2, [r2_p[m] for m in models_list], width, label="Pipeline")
            ax.set_xticks(x)
            ax.set_xticklabels(models_list)
            ax.set_ylabel("R² Score")
            ax.set_title("R² comparison")
            ax.legend()
            ax.grid(axis="y", linestyle="--", alpha=0.5)
            st.pyplot(fig)

    with tab_predict:
        st.subheader("Predict Magnitude")
        # Choose which trained pipeline to use
        available = list(st.session_state.trained_pipelines.keys())
        if not available:
            st.info("Train a pipeline model first (sidebar → Train Selected Model or Train All).")
        else:
            which = st.selectbox("Select trained pipeline", options=available, index=0)
            # Input form
            with st.form("predict_form"):
                cols = st.columns(3)
                inputs = {}
                numeric_defaults = df[features].median(numeric_only=True)
                for i, col in enumerate(features):
                    with cols[i % 3]:
                        val = st.number_input(col, value=float(numeric_defaults.get(col, 0.0)))
                        inputs[col] = val
                submit_pred = st.form_submit_button("Predict magnitude")
            if submit_pred:
                pipe = st.session_state.trained_pipelines[which]
                user_df = pd.DataFrame([inputs])
                pred = pipe.predict(user_df)[0]
                st.success(f"Predicted Magnitude: {pred:.2f}")


if __name__ == "__main__":
    main()


