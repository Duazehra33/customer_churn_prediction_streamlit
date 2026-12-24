
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)
from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    RandomizedSearchCV
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="ChurnIQ | Customer Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

ROOT = Path(__file__).resolve().parent

DATA_PATHS = [
    ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv",
    ROOT / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
]


# =========================================================
# THEME CONFIGURATION
# =========================================================

THEMES = {
    "Midnight": {
        "app": "#090D1B",
        "sidebar": "#10172A",
        "card": "#151E34",
        "text": "#F4F5FC",
        "muted": "#A5B0C7",
        "border": "rgba(173,190,220,.15)",
        "hero1": "#25215A",
        "hero2": "#493078",
        "input": "#19243B"
    },
    "Light": {
        "app": "#F3F5FC",
        "sidebar": "#FFFFFF",
        "card": "#FFFFFF",
        "text": "#19233A",
        "muted": "#68758B",
        "border": "rgba(32,48,78,.12)",
        "hero1": "#DCE5FF",
        "hero2": "#F0DFFF",
        "input": "#FFFFFF"
    },
    "Ocean": {
        "app": "#071B25",
        "sidebar": "#0B2935",
        "card": "#103342",
        "text": "#E9F8FA",
        "muted": "#A6C5CC",
        "border": "rgba(141,211,220,.16)",
        "hero1": "#10536A",
        "hero2": "#245B75",
        "input": "#143B49"
    }
}

with st.sidebar:
    st.markdown(
        """
        <div class="brand">
            <div class="brand-icon">C</div>
            <div>
                <div class="brand-name">ChurnIQ</div>
                <div class="brand-caption">CUSTOMER INTELLIGENCE</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    theme_name = st.selectbox(
        "Appearance",
        list(THEMES.keys())
    )

theme = THEMES[theme_name]

PLOT_TEMPLATE = (
    "plotly_white" if theme_name == "Light"
    else "plotly_dark"
)


# =========================================================
# BOOTSTRAP + CUSTOM GRADIENT CSS
# =========================================================

st.markdown(
    f"""
    <link
        href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/css/bootstrap.min.css"
        rel="stylesheet"
    >

    <link
        href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.11.3/font/bootstrap-icons.min.css"
        rel="stylesheet"
    >

    <style>

    @import url(
        'https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap'
    );

    :root {{
        --app-bg: {theme['app']};
        --sidebar-bg: {theme['sidebar']};
        --card-bg: {theme['card']};
        --text: {theme['text']};
        --muted: {theme['muted']};
        --border: {theme['border']};
        --hero1: {theme['hero1']};
        --hero2: {theme['hero2']};
        --input-bg: {theme['input']};

        --purple: #8065F5;
        --violet: #A56BFF;
        --cyan: #28D7D0;
        --pink: #F06ACB;
    }}

    html, body, [class*="css"] {{
        font-family: 'DM Sans', sans-serif;
    }}

    .stApp {{
        background:
            radial-gradient(
                circle at 10% 5%,
                rgba(128,101,245,.12),
                transparent 30%
            ),
            radial-gradient(
                circle at 90% 20%,
                rgba(40,215,208,.08),
                transparent 28%
            ),
            var(--app-bg);

        color: var(--text);
    }}

    .block-container {{
        max-width: 1550px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }}

    h1, h2, h3, h4 {{
        font-family: 'Manrope', sans-serif;
        letter-spacing: -.035em;
        color: var(--text);
    }}

    p, label, span {{
        color: inherit;
    }}

    [data-testid="stSidebar"] {{
        background: var(--sidebar-bg);
        border-right: 1px solid var(--border);
    }}

    [data-testid="stSidebar"] * {{
        color: var(--text);
    }}

    [data-testid="stSidebar"] .stRadio label {{
        font-weight: 600;
    }}

    .brand {{
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 12px 4px 22px;
    }}

    .brand-icon {{
        width: 43px;
        height: 43px;
        border-radius: 13px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 23px;
        font-weight: 800;
        color: white;
        background: linear-gradient(
            135deg,
            #7358EA,
            #BD68E8
        );
        box-shadow: 0 5px 20px rgba(128,101,245,.35);
    }}

    .brand-name {{
        font: 800 22px 'Manrope', sans-serif;
        color: var(--text);
    }}

    .brand-caption {{
        font-size: 9px;
        letter-spacing: 1.5px;
        color: var(--muted);
        font-weight: 700;
    }}

    .hero {{
        position: relative;
        overflow: hidden;
        background:
            linear-gradient(
                115deg,
                var(--hero1),
                var(--hero2)
            );
        border: 1px solid var(--border);
        border-radius: 24px;
        padding: 34px;
        margin-bottom: 25px;
        box-shadow: 0 15px 45px rgba(0,0,0,.13);
    }}

    .hero:after {{
        content: "";
        position: absolute;
        width: 240px;
        height: 240px;
        right: -65px;
        top: -100px;
        border-radius: 50%;
        background: rgba(255,255,255,.09);
        filter: blur(3px);
    }}

    .kicker {{
        font-size: 10px;
        font-weight: 800;
        letter-spacing: 2px;
        text-transform: uppercase;
        color: var(--cyan);
    }}

    .hero-title {{
        font: 800 clamp(27px, 4vw, 43px) 'Manrope', sans-serif;
        margin: 12px 0;
        line-height: 1.2;
        color: var(--text);
    }}

    .hero-sub {{
        color: var(--muted);
        font-size: 14px;
        max-width: 760px;
        line-height: 1.7;
    }}

    .metric-card {{
        position: relative;
        overflow: hidden;
        background: var(--card-bg);
        border: 1px solid var(--border);
        border-radius: 18px;
        padding: 21px;
        min-height: 125px;
        box-shadow: 0 8px 25px rgba(0,0,0,.08);
        transition: all .25s ease;
    }}

    .metric-card:hover {{
        transform: translateY(-5px);
        border-color: rgba(128,101,245,.6);
        box-shadow: 0 14px 35px rgba(128,101,245,.15);
    }}

    .metric-label {{
        color: var(--muted);
        font-size: 10px;
        font-weight: 800;
        letter-spacing: 1px;
        text-transform: uppercase;
    }}

    .metric-value {{
        font: 800 30px 'Manrope', sans-serif;
        margin-top: 12px;
        background: linear-gradient(
            100deg,
            #9C7BFF,
            #D77BEA,
            #35D6D1
        );
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }}

    .metric-note {{
        color: var(--muted);
        font-size: 11px;
        margin-top: 5px;
    }}

    .section-head {{
        font: 800 19px 'Manrope', sans-serif;
        margin: 26px 0 13px;
        color: var(--text);
    }}

    .panel {{
        background: var(--card-bg);
        border: 1px solid var(--border);
        border-radius: 17px;
        padding: 21px;
        box-shadow: 0 8px 25px rgba(0,0,0,.07);
        transition: all .2s ease;
    }}

    .panel:hover {{
        border-color: rgba(128,101,245,.4);
    }}

    .panel-number {{
        font-size: 12px;
        font-weight: 800;
        color: var(--cyan);
    }}

    .stButton > button,
    .stDownloadButton > button {{
        border: 0;
        border-radius: 12px;
        min-height: 43px;
        font-weight: 800;
        background: linear-gradient(
            110deg,
            #7358EA,
            #A56BFF,
            #D16CE0
        );
        color: white;
        transition: all .2s ease;
        box-shadow: 0 6px 18px rgba(128,101,245,.2);
    }}

    .stButton > button:hover,
    .stDownloadButton > button:hover {{
        color: white;
        border: 0;
        transform: translateY(-2px);
        filter: brightness(1.1);
        box-shadow: 0 9px 24px rgba(128,101,245,.35);
    }}

    .stButton > button:disabled {{
        opacity: .5;
    }}

    [data-testid="stDataFrame"] {{
        border: 1px solid var(--border);
        border-radius: 13px;
        overflow: hidden;
    }}

    [data-baseweb="select"] > div,
    [data-baseweb="input"] > div,
    [data-baseweb="textarea"] > div {{
        background: var(--input-bg);
        border-color: var(--border);
        border-radius: 10px;
    }}

    [data-baseweb="tab-list"] {{
        gap: 8px;
    }}

    [data-baseweb="tab"] {{
        border-radius: 9px;
        font-weight: 700;
    }}

    [data-baseweb="tab-highlight"] {{
        background: linear-gradient(90deg, #8065F5, #D16CE0);
    }}

    [data-testid="stAlert"] {{
        border-radius: 13px;
        border: 1px solid var(--border);
    }}

    [data-testid="stProgressBar"] > div > div {{
        background: linear-gradient(
            90deg,
            #7358EA,
            #D16CE0,
            #28D7D0
        );
    }}

    hr {{
        border-color: var(--border);
    }}

    .stCaption {{
        color: var(--muted);
    }}

    @media(max-width: 768px) {{
        .block-container {{
            padding: 1rem;
        }}

        .hero {{
            padding: 23px;
            border-radius: 17px;
        }}

        .hero-title {{
            font-size: 28px;
        }}

        .metric-card {{
            padding: 15px;
        }}

        .metric-value {{
            font-size: 24px;
        }}
    }}

    </style>
    """,
    unsafe_allow_html=True
)


# =========================================================
# REUSABLE UI FUNCTIONS
# =========================================================

def style_plot(fig):
    fig.update_layout(
        template=PLOT_TEMPLATE,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="DM Sans",
            color=theme["text"]
        ),
        margin=dict(l=15, r=15, t=45, b=15),
        legend_title_text=""
    )
    return fig


def hero(kicker, title, subtitle):
    st.markdown(
        f"""
        <div class="hero">
            <div class="kicker">{kicker}</div>
            <div class="hero-title">{title}</div>
            <div class="hero-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def metric_card(label, value, note=""):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def section(title):
    st.markdown(
        f'<div class="section-head">{title}</div>',
        unsafe_allow_html=True
    )


# =========================================================
# DATA LOADING
# =========================================================

@st.cache_data
def load_dataset(path):
    return pd.read_csv(path)


def locate_dataset():
    for path in DATA_PATHS:
        if path.exists():
            return path

    folder = ROOT / "data"

    if folder.exists():
        files = list(folder.glob("*.csv"))

        if len(files) == 1:
            return files[0]

    return None


def normalize_target(series):
    values = series.astype(str).str.strip().str.lower()

    mapping = {
        "yes": 1,
        "no": 0,
        "1": 1,
        "0": 0,
        "true": 1,
        "false": 0
    }

    target = values.map(mapping)

    if target.isna().any():
        unique = list(series.dropna().unique())

        if len(unique) == 2:
            target = series.map({
                unique[0]: 0,
                unique[1]: 1
            })
        else:
            raise ValueError(
                "Churn must contain two classes."
            )

    return target.astype(int)


def prepare_dataset(raw):
    df = raw.copy()

    df.columns = [
        str(col).strip()
        for col in df.columns
    ]

    if "Churn" not in df.columns:
        raise ValueError(
            "The dataset must contain a Churn column."
        )

    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(
            df["TotalCharges"],
            errors="coerce"
        )

    df = df.drop_duplicates().reset_index(drop=True)

    y = normalize_target(df["Churn"])
    X = df.drop(columns=["Churn"])

    for col in X.select_dtypes(include=["object"]).columns:
        X[col] = X[col].replace(
            r"^\s*$",
            np.nan,
            regex=True
        )

    numeric_cols = X.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_cols = [
        col for col in X.columns
        if col not in numeric_cols
    ]

    return X, y, df, numeric_cols, categorical_cols


# =========================================================
# PREPROCESSING
# =========================================================

def make_preprocessor(numeric_cols, categorical_cols):
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_cols),
        ("categorical", categorical_pipeline, categorical_cols)
    ])


# =========================================================
# MACHINE LEARNING MODELS
# =========================================================

MODEL_BUILDERS = {
    "Logistic Regression": lambda: LogisticRegression(
        max_iter=2000,
        class_weight="balanced"
    ),

    "Decision Tree": lambda: DecisionTreeClassifier(
        random_state=42,
        class_weight="balanced"
    ),

    "Random Forest": lambda: RandomForestClassifier(
        n_estimators=250,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    )
}


def make_pipeline(model_name, numeric_cols, categorical_cols):
    return Pipeline([
        (
            "preprocessor",
            make_preprocessor(numeric_cols, categorical_cols)
        ),
        (
            "classifier",
            MODEL_BUILDERS[model_name]()
        )
    ])


# =========================================================
# MODEL EVALUATION
# =========================================================

def evaluate_model(model, X_test, y_test, elapsed=0):
    predictions = model.predict(X_test)

    probabilities = (
        model.predict_proba(X_test)[:, 1]
        if hasattr(model, "predict_proba")
        else None
    )

    return {
        "Training Time (s)": elapsed,

        "Accuracy": accuracy_score(
            y_test, predictions
        ),

        "Precision": precision_score(
            y_test, predictions,
            zero_division=0
        ),

        "Recall": recall_score(
            y_test, predictions,
            zero_division=0
        ),

        "F1-score": f1_score(
            y_test, predictions,
            zero_division=0
        ),

        "ROC-AUC": (
            roc_auc_score(y_test, probabilities)
            if probabilities is not None
            else np.nan
        ),

        "Confusion Matrix": confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1]
        ),

        "Predictions": predictions,
        "Probabilities": probabilities,

        "Report": classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["Retained", "Churned"],
            output_dict=True,
            zero_division=0
        )
    }


def comparison_frame(results):
    rows = []

    for name, values in results.items():
        rows.append({
            "Model": name,
            "Training Time (s)": values["Training Time (s)"],
            "Accuracy": values["Accuracy"],
            "Precision": values["Precision"],
            "Recall": values["Recall"],
            "F1-score": values["F1-score"],
            "ROC-AUC": values["ROC-AUC"]
        })

    return pd.DataFrame(rows).sort_values(
        "F1-score",
        ascending=False
    )


# =========================================================
# NAVIGATION
# =========================================================

with st.sidebar:
    st.divider()

    st.markdown(
        '<div class="kicker">WORKSPACE</div>',
        unsafe_allow_html=True
    )

    page = st.radio(
        "Navigation",
        [
            "Overview",
            "Dataset Explorer",
            "Churn Insights",
            "Model Studio",
            "Model Evaluation",
            "Hyperparameter Tuning",
            "Churn Prediction",
            "Project Guide"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.caption("CHURNIQ ANALYTICS")
    st.caption("Machine Learning Platform")


# =========================================================
# LOAD DATASET AUTOMATICALLY
# =========================================================

dataset_path = locate_dataset()

if dataset_path is None:
    st.error(
        "Dataset not found. Place your CSV file inside the data folder."
    )

    st.code(
        "customer_churn_prediction/\n"
        "├── app.py\n"
        "└── data/\n"
        "    └── WA_Fn-UseC_-Telco-Customer-Churn.csv"
    )

    st.stop()


try:
    raw_data = load_dataset(str(dataset_path))

    X, y, clean_df, numeric_cols, categorical_cols = (
        prepare_dataset(raw_data)
    )

except Exception as error:
    st.error(f"Dataset error: {error}")
    st.stop()


signature = (
    str(dataset_path),
    len(raw_data),
    tuple(raw_data.columns)
)

if st.session_state.get("dataset_signature") != signature:
    for key in [
        "model_results",
        "fitted_models",
        "split_data",
        "tuning_details"
    ]:
        st.session_state.pop(key, None)

    st.session_state["dataset_signature"] = signature


# =========================================================
# 1. OVERVIEW
# =========================================================

if page == "Overview":

    hero(
        "CUSTOMER INTELLIGENCE",
        "See the signals. Predict the risk.",
        "Explore customer behaviour, discover churn patterns and "
        "predict customer retention."
    )

    churn_rate = y.mean() * 100
    retained = int((y == 0).sum())
    churned = int((y == 1).sum())

    cols = st.columns(4)

    with cols[0]:
        metric_card(
            "Total Customers",
            f"{len(clean_df):,}",
            "Available records"
        )

    with cols[1]:
        metric_card(
            "Features",
            str(X.shape[1]),
            "Customer attributes"
        )

    with cols[2]:
        metric_card(
            "Churn Rate",
            f"{churn_rate:.1f}%",
            "Customers who left"
        )

    with cols[3]:
        metric_card(
            "Algorithms",
            "03",
            "Classification models"
        )

    left, right = st.columns([1.1, 1])

    with left:
        section("Customer Status")

        distribution = pd.DataFrame({
            "Status": ["Retained", "Churned"],
            "Customers": [retained, churned]
        })

        fig = px.pie(
            distribution,
            names="Status",
            values="Customers",
            hole=0.65,
            color="Status",
            color_discrete_map={
                "Retained": "#20C6B7",
                "Churned": "#8065F5"
            }
        )

        fig.update_traces(
            textposition="outside",
            textinfo="label+percent"
        )

        st.plotly_chart(
            style_plot(fig),
            use_container_width=True
        )

    with right:
        section("Dataset Preview")

        st.dataframe(
            raw_data.head(8),
            use_container_width=True,
            height=300
        )

    section("Your Workflow")

    steps = st.columns(4)

    workflow = [
        ("01", "Explore Data"),
        ("02", "Train Models"),
        ("03", "Tune Parameters"),
        ("04", "Predict Churn")
    ]

    for col, (number, label) in zip(steps, workflow):
        with col:
            st.markdown(
                f"""
                <div class="panel">
                    <div class="panel-number">{number}</div>
                    <h3>{label}</h3>
                </div>
                """,
                unsafe_allow_html=True
            )


# =========================================================
# 2. DATASET EXPLORER
# =========================================================

elif page == "Dataset Explorer":

    hero(
        "DATA WORKSPACE",
        "Know your data.",
        "Explore customer records, feature types and data quality."
    )

    a, b, c, d = st.columns(4)

    with a:
        metric_card("Rows", f"{len(raw_data):,}")

    with b:
        metric_card("Columns", str(raw_data.shape[1]))

    with c:
        metric_card("Numeric", str(len(numeric_cols)))

    with d:
        metric_card("Categorical", str(len(categorical_cols)))

    tab1, tab2, tab3 = st.tabs([
        "Data Preview",
        "Data Quality",
        "Feature Profile"
    ])

    with tab1:
        st.dataframe(
            raw_data,
            use_container_width=True,
            height=420
        )

        st.download_button(
            "Download Dataset",
            raw_data.to_csv(index=False).encode("utf-8"),
            "customer_churn_dataset.csv",
            "text/csv"
        )

    with tab2:
        quality = pd.DataFrame({
            "Feature": raw_data.columns,
            "Data Type": raw_data.dtypes.astype(str).values,
            "Missing": raw_data.isna().sum().values,
            "Missing (%)": (
                raw_data.isna().mean().values * 100
            ).round(2),
            "Unique": raw_data.nunique().values
        })

        st.dataframe(
            quality,
            use_container_width=True
        )

        st.caption(
            f"Duplicate records: {raw_data.duplicated().sum():,}"
        )

    with tab3:
        selected_feature = st.selectbox(
            "Select Feature",
            raw_data.columns
        )

        feature = raw_data[selected_feature]

        if pd.api.types.is_numeric_dtype(feature):
            fig = px.histogram(
                raw_data,
                x=selected_feature,
                marginal="box"
            )
        else:
            counts = (
                feature.fillna("Missing")
                .astype(str)
                .value_counts()
                .head(20)
                .reset_index()
            )

            counts.columns = [
                selected_feature,
                "Count"
            ]

            fig = px.bar(
                counts,
                x=selected_feature,
                y="Count",
                text="Count"
            )

        st.plotly_chart(
            style_plot(fig),
            use_container_width=True
        )


# =========================================================
# 3. CHURN INSIGHTS
# =========================================================

elif page == "Churn Insights":

    hero(
        "PATTERN DISCOVERY",
        "What shapes churn?",
        "Discover how customer services, contracts and tenure "
        "relate to churn."
    )

    insight_data = X.copy()

    insight_data["Churn"] = y.map({
        0: "Retained",
        1: "Churned"
    })

    category_options = [
        col for col in categorical_cols
        if insight_data[col].nunique(dropna=True) <= 30
    ]

    if category_options:

        left, right = st.columns(2)

        with left:
            default_index = (
                category_options.index("Contract")
                if "Contract" in category_options
                else 0
            )

            feature = st.selectbox(
                "Compare Churn by Category",
                category_options,
                index=default_index
            )

            grouped = (
                insight_data.groupby(
                    [feature, "Churn"],
                    dropna=False
                )
                .size()
                .reset_index(name="Customers")
            )

            fig = px.bar(
                grouped,
                x=feature,
                y="Customers",
                color="Churn",
                barmode="group",
                color_discrete_map={
                    "Retained": "#20C6B7",
                    "Churned": "#8065F5"
                }
            )

            st.plotly_chart(
                style_plot(fig),
                use_container_width=True
            )

        with right:
            rate = (
                insight_data.groupby(
                    feature,
                    dropna=False
                )["Churn"]
                .apply(
                    lambda values:
                    (values == "Churned").mean() * 100
                )
                .reset_index(name="Churn Rate (%)")
            )

            fig = px.bar(
                rate,
                x=feature,
                y="Churn Rate (%)",
                text_auto=".1f",
                color="Churn Rate (%)",
                color_continuous_scale="Purples"
            )

            st.plotly_chart(
                style_plot(fig),
                use_container_width=True
            )

    numeric_options = [
        col for col in numeric_cols
        if insight_data[col].nunique(dropna=True) > 1
    ]

    if numeric_options:
        default_index = (
            numeric_options.index("tenure")
            if "tenure" in numeric_options
            else 0
        )

        numeric_feature = st.selectbox(
            "Explore Numeric Feature",
            numeric_options,
            index=default_index
        )

        fig = px.histogram(
            insight_data,
            x=numeric_feature,
            color="Churn",
            marginal="box",
            barmode="overlay",
            opacity=0.72,
            color_discrete_map={
                "Retained": "#20C6B7",
                "Churned": "#8065F5"
            }
        )

        st.plotly_chart(
            style_plot(fig),
            use_container_width=True
        )


# =========================================================
# 4. MODEL STUDIO
# =========================================================

elif page == "Model Studio":

    hero(
        "MODEL LAB",
        "Build your baseline.",
        "Train three classifiers using the same stratified "
        "train-test split."
    )

    col1, col2 = st.columns(2)

    with col1:
        test_pct = st.slider(
            "Test Data (%)",
            10, 40, 20, 5
        )

        selected_models = st.multiselect(
            "Select Algorithms",
            list(MODEL_BUILDERS.keys()),
            default=list(MODEL_BUILDERS.keys())
        )

    with col2:
        st.markdown(
            """
            <div class="panel">
                <h3>Experiment Setup</h3>
                <p>✓ Stratified train-test split</p>
                <p>✓ Median and mode imputation</p>
                <p>✓ One-hot encoding</p>
                <p>✓ Standard scaling</p>
                <p>✓ Customer ID excluded</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    if st.button(
        "Train Selected Models",
        type="primary",
        use_container_width=True,
        disabled=not selected_models
    ):

        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=test_pct / 100,
                random_state=42,
                stratify=y
            )

            results = {}
            fitted = {}

            progress = st.progress(0)
            status = st.empty()

            for index, name in enumerate(selected_models):
                status.write(f"Training {name}...")

                model = make_pipeline(
                    name,
                    numeric_cols,
                    categorical_cols
                )

                start = time.perf_counter()

                model.fit(X_train, y_train)

                elapsed = time.perf_counter() - start

                results[name] = evaluate_model(
                    model,
                    X_test,
                    y_test,
                    elapsed
                )

                fitted[name] = model

                progress.progress(
                    (index + 1) / len(selected_models)
                )

            st.session_state["model_results"] = results
            st.session_state["fitted_models"] = fitted

            st.session_state["split_data"] = (
                X_train,
                X_test,
                y_train,
                y_test
            )

            st.session_state.pop(
                "tuning_details",
                None
            )

            status.success(
                "Training complete. Explore results in Model Evaluation."
            )

        except Exception as error:
            st.error(f"Training failed: {error}")

    if "model_results" in st.session_state:
        comparison = comparison_frame(
            st.session_state["model_results"]
        )

        section("Experiment Results")

        st.dataframe(
            comparison.style.format({
                "Training Time (s)": "{:.2f}",
                "Accuracy": "{:.3f}",
                "Precision": "{:.3f}",
                "Recall": "{:.3f}",
                "F1-score": "{:.3f}",
                "ROC-AUC": "{:.3f}"
            }),
            use_container_width=True
        )

        st.download_button(
            "Export Model Comparison",
            comparison.to_csv(index=False).encode("utf-8"),
            "model_comparison.csv",
            "text/csv"
        )

        export_name = st.selectbox(
            "Select Pipeline to Save",
            list(st.session_state["fitted_models"].keys())
        )

        if st.button("Save Selected Pipeline"):
            model_dir = ROOT / "models"
            model_dir.mkdir(exist_ok=True)

            filename = (
                export_name.lower().replace(" ", "_")
                + "_pipeline.joblib"
            )

            joblib.dump(
                st.session_state["fitted_models"][export_name],
                model_dir / filename
            )

            st.success(f"Pipeline saved: models/{filename}")


# =========================================================
# 5. MODEL EVALUATION
# =========================================================

elif page == "Model Evaluation":

    hero(
        "PERFORMANCE ANALYTICS",
        "Measure what matters.",
        "Compare model performance and inspect classification results."
    )

    if "model_results" not in st.session_state:
        st.info(
            "Train your models in Model Studio to unlock evaluation."
        )
        st.stop()

    results = st.session_state["model_results"]
    comparison = comparison_frame(results)
    best_row = comparison.iloc[0]

    a, b, c = st.columns(3)

    with a:
        metric_card(
            "Top F1-score",
            f"{best_row['F1-score']:.3f}",
            best_row["Model"]
        )

    with b:
        metric_card(
            "Top Recall",
            f"{comparison['Recall'].max():.3f}",
            "Across trained models"
        )

    with c:
        metric_card(
            "Models Evaluated",
            str(len(comparison)),
            "Held-out test data"
        )

    section("Model Comparison")

    metric_name = st.selectbox(
        "Performance Metric",
        [
            "F1-score",
            "Recall",
            "Precision",
            "Accuracy",
            "ROC-AUC",
            "Training Time (s)"
        ]
    )

    fig = px.bar(
        comparison,
        x="Model",
        y=metric_name,
        color="Model",
        text=metric_name
    )

    fig.update_traces(
        texttemplate="%{text:.3f}",
        textposition="outside"
    )

    st.plotly_chart(
        style_plot(fig),
        use_container_width=True
    )

    selected = st.selectbox(
        "Inspect Model",
        list(results.keys())
    )

    result = results[selected]

    left, right = st.columns(2)

    with left:
        section("Confusion Matrix")

        fig = px.imshow(
            result["Confusion Matrix"],
            text_auto=True,
            x=["Predicted: Stay", "Predicted: Churn"],
            y=["Actual: Stay", "Actual: Churn"],
            color_continuous_scale="Purples",
            aspect="auto"
        )

        fig.update_layout(
            xaxis_title="",
            yaxis_title=""
        )

        st.plotly_chart(
            style_plot(fig),
            use_container_width=True
        )

    with right:
        section("Classification Report")

        report = pd.DataFrame(
            result["Report"]
        ).T

        st.dataframe(
            report.style.format("{:.3f}"),
            use_container_width=True
        )

    if result["Probabilities"] is not None:
        section("Prediction Confidence")

        _, X_test, _, y_test = st.session_state["split_data"]

        probability_df = pd.DataFrame({
            "Actual": y_test.map({
                0: "Retained",
                1: "Churned"
            }).values,

            "Churn Probability": result["Probabilities"]
        })

        fig = px.histogram(
            probability_df,
            x="Churn Probability",
            color="Actual",
            nbins=25,
            barmode="overlay",
            opacity=0.7,
            color_discrete_map={
                "Retained": "#20C6B7",
                "Churned": "#8065F5"
            }
        )

        st.plotly_chart(
            style_plot(fig),
            use_container_width=True
        )


# =========================================================
# 6. HYPERPARAMETER TUNING
# =========================================================

elif page == "Hyperparameter Tuning":

    hero(
        "MODEL OPTIMIZATION",
        "Find a stronger model.",
        "Optimize model parameters using GridSearchCV or RandomizedSearchCV."
    )

    if "split_data" not in st.session_state:
        st.info(
            "Train baseline models in Model Studio before tuning."
        )
        st.stop()

    X_train, X_test, y_train, y_test = (
        st.session_state["split_data"]
    )

    left, right = st.columns(2)

    with left:
        search_method = st.radio(
            "Search Strategy",
            ["RandomizedSearchCV", "GridSearchCV"],
            horizontal=True
        )

        model_name = st.selectbox(
            "Algorithm",
            list(MODEL_BUILDERS.keys())
        )

        scoring = st.selectbox(
            "Optimization Metric",
            ["f1", "recall", "precision", "roc_auc"]
        )

    with right:
        cv_folds = st.slider(
            "Cross-validation Folds",
            3, 8, 5
        )

        iterations = st.slider(
            "Random Search Iterations",
            5, 40, 15,
            disabled=(search_method == "GridSearchCV")
        )

    param_grids = {
        "Logistic Regression": {
            "classifier__C": [
                0.01, 0.1, 1, 5, 10, 20
            ],
            "classifier__solver": [
                "lbfgs", "liblinear"
            ],
            "classifier__class_weight": [
                None, "balanced"
            ]
        },

        "Decision Tree": {
            "classifier__max_depth": [
                None, 3, 5, 7, 10, 15, 20
            ],
            "classifier__min_samples_split": [
                2, 5, 10, 15
            ],
            "classifier__min_samples_leaf": [
                1, 2, 4, 6
            ],
            "classifier__criterion": [
                "gini", "entropy"
            ]
        },

        "Random Forest": {
            "classifier__n_estimators": [
                100, 150, 200, 300, 400
            ],
            "classifier__max_depth": [
                None, 6, 10, 14, 20
            ],
            "classifier__min_samples_split": [
                2, 5, 10
            ],
            "classifier__min_samples_leaf": [
                1, 2, 4
            ],
            "classifier__max_features": [
                "sqrt", "log2"
            ]
        }
    }

    st.markdown(
        """
        <div class="panel">
            <h3>Search Strategies</h3>
            <p><b>GridSearchCV:</b> Tests every parameter combination.</p>
            <p><b>RandomizedSearchCV:</b> Samples selected combinations.</p>
            <p>Both use cross-validation while keeping the test set separate.</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    if st.button(
        "Start Parameter Search",
        type="primary",
        use_container_width=True
    ):

        try:
            estimator = make_pipeline(
                model_name,
                numeric_cols,
                categorical_cols
            )

            params = param_grids[model_name]

            if search_method == "GridSearchCV":
                search = GridSearchCV(
                    estimator,
                    params,
                    cv=cv_folds,
                    scoring=scoring,
                    n_jobs=-1,
                    refit=True,
                    verbose=0
                )
            else:
                search = RandomizedSearchCV(
                    estimator,
                    params,
                    n_iter=iterations,
                    cv=cv_folds,
                    scoring=scoring,
                    n_jobs=-1,
                    refit=True,
                    random_state=42,
                    verbose=0
                )

            with st.spinner(
                f"Running {search_method}..."
            ):
                start = time.perf_counter()

                search.fit(X_train, y_train)

                elapsed = time.perf_counter() - start

            tuned_name = (
                f"Tuned {model_name} "
                f"({'Random' if search_method == 'RandomizedSearchCV' else 'Grid'})"
            )

            tuned_result = evaluate_model(
                search.best_estimator_,
                X_test,
                y_test,
                elapsed
            )

            st.session_state.setdefault(
                "model_results", {}
            )[tuned_name] = tuned_result

            st.session_state.setdefault(
                "fitted_models", {}
            )[tuned_name] = search.best_estimator_

            st.session_state["tuning_details"] = {
                "name": tuned_name,
                "method": search_method,
                "model": model_name,
                "best_params": search.best_params_,
                "best_score": search.best_score_,
                "scoring": scoring,
                "elapsed": elapsed,
                "cv_results": pd.DataFrame(
                    search.cv_results_
                )
            }

            st.success(
                "Search completed. Tuned model added to evaluation."
            )

        except Exception as error:
            st.error(f"Tuning failed: {error}")

    if "tuning_details" in st.session_state:
        details = st.session_state["tuning_details"]

        a, b, c = st.columns(3)

        with a:
            metric_card(
                "Best CV Score",
                f"{details['best_score']:.4f}",
                details["scoring"]
            )

        with b:
            metric_card(
                "Search Method",
                details["method"].replace("SearchCV", ""),
                details["model"]
            )

        with c:
            metric_card(
                "Search Time",
                f"{details['elapsed']:.1f}s",
                "Elapsed time"
            )

        section("Best Parameters")
        st.json(details["best_params"])

        section("Search Candidates")

        cv_results = details["cv_results"].sort_values(
            "rank_test_score"
        )

        columns_to_show = [
            col for col in [
                "rank_test_score",
                "mean_test_score",
                "std_test_score",
                "mean_fit_time",
                "params"
            ]
            if col in cv_results.columns
        ]

        st.dataframe(
            cv_results[columns_to_show],
            use_container_width=True
        )

        section("Updated Model Comparison")

        st.dataframe(
            comparison_frame(
                st.session_state["model_results"]
            ),
            use_container_width=True
        )


# =========================================================
# 7. CHURN PREDICTION
# =========================================================

elif page == "Churn Prediction":

    hero(
        "PREDICTIVE WORKSPACE",
        "Assess a customer profile.",
        "Enter customer details to estimate their churn probability."
    )

    if (
        "fitted_models" not in st.session_state
        or not st.session_state["fitted_models"]
    ):
        st.info(
            "Train a model in Model Studio before making predictions."
        )
        st.stop()

    models = st.session_state["fitted_models"]

    selected_model = st.selectbox(
        "Prediction Model",
        list(models.keys())
    )

    input_values = {}

    section("Customer Details")

    numeric_tab, category_tab = st.tabs([
        "Account Metrics",
        "Services & Contract"
    ])

    with numeric_tab:
        columns = st.columns(3)

        for index, col in enumerate(numeric_cols):
            series = pd.to_numeric(
                X[col],
                errors="coerce"
            )

            default = (
                float(series.median())
                if series.notna().any()
                else 0.0
            )

            low = (
                float(series.min())
                if series.notna().any()
                else default
            )

            high = (
                float(series.max())
                if series.notna().any()
                else default + 1
            )

            if low == high:
                high = low + 1

            with columns[index % 3]:
                input_values[col] = st.number_input(
                    col,
                    min_value=low,
                    max_value=high,
                    value=min(max(default, low), high),
                    key=f"prediction_{col}"
                )

    with category_tab:
        columns = st.columns(3)

        for index, col in enumerate(categorical_cols):
            options = sorted(
                X[col].dropna().astype(str).unique().tolist()
            )

            if not options:
                options = ["Unknown"]

            with columns[index % 3]:
                input_values[col] = st.selectbox(
                    col,
                    options,
                    key=f"prediction_{col}"
                )

    if st.button(
        "Generate Prediction",
        type="primary",
        use_container_width=True
    ):

        try:
            profile = pd.DataFrame(
                [input_values],
                columns=X.columns
            )

            model = models[selected_model]

            prediction = int(
                model.predict(profile)[0]
            )

            probability = (
                float(model.predict_proba(profile)[0][1])
                if hasattr(model, "predict_proba")
                else None
            )

            st.divider()

            if prediction == 1:
                st.error(
                    "Higher Churn Risk · This customer is predicted to leave."
                )
            else:
                st.success(
                    "Lower Churn Risk · This customer is predicted to stay."
                )

            if probability is not None:
                left, right = st.columns(2)

                with left:
                    metric_card(
                        "Churn Probability",
                        f"{probability * 100:.1f}%",
                        selected_model
                    )

                with right:
                    gauge = go.Figure(
                        go.Indicator(
                            mode="gauge+number",
                            value=probability * 100,
                            number={"suffix": "%"},
                            title={
                                "text": "Churn Probability"
                            },
                            gauge={
                                "axis": {
                                    "range": [0, 100]
                                },
                                "bar": {
                                    "color": "#8065F5"
                                },
                                "steps": [
                                    {
                                        "range": [0, 50],
                                        "color": "rgba(32,198,183,.18)"
                                    },
                                    {
                                        "range": [50, 100],
                                        "color": "rgba(128,101,245,.18)"
                                    }
                                ]
                            }
                        )
                    )

                    st.plotly_chart(
                        style_plot(gauge),
                        use_container_width=True
                    )

            st.caption(
                "Predictions are estimates based on historical customer patterns."
            )

        except Exception as error:
            st.error(f"Prediction failed: {error}")


# =========================================================
# 8. PROJECT GUIDE
# =========================================================

elif page == "Project Guide":

    hero(
        "QUICK GUIDE",
        "A simple workflow.",
        "Explore the project and understand each stage of the prediction process."
    )

    guide = [
        (
            "01",
            "Explore",
            "Review customer records, features and data quality."
        ),
        (
            "02",
            "Understand",
            "Discover churn patterns through interactive visualizations."
        ),
        (
            "03",
            "Train",
            "Compare Logistic Regression, Decision Tree and Random Forest."
        ),
        (
            "04",
            "Tune",
            "Optimize model parameters using GridSearchCV or RandomizedSearchCV."
        ),
        (
            "05",
            "Evaluate",
            "Review F1-score, recall, precision, accuracy and ROC-AUC."
        ),
        (
            "06",
            "Predict",
            "Enter a customer profile and estimate churn probability."
        )
    ]

    for number, title, description in guide:
        st.markdown(
            f"""
            <div class="panel" style="margin-bottom:12px">
                <span class="panel-number">{number}</span>
                &nbsp;&nbsp;
                <b>{title}</b>
                <p style="margin:7px 0 0;color:{theme['muted']}">
                    {description}
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    section("Run the Application")

    st.code(
        "pip install -r requirements.txt\n"
        "streamlit run app.py",
        language="bash"
    )

    section("Dataset Location")

    st.code(
        "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
    )

    section("Project Notes")

    st.write(
        "CustomerID is excluded from training. TotalCharges is "
        "converted to numeric. Missing values are handled inside "
        "the preprocessing pipeline, and categorical features are "
        "one-hot encoded. Hyperparameter tuning uses training data, "
        "while the held-out test set is reserved for final evaluation."
    )
