
import pandas as pd  
import numpy as np 


from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer 


def load_data(file_path):
    df = pd.read_csv(file_path)
    return clean_data(df)


def clean_data(df):
    df = df.copy()

    df.columns = df.columns.str.strip()

    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(
            df["TotalCharges"], errors="coerce"
        )

    df.replace(r"^\s*$", np.nan, regex=True, inplace=True)
    df.drop_duplicates(inplace=True)
    df.dropna(subset=["Churn"], inplace=True)

    df["Churn"] = df["Churn"].astype(str).str.strip().map({
        "Yes": 1,
        "No": 0
    })

    df.dropna(subset=["Churn"], inplace=True)

    if "customerID" in df.columns:
        df.drop(columns=["customerID"], inplace=True)

    df["Churn"] = df["Churn"].astype(int)

    return df


def get_feature_columns(df):
    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    numeric_features = X.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    return X, y, numeric_features, categorical_features


def build_preprocessor(numeric_features, categorical_features):
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    return preprocessor


def split_data(df, test_size=0.2, random_state=42):
    X, y, numeric_features, categorical_features = get_feature_columns(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    preprocessor = build_preprocessor(
        numeric_features,
        categorical_features
    )

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        preprocessor
    )
