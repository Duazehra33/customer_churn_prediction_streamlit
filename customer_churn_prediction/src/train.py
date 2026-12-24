
try:
    import joblib  # type: ignore[import-not-found]
except ImportError:
    import pickle

    class joblib:
        @staticmethod
        def dump(value, filename):
            with open(filename, "wb") as file:
                pickle.dump(value, file)

        @staticmethod
        def load(filename):
            with open(filename, "rb") as file:
                return pickle.load(file)

import pandas as pd

from pathlib import Path

from sklearn.pipeline import Pipeline  # type: ignore[import-not-found]
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV

from src.preprocessing import split_data
from src.evaluate import evaluate_model


MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)


def get_models():
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        ),

        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced",
            random_state=42
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )
    }


def train_model(X_train, y_train, preprocessor, model):
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])

    pipeline.fit(X_train, y_train)

    return pipeline


def train_all_models(df):
    X_train, X_test, y_train, y_test, preprocessor = split_data(df)

    results = []
    trained_models = {}

    for name, model in get_models().items():
        pipeline = train_model(
            X_train,
            y_train,
            preprocessor,
            model
        )

        metrics = evaluate_model(
            pipeline,
            X_test,
            y_test
        )

        metrics["Model"] = name

        results.append(metrics)
        trained_models[name] = pipeline

    comparison = pd.DataFrame(results)

    best_name = comparison.sort_values(
        "F1 Score",
        ascending=False
    ).iloc[0]["Model"]

    best_model = trained_models[best_name]

    joblib.dump(
        best_model,
        MODEL_DIR / "best_churn_pipeline.joblib"
    )

    comparison.to_csv(
        "reports/model_comparison.csv",
        index=False
    )

    return comparison, trained_models, best_name, X_test, y_test


def tune_model(df, model_name="Random Forest"):
    X_train, X_test, y_train, y_test, preprocessor = split_data(df)

    models = get_models()
    model = models[model_name]

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])

    parameter_grids = {
        "Logistic Regression": {
            "classifier__C": [0.01, 0.1, 1, 10]
        },

        "Decision Tree": {
            "classifier__max_depth": [3, 5, 10, None],
            "classifier__min_samples_split": [2, 5, 10]
        },

        "Random Forest": {
            "classifier__n_estimators": [100, 200, 300],
            "classifier__max_depth": [5, 10, None],
            "classifier__min_samples_split": [2, 5]
        }
    }

    grid_search = GridSearchCV(
        pipeline,
        parameter_grids[model_name],
        cv=3,
        scoring="f1",
        n_jobs=-1
    )

    grid_search.fit(X_train, y_train)

    joblib.dump(
        grid_search.best_estimator_,
        MODEL_DIR / "best_churn_pipeline.joblib"
    )

    metrics = evaluate_model(
        grid_search.best_estimator_,
        X_test,
        y_test
    )

    return grid_search, metrics, X_test, y_test


def save_model(model, filename="best_churn_pipeline.joblib"):
    joblib.dump(model, MODEL_DIR / filename)


def load_model(filename="best_churn_pipeline.joblib"):
    return joblib.load(MODEL_DIR / filename)
