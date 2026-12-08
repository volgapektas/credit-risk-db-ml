from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
from psycopg2.extras import execute_values
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sqlalchemy import text
from config import get_connection, get_engine

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "best_model.joblib"

FETCH_QUERY = """
SELECT
    l.application_id,
    a.person_age,
    a.person_income,
    a.person_home_ownership,
    a.person_emp_length,
    a.cb_person_default_on_file,
    a.cb_person_cred_hist_length,
    l.loan_intent,
    l.loan_grade,
    l.loan_amnt,
    l.loan_int_rate,
    l.loan_percent_income,
    l.loan_status
FROM loan_applications l
JOIN applicants a ON l.applicant_id = a.applicant_id
WHERE l.loan_status IS NOT NULL;
"""

NUMERICAL_FEATURES = [
    "person_age",
    "person_income",
    "person_emp_length",
    "cb_person_cred_hist_length",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
]

CATEGORICAL_FEATURES = [
    "person_home_ownership",
    "cb_person_default_on_file",
    "loan_intent",
    "loan_grade",
]


def load_data_from_db():
    engine = get_engine()
    start_time = time.perf_counter()
    with engine.connect() as conn:
        df = pd.read_sql_query(text(FETCH_QUERY), conn)
    query_time_ms = (time.perf_counter() - start_time) * 1000
    engine.dispose()
    return df, query_time_ms


def clean_data(df):
    cleaned = df[df["person_age"] <= 100].copy()
    cleaned.loc[cleaned["person_emp_length"] > 60, "person_emp_length"] = np.nan
    return cleaned


def build_preprocessor():
    num_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipeline, NUMERICAL_FEATURES),
            ("cat", cat_pipeline, CATEGORICAL_FEATURES),
        ]
    )


def save_model_run(cur, model_name, metrics, train_size, test_size, query_time_ms):
    cur.execute(
        """
        INSERT INTO model_runs (
            model_name,
            accuracy,
            precision_score,
            recall_score,
            f1_score,
            error_rate,
            train_size,
            test_size,
            query_time_ms
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        RETURNING run_id;
        """,
        (
            model_name,
            round(float(metrics["accuracy"]), 4),
            round(float(metrics["precision"]), 4),
            round(float(metrics["recall"]), 4),
            round(float(metrics["f1"]), 4),
            round(float(metrics["error_rate"]), 4),
            int(train_size),
            int(test_size),
            round(float(query_time_ms), 2),
        ),
    )
    return cur.fetchone()[0]


def save_predictions(cur, run_id, app_ids, preds, probs):
    rows = [
        (int(app_id), int(run_id), int(pred), round(float(prob), 4))
        for app_id, pred, prob in zip(app_ids, preds, probs)
    ]
    execute_values(
        cur,
        """
        INSERT INTO risk_predictions (
            application_id,
            run_id,
            predicted_status,
            risk_probability
        )
        VALUES %s;
        """,
        rows,
        page_size=1000,
    )


def main():
    df, query_time_ms = load_data_from_db()
    print(f"Fetched {len(df)} rows from PostgreSQL in {query_time_ms:.2f} ms")

    df = clean_data(df)
    print(f"Rows after outlier cleaning: {len(df)}")

    feature_cols = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
    X = df[feature_cols]
    y = df["loan_status"].astype(int)
    app_ids = df["application_id"].values

    X_train, X_test, y_train, y_test, _, test_app_ids = train_test_split(
        X, y, app_ids, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=150, random_state=42, n_jobs=-1
        ),
    }

    conn = get_connection()
    cur = conn.cursor()

    best_f1 = -1.0
    best_artifact = None
    best_preds = None
    best_probs = None

    try:
        for name, clf in models.items():
            pipeline = Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor()),
                    ("classifier", clf),
                ]
            )
            pipeline.fit(X_train, y_train)
            preds = pipeline.predict(X_test)
            probs = pipeline.predict_proba(X_test)[:, 1]

            acc = accuracy_score(y_test, preds)
            metrics = {
                "accuracy": acc,
                "precision": precision_score(y_test, preds),
                "recall": recall_score(y_test, preds),
                "f1": f1_score(y_test, preds),
                "error_rate": 1.0 - acc,
            }

            run_id = save_model_run(
                cur, name, metrics, len(X_train), len(X_test), query_time_ms
            )

            print(
                f"[{name}] run_id={run_id} | "
                f"Accuracy={metrics['accuracy']:.4f} | "
                f"Precision={metrics['precision']:.4f} | "
                f"Recall={metrics['recall']:.4f} | "
                f"F1={metrics['f1']:.4f} | "
                f"Error={metrics['error_rate']:.4f}"
            )

            if metrics["f1"] > best_f1:
                best_f1 = metrics["f1"]
                best_artifact = {
                    "model": pipeline,
                    "model_name": name,
                    "run_id": int(run_id),
                    "feature_columns": feature_cols,
                }
                best_preds = preds
                best_probs = probs

        save_predictions(
            cur, best_artifact["run_id"], test_app_ids, best_preds, best_probs
        )
        conn.commit()

        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(best_artifact, MODEL_PATH)

        print(
            f"Saved {len(test_app_ids)} predictions to risk_predictions for "
            f"{best_artifact['model_name']} (run_id={best_artifact['run_id']})."
        )
        print(f"Saved model artifact to {MODEL_PATH}")
    except Exception:
        conn.rollback()
        raise
    finally:
        cur.close()
        conn.close()


if __name__ == "__main__":
    main()