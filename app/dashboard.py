from pathlib import Path
import sys
import joblib
import pandas as pd
import streamlit as st
from sqlalchemy import text

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "src"))

from config import get_connection, get_engine

MODEL_PATH = ROOT_DIR / "models" / "best_model.joblib"

st.set_page_config(page_title="Credit Risk Prediction System", layout="wide")


@st.cache_resource
def load_model_artifact():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


def query_df(sql, params=None):
    engine = get_engine()
    with engine.connect() as conn:
        df = pd.read_sql_query(text(sql), conn, params=params)
    engine.dispose()
    return df


def save_live_application_and_predict(payload, artifact):
    model = artifact["model"]
    run_id = artifact["run_id"]
    feature_columns = artifact["feature_columns"]

    input_df = pd.DataFrame([payload])[feature_columns]
    predicted_status = int(model.predict(input_df)[0])
    risk_probability = round(float(model.predict_proba(input_df)[0, 1]), 4)

    conn = get_connection()
    cur = conn.cursor()
    try:
        cur.execute(
            """
            INSERT INTO applicants (
                person_age,
                person_income,
                person_home_ownership,
                person_emp_length,
                cb_person_default_on_file,
                cb_person_cred_hist_length
            )
            VALUES (%s, %s, %s, %s, %s, %s)
            RETURNING applicant_id;
            """,
            (
                payload["person_age"],
                payload["person_income"],
                payload["person_home_ownership"],
                payload["person_emp_length"],
                payload["cb_person_default_on_file"],
                payload["cb_person_cred_hist_length"],
            ),
        )
        applicant_id = cur.fetchone()[0]

        cur.execute(
            """
            INSERT INTO loan_applications (
                applicant_id,
                loan_intent,
                loan_grade,
                loan_amnt,
                loan_int_rate,
                loan_percent_income,
                loan_status
            )
            VALUES (%s, %s, %s, %s, %s, %s, NULL)
            RETURNING application_id;
            """,
            (
                applicant_id,
                payload["loan_intent"],
                payload["loan_grade"],
                payload["loan_amnt"],
                payload["loan_int_rate"],
                payload["loan_percent_income"],
            ),
        )
        application_id = cur.fetchone()[0]

        cur.execute(
            """
            INSERT INTO risk_predictions (
                application_id,
                run_id,
                predicted_status,
                risk_probability
            )
            VALUES (%s, %s, %s, %s)
            RETURNING prediction_id;
            """,
            (application_id, run_id, predicted_status, risk_probability),
        )
        prediction_id = cur.fetchone()[0]

        conn.commit()
        return {
            "applicant_id": applicant_id,
            "application_id": application_id,
            "prediction_id": prediction_id,
            "predicted_status": predicted_status,
            "risk_probability": risk_probability,
        }
    except Exception:
        conn.rollback()
        raise
    finally:
        cur.close()
        conn.close()


st.title("Credit Risk Prediction System")

artifact = load_model_artifact()

tab_overview, tab_predictions, tab_live = st.tabs(
    ["Overview & Model Metrics", "Stored Predictions", "Live Risk Scoring"]
)

with tab_overview:
    counts = query_df(
        """
        SELECT
            (SELECT COUNT(*) FROM applicants) AS applicants_count,
            (SELECT COUNT(*) FROM loan_applications) AS applications_count,
            (SELECT COUNT(*) FROM risk_predictions) AS predictions_count;
        """
    ).iloc[0]

    runs_df = query_df(
        """
        SELECT
            run_id,
            model_name,
            accuracy,
            precision_score,
            recall_score,
            f1_score,
            error_rate,
            train_size,
            test_size,
            query_time_ms,
            trained_at
        FROM model_runs
        ORDER BY f1_score DESC, run_id DESC;
        """
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Applicants in DB", f"{int(counts['applicants_count']):,}")
    col2.metric("Loan Applications", f"{int(counts['applications_count']):,}")
    col3.metric("Stored Predictions", f"{int(counts['predictions_count']):,}")
    if not runs_df.empty:
        col4.metric("Best F1-Score", f"{float(runs_df.iloc[0]['f1_score']):.4f}")
    else:
        col4.metric("Best F1-Score", "N/A")

    st.subheader("Model Evaluation Runs (PostgreSQL: model_runs)")
    st.dataframe(runs_df, hide_index=True)

    dist_df = query_df(
        """
        SELECT
            CASE
                WHEN predicted_status = 1 THEN 'High Risk (1)'
                ELSE 'Low Risk (0)'
            END AS risk_class,
            COUNT(*) AS total_count,
            ROUND(AVG(risk_probability), 4) AS avg_probability
        FROM risk_predictions
        GROUP BY predicted_status
        ORDER BY predicted_status;
        """
    )

    if not dist_df.empty:
        st.subheader("Prediction Distribution (PostgreSQL: risk_predictions)")
        chart_col, table_col = st.columns([2, 1])
        with chart_col:
            st.bar_chart(dist_df.set_index("risk_class")["total_count"])
        with table_col:
            st.dataframe(dist_df, hide_index=True)

with tab_predictions:
    st.subheader("Explore Predictions Stored in PostgreSQL")
    f_col1, f_col2, f_col3 = st.columns(3)
    with f_col1:
        risk_filter = st.selectbox(
            "Predicted Risk", ["All", "High Risk (1)", "Low Risk (0)"]
        )
    with f_col2:
        grade_filter = st.selectbox(
            "Loan Grade", ["All", "A", "B", "C", "D", "E", "F", "G"]
        )
    with f_col3:
        min_prob = st.slider("Minimum Risk Probability", 0.0, 1.0, 0.0, 0.05)

    conditions = ["rp.risk_probability >= :min_prob"]
    params = {"min_prob": min_prob}

    if risk_filter == "High Risk (1)":
        conditions.append("rp.predicted_status = 1")
    elif risk_filter == "Low Risk (0)":
        conditions.append("rp.predicted_status = 0")

    if grade_filter != "All":
        conditions.append("l.loan_grade = :loan_grade")
        params["loan_grade"] = grade_filter

    where_clause = " AND ".join(conditions)

    pred_df = query_df(
        f"""
        SELECT
            rp.prediction_id,
            rp.application_id,
            a.person_age,
            a.person_income,
            a.person_home_ownership,
            l.loan_intent,
            l.loan_grade,
            l.loan_amnt,
            l.loan_int_rate,
            l.loan_status AS actual_status,
            rp.predicted_status,
            rp.risk_probability,
            rp.predicted_at
        FROM risk_predictions rp
        JOIN loan_applications l ON rp.application_id = l.application_id
        JOIN applicants a ON l.applicant_id = a.applicant_id
        WHERE {where_clause}
        ORDER BY rp.prediction_id DESC
        LIMIT 200;
        """,
        params=params,
    )

    st.write(f"Showing {len(pred_df)} latest matching records from PostgreSQL")
    st.dataframe(pred_df, hide_index=True)

with tab_live:
    st.subheader("Score a New Loan Application & Save to PostgreSQL")

    if artifact is None:
        st.error("Model file not found. Run `python src/train_and_predict.py` first.")
    else:
        st.info(
            f"Active model: **{artifact['model_name']}** (run_id={artifact['run_id']})"
        )
        with st.form("live_scoring_form"):
            c1, c2 = st.columns(2)
            with c1:
                person_age = st.number_input("Age", min_value=18, max_value=100, value=28)
                person_income = st.number_input(
                    "Annual Income ($)", min_value=1000, max_value=10000000, value=55000, step=1000
                )
                person_home_ownership = st.selectbox(
                    "Home Ownership", ["RENT", "MORTGAGE", "OWN", "OTHER"]
                )
                person_emp_length = st.number_input(
                    "Employment Length (years)", min_value=0.0, max_value=60.0, value=4.0, step=0.5
                )
                cb_person_default_on_file = st.selectbox(
                    "Historical Default on File", ["N", "Y"]
                )
            with c2:
                cb_person_cred_hist_length = st.number_input(
                    "Credit History Length (years)", min_value=1, max_value=50, value=4
                )
                loan_intent = st.selectbox(
                    "Loan Intent",
                    [
                        "PERSONAL",
                        "EDUCATION",
                        "MEDICAL",
                        "VENTURE",
                        "HOMEIMPROVEMENT",
                        "DEBTCONSOLIDATION",
                    ],
                )
                loan_grade = st.selectbox("Loan Grade", ["A", "B", "C", "D", "E", "F", "G"])
                loan_amnt = st.number_input(
                    "Loan Amount ($)", min_value=500, max_value=100000, value=10000, step=500
                )
                loan_int_rate = st.number_input(
                    "Interest Rate (%)", min_value=1.0, max_value=40.0, value=11.5, step=0.1
                )

            submitted = st.form_submit_button("Predict & Save to Database")

        if submitted:
            loan_percent_income = min(round(loan_amnt / max(person_income, 1), 2), 999.99)
            payload = {
                "person_age": int(person_age),
                "person_income": int(person_income),
                "person_home_ownership": person_home_ownership,
                "person_emp_length": float(person_emp_length),
                "cb_person_default_on_file": cb_person_default_on_file,
                "cb_person_cred_hist_length": int(cb_person_cred_hist_length),
                "loan_intent": loan_intent,
                "loan_grade": loan_grade,
                "loan_amnt": int(loan_amnt),
                "loan_int_rate": float(loan_int_rate),
                "loan_percent_income": float(loan_percent_income),
            }

            result = save_live_application_and_predict(payload, artifact)

            if result["predicted_status"] == 1:
                st.error(
                    f"High Credit Risk — Probability: {result['risk_probability'] * 100:.2f}%"
                )
            else:
                st.success(
                    f"Low Credit Risk — Probability: {result['risk_probability'] * 100:.2f}%"
                )

            st.write(
                f"Saved to PostgreSQL -> applicant_id: `{result['applicant_id']}`, "
                f"application_id: `{result['application_id']}`, "
                f"prediction_id: `{result['prediction_id']}`"
            )