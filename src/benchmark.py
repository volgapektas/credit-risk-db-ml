import json
import time
import pandas as pd
from sqlalchemy import text
from config import get_engine

RELATIONAL_QUERY = """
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

POPULATE_JSONB_QUERY = """
INSERT INTO benchmark_jsonb_docs (payload)
SELECT jsonb_build_object(
    'application_id', l.application_id,
    'applicant', jsonb_build_object(
        'person_age', a.person_age,
        'person_income', a.person_income,
        'person_home_ownership', a.person_home_ownership,
        'person_emp_length', a.person_emp_length,
        'cb_person_default_on_file', a.cb_person_default_on_file,
        'cb_person_cred_hist_length', a.cb_person_cred_hist_length
    ),
    'loan', jsonb_build_object(
        'loan_intent', l.loan_intent,
        'loan_grade', l.loan_grade,
        'loan_amnt', l.loan_amnt,
        'loan_int_rate', l.loan_int_rate,
        'loan_percent_income', l.loan_percent_income,
        'loan_status', l.loan_status
    )
)
FROM loan_applications l
JOIN applicants a ON l.applicant_id = a.applicant_id
WHERE l.loan_status IS NOT NULL;
"""

JSONB_SQL_EXTRACT_QUERY = """
SELECT
    (payload->>'application_id')::INT AS application_id,
    (payload->'applicant'->>'person_age')::SMALLINT AS person_age,
    (payload->'applicant'->>'person_income')::INT AS person_income,
    payload->'applicant'->>'person_home_ownership' AS person_home_ownership,
    (payload->'applicant'->>'person_emp_length')::NUMERIC AS person_emp_length,
    payload->'applicant'->>'cb_person_default_on_file' AS cb_person_default_on_file,
    (payload->'applicant'->>'cb_person_cred_hist_length')::SMALLINT AS cb_person_cred_hist_length,
    payload->'loan'->>'loan_intent' AS loan_intent,
    payload->'loan'->>'loan_grade' AS loan_grade,
    (payload->'loan'->>'loan_amnt')::INT AS loan_amnt,
    (payload->'loan'->>'loan_int_rate')::NUMERIC AS loan_int_rate,
    (payload->'loan'->>'loan_percent_income')::NUMERIC AS loan_percent_income,
    (payload->'loan'->>'loan_status')::SMALLINT AS loan_status
FROM benchmark_jsonb_docs;
"""

JSONB_RAW_QUERY = """
SELECT payload FROM benchmark_jsonb_docs;
"""


def measure_average(fn, runs=5):
    fn()
    times = []
    row_count = 0
    for _ in range(runs):
        start = time.perf_counter()
        df = fn()
        elapsed_ms = (time.perf_counter() - start) * 1000
        times.append(elapsed_ms)
        row_count = len(df)
    return sum(times) / len(times), row_count


def main():
    engine = get_engine()
    with engine.connect() as conn:
        try:
            conn.execute(text("DROP TABLE IF EXISTS benchmark_jsonb_docs;"))
            conn.execute(
                text(
                    """
                    CREATE TABLE benchmark_jsonb_docs (
                        doc_id SERIAL PRIMARY KEY,
                        payload JSONB NOT NULL
                    );
                    """
                )
            )
            conn.execute(text(POPULATE_JSONB_QUERY))
            conn.commit()

            rel_size_bytes = conn.execute(
                text(
                    "SELECT pg_total_relation_size('applicants') + pg_total_relation_size('loan_applications');"
                )
            ).scalar()

            jsonb_size_bytes = conn.execute(
                text("SELECT pg_total_relation_size('benchmark_jsonb_docs');")
            ).scalar()

            rel_ms, rel_rows = measure_average(
                lambda: pd.read_sql_query(text(RELATIONAL_QUERY), conn)
            )

            jsonb_sql_ms, jsonb_sql_rows = measure_average(
                lambda: pd.read_sql_query(text(JSONB_SQL_EXTRACT_QUERY), conn)
            )

            def fetch_and_flatten_jsonb():
                raw_df = pd.read_sql_query(text(JSONB_RAW_QUERY), conn)
                docs = [
                    json.loads(item) if isinstance(item, str) else item
                    for item in raw_df["payload"]
                ]
                return pd.json_normalize(docs)

            jsonb_py_ms, jsonb_py_rows = measure_average(fetch_and_flatten_jsonb)

            rel_mb = rel_size_bytes / (1024 * 1024)
            jsonb_mb = jsonb_size_bytes / (1024 * 1024)

            print("Benchmark Results (5-run average, 32,581 records)")
            print("-" * 65)
            print(
                f"1. Relational Normalized Tables (JOIN) : {rel_ms:8.2f} ms | rows={rel_rows} | size={rel_mb:.2f} MB"
            )
            print(
                f"2. JSONB Document (SQL Extraction)     : {jsonb_sql_ms:8.2f} ms | rows={jsonb_sql_rows} | size={jsonb_mb:.2f} MB"
            )
            print(
                f"3. JSONB Document (Python Flatten)     : {jsonb_py_ms:8.2f} ms | rows={jsonb_py_rows} | size={jsonb_mb:.2f} MB"
            )
            print("-" * 65)
            print(
                f"Relational vs JSONB (SQL) speedup      : {jsonb_sql_ms / rel_ms:.2f}x"
            )
            print(
                f"Relational vs JSONB (Python) speedup   : {jsonb_py_ms / rel_ms:.2f}x"
            )
            print(
                f"Storage overhead (JSONB vs Relational) : {jsonb_mb / rel_mb:.2f}x"
            )
        finally:
            conn.execute(text("DROP TABLE IF EXISTS benchmark_jsonb_docs;"))
            conn.commit()
    engine.dispose()


if __name__ == "__main__":
    main()