from pathlib import Path
import pandas as pd
from psycopg2.extras import execute_values
from config import get_connection

CSV_PATH = Path(__file__).resolve().parent.parent / "data" / "credit_risk_dataset.csv"


def to_nullable_float(value):
    if pd.isna(value):
        return None
    return float(value)


def main():
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {CSV_PATH}")

    conn = get_connection()
    cur = conn.cursor()

    try:
        cur.execute("SELECT COUNT(*) FROM applicants;")
        existing_count = cur.fetchone()[0]
        if existing_count > 0:
            print(f"Database already has {existing_count} applicants. Skipping ingestion.")
            return

        df = pd.read_csv(CSV_PATH)
        print(f"Loaded {len(df)} rows from {CSV_PATH.name}")

        applicant_rows = [
            (
                int(row.person_age),
                int(row.person_income),
                str(row.person_home_ownership),
                to_nullable_float(row.person_emp_length),
                str(row.cb_person_default_on_file),
                int(row.cb_person_cred_hist_length),
            )
            for row in df.itertuples(index=False)
        ]

        inserted_ids = execute_values(
            cur,
            """
            INSERT INTO applicants (
                person_age,
                person_income,
                person_home_ownership,
                person_emp_length,
                cb_person_default_on_file,
                cb_person_cred_hist_length
            )
            VALUES %s
            RETURNING applicant_id;
            """,
            applicant_rows,
            page_size=1000,
            fetch=True,
        )

        applicant_ids = [row[0] for row in inserted_ids]

        loan_rows = [
            (
                applicant_ids[idx],
                str(row.loan_intent),
                str(row.loan_grade),
                int(row.loan_amnt),
                to_nullable_float(row.loan_int_rate),
                float(row.loan_percent_income),
                int(row.loan_status),
            )
            for idx, row in enumerate(df.itertuples(index=False))
        ]

        execute_values(
            cur,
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
            VALUES %s;
            """,
            loan_rows,
            page_size=1000,
        )

        conn.commit()
        print(f"Inserted {len(applicant_ids)} applicants and {len(loan_rows)} loan applications.")
    except Exception:
        conn.rollback()
        raise
    finally:
        cur.close()
        conn.close()


if __name__ == "__main__":
    main()