# Credit Risk Prediction System

This project is a credit risk prediction application built with PostgreSQL, Scikit-Learn, and Streamlit. The main goal is to connect a machine learning model directly to a relational database with a two-way data flow. Instead of loading a CSV file during training or prediction, the application reads data directly from PostgreSQL using SQL queries and saves model metrics and prediction results back into the database.

## Project Goals

In this project, the following steps are implemented:

1. Storing the dataset in a normalized PostgreSQL database instead of using flat CSV files.
2. Fetching the training data directly from PostgreSQL with SQL JOIN queries.
3. Cleaning and preprocessing the data before training.
4. Training and comparing two classification models (Logistic Regression and Random Forest).
5. Saving model metrics and prediction outputs back to PostgreSQL.
6. Displaying the results and scoring new loan applications through a Streamlit web interface.
7. Comparing normalized relational tables with JSONB document storage in terms of query speed and disk usage.

## System Architecture

The application runs on a single machine using Docker for PostgreSQL and a local Python environment for the machine learning pipeline and web interface.

```mermaid
flowchart LR
    CSV[(credit_risk_dataset.csv)] -->|One-time import| PG[(PostgreSQL 16)]
    PG -->|SQL JOIN query| ML[Scikit-Learn Training]
    ML -->|Save metrics and predictions| PG
    ML -->|Save model file| MODEL[best_model.joblib]
    PG <-->|Read predictions and insert new data| UI[Streamlit App]
    MODEL -->|Live prediction| UI
```

The raw CSV file is only used once by `src/ingest_data.py` to load the initial 32,581 records into PostgreSQL. After that step, all training, benchmarking, and live predictions work directly with the database.

## Database Design

The database (`credit_risk_db`) is created with `db/init.sql` and uses four normalized tables in Third Normal Form (3NF):

```mermaid
erDiagram
    APPLICANTS ||--o{ LOAN_APPLICATIONS : submits
    LOAN_APPLICATIONS ||--o{ RISK_PREDICTIONS : evaluated_by
    MODEL_RUNS ||--o{ RISK_PREDICTIONS : generates

    APPLICANTS {
        int applicant_id PK
        smallint person_age
        int person_income
        varchar person_home_ownership
        numeric person_emp_length
        char cb_person_default_on_file
        smallint cb_person_cred_hist_length
        timestamp created_at
    }

    LOAN_APPLICATIONS {
        int application_id PK
        int applicant_id FK
        varchar loan_intent
        char loan_grade
        int loan_amnt
        numeric loan_int_rate
        numeric loan_percent_income
        smallint loan_status
        timestamp applied_at
    }

    MODEL_RUNS {
        int run_id PK
        varchar model_name
        numeric accuracy
        numeric precision_score
        numeric recall_score
        numeric f1_score
        numeric error_rate
        int train_size
        int test_size
        numeric query_time_ms
        timestamp trained_at
    }

    RISK_PREDICTIONS {
        int prediction_id PK
        int application_id FK
        int run_id FK
        smallint predicted_status
        numeric risk_probability
        timestamp predicted_at
    }
```

Why this structure was chosen:

- `applicants` holds personal and credit history details, while `loan_applications` holds loan details. Separating them prevents repeating applicant information if one person applies for more than one loan.
- Historical loan records have a known `loan_status` (`0` for non-default, `1` for default). New applications added from the web form are saved with `loan_status = NULL` so they do not mix with labeled training data.
- `model_runs` stores the evaluation metrics and SQL query time for each training run.
- `risk_predictions` links each prediction to both the loan application and the model run that produced it.
- B-tree indexes are added on foreign keys and frequently filtered columns (`applicant_id`, `loan_grade`, `loan_status`, `application_id`, `run_id`, `predicted_status`) to keep joins and dashboard filters fast.

### SQL Query Used for Training

The training script (`src/train_and_predict.py`) pulls labeled records directly from PostgreSQL using this query:

```sql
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
INNER JOIN applicants a ON l.applicant_id = a.applicant_id
WHERE l.loan_status IS NOT NULL;
```

## Machine Learning Pipeline and Results

After fetching the 32,581 labeled rows from PostgreSQL in 162.04 ms, the following preprocessing steps are applied:

- Removed 5 outlier rows where age was over 100 or employment length was over 60 years (leaving 32,576 rows).
- Split the data into 80% training (26,060 rows) and 20% testing (6,516 rows) using stratified sampling (`random_state=42`).
- Filled missing numerical values with the median and scaled them using `StandardScaler`.
- Filled missing categorical values with the most frequent category and encoded them with `OneHotEncoder`.

All preprocessing steps run inside a Scikit-Learn `Pipeline` so statistics are only calculated on the training set.

### Model Comparison

| Run ID | Model               | Accuracy | Precision | Recall | F1-Score | Error Rate | SQL Fetch Time |
| :----- | :------------------ | :------- | :-------- | :----- | :------- | :--------- | :------------- |
| 2      | Random Forest       | 0.9334   | 0.9705    | 0.7166 | 0.8244   | 0.0666     | 162.04 ms      |
| 1      | Logistic Regression | 0.8672   | 0.7635    | 0.5675 | 0.6511   | 0.1328     | 162.04 ms      |

Random Forest performed clearly better than Logistic Regression on every metric, with an F1-score of 0.8244 and an error rate of 0.0666. Because of this, Random Forest (`run_id=2`) was selected as the active model, saved to `models/best_model.joblib`, and its 6,516 test predictions were written back to the `risk_predictions` table.

## Relational Tables vs. JSONB Benchmark

To see how the database data structure affects data processing speed and storage size, `src/benchmark.py` copies all 32,581 records into a PostgreSQL `JSONB` document table and compares retrieval time (average of 5 runs after a warm-up query) and total disk space:

| Storage Method                         | Avg. Query + Flatten Time | Disk Space | Speed Comparison   |
| :------------------------------------- | :------------------------ | :--------- | :----------------- |
| Relational Tables (SQL JOIN)           | 112.49 ms                 | 7.66 MB    | Fastest (baseline) |
| JSONB Document (SQL extraction)        | 140.84 ms                 | 16.65 MB   | 1.25x slower       |
| JSONB Document (Pandas json_normalize) | 322.45 ms                 | 16.65 MB   | 2.87x slower       |

Model accuracy does not change between the two structures because the final feature table is the same. However, normalized relational tables were faster to load for training (1.25x faster than SQL JSONB extraction and 2.87x faster than flattening JSON in Python) and used less than half the disk space (7.66 MB vs. 16.65 MB) because JSONB repeats field names in every row.

## Dashboard Screenshots

The Streamlit dashboard (`app/dashboard.py`) connects directly to PostgreSQL and the saved Random Forest model.

### Overview and Model Metrics

Shows total database counts, model evaluation results from `model_runs`, and the prediction distribution from `risk_predictions`.

![Overview and Model Metrics](docs/screenshots/01_overview_metrics.png)

### Live Risk Scoring

Allows entering a new loan application, predicts the default risk in real time, and saves the new applicant, application, and prediction to PostgreSQL in a single transaction.

Low risk example (`0.00%` probability):
![Live Low Risk Scoring](docs/screenshots/02_live_low_risk.png)

High risk example (`98.67%` probability):
![Live High Risk Scoring](docs/screenshots/03_live_high_risk.png)

### Stored Predictions and Filtering

Displays predictions read directly from PostgreSQL. Newly submitted live applications appear at the top with `actual_status = None`, and records can be filtered by predicted risk, loan grade, and minimum probability.

All recent predictions:
![Stored Predictions All](docs/screenshots/04_stored_predictions_all.png)

Filtered by high risk:
![Stored Predictions High Risk](docs/screenshots/05_stored_predictions_high_risk.png)

Filtered by high risk, grade D, and probability >= 0.80:
![Stored Predictions Multi Filter](docs/screenshots/06_stored_predictions_multi_filter.png)

## Project Structure

```text
credit-risk-db-ml/
├── app/
│   └── dashboard.py
├── data/
│   └── credit_risk_dataset.csv
├── db/
│   ├── init.sql
│   └── queries.sql
├── docs/
│   └── screenshots/
├── models/
│   └── best_model.joblib
├── src/
│   ├── config.py
│   ├── ingest_data.py
│   ├── train_and_predict.py
│   └── benchmark.py
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## How to Run

### Requirements

- Docker Desktop
- Python 3.10+
- Credit Risk Dataset (`credit_risk_dataset.csv`) placed inside `data/`

### Setup Steps

1. Start PostgreSQL with Docker (this automatically creates the tables and indexes from `db/init.sql`):

   ```bash
   docker compose up -d
   ```

2. Create a virtual environment and install Python packages:

   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

3. Load the dataset into PostgreSQL (one-time step):

   ```bash
   python src/ingest_data.py
   ```

4. Train the models and save results back to PostgreSQL:

   ```bash
   python src/train_and_predict.py
   ```

5. Run the relational vs. JSONB benchmark (optional):

   ```bash
   python src/benchmark.py
   ```

6. Start the Streamlit web interface:
   ```bash
   streamlit run app/dashboard.py
   ```

Open `http://localhost:8501` in your browser.
