CREATE TABLE IF NOT EXISTS applicants (
    applicant_id SERIAL PRIMARY KEY,
    person_age SMALLINT NOT NULL,
    person_income INTEGER NOT NULL,
    person_home_ownership VARCHAR(20) NOT NULL,
    person_emp_length NUMERIC(6, 2),
    cb_person_default_on_file CHAR(1) NOT NULL,
    cb_person_cred_hist_length SMALLINT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS loan_applications (
    application_id SERIAL PRIMARY KEY,
    applicant_id INTEGER NOT NULL REFERENCES applicants(applicant_id) ON DELETE CASCADE,
    loan_intent VARCHAR(30) NOT NULL,
    loan_grade CHAR(1) NOT NULL,
    loan_amnt INTEGER NOT NULL,
    loan_int_rate NUMERIC(5, 2),
    loan_percent_income NUMERIC(5, 2) NOT NULL,
    loan_status SMALLINT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS model_runs (
    run_id SERIAL PRIMARY KEY,
    model_name VARCHAR(50) NOT NULL,
    accuracy NUMERIC(6, 4) NOT NULL,
    precision_score NUMERIC(6, 4) NOT NULL,
    recall_score NUMERIC(6, 4) NOT NULL,
    f1_score NUMERIC(6, 4) NOT NULL,
    error_rate NUMERIC(6, 4) NOT NULL,
    train_size INTEGER NOT NULL,
    test_size INTEGER NOT NULL,
    query_time_ms NUMERIC(10, 2) NOT NULL,
    trained_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS risk_predictions (
    prediction_id SERIAL PRIMARY KEY,
    application_id INTEGER NOT NULL REFERENCES loan_applications(application_id) ON DELETE CASCADE,
    run_id INTEGER NOT NULL REFERENCES model_runs(run_id) ON DELETE CASCADE,
    predicted_status SMALLINT NOT NULL,
    risk_probability NUMERIC(6, 4) NOT NULL,
    predicted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_loan_applications_applicant_id ON loan_applications(applicant_id);
CREATE INDEX IF NOT EXISTS idx_loan_applications_loan_status ON loan_applications(loan_status);
CREATE INDEX IF NOT EXISTS idx_loan_applications_loan_grade ON loan_applications(loan_grade);
CREATE INDEX IF NOT EXISTS idx_risk_predictions_application_id ON risk_predictions(application_id);
CREATE INDEX IF NOT EXISTS idx_risk_predictions_run_id ON risk_predictions(run_id);