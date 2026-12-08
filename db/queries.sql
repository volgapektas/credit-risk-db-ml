SELECT run_id, model_name, accuracy, precision_score, recall_score, f1_score, error_rate, query_time_ms, trained_at
FROM model_runs
ORDER BY run_id DESC;

SELECT
    rp.prediction_id,
    rp.application_id,
    a.person_age,
    a.person_income,
    l.loan_amnt,
    l.loan_grade,
    l.loan_status AS actual_status,
    rp.predicted_status,
    rp.risk_probability
FROM risk_predictions rp
JOIN loan_applications l ON rp.application_id = l.application_id
JOIN applicants a ON l.applicant_id = a.applicant_id
ORDER BY rp.risk_probability DESC
LIMIT 10;

SELECT
    predicted_status,
    COUNT(*) AS total_predictions,
    ROUND(AVG(risk_probability), 4) AS avg_risk_probability
FROM risk_predictions
GROUP BY predicted_status;