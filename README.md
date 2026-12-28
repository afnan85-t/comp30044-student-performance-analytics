# comp30044-student-performance-analytics
# COMP30044 Student Performance Analytics

CRISP-DM predictive analytics project using the 10,000-row synthetic Student Performance dataset (`Student_Performance[1].csv`).

## Files
- `mining_predictive_analytics.ipynb` — Full CRISP-DM workflow (preprocessing, EDA, `GridSearchCV` tuning, evaluation)
- `app.py` — Streamlit web app for interactive predictions
- `scaler.joblib` — Fitted `StandardScaler` artifact
- `best_model.joblib` — Tuned `RandomForestRegressor` (`max_depth=12`, `min_samples_split=5`, `n_estimators=200`, CV R² ≈ 0.9856)
- `requirements.txt` — Python dependencies

## How to Run the App
```bash
pip install -r requirements.txt
streamlit run app.py
