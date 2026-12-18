# House Price Prediction System

A beginner-friendly Streamlit application that trains a Random Forest regression model from `modified_data.csv` and predicts an estimated house sale price from property details.

## Run locally

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Create a public GitHub repository and upload `app.py`, `modified_data.csv`, `requirements.txt`, and this README.
2. Sign in to Streamlit Community Cloud with GitHub.
3. Choose **Create app**, select the repository and branch, and set the main file path to `app.py`.
4. Deploy. Streamlit will provide a public `*.streamlit.app` URL after the build succeeds.

## Dataset notes

The included dataset has 4,600 rows and 18 columns. It describes housing records from Washington State, USA. The model predicts `price` in USD. The derived `price_per_sqft` column is excluded to avoid target leakage.

## Limitations

This is an educational project, not a professional appraisal tool. Its predictions reflect the historical supplied dataset and should not be treated as current market valuations.
