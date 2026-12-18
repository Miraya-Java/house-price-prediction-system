from pathlib import Path
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

st.set_page_config(page_title="House Price Predictor", page_icon="🏡", layout="wide")
DATA_PATH = Path(__file__).parent / "modified_data.csv"

NUMERIC_FEATURES = [
    "bedrooms", "bathrooms", "sqft_living", "sqft_lot", "floors",
    "waterfront", "view", "condition", "sqft_above", "sqft_basement",
    "yr_built", "yr_renovated",
]
CATEGORICAL_FEATURES = ["city", "statezip"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "price"

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    required = FEATURES + [TARGET]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing)}")
    df = df[required].dropna().copy()
    df["city"] = df["city"].astype(str)
    df["statezip"] = df["statezip"].astype(str)
    return df

@st.cache_resource
def train_model():
    df = load_data()
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", "passthrough", NUMERIC_FEATURES),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(
            n_estimators=250, min_samples_leaf=2, random_state=42, n_jobs=-1
        )),
    ])
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    return model, mean_absolute_error(y_test, predictions), r2_score(y_test, predictions), len(df)

st.title("🏡 House Price Prediction System")
st.caption("Estimate a property's sale price using a machine-learning model trained on the supplied housing dataset.")

try:
    data = load_data()
    model, mae, r2, row_count = train_model()
except Exception as exc:
    st.error(f"The app could not load or train the model: {exc}")
    st.stop()

with st.sidebar:
    st.header("Property details")
    city_options = sorted(data["city"].unique().tolist())
    city = st.selectbox("City", city_options, index=city_options.index("Seattle") if "Seattle" in city_options else 0)
    zip_options = sorted(data.loc[data.city == city, "statezip"].unique().tolist())
    if not zip_options:
        zip_options = sorted(data["statezip"].unique().tolist())
    statezip = st.selectbox("ZIP code", zip_options)
    bedrooms = st.number_input("Bedrooms", min_value=0, max_value=15, value=3, step=1)
    bathrooms = st.number_input("Bathrooms", min_value=0.0, max_value=10.0, value=2.0, step=0.5)
    sqft_living = st.number_input("Living area (sq ft)", min_value=100, max_value=20000, value=1800, step=50)
    sqft_lot = st.number_input("Lot area (sq ft)", min_value=100, max_value=500000, value=5000, step=100)
    floors = st.selectbox("Floors", [1.0, 1.5, 2.0, 2.5, 3.0], index=1)
    waterfront = st.selectbox("Waterfront property?", [0, 1], format_func=lambda x: "Yes" if x else "No")
    view = st.slider("View rating", 0, 4, 0)
    condition = st.slider("Condition rating", 1, 5, 3)
    sqft_above = st.number_input("Area above ground (sq ft)", min_value=0, max_value=20000, value=1500, step=50)
    sqft_basement = st.number_input("Basement area (sq ft)", min_value=0, max_value=10000, value=max(0, sqft_living-1500), step=50)
    yr_built = st.number_input("Year built", min_value=1800, max_value=2026, value=1990, step=1)
    yr_renovated = st.number_input("Year renovated (0 if never)", min_value=0, max_value=2026, value=0, step=1)
    predict_clicked = st.button("Predict house price", type="primary", use_container_width=True)

left, right = st.columns([1.2, 1])
with left:
    st.subheader("Your estimate")
    st.write("Enter the property details in the sidebar, then select **Predict house price**.")
    if predict_clicked:
        input_row = pd.DataFrame([{
            "bedrooms": bedrooms, "bathrooms": bathrooms, "sqft_living": sqft_living,
            "sqft_lot": sqft_lot, "floors": floors, "waterfront": waterfront,
            "view": view, "condition": condition, "sqft_above": sqft_above,
            "sqft_basement": sqft_basement, "yr_built": yr_built,
            "yr_renovated": yr_renovated, "city": city, "statezip": statezip,
        }], columns=FEATURES)
        estimate = float(model.predict(input_row)[0])
        st.metric("Estimated sale price", f"${estimate:,.0f} USD")
        st.caption("This is a model estimate, not a formal appraisal or guaranteed market price.")
with right:
    st.subheader("Model information")
    st.metric("Training records", f"{row_count:,}")
    st.metric("Mean absolute error (test set)", f"${mae:,.0f} USD")
    st.metric("R² score (test set)", f"{r2:.3f}")
    st.caption("Evaluation uses a held-out 20% test split. Results depend on the supplied dataset and may not generalize to other regions or current market conditions.")

st.divider()
st.subheader("About this project")
st.write(
    "The app trains a Random Forest regression model from the included CSV dataset. "
    "It uses property size, rooms, condition, location, and related features to estimate sale price. "
    "The columns `price_per_sqft` and `date` are intentionally excluded from model inputs; "
    "`price_per_sqft` is derived from the target price and could leak the answer into training."
)
st.caption("Dataset scope: the supplied records are for cities and ZIP codes in Washington State, USA. Predictions are shown in US dollars.")
