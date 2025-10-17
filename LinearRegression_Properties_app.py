import streamlit as st
import pandas as pd
import numpy as np
import logging
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error

# ---------------------------------------------------
# 1️⃣ Logging Configuration
# ---------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    filename="price_prediction.log",
    filemode="a"
)

# ---------------------------------------------------
# 2️⃣ Load and Train Model
# ---------------------------------------------------
@st.cache_data
def load_and_train_model(csv_path="property_data.csv"):
    try:
        df = pd.read_csv(csv_path)

        # Features and target
        X = df[['Area_sqft', 'Bedrooms', 'Location_Rating']]
        y = df['Price']

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # Train model
        model = LinearRegression()
        model.fit(X_train, y_train)

        # Evaluate model
        y_pred = model.predict(X_test)
        r2 = r2_score(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)

        logging.info(f"Model trained successfully with {len(df)} records | R²={r2:.2f}, MSE={mse:.2f}")
        return model, len(df), r2

    except Exception as e:
        logging.error("Error loading/training model", exc_info=True)
        st.error(f"Error training model: {e}")
        return None, 0, 0.0


# ---------------------------------------------------
# 3️⃣ Streamlit Web UI
# ---------------------------------------------------
def main():
    st.set_page_config(page_title="🏡 Property Price Prediction", layout="centered")

    st.title("🏡 Property Price Prediction using Linear Regression")
    st.write("Predict estimated house prices based on area, bedrooms, and location rating.")
    st.divider()

    # Load trained model
    model, record_count, r2 = load_and_train_model()

    if model is None:
        st.error("Model could not be trained. Please check logs.")
        return

    # Display metrics
    st.metric(label="📊 Total Data Used for Training", value=f"{record_count}")
    st.metric(label="✅ Model Accuracy (R² Score)", value=f"{r2*100:.2f}%")
    st.divider()

    # Input fields for prediction
    st.subheader("Enter Property Details:")
    area = st.number_input("🏠 Area (sq. ft.)", min_value=300.0, max_value=10000.0, step=50.0)
    bedrooms = st.number_input("🛏️ Number of Bedrooms", min_value=1, max_value=10, step=1)
    location_rating = st.slider("📍 Location Rating (1 = Poor, 10 = Excellent)", 1, 10, 5)

    if st.button("Predict Property Price 💰"):
        try:
            input_df = pd.DataFrame([[area, bedrooms, location_rating]],
                                    columns=['Area_sqft', 'Bedrooms', 'Location_Rating'])
            predicted_price = model.predict(input_df)[0]
            st.success(f"💰 Predicted Property Price: ₹{predicted_price:,.2f}")
            logging.info(f"Predicted price: ₹{predicted_price:,.2f} for {area} sqft, {bedrooms} BHK, rating {location_rating}")
        except Exception as e:
            st.error(f"Error predicting price: {e}")
            logging.error("Error predicting price", exc_info=True)

    st.divider()
    st.caption("Developed with ❤️ using Streamlit and Scikit-learn")

if __name__ == "__main__":
    main()
