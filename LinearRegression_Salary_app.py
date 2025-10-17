import streamlit as st
import pandas as pd
import numpy as np
import logging
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error

# ---------------------------------
# Logging Configuration
# ---------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    filename="salary_prediction.log",
    filemode="a"
)

# ---------------------------------
# Load and Train Model
# ---------------------------------
@st.cache_data
def load_and_train_model(csv_path="employee_salary_data.csv"):
    try:
        df = pd.read_csv(csv_path)
        X = df[['YearsExperience']]
        y = df['Salary']

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        model = LinearRegression()
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        r2 = r2_score(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)

        logging.info(f"Model trained with {len(df)} records | R2: {r2:.2f} | MSE: {mse:.2f}")
        return model, len(df), r2
    except Exception as e:
        logging.error("Error training model", exc_info=True)
        st.error(f"Error training model: {e}")
        return None, 0, 0.0


# ---------------------------------
# Streamlit UI
# ---------------------------------
def main():
    st.set_page_config(page_title="💼 Salary Prediction App", layout="centered")

    st.title("💼 Salary Prediction using Linear Regression")
    st.write("Enter years of experience to predict employee salary.")
    st.divider()

    # Load model
    model, record_count, r2 = load_and_train_model()

    if model is None:
        st.error("Model could not be trained. Please check logs.")
        return

    # Display model info
    st.metric(label="📊 Total Data Used for Training", value=f"{record_count}")
    st.metric(label="✅ Model Accuracy (R² Score)", value=f"{r2*100:.2f}%")

    st.divider()

    # User input for experience
    st.subheader("🔢 Enter Years of Experience")
    exp_input = st.number_input("Years of Experience", min_value=0.0, max_value=40.0, step=0.1)

    if st.button("Predict Salary 💰"):
        try:
            input_df = pd.DataFrame([[exp_input]], columns=['YearsExperience'])
            predicted_salary = model.predict(input_df)[0]
            st.success(f"💰 Predicted Salary for {exp_input:.1f} years of experience: **${predicted_salary:,.2f}**")
            logging.info(f"Predicted salary for {exp_input} yrs experience: {predicted_salary}")
        except Exception as e:
            st.error(f"Error predicting salary: {e}")
            logging.error("Error predicting salary", exc_info=True)

    st.divider()
    st.caption("Developed with ❤️ using Streamlit and Scikit-learn")

if __name__ == "__main__":
    main()
