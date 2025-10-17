import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import logging
import sys
import os
import numpy as np

# ------------------------------------------
# 1️⃣ Setup Logging Configuration
# ------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("salary_prediction.log"),
        logging.StreamHandler(sys.stdout)
    ]
)

def generate_dataset(csv_file="employee_salary_data.csv"):
    """
    Generate a synthetic dataset of employee experience vs salary,
    double the original size (80 records), and save it to a CSV file.
    """
    try:
        logging.info("Generating dataset...")

        # Create base data pattern
        np.random.seed(42)
        experience = np.linspace(1, 20, 80)  # 1 to 20 years experience
        salary = 30000 + (experience * 10000) + np.random.normal(0, 5000, len(experience))

        # Build DataFrame
        df = pd.DataFrame({
            'YearsExperience': np.round(experience, 2),
            'Salary': np.round(salary, 2)
        })

        df.to_csv(csv_file, index=False)
        logging.info(f"Dataset saved to {csv_file} with {len(df)} records.")

        return df

    except Exception as e:
        logging.error("Error while generating dataset", exc_info=True)
        raise e

def train_and_evaluate_model(csv_file="employee_salary_data.csv"):
    """
    Train a Linear Regression model using the saved dataset and evaluate its performance.
    """
    try:
        # Load data
        if not os.path.exists(csv_file):
            raise FileNotFoundError(f"{csv_file} not found. Please generate it first.")

        df = pd.read_csv(csv_file)
        logging.info(f"Loaded dataset with {len(df)} rows.")

        # Define features and target
        X = df[['YearsExperience']]
        y = df['Salary']

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        logging.info(f"Training samples: {len(X_train)}, Testing samples: {len(X_test)}")

        # Train model
        model = LinearRegression()
        model.fit(X_train, y_train)
        logging.info("Linear Regression model trained successfully.")

        # Predict and evaluate
        y_pred = model.predict(X_test)
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        logging.info(f"Model Evaluation -> MSE: {mse:.2f}, R2: {r2:.2f}")
        print(f"\nModel Performance:")
        print(f"Mean Squared Error: {mse:.2f}")
        print(f"R-squared: {r2:.2f}")

        # Visualization
        plt.figure(figsize=(10, 6))
        plt.scatter(X_test, y_test, color='blue', label='Actual Salary')
        plt.plot(X_test, y_pred, color='red', linewidth=2, label='Predicted Salary')
        plt.title('Linear Regression: Years of Experience vs Salary')
        plt.xlabel('Years of Experience')
        plt.ylabel('Salary')
        plt.legend()
        plt.grid(True)
        #plt.show()

        return model

    except Exception as e:
        logging.error("Error during training or evaluation", exc_info=True)
        print(f"❌ Error: {str(e)}")
        return None

def test_predictions(model):
    """
    Test the trained model with new data points.
    """
    try:
        logging.info("Running test predictions...")
        test_data = pd.DataFrame({
            'YearsExperience': [2.5, 5.0, 10.0, 15.0, 18.5]
        })

        predictions = model.predict(test_data)
        test_data['PredictedSalary'] = np.round(predictions, 2)
        print("\nTest Predictions (YearsExperience → Predicted Salary):")
        print(test_data)

        # Log predictions
        for i, row in test_data.iterrows():
            logging.info(f"Experience: {row['YearsExperience']} yrs -> Predicted Salary: ${row['PredictedSalary']}")

    except Exception as e:
        logging.error("Error during test prediction", exc_info=True)
        print(f"❌ Error: {str(e)}")

def main():
    try:
        csv_file = "employee_salary_data.csv"

        # Step 1: Generate and save dataset
        generate_dataset(csv_file)

        # Step 2: Train & evaluate the model
        model = train_and_evaluate_model(csv_file)

        # Step 3: Run test predictions
        if model:
            test_predictions(model)

        logging.info("Program completed successfully.")

    except Exception as e:
        logging.error("Fatal error in main()", exc_info=True)
        print(f"❌ Fatal Error: {str(e)}")

if __name__ == "__main__":
    main()
