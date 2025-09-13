
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import numpy as np
import warnings

# Ignore warnings from sklearn about unknown categories
warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')

def evaluate_model():
    """
    Loads the dataset, preprocesses it, evaluates the pre-trained XGBoost model,
    and prints the performance metrics.
    """
    try:
        # Construct paths relative to the script's location for robustness
        import os
        script_dir = os.path.dirname(__file__)
        project_root = os.path.abspath(os.path.join(script_dir, '..', '..'))
        data_path = os.path.join(script_dir, 'data', 'used_cars.csv')
        model_path = os.path.join(project_root, 'Model', 'xgboost', 'new_xgb_model.xgb')

        # Load the dataset
        data = pd.read_csv(data_path)

        # --- Preprocessing (mirroring app.py) ---

        # Clean mileage column
        if data['milage'].dtype == 'object':
            data['milage'] = data['milage'].str.replace(' mi.', '').str.replace(',', '').astype(float)

        # Define categorical and numerical features based on CSV columns
        categorical_features = ['brand', 'model', 'fuel_type', 'engine', 'transmission', 'ext_col', 'int_col', 'accident', 'clean_title']
        numerical_features = ['model_year', 'milage']
        
        # Apply Label Encoding to each categorical feature
        encoders = {}
        for col in categorical_features:
            if col in data.columns:
                le = LabelEncoder()
                data[col] = data[col].astype(str) # Ensure column is string type
                le.fit(data[col])
                encoders[col] = le
        
        # Separate features (X) and target (y)
        y = data['price']
        X = data[numerical_features + categorical_features]

        # Split data into training and testing sets
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # --- Transform Test Data ---
        X_test_encoded = X_test.copy()
        for col, encoder in encoders.items():
            # Handle unseen labels in test data by assigning a default value (e.g., -1)
            X_test_encoded[col] = X_test_encoded[col].apply(lambda x: encoder.transform([x])[0] if x in encoder.classes_ else -1)
        
        # Ensure the order of columns matches the model's expectation
        # Order from app.py: brand, year, mileage, fuel_type, transmission, engine, ext_color, int_color, accident, clean_title, model
        feature_order = ['brand', 'model_year', 'milage', 'fuel_type', 'transmission', 'engine', 'ext_col', 'int_col', 'accident', 'clean_title', 'model']
        X_test_final = X_test_encoded[feature_order]

        # Load the pre-trained model
        model = xgb.Booster()
        model.load_model(model_path)

        # Make predictions on the test set
        dtest = xgb.DMatrix(X_test_final)
        predictions = model.predict(dtest)

        # --- Calculate and Print Metrics ---
        r2 = r2_score(y_test, predictions)
        mae = mean_absolute_error(y_test, predictions)
        rmse = np.sqrt(mean_squared_error(y_test, predictions))

        print("--- Model Performance Metrics ---")
        print(f"R-squared (R²): {r2:.4f}")
        print(f"Mean Absolute Error (MAE): ${mae:,.2f}")
        print(f"Root Mean Squared Error (RMSE): ${rmse:,.2f}")
        print("\n---------------------------------")
        print("R-squared indicates how much of the variance in the car price your model explains (higher is better).")
        print("MAE and RMSE measure the average prediction error in dollars (lower is better).")

    except FileNotFoundError as e:
        print(f"Error: Could not find a required file. {e}")
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    evaluate_model()
