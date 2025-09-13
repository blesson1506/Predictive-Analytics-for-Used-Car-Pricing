import streamlit as st
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder

# Load the pre-trained model
import xgboost as xgb
model = xgb.Booster()
model.load_model('src/models/new_xgb_model(1).xgb')


# Load the CSV data
data = pd.read_csv('src/data/used_cars.csv')

# Preprocess the data (e.g., clean mileage, extract unique values for dropdowns)
data['milage'] = data['milage'].str.replace(' mi.', '').str.replace(',', '').astype(float)

brands = data['brand'].unique()
fuel_types = data['fuel_type'].dropna().unique()
transmission_types = data['transmission'].dropna().unique()
engine_types = data['engine'].dropna().unique() if 'engine' in data.columns else []
exterior_colors = data['exterior_color'].dropna().unique() if 'exterior_color' in data.columns else []
interior_colors = data['interior_color'].dropna().unique() if 'interior_color' in data.columns else []

# Handle potential missing column for accident history
if 'accident_history' in data.columns:
    accident_types = data['accident_history'].dropna().unique()
    accident_encoder = LabelEncoder()
    data['accident_encoded'] = accident_encoder.fit_transform(data['accident_history'])
else:
    accident_types = ['None reported', 'At least 1 accident or damage reported']
    accident_encoder = LabelEncoder()
    accident_encoder.fit(accident_types)
    data['accident_encoded'] = [0] * len(data)  # Default to 'None reported'

clean_title_types = data['clean_title'].dropna().unique()

# Encode categorical features
brand_encoder = LabelEncoder().fit(data['brand'])
fuel_type_encoder = LabelEncoder().fit(data['fuel_type'])
transmission_encoder = LabelEncoder().fit(data['transmission'])
engine_encoder = LabelEncoder().fit(data['engine']) if 'engine' in data.columns else None
ext_color_encoder = LabelEncoder().fit(data['exterior_color']) if 'exterior_color' in data.columns else None
int_color_encoder = LabelEncoder().fit(data['interior_color']) if 'interior_color' in data.columns else None
clean_title_encoder = LabelEncoder().fit(data['clean_title'])
model_name_encoder = LabelEncoder().fit(data['model_name']) if 'model_name' in data.columns else None

# Streamlit app layout
st.title('Used Car Price Predictor')

# User input fields
st.header('Enter Car Details:')
brand = st.selectbox('Brand', brands)
model_name = st.text_input('Model', placeholder='e.g., Corolla')
year = st.slider('Year', min_value=2000, max_value=2023, value=2015)
mileage = st.number_input('Mileage (in miles)', min_value=0, step=1000)
fuel_type = st.selectbox('Fuel Type', fuel_types)
transmission = st.selectbox('Transmission', transmission_types)
engine = st.selectbox('Engine', engine_types) if len(engine_types) > 0 else st.text_input('Engine')
exterior_color = st.selectbox('Exterior Color', exterior_colors) if len(exterior_colors) > 0 else st.text_input('Exterior Color')
interior_color = st.selectbox('Interior Color', interior_colors) if len(interior_colors) > 0 else st.text_input('Interior Color')
accident = st.selectbox('Accident History', accident_types)
clean_title = st.selectbox('Clean Title', clean_title_types)

# Predict button
if st.button('Predict Price'):
    try:
        # Encode user inputs
        brand_encoded = brand_encoder.transform([brand])[0]
        fuel_type_encoded = fuel_type_encoder.transform([fuel_type])[0]
        transmission_encoded = transmission_encoder.transform([transmission])[0]
        accident_encoded = accident_encoder.transform([accident])[0]
        clean_title_encoded = clean_title_encoder.transform([clean_title])[0]
        engine_encoded = engine_encoder.transform([engine])[0] if engine_encoder and engine in engine_encoder.classes_ else -1
        ext_color_encoded = ext_color_encoder.transform([exterior_color])[0] if ext_color_encoder and exterior_color in ext_color_encoder.classes_ else -1
        int_color_encoded = int_color_encoder.transform([interior_color])[0] if int_color_encoder and interior_color in int_color_encoder.classes_ else -1
        model_name_encoded = model_name_encoder.transform([model_name])[0] if model_name_encoder and model_name in model_name_encoder.classes_ else -1

        # Prepare features for prediction
        features = [
            brand_encoded, year, mileage, fuel_type_encoded,
            transmission_encoded, engine_encoded, ext_color_encoded,
            int_color_encoded, accident_encoded, clean_title_encoded, model_name_encoded
        ]

        # Make prediction
        predicted_price = model.predict([features])[0]
        st.success(f'The predicted price for the car is: ${predicted_price:.2f}')
    except Exception as e:
        st.error(f"Error in prediction: {e}")
