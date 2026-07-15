import streamlit as st
import joblib
import pandas as pd
import os
import datetime

# 1. Setup paths and load the model safely
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# We use .pk1 to match your exact file name
model_path = os.path.join(BASE_DIR, "random_forest_weather_model.pk1")
model = joblib.load(model_path)

# 2. Design the Streamlit App UI
st.title("🌤️ Weather Temperature Prediction")
st.write("Enter the weather conditions below to predict the temperature.")

st.markdown("---")

# We'll organize the input fields into two neat columns
col1, col2 = st.columns(2)

with col1:
    st.subheader("📅 Date & Time")
    # Date picker (automatically handles Year, Month, and Day)
    selected_date = st.date_input("Select Date", datetime.date.today())
    # Hour slider (0 to 23)
    selected_hour = st.slider("Hour of the Day", min_value=0, max_value=23, value=12)
    
    st.subheader("💧 Atmosphere")
    # Humidity (usually scaled between 0.0 and 1.0 in this dataset)
    humidity = st.slider("Humidity (0.0 = Dry, 1.0 = Wet)", min_value=0.0, max_value=1.0, value=0.5, step=0.01)
    # Visibility
    visibility = st.slider("Visibility (km)", min_value=0.0, max_value=20.0, value=10.0, step=0.1)
    # Cloud Cover
    cloud_cover = st.slider("Cloud Cover", min_value=0.0, max_value=1.0, value=0.0, step=0.1)

with col2:
    st.subheader("💨 Wind & Pressure")
    # Wind Speed
    wind_speed = st.number_input("Wind Speed (km/h)", min_value=0.0, max_value=150.0, value=10.0, step=0.5)
    # Wind Bearing
    wind_bearing = st.slider("Wind Bearing (degrees)", min_value=0, max_value=360, value=180)
    # Pressure
    pressure = st.number_input("Pressure (millibars)", min_value=900.0, max_value=1050.0, value=1010.0, step=0.1)
    
    st.subheader("🌧️ Precipitation")
    # Precipitation Type
    precip_type = st.selectbox("Precipitation Type", options=["Rain", "Snow", "None"])

st.markdown("---")

# 3. Process the inputs and format them for the model
if st.button("Predict Temperature", type="primary"):
    # Create the base input data dictionary
    input_data = {
        'humidity': humidity,
        'wind_speed_(km/h)': wind_speed,
        'wind_bearing_(degrees)': wind_bearing,
        'visibility_(km)': visibility,
        'cloud_cover': cloud_cover,
        'pressure_(millibars)': pressure,
        'year': selected_date.year,
        'month': selected_date.month,
        'day': selected_date.day,
        'hour': selected_hour
    }
    
    # Convert base dictionary to a DataFrame
    input_df = pd.DataFrame([input_data])
    
    # Check the exact features your trained model expects
    try:
        expected_features = model.feature_names_in_
    except AttributeError:
        # Fallback list if feature names aren't embedded in the model
        expected_features = [
            'humidity', 'wind_speed_(km/h)', 'wind_bearing_(degrees)', 
            'visibility_(km)', 'cloud_cover', 'pressure_(millibars)', 
            'year', 'month', 'day', 'hour', 'precip_type_snow'
        ]
    
    # Dynamically match the dummy columns created during training (one-hot encoding)
    for col in expected_features:
        if col not in input_df.columns:
            if col.startswith("precip_type_"):
                # Extract the category from the dummy column name (e.g. "precip_type_snow" -> "snow")
                category = col.replace("precip_type_", "")
                # If selected type matches, set to 1, else 0
                input_df[col] = 1 if precip_type.lower() == category.lower() else 0
            else:
                input_df[col] = 0  # Default fallback if a feature is missing
                
    # Reorder columns to match the model's expected order exactly
    input_df = input_df[expected_features]
    
    # 4. Make the prediction!
    prediction = model.predict(input_df)[0]
    
    # Display the result beautifully
    st.success(f"🌡️ Predicted Temperature: **{prediction:.2f} °C**")

