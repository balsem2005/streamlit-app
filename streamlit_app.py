import streamlit as st
import numpy as np
import tensorflow as tf
import joblib

CLASS_NAMES = ["Iris Setosa", "Iris Versicolor", "Iris Virginica"]

st.set_page_config(page_title="Iris Classifier", page_icon="🌸", layout="centered")

st.title("🌸 Iris Flower Classifier")
st.markdown("Enter the flower measurements below to get a prediction.")

@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("iris_model.h5")
    scaler = joblib.load("scaler.pkl")
    return model, scaler

model, scaler = load_model()

st.subheader("Input Features")
col1, col2 = st.columns(2)

with col1:
    sepal_length = st.number_input("Sepal Length (cm)", min_value=0.0, max_value=10.0, value=5.1, step=0.1)
    sepal_width = st.number_input("Sepal Width (cm)", min_value=0.0, max_value=10.0, value=3.5, step=0.1)

with col2:
    petal_length = st.number_input("Petal Length (cm)", min_value=0.0, max_value=10.0, value=1.4, step=0.1)
    petal_width = st.number_input("Petal Width (cm)", min_value=0.0, max_value=10.0, value=0.2, step=0.1)

if st.button("Predict", use_container_width=True):
    features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    features_scaled = scaler.transform(features)
    probabilities = model.predict(features_scaled)[0]
    predicted_class = CLASS_NAMES[np.argmax(probabilities)]

    st.success(f"**Prediction: {predicted_class}**")

    st.subheader("Confidence Scores")
    chart_data = {name: float(prob) for name, prob in zip(CLASS_NAMES, probabilities)}
    st.bar_chart(chart_data)

    st.subheader("Probability Breakdown")
    for name, prob in zip(CLASS_NAMES, probabilities):
        st.write(f"**{name}**: {prob * 100:.2f}%")