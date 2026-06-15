import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide"
)

model = joblib.load("models/house_price_model.pkl")

st.markdown("""
<style>
.main {
    background: linear-gradient(135deg, #0f172a, #1e293b, #0f172a);
}

.big-title{
    font-size:48px;
    font-weight:700;
    color:white;
    text-align:center;
}

.subtitle{
    color:#cbd5e1;
    text-align:center;
    margin-bottom:30px;
}

.result-box{
    background: linear-gradient(90deg, #10b981, #06b6d4);
    padding:25px;
    border-radius:15px;
    text-align:center;
    color:white;
    font-size:30px;
    font-weight:bold;
    margin-top:20px;
}

.stButton > button {
    width:100%;
    height:55px;
    font-size:18px;
    font-weight:bold;
}
</style>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="big-title">🏠 House Price Prediction AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Predict property prices using Machine Learning</div>',
    unsafe_allow_html=True
)

col1, col2 = st.columns(2)

with col1:

    amount = st.number_input(
        "💰 Amount (Lakh)",
        min_value=0.0
    )

    carpet_area = st.number_input(
        "📐 Carpet Area",
        min_value=0.0
    )

    bathroom = st.number_input(
        "🚿 Bathrooms",
        min_value=0
    )

    balcony = st.number_input(
        "🌇 Balconies",
        min_value=0
    )

    car_parking = st.number_input(
        "🚗 Car Parking",
        min_value=0
    )

with col2:

    super_area = st.number_input(
        "🏢 Super Area",
        min_value=0.0
    )

    location = st.text_input(
        "📍 Location"
    )

    floor = st.text_input(
        "🏗 Floor"
    )

    transaction = st.text_input(
        "📄 Transaction"
    )

    furnishing = st.text_input(
        "🛋 Furnishing"
    )

    facing = st.text_input(
        "🧭 Facing"
    )

    overlooking = st.text_input(
        "🌳 Overlooking"
    )

    ownership = st.text_input(
        "👤 Ownership"
    )

if st.button("🔮 Predict Price"):

    sample = pd.DataFrame({
        "Amount(in rupees)": [amount],
        "location": [location],
        "Carpet Area": [carpet_area],
        "Floor": [floor],
        "Transaction": [transaction],
        "Furnishing": [furnishing],
        "facing": [facing],
        "overlooking": [overlooking],
        "Bathroom": [bathroom],
        "Balcony": [balcony],
        "Car Parking": [car_parking],
        "Ownership": [ownership],
        "Super Area": [super_area]
    })

    prediction = model.predict(sample)

    st.markdown(
        f"""
        <div class="result-box">
            Predicted Price<br>
            ₹ {prediction[0]:,.2f}
        </div>
        """,
        unsafe_allow_html=True
    )

st.write("")
st.write("")
st.caption("Built with Streamlit • Scikit-Learn • Machine Learning")

