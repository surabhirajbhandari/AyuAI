
import streamlit as st
import pandas as pd
import numpy as np
from tensorflow.keras.models import load_model
import joblib

# Load model, encoder, and column structure
model = load_model("ayurai_model.h5")
label_encoder = joblib.load("label_encoder.pkl")
column_template = pd.read_csv("sample_model_input_columns.csv", header=None).values[0].tolist()

st.title("AyurAI – Discover Your Dosha")
st.markdown("Answer a few questions and let AyurAI predict your dominant dosha and offer personalized recommendations.")

# The 25 traits in ayurvedic_dosha_dataset.csv, in the same order.
# Each answer is "exact value in the dataset": "label shown in the quiz".
# The values must match the dataset, or the model never sees the answer.
QUESTIONS = {
    "Body Frame": ("Your body frame?", {
        "Thin and Lean": "Thin and lean", "Medium": "Medium", "Well Built": "Well built"}),
    "Type of Hair": ("Hair type?", {
        "Dry": "Dry", "Normal": "Normal", "Greasy": "Greasy"}),
    "Color of Hair": ("Hair color?", {
        "Black": "Black", "Brown": "Brown", "Grey": "Grey"}),
    "Skin": ("Your skin texture?", {
        "Dry,Rough": "Dry, rough", "Soft,Sweating": "Soft, sweating", "Moist,Greasy": "Moist, greasy"}),
    "Complexion": ("Your complexion?", {
        "Dark": "Dark", "Pinkish": "Pinkish", "Glowing": "Glowing"}),
    "Body Weight": ("Your body weight?", {
        "Underweight": "Underweight", "Normal": "Normal", "Overweight": "Overweight"}),
    "Nails": ("Nail color?", {
        "Blackish": "Blackish", "Redish": "Reddish", "Pinkish": "Pinkish"}),
    "Size and Color of the Teeth": ("Size and color of your teeth?", {
        "Irregular,Blackish": "Irregular, blackish", "Medium,Yellowish": "Medium, yellowish",
        "Large,White": "Large, white"}),
    "Pace of Performing Work": ("Your pace when working?", {
        "Fast": "Fast", "Medium": "Medium", "Slow": "Slow"}),
    "Mental Activity": ("Mental activity?", {
        "Restless": "Restless", "Aggressive": "Aggressive", "Stable": "Stable"}),
    "Memory": ("Memory type?", {
        "Short term": "Short term", "Good Memory": "Good memory", "Long Term": "Long term"}),
    "Sleep Pattern": ("Sleep pattern?", {
        "Less": "Less sleep", "Moderate": "Moderate sleep", "Sleepy": "Sleepy"}),
    "Weather Conditions": ("Weather you dislike?", {
        "Dislike Cold": "Cold", "Dislike Heat": "Heat", "Dislike Moist": "Moist"}),
    "Reaction under Adverse Situations": ("Your reaction in difficult situations?", {
        "Anxiety": "Anxiety", "Anger": "Anger", "Calm": "Calm"}),
    "Mood": ("Your typical mood?", {
        "Changes Quickly": "Changes quickly", "Changes Slowly": "Changes slowly", "Constant": "Constant"}),
    "Eating Habit": ("How do you chew your food?", {
        "Irregular Chewing": "Irregular chewing", "Improper Chewing": "Improper chewing",
        "Proper Chewing": "Proper chewing"}),
    "Hunger": ("How’s your hunger?", {
        "Irregular": "Irregular", "Sudden and Sharp": "Sudden and sharp", "Skips Meal": "I skip meals"}),
    "Body Temperature": ("Your body temperature?", {
        "Less than Normal": "Less than normal", "Normal": "Normal", "More than Normal": "More than normal"}),
    "Joints": ("Your joints?", {
        "Weak": "Weak", "Healthy": "Healthy", "Heavy": "Heavy"}),
    "Nature": ("You are mostly…", {
        "Jealous,Fearful": "Jealous, fearful", "Egoistic,Fearless": "Egoistic, fearless",
        "Forgiving,Grateful": "Forgiving, grateful"}),
    "Body Energy": ("Body energy level?", {
        "Low": "Low", "Medium": "Medium", "High": "High"}),
    "Quality of Voice": ("Quality of your voice?", {
        "Rough": "Rough", "Fast": "Fast", "Deep": "Deep"}),
    "Dreams": ("Dreams about?", {
        "Sky": "Sky", "Fire": "Fire", "Water": "Water"}),
    "Social Relations": ("Your social nature?", {
        "Introvert": "Introvert", "Ambivert": "Ambivert", "Extrovert": "Extrovert"}),
    "Body Odor": ("Your body odor is?", {
        "Negligible": "Negligible", "Mild": "Mild", "Strong": "Strong"}),
}

with st.form("dosha_quiz"):
    answers = {}
    for trait, (question, options) in QUESTIONS.items():
        answers[trait] = st.selectbox(question, list(options), format_func=options.get)
    submit = st.form_submit_button("Predict My Dosha")

if submit:
    user_input = pd.DataFrame([answers])

    # Encode and align with training columns
    user_encoded = pd.get_dummies(user_input)
    unknown = [c for c in user_encoded.columns if c not in column_template]
    if unknown:
        st.error(f"These answers are not in the training data: {', '.join(unknown)}")
        st.stop()
    user_encoded = user_encoded.reindex(columns=column_template, fill_value=0)
    prediction = model.predict(user_encoded.astype(np.float32).values)
    dosha = label_encoder.inverse_transform([np.argmax(prediction)])

    st.success(f" You are primarily **{dosha[0]}** dosha.")

    # Recommend herbs and tips
    if dosha[0] == "Vata":
        st.markdown("**Recommendations for Vata:** Warm, moist foods, oils, ashwagandha, ginger tea, meditation.")
    elif dosha[0] == "Pitta":
        st.markdown("**Recommendations for Pitta:** Cooling foods, aloe vera, coconut water, time in nature.")
    elif dosha[0] == "Kapha":
        st.markdown("**Recommendations for Kapha:** Light, spicy foods, turmeric, early wake-up, vigorous exercise.")
