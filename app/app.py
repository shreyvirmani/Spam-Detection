import sys
from pathlib import Path

import joblib
import streamlit as st


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
sys.path.append(str(SRC_DIR))

from preprocess import preprocess_text


MODEL_PATH = ROOT_DIR / "models" / "spam_model.pkl"
VECTORIZER_PATH = ROOT_DIR / "models" / "tfidf_vectorizer.pkl"


@st.cache_resource
def load_assets():
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    return model, vectorizer


model, vectorizer = load_assets()

st.title("📩Spam Detection")
st.write("Enter an Email message and the model will predict whether it is a spam or not spam.")

message = st.text_area("Enter your message👇")

if st.button("Predict"):
    if not message.strip():
        st.warning("Please enter a message first.")
    else:
        processed_message = preprocess_text(message)
        message_vector = vectorizer.transform([processed_message])
        prediction = model.predict(message_vector)[0]

        if prediction == "spam":
            st.error("SPAM🚩")
        else:
            st.success("NOT SPAM✅")
