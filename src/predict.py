from pathlib import Path

import joblib

from preprocess import preprocess_text


ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT_DIR / "models" / "spam_model.pkl"
VECTORIZER_PATH = ROOT_DIR / "models" / "tfidf_vectorizer.pkl"


def load_assets():
    missing = [str(path) for path in (MODEL_PATH, VECTORIZER_PATH) if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing model asset(s):\n"
            + "\n".join(f"- {path}" for path in missing)
            + "\n\nSave both files from the notebook into the models/ folder before running predictions."
        )

    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    return model, vectorizer


def predict_message(message: str) -> str:
    model, vectorizer = load_assets()
    processed_message = preprocess_text(message)
    features = vectorizer.transform([processed_message])
    return model.predict(features)[0]


if __name__ == "__main__":
    sample_message = "Congratulations! You've won a free cruise ticket. Call now to claim!"
    prediction = predict_message(sample_message)
    print(f"Message: {sample_message}")
    print(f"Prediction: {prediction}")
