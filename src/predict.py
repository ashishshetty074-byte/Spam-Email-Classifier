"""
predict.py
----------
Load the trained model + TF-IDF vectorizer and classify new messages as
"spam" or "ham".

Usage
-----
    python src/predict.py "Congratulations! You won a free iPhone, click here"
    python src/predict.py   # no args -> interactive mode
"""

import os
import sys

import joblib

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from preprocess import clean_text  # noqa: E402

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODELS_DIR, "spam_classifier.joblib")
VECTORIZER_PATH = os.path.join(MODELS_DIR, "tfidf_vectorizer.joblib")


class SpamClassifier:
    """Thin wrapper around the persisted model + vectorizer."""

    def __init__(self, model_path: str = MODEL_PATH, vectorizer_path: str = VECTORIZER_PATH):
        if not (os.path.exists(model_path) and os.path.exists(vectorizer_path)):
            raise FileNotFoundError(
                "Trained model/vectorizer not found. Run `python src/train.py` first."
            )
        self.model = joblib.load(model_path)
        self.vectorizer = joblib.load(vectorizer_path)

    def predict(self, message: str) -> dict:
        cleaned = clean_text(message)
        features = self.vectorizer.transform([cleaned])
        pred = self.model.predict(features)[0]
        label = "spam" if pred == 1 else "ham"

        result = {"message": message, "prediction": label}

        # Not every sklearn estimator exposes predict_proba (LinearSVC doesn't),
        # so we surface a confidence score only when it's available.
        if hasattr(self.model, "predict_proba"):
            proba = self.model.predict_proba(features)[0]
            result["confidence"] = round(float(max(proba)), 4)
        elif hasattr(self.model, "decision_function"):
            score = self.model.decision_function(features)[0]
            result["decision_score"] = round(float(score), 4)

        return result


def main():
    clf = SpamClassifier()

    if len(sys.argv) > 1:
        message = " ".join(sys.argv[1:])
        result = clf.predict(message)
        print(f"Message   : {result['message']}")
        print(f"Prediction: {result['prediction'].upper()}")
        if "confidence" in result:
            print(f"Confidence: {result['confidence']}")
        elif "decision_score" in result:
            print(f"Decision score: {result['decision_score']}")
        return

    print("Spam Classifier - interactive mode (type 'quit' to exit)\n")
    while True:
        message = input("Enter a message: ").strip()
        if message.lower() in {"quit", "exit"}:
            break
        if not message:
            continue
        result = clf.predict(message)
        print(f"  -> {result['prediction'].upper()}\n")


if __name__ == "__main__":
    main()
