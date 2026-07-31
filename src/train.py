"""
train.py
--------
Trains and evaluates spam-classification models (Multinomial Naive Bayes and
Linear SVM) on the SMS Spam Collection dataset, then saves the best-performing
model + TF-IDF vectorizer to the models/ directory.

Usage
-----
    python src/train.py
"""

import os
import sys

import joblib
import matplotlib
matplotlib.use("Agg")  # non-interactive backend, safe for headless runs
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

# Allow running this file both as `python src/train.py` and as a module
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from preprocess import clean_text  # noqa: E402

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "SMSSpamCollection.tsv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")


def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    """Load the tab-separated (label, message) dataset into a DataFrame."""
    df = pd.read_csv(path, sep="\t", header=None, names=["label", "message"])
    df["label_num"] = df["label"].map({"ham": 0, "spam": 1})
    return df


def build_features(df: pd.DataFrame):
    """Clean text and split into train/test sets."""
    df["clean_message"] = df["message"].apply(clean_text)

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_message"],
        df["label_num"],
        test_size=0.2,
        random_state=42,
        stratify=df["label_num"],
    )

    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    return X_train_tfidf, X_test_tfidf, y_train, y_test, vectorizer


def evaluate(name, model, X_test, y_test) -> dict:
    """Print + return evaluation metrics for a trained model."""
    y_pred = model.predict(X_test)

    metrics = {
        "model": name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
    }

    print(f"\n===== {name} =====")
    print(f"Accuracy : {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall   : {metrics['recall']:.4f}")
    print(f"F1-score : {metrics['f1']:.4f}")
    print("\nClassification report:\n", classification_report(y_test, y_pred, target_names=["ham", "spam"]))

    # Confusion matrix plot
    os.makedirs(REPORTS_DIR, exist_ok=True)
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(4.5, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["ham", "spam"], yticklabels=["ham", "spam"],
    )
    plt.title(f"Confusion Matrix - {name}")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(os.path.join(REPORTS_DIR, f"confusion_matrix_{name.replace(' ', '_').lower()}.png"), dpi=150)
    plt.close()

    return metrics


def main():
    print("Loading data...")
    df = load_data()
    print(f"Total messages: {len(df)}  |  spam: {df['label_num'].sum()}  |  ham: {(df['label_num']==0).sum()}")

    print("\nCleaning text and building TF-IDF features...")
    X_train, X_test, y_train, y_test, vectorizer = build_features(df)

    os.makedirs(MODELS_DIR, exist_ok=True)

    results = []

    # ---- Multinomial Naive Bayes ----
    nb_model = MultinomialNB()
    nb_model.fit(X_train, y_train)
    results.append(evaluate("Naive Bayes", nb_model, X_test, y_test))

    # ---- Linear SVM ----
    svm_model = LinearSVC(random_state=42)
    svm_model.fit(X_train, y_train)
    results.append(evaluate("Linear SVM", svm_model, X_test, y_test))

    # ---- Pick best model by F1-score and persist it ----
    results_df = pd.DataFrame(results)
    results_df.to_csv(os.path.join(REPORTS_DIR, "model_comparison.csv"), index=False)
    print("\n===== Model comparison =====")
    print(results_df.to_string(index=False))

    best_row = results_df.loc[results_df["f1"].idxmax()]
    best_name = best_row["model"]
    best_model = nb_model if best_name == "Naive Bayes" else svm_model

    joblib.dump(best_model, os.path.join(MODELS_DIR, "spam_classifier.joblib"))
    joblib.dump(vectorizer, os.path.join(MODELS_DIR, "tfidf_vectorizer.joblib"))

    print(f"\nBest model: {best_name} (F1 = {best_row['f1']:.4f})")
    print(f"Saved model      -> models/spam_classifier.joblib")
    print(f"Saved vectorizer -> models/tfidf_vectorizer.joblib")


if __name__ == "__main__":
    main()
