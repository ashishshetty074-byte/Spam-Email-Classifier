# 📧 Spam Email Classifier

A machine learning project built during a 1-Month AI Internship. It trains a
text classification model that detects whether a message (email/SMS) is
**spam** or **ham** (not spam), based on its content.

## 🎯 Project Overview

| | |
|---|---|
| **Task** | Binary text classification (spam vs. ham) |
| **Dataset** | [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) (5,572 labeled messages) |
| **Techniques** | TF-IDF vectorization, Multinomial Naive Bayes, Linear SVM |
| **Best model** | Linear SVM — **98.5% accuracy**, 0.94 F1-score on spam class |

## 🧠 How It Works

1. **Preprocessing** (`src/preprocess.py`) — lowercases text, strips URLs,
   emails, punctuation, and digits, removes English stopwords, and applies
   Porter stemming.
2. **Feature extraction** — cleaned text is converted into numeric features
   using **TF-IDF** (unigrams + bigrams, top 5,000 features).
3. **Model training** (`src/train.py`) — trains and evaluates two classic
   classifiers commonly used for spam detection:
   - **Multinomial Naive Bayes**
   - **Linear SVM (Support Vector Machine)**

   The model with the higher F1-score is automatically saved to `models/`.
4. **Prediction** (`src/predict.py`) — loads the saved model + vectorizer to
   classify new, unseen messages.

## 📊 Results

| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| Naive Bayes | 97.0% | 1.00 | 0.78 | 0.876 |
| **Linear SVM** | **98.5%** | **0.98** | **0.91** | **0.941** |

Confusion matrices for both models are saved automatically to `reports/`
after training.

## 📁 Project Structure

```
spam-email-classifier/
├── app.py                     # CLI entry point (train / predict)
├── data/
│   └── SMSSpamCollection.tsv  # labeled dataset
├── models/                    # saved model + TF-IDF vectorizer (generated)
├── reports/                   # confusion matrices + metrics (generated)
├── src/
│   ├── preprocess.py          # text cleaning utilities
│   ├── train.py                # trains & evaluates models
│   └── predict.py             # loads model, classifies new messages
├── requirements.txt
└── README.md
```

## 🚀 Getting Started

### 1. Clone & install dependencies

```bash
git clone https://github.com/<your-username>/spam-email-classifier.git
cd spam-email-classifier
pip install -r requirements.txt
```

### 2. Train the model

```bash
python app.py train
```

This cleans the dataset, extracts TF-IDF features, trains both models,
prints evaluation metrics, and saves the best model to `models/`.

### 3. Classify a message

```bash
python app.py predict "Congratulations! You've won a free iPhone, click here to claim"
# -> SPAM

python app.py predict "Hey, are we still on for lunch tomorrow?"
# -> HAM
```

Or run it interactively:

```bash
python app.py predict
```

## 🔧 Tech Stack

- Python 3
- pandas / numpy
- scikit-learn (TF-IDF, Naive Bayes, SVM)
- NLTK (stopwords, stemming)
- matplotlib / seaborn (visualization)
- joblib (model persistence)

## 📈 Future Improvements

- Try deep learning approaches (LSTM / BERT) for comparison
- Add a Flask/Streamlit web UI for live predictions
- Expand the dataset with real-world email data (not just SMS)
- Hyperparameter tuning with `GridSearchCV`

## 📜 License

This project is open source and available under the [MIT License](LICENSE).

---

*Built as part of a 1-Month Artificial Intelligence Internship project
submission — Project 7: Spam Email Classifier.*
