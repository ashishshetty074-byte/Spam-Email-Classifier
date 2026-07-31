"""
preprocess.py
-------------
Text cleaning and preprocessing utilities for the Spam Email/SMS Classifier.

Steps applied to every raw message:
    1. Lowercase
    2. Remove punctuation / numbers / special characters
    3. Tokenize
    4. Remove stopwords (using NLTK)
    5. Stem words (using Porter Stemmer)
"""

import re
import string

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Make sure the required NLTK resources are available. This is safe to call
# every run -- nltk skips the download if the data already exists locally.
for resource in ("stopwords", "punkt", "punkt_tab"):
    try:
        nltk.data.find(
            f"corpora/{resource}" if resource == "stopwords" else f"tokenizers/{resource}"
        )
    except LookupError:
        nltk.download(resource, quiet=True)

_STOPWORDS = set(stopwords.words("english"))
_STEMMER = PorterStemmer()


def clean_text(text: str) -> str:
    """Lowercase, strip punctuation/numbers, remove stopwords, and stem.

    Parameters
    ----------
    text : str
        Raw email / SMS message.

    Returns
    -------
    str
        Cleaned, whitespace-joined string ready for vectorization.
    """
    if not isinstance(text, str):
        return ""

    # 1. Lowercase
    text = text.lower()

    # 2. Remove URLs
    text = re.sub(r"http\S+|www\.\S+", " ", text)

    # 3. Remove email addresses
    text = re.sub(r"\S+@\S+", " ", text)

    # 4. Remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))

    # 5. Remove digits
    text = re.sub(r"\d+", " ", text)

    # 6. Tokenize on whitespace
    tokens = text.split()

    # 7. Remove stopwords + very short tokens, then stem
    cleaned_tokens = [
        _STEMMER.stem(tok) for tok in tokens if tok not in _STOPWORDS and len(tok) > 1
    ]

    return " ".join(cleaned_tokens)


if __name__ == "__main__":
    sample = "WINNER!! You have been selected to receive a $1000 cash prize! Call 09061701461 now!"
    print("Original :", sample)
    print("Cleaned  :", clean_text(sample))
