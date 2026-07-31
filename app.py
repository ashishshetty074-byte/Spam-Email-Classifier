"""
app.py
------
Simple entry point for the Spam Email Classifier project.

    python app.py train                 -> trains the model (data/SMSSpamCollection.tsv)
    python app.py predict "some text"   -> classifies a single message
    python app.py predict               -> interactive prediction mode
"""

import sys

from src.predict import main as predict_main
from src.train import main as train_main


def usage():
    print(__doc__)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        usage()
        sys.exit(1)

    command = sys.argv[1]
    sys.argv = sys.argv[1:]  # reslice so downstream argv parsing lines up

    if command == "train":
        train_main()
    elif command == "predict":
        predict_main()
    else:
        usage()
        sys.exit(1)
