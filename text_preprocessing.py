"""
text_preprocessing.py
---------------------
Text cleaning helpers shared by the training script and the Streamlit app,
so a message is cleaned in exactly the same way during training and prediction.
"""

# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------
import re

from nltk.stem import PorterStemmer
from nltk.tokenize import wordpunct_tokenize
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
stemmer = PorterStemmer()
STOP_WORDS = set(ENGLISH_STOP_WORDS)

URL_PATTERN = re.compile(r"(http\S+|www\.\S+)")
NUMBER_PATTERN = re.compile(r"\d+")
CURRENCY_PATTERN = re.compile(r"[£$€]")
NON_LETTER_PATTERN = re.compile(r"[^a-z\s]")


def preprocess_text(message: str) -> str:
    """Clean one SMS message and return a string of stemmed tokens.

    Steps:
        1. Lowercase the text.
        2. Replace URLs, currency symbols and numbers with placeholder words,
           because spam often contains links, prices and phone numbers.
        3. Remove punctuation and other non-letter characters.
        4. Tokenize into words.
        5. Remove stopwords and very short tokens.
        6. Stem each word (e.g. "winning" -> "win").
    """
    text = str(message).lower()
    text = URL_PATTERN.sub(" urltoken ", text)
    text = CURRENCY_PATTERN.sub(" moneytoken ", text)
    text = NUMBER_PATTERN.sub(" numtoken ", text)
    text = NON_LETTER_PATTERN.sub(" ", text)

    tokens = wordpunct_tokenize(text)
    tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 1]
    tokens = [stemmer.stem(t) for t in tokens]

    return " ".join(tokens)
