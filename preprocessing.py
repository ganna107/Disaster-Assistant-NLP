"""Dataset paths and loading, text cleaning and NLP preprocessing."""

from pathlib import Path
import os, re, json, html, unicodedata
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(r"cleaned_output")
MODEL_DIR = APP_DIR / "models"          
SEED = 42


def resolve_dir(path):
    """A relative DATA_DIR is looked up next to app.py first, then in the current working folder."""
    path = Path(path).expanduser()
    if path.is_absolute():
        return path
    for base in (APP_DIR, Path.cwd()):
        if (base / path).exists():
            return (base / path).resolve()
    return APP_DIR / path

DATA_DIR = resolve_dir(DATA_DIR)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

for _pkg in ("stopwords", "wordnet"):
    try:
        nltk.data.find(f"corpora/{_pkg}")
    except LookupError:
        try:
            nltk.data.find(f"corpora/{_pkg}.zip")
        except LookupError:
            nltk.download(_pkg, quiet=True)

NEGATIONS = {"no", "nor", "not", "never", "none", "nobody", "nothing", "nowhere", "neither", "without", "cannot"}
CONTEXT_WORDS = {"under", "over", "out", "off", "up", "down", "against"}

EMERGENCY_WORDS = {"help", "need", "needs", "urgent", "emergency", "trapped", "rescue", "injured", "sick",
                   "dead", "dying", "missing", "fire", "gas", "flood", "earthquake", "collapsed", "hospital"}

KEEP_WORDS = NEGATIONS | CONTEXT_WORDS | EMERGENCY_WORDS
STOPWORDS = set(stopwords.words("english")) - KEEP_WORDS
lemmatizer = WordNetLemmatizer()

CONTRACTIONS = [(r"won't", "will not"), (r"can't|cannot", "can not"), (r"n't", " not"), (r"'m", " am"),
                (r"'re", " are"), (r"'ve", " have"), (r"'ll", " will"), (r"'d", " would"), (r"'s", "")]


def lowercase(text):
    return text.lower()


def remove_html(text):
    return re.sub(r"<[^>]+>", " ", html.unescape(text))


def handle_urls(text, replacement=" "):
    return re.sub(r"(https?://\S+|www\.\S+|\S+@\S+\.\S+)", replacement, text)


def expand_contractions(text):
    text = text.replace("\u2019", "'")
    for pattern, repl in CONTRACTIONS:
        text = re.sub(pattern, repl, text)
    return text


def remove_special_chars(text, keep_punct=False):
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    text = re.sub(r"[^a-z0-9?!.\s]", " ", text)
    text = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", text)          
    if not keep_punct:
        text = re.sub(r"[?!]", " ", text)
    return text


def normalize_whitespace(text):
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text):
    return re.findall(r"\d+(?:\.\d+)+|[a-z0-9]+|[?!]", text)


def remove_stopwords(tokens):
    return [t for t in tokens if t not in STOPWORDS and not (len(t) == 1 and t.isalpha())]


def lemmatize_tokens(tokens):
    return [t if t in KEEP_WORDS else lemmatizer.lemmatize(t) for t in tokens]


def preprocess_ml(text):
    """Text for Bag of Words / TF-IDF models: stopwords removed, lemmatized."""
    text = remove_special_chars(expand_contractions(handle_urls(remove_html(lowercase(str(text))), " ")))
    return normalize_whitespace(" ".join(lemmatize_tokens(remove_stopwords(tokenize(text)))))


def preprocess_nn(text):
    """Lightly cleaned text for LSTM / BiLSTM: word order and context preserved."""
    text = remove_special_chars(expand_contractions(handle_urls(remove_html(lowercase(str(text))), " url ")),
                                keep_punct=True)
    return normalize_whitespace(" ".join(tokenize(text)))

TEXT_COLS = ["message_raw", "message_clean_ml", "message_clean_nn"]


def load_labels():
    with open(DATA_DIR / "label_mapping.json", encoding="utf-8") as f:
        return json.load(f)["label_columns"]


def load_splits(labels):
    data = {}
    for name, fname in [("train", "train_cleaned.csv"), ("validation", "validation_cleaned.csv"),
                        ("test", "test_cleaned.csv")]:
        df = pd.read_csv(DATA_DIR / fname, keep_default_na=False, dtype={c: str for c in TEXT_COLS})
        assert all(c in df.columns for c in TEXT_COLS + labels), f"{fname} does not match label_mapping.json"
        data[name] = df
    return data


def load_knowledge_files():
    contacts = pd.read_csv(DATA_DIR / "emergency_contacts_cleaned.csv", dtype=str, keep_default_na=False)
    with open(DATA_DIR / "safety_instructions_cleaned.json", encoding="utf-8") as f:
        safety = json.load(f)
    return contacts, safety


def slug(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def lemma(word):
    word = word.lower()
    return lemmatizer.lemmatize(lemmatizer.lemmatize(word, "v"), "n")     


def pipeline_trace(text):
    """Intermediate results of the preprocessing functions (used by the dashboard)."""
    normalized = normalize_whitespace(remove_special_chars(expand_contractions(handle_urls(remove_html(lowercase(str(text))), " "))))
    tokens = tokenize(normalized)
    kept = remove_stopwords(tokens)
    return {"normalized": normalized, "tokens": tokens, "removed": [t for t in tokens if t not in kept], "kept": kept,
            "lemmas": lemmatize_tokens(kept), "ml": preprocess_ml(text), "nn": preprocess_nn(text)}
