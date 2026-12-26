"""Text representation: BoW, TF-IDF, padded sequences and synonym expansion."""

from collections import Counter
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from preprocessing import lemma

def build_vectorizers():
    vectorizers = {"BoW": CountVectorizer(ngram_range=(1, 2), min_df=2, max_features=30000),
                   "TF-IDF": TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=30000, sublinear_tf=True)}
    return vectorizers


def build_vocab(texts, max_words=20000, min_count=2):
    counts = Counter(w for t in texts for w in t.split())
    words = [w for w, c in counts.most_common(max_words) if c >= min_count]
    return {w: i + 2 for i, w in enumerate(words)}                


def to_padded_sequences(texts, vocab, maxlen):
    seq = np.zeros((len(texts), maxlen), dtype="int32")         
    for i, t in enumerate(texts):
        ids = [vocab.get(w, 1) for w in t.split()][:maxlen]
        if ids:
            seq[i, maxlen - len(ids):] = ids
    return seq

SYNONYM_GROUPS = [
    ["police", "cop", "policeman", "officer", "patrol", "law enforcement"],
    ["theft", "robbery", "steal", "rob", "burglar", "burglary", "thief", "mug", "snatch", "pickpocket", "crime", "loot"],
    ["ambulance", "paramedic", "medic"],
    ["doctor", "physician", "nurse", "medical", "hospital"],
    ["injure", "injury", "wound", "hurt", "bleed", "bleeding"],
    ["fire", "blaze", "flame", "burn", "smoke", "firefighter", "fireman"],
    ["gas", "cylinder", "lpg"],
    ["flood", "inundate", "submerge", "overflow"],
    ["earthquake", "quake", "tremor", "aftershock", "seismic"],
    ["electricity", "electric", "power", "outage", "blackout", "wire", "voltage"],
    ["water", "thirsty", "thirst", "dehydrated"],
    ["food", "hungry", "hunger", "starve", "meal", "bread"],
    ["shelter", "homeless", "displace", "tent", "refuge", "evacuate", "evacuation"],
    ["traffic", "road", "car", "vehicle", "crash", "collision", "accident", "highway"],
    ["child", "kid", "minor", "baby", "infant"],
    ["tourist", "visitor", "foreigner", "traveler"],
]

WORD2GROUP = {}

for _i, _group in enumerate(SYNONYM_GROUPS):
    for _w in _group:
        WORD2GROUP.setdefault(lemma(_w), _i)


def expand_with_synonyms(ml_text):
    """Query expansion: add the synonyms of every known word, so 'stolen' also brings 'theft' and 'robbery'."""
    extra = []
    for token in ml_text.split():
        group = WORD2GROUP.get(lemma(token))
        if group is not None:
            extra += [w for w in SYNONYM_GROUPS[group][:5] if w not in ml_text.split()]
    return (ml_text + " " + " ".join(dict.fromkeys(extra))).strip()
