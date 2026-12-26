"""Model training, loading saved models and prediction."""

from pathlib import Path
import os, sys, json, time
import numpy as np
import pandas as pd
import joblib
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from preprocessing import (APP_DIR, DATA_DIR, MODEL_DIR, SEED, load_labels, load_splits,
    preprocess_ml, preprocess_nn, slug)
from feature_extraction import build_vectorizers, build_vocab, to_padded_sequences
from evaluation import best_threshold, evaluate

def get_scores(model, X):
    """Probability-like score in [0, 1] for every label (SVM margins go through a sigmoid)."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)
    return 1 / (1 + np.exp(-model.decision_function(X)))


def build_nn(kind, vocab_size, maxlen, n_labels):
    from tensorflow import keras
    L = keras.layers
    rnn = L.Bidirectional(L.LSTM(64)) if kind == "BiLSTM" else L.LSTM(64)
    model = keras.Sequential([L.Input(shape=(maxlen,)), L.Embedding(vocab_size, 64), rnn,
                              L.Dropout(0.3), L.Dense(64, activation="relu"), L.Dense(n_labels, activation="sigmoid")])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["binary_accuracy"])
    return model


def train_all(epochs=15):
    np.random.seed(SEED)
    labels = load_labels()
    data = load_splits(labels)
    Y = {k: d[labels].values.astype(int) for k, d in data.items()}
    MODEL_DIR.mkdir(exist_ok=True)
    print({k: d.shape for k, d in data.items()}, "|", len(labels), "labels")

    results = {"labels": labels, "created": time.strftime("%Y-%m-%d %H:%M"), "models": {}, "experiments": [],
               "dataset": {k: len(d) for k, d in data.items()}}

    vectorizers = build_vectorizers()
    X = {}
    for fname, vec in vectorizers.items():
        Xtr = vec.fit_transform(data["train"]["message_clean_ml"])
        X[fname] = (Xtr, vec.transform(data["validation"]["message_clean_ml"]), vec.transform(data["test"]["message_clean_ml"]))
        joblib.dump(vec, MODEL_DIR / f"vectorizer_{slug(fname)}.joblib")

    factories = {
        "Logistic Regression": lambda: OneVsRestClassifier(LogisticRegression(max_iter=1000, class_weight="balanced"), n_jobs=-1),
        "Linear SVM": lambda: OneVsRestClassifier(LinearSVC(class_weight="balanced", max_iter=3000), n_jobs=-1),
        "Naive Bayes": lambda: OneVsRestClassifier(MultinomialNB(alpha=0.5), n_jobs=-1),
    }
    for mname, make in factories.items():
        best = None
        for fname in vectorizers:
            clf = make().fit(X[fname][0], Y["train"])
            s_val = get_scores(clf, X[fname][1])
            thr = best_threshold(Y["validation"], s_val)
            val = evaluate(Y["validation"], s_val >= thr)
            results["experiments"].append({"model": mname, "features": fname, "threshold": thr,
                                           "val_micro_f1": val["micro_f1"], "val_macro_f1": val["macro_f1"]})
            print(f"  {mname:<20} {fname:<7} val micro-F1 = {val['micro_f1']:.3f}  macro-F1 = {val['macro_f1']:.3f}  thr = {thr}")
            if best is None or val["micro_f1"] > best["val"]["micro_f1"]:
                best = {"clf": clf, "features": fname, "thr": thr, "val": val}
        s_test = get_scores(best["clf"], X[best["features"]][2])
        P = s_test >= best["thr"]
        joblib.dump(best["clf"], MODEL_DIR / f"{slug(mname)}.joblib")
        results["models"][mname] = {"type": "classical", "features": best["features"], "threshold": best["thr"],
                                    "val": best["val"], "test": evaluate(Y["test"], P),
                                    "per_label_f1_test": dict(zip(labels, f1_score(Y["test"], P, average=None, zero_division=0).tolist()))}

    try:
        from tensorflow import keras
    except ImportError:
        raise SystemExit("TensorFlow is required for the LSTM / BiLSTM models:  pip install tensorflow")
    keras.utils.set_random_seed(SEED)
    vocab = build_vocab(data["train"]["message_clean_nn"])
    lengths = data["train"]["message_clean_nn"].str.split().str.len()
    maxlen = int(max(20, min(100, np.percentile(lengths, 95))))
    seqs = {k: to_padded_sequences(d["message_clean_nn"], vocab, maxlen) for k, d in data.items()}
    with open(MODEL_DIR / "nn_vocab.json", "w", encoding="utf-8") as f:
        json.dump({"maxlen": maxlen, "word_index": vocab}, f)
    results["nn_settings"] = {"maxlen": maxlen, "vocab_size": len(vocab) + 2, "embedding_dim": 64, "units": 64}

    for kind in ("LSTM", "BiLSTM"):
        print(f"  training {kind} ...")
        model = build_nn(kind, len(vocab) + 2, maxlen, len(labels))
        stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)
        hist = model.fit(seqs["train"], Y["train"], validation_data=(seqs["validation"], Y["validation"]),
                         epochs=epochs, batch_size=64, callbacks=[stop], verbose=2)
        s_val = model.predict(seqs["validation"], batch_size=256, verbose=0)
        thr = best_threshold(Y["validation"], s_val)
        P = model.predict(seqs["test"], batch_size=256, verbose=0) >= thr
        model.save(MODEL_DIR / f"{slug(kind)}.keras")
        results["models"][kind] = {"type": "nn", "features": "Embedding sequences", "threshold": thr,
                                   "val": evaluate(Y["validation"], s_val >= thr), "test": evaluate(Y["test"], P),
                                   "per_label_f1_test": dict(zip(labels, f1_score(Y["test"], P, average=None, zero_division=0).tolist())),
                                   "history": {k: [float(x) for x in v] for k, v in hist.history.items()}}

    results["best_model"] = max(results["models"], key=lambda m: results["models"][m]["val"]["micro_f1"])
    with open(MODEL_DIR / "thresholds.json", "w") as f:
        json.dump({m: v["threshold"] for m, v in results["models"].items()}, f, indent=2)
    with open(MODEL_DIR / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    table = pd.DataFrame({m: {**{f"val_{k}": v for k, v in r["val"].items() if k == "micro_f1"},
                              **{f"test_{k}": v for k, v in r["test"].items()}} for m, r in results["models"].items()}).T
    print("\n", table.round(3).to_string())
    print(f"\nBest model on validation micro-F1: {results['best_model']}")
    print(f"Artifacts saved in {MODEL_DIR}. Now run:  streamlit run app.py")

SKIP_DIRS = {"__pycache__", "node_modules", "site-packages", "venv", "env", "$RECYCLE.BIN"}


def is_results_file(path):
    """A usable results.json written by `python app.py --train` (has the models and the label list)."""
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return "models" in data and "labels" in data
    except Exception:
        return False


def model_dir_candidates():
    """Folders checked first (cheap): next to app.py, the working folder and the data folder."""
    dirs = [MODEL_DIR, APP_DIR, Path.cwd() / "models", Path.cwd(), DATA_DIR / "models", DATA_DIR.parent / "models"]
    return list(dict.fromkeys(d.resolve() for d in dirs))


@st.cache_data(ttl=20, show_spinner=False)
def scan_for_results(roots):
    """Fallback: look up to three folder levels below the project folders for a valid results.json
    (for example when the models were trained from another copy of the project)."""
    hits = []
    for root in roots:
        base = Path(root)
        if not base.is_dir():
            continue
        for folder, subdirs, files in os.walk(base):
            subdirs[:] = [d for d in subdirs if d not in SKIP_DIRS and not d.startswith(".")]
            if len(Path(folder).parts) - len(base.parts) >= 3:
                subdirs[:] = []
            if "results.json" in files and is_results_file(Path(folder) / "results.json"):
                hits.append(Path(folder))
    return sorted(set(hits), key=lambda d: -(d / "results.json").stat().st_mtime)


def find_model_dir():
    for d in model_dir_candidates():
        if is_results_file(d / "results.json"):
            return d
    roots = [r for r in dict.fromkeys([APP_DIR.parent, Path.cwd(), DATA_DIR.parent, DATA_DIR]) if len(r.parts) > 2]
    hits = scan_for_results(tuple(str(r) for r in roots))
    return hits[0] if hits else None


def model_file(name, info):
    return f"{slug(name)}.joblib" if info["type"] == "classical" else f"{slug(name)}.keras"


@st.cache_resource
def log_once(message):
    """Technical details go to the terminal (once), never to the web page."""
    print("\n[EmergencyAssist] " + message, file=sys.stderr, flush=True)
    return True


def load_results():
    """Saved evaluation results and training history. Needs only results.json, not the model files."""
    folder = find_model_dir()
    if folder is None:
        log_once("results.json not found. Checked: " + "; ".join(str(d) for d in model_dir_candidates()) +
                 "\nFix: run `python app.py --train` once, or copy the trained `models` folder next to app.py.")
        return None
    with open(folder / "results.json", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource
def _load_artifacts(signature):
    """`signature` = (folder, results.json modified time, size). It changes whenever the models are
    re-trained or moved, so Streamlit never keeps serving an outdated 'models not found' result."""
    folder = Path(signature[0])
    with open(folder / "results.json", encoding="utf-8") as f:
        results = json.load(f)
    art = {"results": results, "labels": results["labels"], "dir": folder, "vec": {}, "clf": {}, "problems": [], "available": []}
    def problem(filename, reason):
        art["problems"].append((filename, str(reason)))
    for fname in ("BoW", "TF-IDF"):
        path = folder / f"vectorizer_{slug(fname)}.joblib"
        try:
            art["vec"][fname] = joblib.load(path)
        except Exception as e:
            problem(path.name, e)
    try:
        with open(folder / "nn_vocab.json", encoding="utf-8") as f:
            nn = json.load(f)
        art["vocab"], art["maxlen"] = nn["word_index"], nn["maxlen"]
    except Exception as e:
        problem("nn_vocab.json", e)
    for name, info in results["models"].items():
        path = folder / model_file(name, info)
        if not path.exists():
            problem(path.name, "file not found")
        elif info["type"] == "classical":
            try:
                art["clf"][name] = joblib.load(path)
                if info["features"] in art["vec"]:
                    art["available"].append(name)
            except Exception as e:
                problem(path.name, e)
        elif "vocab" in art:
            art["available"].append(name)                     
    ranked = sorted(art["available"], key=lambda m: -results["models"][m]["val"]["micro_f1"])
    art["best"] = results.get("best_model") if results.get("best_model") in art["available"] else (ranked[0] if ranked else None)
    return art


def get_models():
    """Returns (artifacts or None, short message). The message names files but never full paths."""
    folder = find_model_dir()
    if folder is None:
        load_results()                                              
        return None, "Trained models were not found. Run `python app.py --train` once, or copy your trained `models` folder next to app.py."
    stat = (folder / "results.json").stat()
    try:
        art = _load_artifacts((str(folder), stat.st_mtime_ns, stat.st_size))
    except Exception as e:
        log_once(f"results.json in {folder} could not be used: {e}")
        return None, "results.json could not be read. Run `python app.py --train` again."
    if art["problems"]:
        log_once(f"Model folder: {folder}\n  " + "\n  ".join(f"{f}: {r}" for f, r in art["problems"]) +
                 "\n  Fix: re-run `python app.py --train`, or use the same scikit-learn / TensorFlow versions that trained the models.")
    if not art["available"]:
        return None, "Model file(s) missing or incompatible: " + ", ".join(f for f, _ in art["problems"]) + \
            ". Run `python app.py --train` again to recreate them."
    return art, ""


@st.cache_resource
def load_nn_model(name, signature):
    from tensorflow import keras
    return keras.models.load_model(Path(signature[0]) / f"{slug(name)}.keras")


def predict_scores(art, model_name, text):
    info = art["results"]["models"][model_name]
    if info["type"] == "classical":
        X = art["vec"][info["features"]].transform([preprocess_ml(text)])
        scores = get_scores(art["clf"][model_name], X)[0]
    else:
        seq = to_padded_sequences([preprocess_nn(text)], art["vocab"], art["maxlen"])
        stat = (art["dir"] / "results.json").stat()
        scores = load_nn_model(model_name, (str(art["dir"]), stat.st_mtime_ns, stat.st_size)).predict(seq, verbose=0)[0]
    return dict(zip(art["labels"], [float(s) for s in scores])), info["threshold"]
