# Disaster Assistant (EmergencyAssist)

NLP-based disaster response and emergency assistance app built with Streamlit.
The datasets and trained models are included, so no training is needed.

## Run

Requires **Python 3.11, 3.12 or 3.13** (64-bit) and an internet connection for installation.

```
pip install -r requirements.txt
streamlit run app.py
```

The first start may also download the NLTK `stopwords` and `wordnet` data automatically.

A virtual environment is recommended so the pinned versions do not clash with other projects:

```
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux
```

Optional retraining: `python app.py --train`. This **overwrites** the included `models/` folder.

## Project structure

```
app.py                      Streamlit interface and entry point
preprocessing.py            Paths, dataset loading, text cleaning
feature_extraction.py       BoW, TF-IDF, padded sequences, synonym expansion
model.py                    Training, model loading, prediction
evaluation.py               Metrics, threshold choice, plots, dataset statistics
information_extraction.py   Entity recognition, negation, intents, resources
assistance.py               Knowledge base, urgency estimate, contact search
cleaned_output/             Cleaned datasets, labels, hotlines, safety instructions
models/                     Trained models, vectorizers, saved evaluation results
extracted/                  Original raw dataset
emergency_contacts.csv      Original hotline list
safety_instructions.json    Original safety instructions
```

The application reads `cleaned_output/` and `models/`. The raw files are kept for reference.

## Data

- Cleaned splits: 18,803 training, 2,308 validation and 2,378 test messages, with 34 labels.
- Raw data: *Disaster Response Messages*, Creative Commons Attribution 4.0 (see the license and README in `extracted/`).
  Cite: Robert Munro (2012), *Processing short message communications in low-resource languages*, Stanford University.

## Saved results

| Model | Features | Validation micro-F1 | Test micro-F1 |
|---|---|---|---|
| Logistic Regression (selected) | TF-IDF | 0.654 | 0.688 |
| Linear SVM | TF-IDF | 0.654 | 0.696 |
| Naive Bayes | BoW | 0.602 | 0.653 |
| BiLSTM | Embedding sequences | 0.594 | 0.629 |
| LSTM | Embedding sequences | 0.586 | 0.619 |

The best model is chosen on validation micro-F1, not on the test set.

## Suggested split for five team members

1. `preprocessing.py` and `feature_extraction.py`
2. `model.py` and `evaluation.py`
3. `information_extraction.py`
4. `assistance.py`
5. `app.py`

## Troubleshooting

- Keep the versions in `requirements.txt`; the saved models were created with scikit-learn 1.8.0 and Keras 3.15.1.
- If TensorFlow fails to install on Windows with a long-path error, enable Windows long paths or move the project
  to a short folder such as `C:\da`.
- Retraining on a different computer can give slightly different scores from the saved ones. Many rare terms tie at the
  30,000-feature limit and computers can break the tie differently. The included models give the saved results.
