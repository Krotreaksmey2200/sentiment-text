import os
import re
import logging
import argparse
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import ComplementNB
from sklearn.ensemble import StackingClassifier
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import accuracy_score, classification_report
import joblib

# Setup Logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# File Paths
POS_REVIEWS = "positive-reviews.txt"
NEG_REVIEWS = "negative-reviews.txt"
POS_WORDS = "positive-words.txt"
NEG_WORDS = "negative-words.txt"
MODEL_PATH = "best_hybrid_ensemble.pkl"

class LexiconFeatureExtractor(BaseEstimator, TransformerMixin):
    def __init__(self, pos_words_file, neg_words_file):
        # Store parameters exactly as passed (scikit-learn requirement for clone/GridSearch)
        self.pos_words_file = pos_words_file
        self.neg_words_file = neg_words_file
        self._load_lexicons()

    def _load_lexicons(self):
        with open(self.pos_words_file, "r", encoding="utf-8") as f:
            self.pos_set = set(word.strip().lower() for word in f if word.strip())
        with open(self.neg_words_file, "r", encoding="utf-8") as f:
            self.neg_set = set(word.strip().lower() for word in f if word.strip())

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        features = []
        for text in X:
            words = re.sub(r"[^a-zA-Z ]", "", text.lower()).split()
            pos_count = sum(1 for w in words if w in self.pos_set)
            neg_count = sum(1 for w in words if w in self.neg_set)
            length = len(words) + 1
            features.append([pos_count / length, neg_count / length, pos_count, neg_count])
        return np.array(features)

def load_data():
    logger.info("Loading review data...")
    with open(POS_REVIEWS, "r", encoding="utf-8") as f:
        pos_lines = [line.strip() for line in f.readlines()[10:] if line.strip()]
    with open(NEG_REVIEWS, "r", encoding="utf-8") as f:
        neg_lines = [line.strip() for line in f.readlines() if line.strip()]
    
    texts = pos_lines + neg_lines
    labels = [1] * len(pos_lines) + [0] * len(neg_lines)
    return texts, labels

def train():
    texts, labels = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )

    features = FeatureUnion([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=15000, sublinear_tf=True)),
        ("lexicon", LexiconFeatureExtractor(POS_WORDS, NEG_WORDS))
    ])

    base_models = [
        ("lr", LogisticRegression(max_iter=1000, solver="liblinear")),
        ("svc", LinearSVC(max_iter=2000, dual=False)),
        ("nb", ComplementNB())
    ]
    
    stacking_clf = StackingClassifier(
        estimators=base_models,
        final_estimator=LogisticRegression(),
        cv=5
    )

    pipeline = Pipeline([
        ("features", features),
        ("clf", stacking_clf)
    ])

    param_grid = {
        "clf__lr__C": [0.1, 1.0, 10],
        "clf__svc__C": [0.1, 1.0, 10]
    }

    logger.info("Starting Grid Search with Hybrid Ensemble...")
    grid_search = GridSearchCV(pipeline, param_grid, cv=3, scoring="accuracy", n_jobs=-1, verbose=1)
    grid_search.fit(X_train, y_train)

    best_pipeline = grid_search.best_estimator_
    logger.info(f"Best Params: {grid_search.best_params_}")

    preds = best_pipeline.predict(X_test)
    acc = accuracy_score(y_test, preds)
    logger.info(f"Final Accuracy: {acc:.4%}")
    print(classification_report(y_test, preds))

    logger.info(f"Saving model to {MODEL_PATH}")
    joblib.dump(best_pipeline, MODEL_PATH)

def predict(text):
    if not os.path.exists(MODEL_PATH):
        print("Model not found.")
        return
    model = joblib.load(MODEL_PATH)
    prediction = model.predict([text])[0]
    probs = model.predict_proba([text])[0]
    confidence = np.max(probs)
    sentiment = "POSITIVE" if prediction == 1 else "NEGATIVE"
    print(f"Review: {text}\nPrediction: {sentiment} ({confidence:.4f})")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["train", "predict"])
    parser.add_argument("--text", type=str)
    args = parser.parse_args()
    if args.mode == "train": train()
    elif args.mode == "predict": predict(args.text if args.text else "Amazing product!")
