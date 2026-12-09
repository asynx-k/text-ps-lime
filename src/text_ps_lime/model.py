import os
from dataclasses import dataclass

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer
from xgboost import XGBClassifier

from .config import MODEL_PATH, SEED
from .preprocessing import BINARY_CLASSES, remove_stopwords_all

TFIDF_PARAMS = {
    "lowercase": True,
    "ngram_range": (1, 2),
    "min_df": 5,
    "max_df": 0.75,
    "stop_words": None,
}

XGB_PARAMS = {
    "objective": "binary:logistic",
    "n_estimators": 1000,
    "learning_rate": 0.3,
    "max_depth": 6,
    "subsample": 0.8,
    "colsample_bytree": 0.5,
    "tree_method": "hist",
    "eval_metric": "logloss",
    "early_stopping_rounds": 50,
    "n_jobs": -1,
    "random_state": SEED,
}


@dataclass
class BlackBox:
    pipeline: Pipeline
    classes: dict

    @property
    def labels(self):
        return [self.classes[i] for i in sorted(self.classes)]

    @property
    def vectorizer(self):
        return self.pipeline.named_steps["tfidfvectorizer"]

    def predict_proba(self, texts):
        return self.pipeline.predict_proba(list(texts))

    def predict(self, texts):
        return self.predict_proba(texts).argmax(axis=1)

    def token_weights(self, text):
        vector = self.pipeline[:-1].transform([text]).toarray()[0]
        vocabulary = self.vectorizer.vocabulary_
        return {token: vector[vocabulary[token]] for token in text.split() if token in vocabulary}


# =========== RAINING SECTION ====================

def fit_vectorizer(train_texts):
    tfidf = TfidfVectorizer(**TFIDF_PARAMS)
    X_train = tfidf.fit_transform(train_texts)

    return tfidf, X_train


def fit_classifier(X_train, y_train, X_val, y_val, verbose=100):
    model = XGBClassifier(**XGB_PARAMS)
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=verbose)

    return model


def train_black_box(train_texts, train_y, val_texts, val_y, classes=BINARY_CLASSES, verbose=100):
    tfidf, X_train = fit_vectorizer(remove_stopwords_all(train_texts))
    X_val = tfidf.transform(remove_stopwords_all(val_texts))

    model = fit_classifier(X_train, train_y, X_val, val_y, verbose)

    stopword_filter = FunctionTransformer(remove_stopwords_all)
    pipeline = make_pipeline(stopword_filter, tfidf, model)

    return BlackBox(pipeline, classes)


# =========== EVALUATION SECTION ====================

def evaluate(black_box, texts, y, digits=3):
    return classification_report(y, black_box.predict(texts), target_names=black_box.labels, digits=digits)


def predictions_table(black_box, texts, y):
    texts = list(texts)
    p_positive = black_box.predict_proba(texts)[:, 1]
    pred = (p_positive > 0.5).astype(int)

    return pd.DataFrame({
        "text": texts,
        "true": [black_box.classes[label] for label in y],
        "pred": [black_box.classes[label] for label in pred],
        "p_positive": p_positive.round(3),
    })


# =========== SAVING SECTION ====================

def save_black_box(black_box, path=MODEL_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump({"pipeline": black_box.pipeline, "classes": black_box.classes}, path)


def load_black_box(path=MODEL_PATH):
    saved = joblib.load(path)
    return BlackBox(saved["pipeline"], saved["classes"])
