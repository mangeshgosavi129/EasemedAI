"""Rebuild the bundled classifier with python -m training.train_router."""

import csv
import pickle
from pathlib import Path
from tempfile import TemporaryDirectory

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from backend.router import CLASSIFIER_PATH, DATA_DIR, Complexity
from .features import instruction_features


def train_classifier() -> tuple[TfidfVectorizer, LogisticRegression]:
    with (DATA_DIR / "routing_train.tsv").open(encoding="utf-8") as file:
        examples = list(csv.DictReader(file, delimiter="\t"))

    vectorizer = TfidfVectorizer(analyzer=instruction_features, min_df=2, sublinear_tf=True)
    features = vectorizer.fit_transform(row["query"] for row in examples)
    classifier = LogisticRegression(C=5.0, solver="liblinear", random_state=42)
    targets = [Complexity(row["complexity"]) == Complexity.COMPLEX for row in examples]
    classifier.fit(features, targets)
    return vectorizer, classifier


def main() -> None:
    vectorizer, classifier = train_classifier()
    pipeline = make_pipeline(vectorizer, classifier)
    with TemporaryDirectory(dir=CLASSIFIER_PATH.parent) as directory:
        staged = Path(directory) / CLASSIFIER_PATH.name
        with staged.open("wb") as file:
            pickle.dump(pipeline, file, protocol=pickle.HIGHEST_PROTOCOL)
        staged.replace(CLASSIFIER_PATH)
    print(f"Saved trained classifier to {CLASSIFIER_PATH.name}.")


if __name__ == "__main__":
    main()
