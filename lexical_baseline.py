"""Fit a word TF-IDF and linear SVM baseline on the router's training split."""
import argparse
import json
from pathlib import Path

import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from common import read_split
from evaluate import score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    train = read_split("train")
    vectorizer = TfidfVectorizer(analyzer="word", ngram_range=(1, 2))
    classifier = LinearSVC(C=1.0, random_state=42)
    pipeline = make_pipeline(vectorizer, classifier)
    pipeline.fit([row["text"] for row in train], [row["label"] for row in train])

    test = read_split("test")
    predictions = pipeline.predict([row["text"] for row in test])
    metrics = score(test, predictions.tolist())
    metrics["experiment"] = {
        "sklearn_version": sklearn.__version__,
        "training_examples": len(train),
        "vocabulary_size": len(vectorizer.vocabulary_),
        "TfidfVectorizer": {"analyzer": vectorizer.analyzer, "ngram_range": vectorizer.ngram_range,
                            "lowercase": vectorizer.lowercase, "norm": vectorizer.norm,
                            "use_idf": vectorizer.use_idf, "smooth_idf": vectorizer.smooth_idf,
                            "sublinear_tf": vectorizer.sublinear_tf},
        "LinearSVC": classifier.get_params(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2) + "\n")
    print({key: metrics[key] for key in ("n", "correct", "accuracy", "macro_f1", "invalid")})


if __name__ == "__main__":
    main()
