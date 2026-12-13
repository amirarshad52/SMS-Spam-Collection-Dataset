"""Run a fixed five-fold evaluation, then export the full-data model."""
import csv
import gzip
import json
import sklearn
from sklearn.model_selection import StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline
from sklearn.metrics import classification_report, confusion_matrix
from model import ROOT, normalize, predict, load


def export(pipe):
    vec, svm = pipe.steps[0][1], pipe.steps[1][1]
    assert list(svm.classes_) == ["ham", "spam"]
    weights = svm.coef_[0]
    idfs = vec.idf_
    return dict(bias=svm.intercept_[0], features={
        term: [idfs[i], weights[i]] for term, i in vec.vocabulary_.items()
    })


def main():
    data = {}
    with open(ROOT / "original/spam.csv", encoding="latin1", newline="") as f:
        rows = csv.reader(f)
        next(rows)
        for label, msg, *_ in rows:
            key = normalize(msg)
            assert key and label in ("ham", "spam")
            assert data.setdefault(key, label) == label
    x, y = list(data), list(data.values())
    pipe = make_pipeline(TfidfVectorizer(analyzer="char", ngram_range=(3, 5),
                         min_df=2, sublinear_tf=True),
                         LinearSVC(C=2, class_weight="balanced", random_state=42))
    actual, predicted = [], []
    for train, test in StratifiedKFold(5, shuffle=True, random_state=42).split(x, y):
        pipe.fit([x[i] for i in train], [y[i] for i in train])
        m = export(pipe)
        for i in test:
            actual.append(y[i])
            predicted.append(predict(x[i], m))
    report = classification_report(actual, predicted, labels=["ham","spam"],
                                   output_dict=True, zero_division=0)
    report.update(version=sklearn.__version__, samples=len(y),
                  accuracy=sum(a == b for a,b in zip(actual,predicted))/len(y),
                  matrix=confusion_matrix(actual, predicted,
                         labels=["ham","spam","unknown"]).tolist())
    print(report)
    (ROOT / "metrics.json").write_text(json.dumps(report, indent=2))
    pipe.fit(x, y)
    (ROOT / "model.json.gz").write_bytes(gzip.compress(
        json.dumps(export(pipe), sort_keys=True).encode(), mtime=0))
    saved = load()
    from export_browser import build
    build()
    for msg, expected in zip(x, pipe.predict(x)):
        assert predict(msg, saved) in (expected, "unknown")


if __name__ == "__main__":
    main()
