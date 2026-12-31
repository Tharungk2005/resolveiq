"""Step 3a. Sort complaints into 8 categories with TF-IDF + logistic regression."""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

from config import MODELS, REPORTS, SEED
from data import load, time_split
from tracking import log_run

BERT_ROWS = 8_000        # DistilBERT is slow, so it trains on this many rows


def build(C=1.0):
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=60_000,
                                  sublinear_tf=True, stop_words="english")),
        ("model", LogisticRegression(C=C, class_weight="balanced", max_iter=1000)),
    ])


def scores(y, pred):
    return {"accuracy": round(accuracy_score(y, pred), 3), "f1_macro": round(f1_score(y, pred, average="macro"), 3)}


def main():
    train, test = time_split(load())
    print("train", len(train), "test", len(test))

    # choose C on a part of the training data with cross-validation (never on the test set)
    part = train.sample(BERT_ROWS, random_state=SEED)
    grid = GridSearchCV(build(), {"model__C": [0.3, 1, 3, 10]}, scoring="f1_macro", cv=3)
    grid.fit(part["text"], part["category"])
    C = grid.best_params_["model__C"]
    print("best C", C, "CV f1", round(grid.best_score_, 3))

    result = {"baseline": scores(test["category"], [train["category"].mode()[0]] * len(test)),
              "tfidf_8k": scores(test["category"], grid.predict(test["text"]))}

    model = build(C).fit(train["text"], train["category"])
    pred = model.predict(test["text"])
    result["tfidf_all"] = scores(test["category"], pred)
    joblib.dump(model, MODELS / "category.joblib", compress=3)

    for name, s in result.items():
        log_run("category", name, {"C": C, "model": name}, s)
        print(name, s)
    print(classification_report(test["category"], pred, digits=2))
    (REPORTS / "category.json").write_text(json.dumps({"C": C, **result}, indent=2))

    fig, ax = plt.subplots(figsize=(7.5, 6))
    ConfusionMatrixDisplay.from_predictions(test["category"], pred, normalize="true", values_format=".2f",
                                            xticks_rotation=45, cmap="Greens", ax=ax, colorbar=False)
    ax.set_title("Which categories get mixed up? (share of each true category)")
    fig.tight_layout()
    fig.savefig(REPORTS / "category_confusion.png", dpi=150)


if __name__ == "__main__":
    main()
