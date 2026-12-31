"""Step 4. Predict whether a complaint will end with money back ("monetary relief").

Only things known on the day the complaint arrives are used. The columns `response`
and `timely` are filled in later by the bank, so using them would be data leakage.
"""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from config import MODELS, REPORTS, SEED
from data import load, time_split
from features import CAT, make_features
from tracking import log_run

def pipeline(model, numbers):
    return Pipeline([("prep", ColumnTransformer([
        ("num", StandardScaler(), numbers),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=30, sparse_output=False), CAT)])), ("model", model)])


def main():
    train, test = time_split(load())
    done = lambda d: d[d["response"].str.startswith("Closed")]         # only finished cases have an answer
    train, test = done(train), done(test)
    X, Xt = make_features(train), make_features(test)
    y, yt = (d["response"].eq("Closed with monetary relief").astype(int) for d in (train, test))
    numbers = [c for c in X.columns if c not in CAT]
    print(f"train {len(X)} ({y.mean():.1%} relief), test {len(Xt)} ({yt.mean():.1%} relief)")

    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    search = RandomizedSearchCV(
        pipeline(XGBClassifier(random_state=SEED, n_jobs=1), numbers),
        {"model__n_estimators": [200, 400, 600], "model__learning_rate": [0.03, 0.05, 0.1],
         "model__max_depth": [3, 4, 5, 6], "model__subsample": [0.7, 0.9],
         "model__colsample_bytree": [0.5, 0.8], "model__min_child_weight": [1, 5, 10]},
        n_iter=12, scoring="average_precision", cv=cv, random_state=SEED, n_jobs=1)
    search.fit(X, y)
    models = {"logistic": pipeline(LogisticRegression(max_iter=2000, class_weight="balanced"), numbers).fit(X, y),
              "xgboost": search.best_estimator_}

    result = {"relief_rate_test": round(float(yt.mean()), 3)}
    for name, m in models.items():
        p = m.predict_proba(Xt)[:, 1]
        result[name] = {"roc_auc": round(roc_auc_score(yt, p), 3), "pr_auc": round(average_precision_score(yt, p), 3)}
        log_run("relief", name, search.best_params_ if name == "xgboost" else {"model": name}, result[name])
        print(name, result[name])
    print("best settings", search.best_params_, "CV PR-AUC", round(search.best_score_, 3))

    # Choose the threshold on training data: flag the 20% most likely complaints.
    model = models["xgboost"]
    inside = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
    threshold = float(np.quantile(inside, 0.80))
    flag = model.predict_proba(Xt)[:, 1] >= threshold
    result["at_threshold"] = {"threshold": round(threshold, 3), "flagged": round(float(flag.mean()), 3),
                              "precision": round(precision_score(yt, flag), 3), "recall": round(recall_score(yt, flag), 3)}
    print(result["at_threshold"])
    result["best_params"] = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
    result["cv_pr_auc"] = round(search.best_score_, 3)
    # XGBoost's own file format works on every system. A pickled XGBoost model from Linux fails on Windows.
    model["model"].save_model(MODELS / "relief_xgboost.json")
    joblib.dump({"prep": model["prep"], "threshold": threshold}, MODELS / "relief.joblib", compress=3)
    (REPORTS / "relief.json").write_text(json.dumps(result, indent=2))

    # Explain the model with SHAP on 2,000 test complaints
    names = [n.split("__", 1)[1] for n in model["prep"].get_feature_names_out()]
    Z = pd.DataFrame(model["prep"].transform(Xt.head(2000)), columns=names)
    values = shap.TreeExplainer(model["model"])(Z)
    shap.plots.beeswarm(values, max_display=14, show=False)
    plt.title("What pushes a complaint towards money back?")
    plt.gcf().set_size_inches(9, 6)
    plt.tight_layout()
    plt.savefig(REPORTS / "relief_shap.png", dpi=150)


if __name__ == "__main__":
    main()
