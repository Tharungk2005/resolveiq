"""Step 2. Look at the data, make charts and test two findings."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from config import REPORTS
from data import load
from features import make_features


def main():
    df = load()
    df = df[df["response"].str.startswith("Closed")].reset_index(drop=True)
    df["relief"] = df["response"].eq("Closed with monetary relief").astype(int)
    f = make_features(df)
    df["amount_given"] = f["amounts_mentioned"] > 0
    df["words"] = f["words"]

    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    df["category"].value_counts().sort_values().plot.barh(ax=ax[0], color="#0b6e69")
    ax[0].set_title("Debt collection is the largest group"); ax[0].set_ylabel("")
    (df.groupby("category")["relief"].mean().sort_values() * 100).plot.barh(ax=ax[1], color="#d08a2e")
    ax[1].set_title("Card complaints get money back most often"); ax[1].set_xlabel("% with money back"); ax[1].set_ylabel("")
    ax[2].hist(df["words"].clip(upper=800), bins=40, color="#0b6e69")
    ax[2].set_title("Most complaints are 80 to 300 words"); ax[2].set_xlabel("words")
    fig.tight_layout(); fig.savefig(REPORTS / "explore.png", dpi=150)

    # Test 1 (chi-square): is naming an amount of money related to getting money back?
    table = pd.crosstab(df["amount_given"], df["relief"])
    chi_p = stats.chi2_contingency(table)[1]
    rate = df.groupby("amount_given")["relief"].mean()
    # Is that only because card complaints name amounts more often? Compare inside each category.
    inside = df.pivot_table(index="category", columns="amount_given", values="relief", aggfunc="mean")

    # Test 2 (Mann-Whitney, because the lengths are very skewed): are complaints with relief shorter or longer?
    a, b = df.loc[df["relief"] == 1, "words"], df.loc[df["relief"] == 0, "words"]
    mw_p = stats.mannwhitneyu(a, b).pvalue

    result = {"rows": len(df), "relief_rate": round(df["relief"].mean(), 4),
              "relief_if_amount": round(rate[True], 3), "relief_if_no_amount": round(rate[False], 3), "chi2_p": float(chi_p),
              "higher_in_categories": int((inside[True] > inside[False]).sum()),
              "median_words_relief": float(a.median()), "median_words_no_relief": float(b.median()), "mannwhitney_p": float(mw_p),
              "words_25_75": [float(q) for q in np.percentile(df["words"], [25, 75])]}
    (REPORTS / "explore.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2)); print((inside * 100).round(1))


if __name__ == "__main__":
    main()
