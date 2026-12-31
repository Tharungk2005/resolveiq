"""Turn a raw complaint into columns for the relief model. Used in training AND in the app."""
import numpy as np

WORDS = {"fee": r"\bfees?\b", "refund": r"\brefund", "fraud": r"\bfraud|\bscam", "charge": r"\bcharge[ds]?\b",
         "closed": r"\bclosed?\b", "transfer": r"\btransfer|\bzelle\b|\bwire\b", "bonus": r"\bbonus|\breward|\bpromotion",
         "interest": r"\binterest\b", "dispute": r"\bdispute", "report": r"\bcredit (?:report|bureau|score)",
         "deposit": r"\bdeposit", "merchant": r"\bmerchant\b"}
CAT = ["category"]


def make_features(df):
    """Turn raw complaints into columns a model can use."""
    text = df["text"].str.lower()
    # amounts look like {$75.00} in the official data, or $75 when typed in our app
    amounts = df["text"].str.findall(r"\$\s?([\d,]+(?:\.\d+)?)").map(
        lambda found: [float(a.replace(",", "")) for a in found if a.strip(",")])
    out = df[CAT].fillna("Unknown").copy()
    out["words"] = text.str.split().str.len().clip(upper=1500)
    out["amounts_mentioned"] = amounts.map(len).clip(upper=20)
    out["largest_amount_log"] = amounts.map(lambda a: np.log1p(min(max(a, default=0), 1e6)))
    out["older_or_military"] = df["tags"].notna().astype(int)
    for name, pattern in WORDS.items():
        out[f"says_{name}"] = text.str.contains(pattern, regex=True).astype(int)
    return out
