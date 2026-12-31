"""Paths and names used by every other file."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA, MODELS, REPORTS, POLICIES = ROOT / "data", ROOT / "models", ROOT / "reports", ROOT / "policies"
RAW = DATA / "raw"
for folder in (RAW, MODELS, REPORTS):
    folder.mkdir(parents=True, exist_ok=True)

# The regulator renamed its products over the years. We map all names to 8 bank categories.
# Credit reporting is left out: those complaints go to credit bureaus, not to a bank.
CATEGORY = {
    "Checking or savings account": "Bank account",
    "Bank account or service": "Bank account",
    "Credit card": "Credit card",
    "Credit card or prepaid card": "Credit card",
    "Prepaid card": "Credit card",
    "Debt collection": "Debt collection",
    "Money transfer, virtual currency, or money service": "Money transfer",
    "Money transfers": "Money transfer",
    "Mortgage": "Mortgage",
    "Student loan": "Student loan",
    "Vehicle loan or lease": "Vehicle loan",
    "Payday loan": "Personal loan",
    "Payday loan, title loan, or personal loan": "Personal loan",
    "Payday loan, title loan, personal loan, or advance loan": "Personal loan",
}
CATEGORIES = sorted(set(CATEGORY.values()))

TEST_START = "2026-01-01"     # train on the past, test on 2026
SEED = 42
