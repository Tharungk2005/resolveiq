import pandas as pd
import pytest

import assistant
from config import CATEGORIES, DATA
from features import make_features

FEE = "I was charged a $35 overdraft fee on my checking account and the bank refuses to refund the fee."


@pytest.fixture(scope="module")
def demo():
    return pd.read_csv(DATA / "demo_complaints.csv")


def test_data_is_sane(demo):
    assert len(demo) == 5000
    assert set(demo["category"]) <= set(CATEGORIES)
    assert demo["complaint_id"].is_unique


def test_features_read_amounts():
    f = make_features(pd.DataFrame([{"text": "They took {$75.00} and $1,200 in fees", "category": "Credit card", "tags": None}]))
    assert f.loc[0, "amounts_mentioned"] == 2
    assert f.loc[0, "says_fee"] == 1


def test_category_model_is_good_enough(demo):
    model = assistant.models()[0]
    assert (model.predict(demo["text"]) == demo["category"]).mean() > 0.78


def test_clear_examples_are_sorted_right():
    assert assistant.sort_complaint(FEE)[0] == "Bank account"
    assert assistant.sort_complaint("My mortgage company lost my escrow payment and my house is in foreclosure")[0] == "Mortgage"


def test_relief_model_makes_sense():
    fee = assistant.predict_relief(FEE, "Bank account")[0]
    debt = assistant.predict_relief("A debt collector keeps calling me about a debt that is not mine", "Debt collection")[0]
    assert fee > debt
