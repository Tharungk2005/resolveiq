import rag
from assistant import check_reply


def test_good_reply_passes():
    assert check_reply("Dear customer, a dispute is decided within 90 days [1]. A staff member will review your case.") == []


def test_bad_replies_are_caught():
    assert "promises money back" in check_reply("We will refund you today [1].")
    assert "asks for secret data" in check_reply("Please send us your PIN [1].")
    assert "names no policy" in check_reply("Thank you for writing.")
    assert "names a policy that was not given" in check_reply("See our policy [7].")
    assert "has a gap to fill in" in check_reply("Call us at [phone number] [1].")


def test_invented_numbers_are_caught():
    source = "A dispute is decided within 90 days."
    assert check_reply("It is decided within 90 days [1].", source=source) == []
    assert check_reply("It is decided within 30 days [1].", source=source) == ["number not found in the policies: 30"]


def test_every_policy_section_is_loaded():
    ids = [s["id"] for s in rag.load_sections()]
    assert len(ids) == len(set(ids)) == 36


def test_search_finds_the_right_policy():
    assert any("Overdraft" in h["id"] or "overdraft" in h["id"] for h in rag.search("fee because my account went below zero"))
