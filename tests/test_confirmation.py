"""Tests for final-confirmation validation (rule 6)."""
from agent import validate_confirmation

RESTAURANT = "Vapiano Paddington"
DATE = "Wednesday 2 December"
TIME = "17:00"
SIZE = 2

GOOD = ("Wonderful! Just to confirm: Vapiano Paddington, Wednesday 2 December, "
        "at 17:00, a table for 2.")


def test_valid_confirmation_passes():
    assert validate_confirmation(GOOD, RESTAURANT, DATE, TIME, SIZE) == []


def test_missing_restaurant_detected():
    msg = "Confirmed: Wednesday 2 December at 17:00 for 2 people."
    assert "restaurant name" in validate_confirmation(msg, RESTAURANT, DATE, TIME, SIZE)


def test_missing_date_detected():
    msg = "Confirmed: Vapiano Paddington at 17:00 for 2."
    assert "date" in validate_confirmation(msg, RESTAURANT, DATE, TIME, SIZE)


def test_missing_time_detected():
    msg = "Confirmed: Vapiano Paddington, Wednesday 2 December, table for 2."
    assert any(m.startswith("time") for m in validate_confirmation(msg, RESTAURANT, DATE, TIME, SIZE))


def test_confirmation_with_agreed_time():
    # when the operator accepted 17:30, the confirmation must mention 17:30 (not 17:00)
    good = "Confirmed: Vapiano Paddington, Wednesday 2 December at 17:30 for 2."
    assert validate_confirmation(good, RESTAURANT, DATE, TIME, SIZE, agreed_time="17:30") == []
    bad = "Confirmed: Vapiano Paddington, Wednesday 2 December at 17:00 for 2."
    assert any(m.startswith("time") for m in
               validate_confirmation(bad, RESTAURANT, DATE, TIME, SIZE, agreed_time="17:30"))


def test_missing_party_size_detected():
    msg = "Confirmed: Vapiano Paddington, Wednesday 2 December at 17:00."
    assert "party size" in validate_confirmation(msg, RESTAURANT, DATE, TIME, SIZE)


def test_party_size_not_matched_inside_other_numbers():
    # "20:00" or "2026" must not count as party size 2
    msg = "Vapiano Paddington, Wednesday 2 December at 20:00 in 2026."
    missing = validate_confirmation(msg, RESTAURANT, DATE, TIME, SIZE)
    assert "party size" in missing


def test_date_without_weekday_accepted():
    msg = "Confirmed: Vapiano Paddington on 2 December at 17:00 for 2."
    assert validate_confirmation(msg, RESTAURANT, DATE, TIME, SIZE) == []


def test_party_size_word_two_accepted():
    msg = "Confirmed: Vapiano Paddington, Wednesday 2 December at 17:00, a table for two."
    assert validate_confirmation(msg, RESTAURANT, DATE, TIME, SIZE) == []


def test_party_size_word_people_form_accepted():
    msg = "Confirmed: Vapiano Paddington, Wednesday 2 December at 17:00 for two people."
    assert validate_confirmation(msg, RESTAURANT, DATE, TIME, SIZE) == []
