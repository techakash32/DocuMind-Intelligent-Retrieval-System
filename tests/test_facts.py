from types import SimpleNamespace as N

from documind.facts import answer, extract_pairs, pairs_for_prompt


def img(body):
    return N(modality="image", body=body, text="")


def test_extracts_clean_series_and_trims_prefix():
    p = extract_pairs("Chart: Acme Corp revenue Q1 150, Q2 135, Q3 190, Q4 175")
    assert [(x.label, x.value) for x in p] == [("Q1", 150), ("Q2", 135), ("Q3", 190), ("Q4", 175)]
    assert pairs_for_prompt("Q1 1, Q2 2, Q3 3") == "Q1 = 1; Q2 = 2; Q3 = 3"


def test_no_pairs_in_prose_or_short_runs():
    assert extract_pairs("users grew in March and fell in April") == []
    assert extract_pairs("Q1 150, Q2 135") == []


def test_unparsed_number_right_before_run_disables_extraction():
    # an unreadable "label ?? 95" sits directly before the run and could be a dropped first value -> do not guess
    assert extract_pairs("Revenue ?? 95, Q2 135, Q3 190, Q4 175") == []


def test_highest_lowest_and_lookup():
    c = img("Revenue Q1 150, Q2 135, Q3 190, Q4 175")
    assert answer("Which quarter had the highest revenue?", [c])[0].startswith("Q3 has the highest")
    assert answer("Which quarter had the lowest revenue?", [c])[0].startswith("Q2 has the lowest")
    pie = img("Segments: Product 45%, Support 15%, Sales 30%, Other 10%")
    assert answer("What share is Support?", [pie])[0] == "Support: 15% [1]."
    assert answer("Which segment has the highest share?", [pie])[0].startswith("Product")


def test_falls_back_to_llm_when_unsure():
    c = img("Revenue Q1 150, Q2 135, Q3 190, Q4 175")
    assert answer("highest", [c]) is None                           # no subject
    assert answer("Which quarter had the highest headcount?", [c]) is None  # chart is about something else
    assert answer("Explain the trend", [c]) is None
    assert answer("Which quarter had the highest revenue?", [N(modality="text", body="Q1 150, Q2 135, Q3 190", text="")]) is None
