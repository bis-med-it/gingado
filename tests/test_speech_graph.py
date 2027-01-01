"""Protect evidence, unknown affiliations and identity boundaries on export."""

import json

import pandas as pd
import pytest

from gingado.speech_graph import speech_graph

BANK = "https://example.org/bank"
IDS = {"Bank": BANK}


@pytest.fixture
def speeches():
    return pd.DataFrame(
        {
            "url": [f"https://example.org/{n}" for n in [1, 2, 3]],
            "title": ["Uno", "İki", "Trois"],
            "author": ["A", "B", "A"],
            "date": ["2020-02-29", "2021-01-01", "2022-03-01"],
            "text": ["private content"] * 3,
            "institution": ["Bank", "Bank", pd.NA],
            "evidence_url": ["https://example.org/a", "https://example.org/b", pd.NA],
        }
    )


def test_graph_preserves_evidence_and_is_independent_of_input_order(speeches):
    graph = speech_graph(speeches, institution_ids=IDS)
    assert graph == speech_graph(speeches.iloc[::-1], institution_ids=IDS)
    assert "private content" not in json.dumps(graph, allow_nan=False)
    first, second, unknown, bank = graph["@graph"]
    assert bank["@id"] == BANK
    assert second["schema:name"] == "İki"
    assert first["review:affiliation"]["review:institution"] == {"@id": BANK}
    assert second["review:affiliation"]["prov:wasDerivedFrom"] == {
        "@id": "https://example.org/b"
    }
    assert "review:affiliation" not in unknown


@pytest.mark.parametrize(
    "column, value",
    [
        ("evidence_url", None),
        ("institution", "Unreviewed"),
        ("url", "file:///tmp/x"),
        ("url", "https://example.org/2"),
        ("url", BANK),
        ("date", "not a date"),
        ("title", None),
    ],
)
def test_inconsistent_records_cannot_silently_form_edges(speeches, column, value):
    speeches.loc[0, column] = value
    with pytest.raises(ValueError):
        speech_graph(speeches, institution_ids=IDS)


def test_ambiguous_institution_identifiers_fail(speeches):
    speeches.loc[1, "institution"] = "Other"
    with pytest.raises(ValueError, match="Conflicting"):
        speech_graph(speeches, institution_ids={**IDS, "Other": BANK})


@pytest.mark.parametrize("zone", ["Z", "+02:00", "-05:00"])
def test_timestamp_preserves_the_source_calendar_day(speeches, zone):
    speeches.loc[0, "date"] = f"2024-01-01T00:15:00{zone}"
    result = speech_graph(speeches, institution_ids=IDS)
    assert result["@graph"][0]["dct:date"] == "2024-01-01"
