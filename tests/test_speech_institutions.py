"""A speaker may represent different institutions on different dates."""

import pandas as pd
import pytest

from gingado.datasets import with_speech_institutions


def test_only_reviewed_speeches_receive_institutions():
    speeches = pd.DataFrame(
        {
            "url": [
                "https://example.org/b",
                "https://example.org/a",
                "https://example.org/c",
                None,
            ],
            "author": ["A"] * 4,
        },
        index=[7, 7, 2, 1],
    )
    reviews = pd.DataFrame(
        {
            "url": ["https://example.org/a", "https://example.org/b"],
            "institution": ["Bank A", "Bank B"],
            "evidence_url": [
                "https://example.org/source-a",
                "https://example.org/source-b",
            ],
        }
    )
    result = with_speech_institutions(speeches, reviews)
    pd.testing.assert_frame_equal(result[speeches.columns], speeches)
    assert result.institution.iloc[:2].tolist() == ["Bank B", "Bank A"]
    assert result.evidence_url.iloc[:2].tolist() == [
        "https://example.org/source-b",
        "https://example.org/source-a",
    ]
    assert result.institution.iloc[2:].isna().all()
    assert "institution" not in speeches


@pytest.mark.parametrize("field", ["url", "institution", "evidence_url"])
@pytest.mark.parametrize("missing", [None, "  "])
def test_missing_review_fields_are_rejected(field, missing):
    row = {
        "url": "https://example.org/a",
        "institution": "Bank",
        "evidence_url": "https://example.org/evidence",
    }
    row[field] = missing
    with pytest.raises(ValueError, match=field):
        with_speech_institutions(
            pd.DataFrame({"url": ["https://example.org/a"]}), pd.DataFrame([row])
        )


def test_ambiguous_and_previously_labelled_rows_are_not_overwritten():
    speeches = pd.DataFrame({"url": ["https://example.org/a"]})
    reviews = pd.DataFrame(
        {
            "url": ["https://example.org/a", "https://example.org/a"],
            "institution": ["A", "B"],
            "evidence_url": ["https://example.org/x", "https://example.org/y"],
        }
    )
    with pytest.raises(ValueError, match="one review"):
        with_speech_institutions(speeches, reviews)
    with pytest.raises(ValueError, match="already"):
        with_speech_institutions(speeches.assign(institution="C"), reviews.iloc[:1])


@pytest.mark.parametrize("field", ["url", "evidence_url"])
@pytest.mark.parametrize(
    "invalid",
    ["missing-host", "file:///local", "https://a b", "https://user@example.org"],
)
def test_reviews_require_web_links(field, invalid):
    row = {
        "url": "https://example.org/a",
        "institution": "Bank",
        "evidence_url": "https://example.org/b",
    }
    row[field] = invalid
    with pytest.raises(ValueError, match=field):
        with_speech_institutions(pd.DataFrame({"url": []}), pd.DataFrame([row]))
