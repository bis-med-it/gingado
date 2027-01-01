"""Exercise the ZIP reader and disk cache without contacting the BIS."""

from io import BytesIO
from zipfile import ZipFile

import pandas as pd
import pytest
import requests

from gingado import datasets


@pytest.fixture
def downloads(monkeypatch, tmp_path):
    monkeypatch.setattr(datasets, "CACHE_DIRECTORY", tmp_path)
    files = {
        "speeches.zip": ("speeches.csv", "All"),
        "speeches-2020.zip": ("speeches_2020.csv", "First"),
        "speeches-2021.zip": ("speeches_2021.csv", "Second"),
    }
    calls = []

    def get(url, *, timeout):
        prefix = "https://www.bis.org/pages/download-central-bankers-speeches/"
        assert url.startswith(prefix)
        archive = url.removeprefix(prefix)
        member, title = files[archive]
        calls.append((archive, timeout))
        payload = BytesIO()
        with ZipFile(payload, "w") as zipped:
            zipped.writestr(member, f"title,author\n{title},García\n")
        response = requests.Response()
        response.status_code = 200
        response._content = payload.getvalue()
        return response

    monkeypatch.setattr(requests, "get", get)
    return calls


@pytest.mark.parametrize(
    "year, archive, title",
    [
        ("all", "speeches.zip", "All"),
        (2020, "speeches-2020.zip", "First"),
        ("2021", "speeches-2021.zip", "Second"),
    ],
)
def test_speech_archives_and_cache(downloads, year, archive, title):
    speeches = datasets.load_CB_speeches(year, timeout=7)
    expected = pd.DataFrame({"title": [title], "author": ["García"]})
    pd.testing.assert_frame_equal(speeches, expected)
    pd.testing.assert_frame_equal(datasets.load_CB_speeches(year), expected)
    assert downloads == [(archive, 7)]


def test_speech_years_keep_request_order_and_can_bypass_cache(downloads):
    datasets.load_CB_speeches(2020)
    result = datasets.load_CB_speeches(["2021", 2020], cache=False, usecols=["title"])
    expected = pd.DataFrame({"title": ["Second", "First"]})
    pd.testing.assert_frame_equal(result.reset_index(drop=True), expected)
    assert [name for name, _ in downloads] == [
        "speeches-2020.zip",
        "speeches-2021.zip",
        "speeches-2020.zip",
    ]
