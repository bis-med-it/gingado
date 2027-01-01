"""Offline JSON-LD export of speech records and reviewed affiliations."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date, datetime
from urllib.parse import urlsplit

import pandas as pd

__all__ = ["speech_graph"]


def _url(value: str) -> str:
    if not isinstance(value, str) or any(
        c.isspace() or not c.isprintable() for c in value
    ):
        raise ValueError("Expected an absolute HTTP(S) URL")
    parts = urlsplit(value)
    if (
        parts.scheme not in {"http", "https"}
        or not parts.hostname
        or parts.username is not None
        or any(c in value for c in '<>"{}|\\^\x60')
    ):
        raise ValueError("Expected an absolute HTTP(S) URL without credentials")
    return value


def speech_graph(speeches: pd.DataFrame, *, institution_ids: Mapping[str, str]) -> dict:
    """Export speech metadata and event-specific reviews as a JSON-LD graph.

    Args:
        speeches: One row per URL with title, author, date, institution and
            evidence_url. The last two columns must be jointly present or null.
        institution_ids: Reviewed institution label to stable HTTP(S) identifier.
            Each label needs its own identifier. No URL is fetched.

    Returns:
        A JSON-compatible dictionary ordered by identifier. Author credits are
        literal strings, so equal names never merge people. The date is the
        source record's date. No speech body or free-form description is copied.

    Raises:
        ValueError: On duplicate or malformed records, unresolved IDs for
            reviewed institutions, or incomplete evidence.
    """
    fields = ["url", "title", "author", "date", "institution", "evidence_url"]
    if not speeches.columns.is_unique or set(fields).difference(speeches):
        raise ValueError(f"Expected unique columns including {fields}")
    if not speeches["url"].is_unique:
        raise ValueError("Each speech URL must be unique")

    nodes = {}
    for url, title, author, recorded, label, source in speeches[fields].itertuples(
        index=False, name=None
    ):
        identifier = _url(url)
        if not all(isinstance(s, str) and s.strip() for s in (title, author)):
            raise ValueError("Each speech must have a title and author credit")
        if isinstance(recorded, str):
            # Python versions before 3.11 require an explicit UTC offset.
            if recorded.endswith("Z") and "T" in recorded:
                recorded = recorded[:-1] + "+00:00"
            recorded = datetime.fromisoformat(recorded)
        if pd.isna(recorded) or not isinstance(recorded, date):
            raise ValueError("Expected an ISO date or timestamp")
        if isinstance(recorded, datetime):
            recorded = recorded.date()
        node = {
            "@id": identifier,
            "@type": "schema:CreativeWork",
            "schema:name": title,
            "schema:creditText": author,
            "dct:date": recorded.isoformat(),
        }
        if pd.isna(label) != pd.isna(source):
            raise ValueError("Each affiliation needs both an institution and evidence")
        if not pd.isna(label):
            if (
                not isinstance(label, str)
                or not label.strip()
                or label not in institution_ids
            ):
                raise ValueError(f"Unknown institution: {label!r}")
            bank_id = _url(institution_ids[label])
            bank = {
                "@id": bank_id,
                "@type": "schema:Organization",
                "schema:name": label,
            }
            if nodes.setdefault(bank_id, bank) != bank:
                raise ValueError("Conflicting names or types for the same identifier")
            node["review:affiliation"] = {
                "review:institution": {"@id": bank_id},
                "prov:wasDerivedFrom": {"@id": _url(source)},
            }
        if identifier in nodes:
            raise ValueError("Conflicting names or types for the same identifier")
        nodes[identifier] = node

    return {
        "@context": {
            "schema": "https://schema.org/",
            "dct": "http://purl.org/dc/terms/",
            "prov": "http://www.w3.org/ns/prov#",
            "review": "https://example.org/gingado/review#",
        },
        "@graph": [nodes[key] for key in sorted(nodes)],
    }
