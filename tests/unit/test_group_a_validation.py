"""Group A - input validation (deterministic). REQ: R2."""

import pytest

from hybrid_search.ai.mock_adapter import MockRetriever
from hybrid_search.rules.query_validator import ValidationError, validate_request


def test_tc01_valid_input_accepted():
    vq = validate_request(
        {
            "q": "river water levels",
            "mode": "hybrid",
            "filters": {"organization": "mwu", "format": "csv"},
            "page": "2",
        }
    )
    assert vq.text == "river water levels" and vq.mode == "hybrid"
    assert vq.filters == {"organization": "mwu", "format": "CSV"} and vq.page == 2


def test_tc02_missing_required_field_rejected_and_ai_not_called(make_coord):
    mock = MockRetriever([("ds-a", 0.9)])
    coord = make_coord(mock)
    with pytest.raises(ValidationError) as e:
        coord.search({"mode": "hybrid"})
    assert e.value.field == "q" and "required" in e.value.message
    assert mock.calls == []


@pytest.mark.parametrize(
    "bad",
    [
        {"q": 123},
        {"q": "x", "page": "abc"},
        {"q": "x", "page": 1.5},
        {"q": "x", "filters": {"organization": 5}},
        {"q": "x", "filters": "sea"},
    ],
)
def test_tc03_wrong_data_type_rejected(bad):
    with pytest.raises(ValidationError):
        validate_request(bad)


@pytest.mark.parametrize("page,ok", [(0, False), (1, True), (50, True), (51, False), (-3, False)])
def test_tc04_page_range_boundaries(page, ok):
    if ok:
        assert validate_request({"q": "x", "page": page}).page == page
    else:
        with pytest.raises(ValidationError):
            validate_request({"q": "x", "page": page})


def test_tc04_query_length_boundary():
    assert len(validate_request({"q": "a" * 500}).text) == 500
    with pytest.raises(ValidationError):
        validate_request({"q": "a" * 501})


@pytest.mark.parametrize(
    "q", ["<script>alert(1)</script>", "water javascript:alert(1)", "<img src=x onerror=alert(1)>"]
)
def test_tc05_unsafe_input_rejected(q):
    with pytest.raises(ValidationError) as e:
        validate_request({"q": q})
    assert "unsafe" in e.value.message


def test_tc05_markup_and_control_chars_cleaned():
    vq = validate_request({"q": "<b>air</b>\x00 quality\x07"})
    assert vq.text == "air quality"


def test_blank_hybrid_query_rejected_but_conventional_browse_allowed():
    with pytest.raises(ValidationError):
        validate_request({"q": "   ", "mode": "hybrid"})
    assert validate_request({"q": "", "mode": "conventional"}).text == ""


def test_unknown_mode_and_filter_rejected():
    with pytest.raises(ValidationError):
        validate_request({"q": "x", "mode": "magic"})
    with pytest.raises(ValidationError):
        validate_request({"q": "x", "filters": {"licence": "cc"}})
    with pytest.raises(ValidationError):
        validate_request({"q": "x", "filters": {"organization": "nasa"}})
