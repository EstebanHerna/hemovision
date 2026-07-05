import pytest

from hemovision.pipeline import (
    MAX_FRAMES,
    parse_series_csv,
    record_from_columns,
)

HEADER = "frame,turbidity,variance,glcm_contrast,hue_delta"


def _csv(rows):
    return "\n".join([HEADER, *rows])


def test_record_from_columns_builds_arrays():
    record = record_from_columns([0, 1], [0.0, 0.2], [10.0, 12.0], [0.1, 0.2], [0.0, 0.1])
    assert record.frames.size == 2
    assert record.turbidity.tolist() == [0.0, 0.2]


def test_parse_valid_csv_orders_by_frame():
    record = parse_series_csv(_csv(["2,0.3,12,0.2,0.1", "0,0.0,10,0.1,0.0", "1,0.1,11,0.15,0.05"]))
    assert record.frames.tolist() == [0.0, 1.0, 2.0]


def test_parse_missing_header_raises():
    with pytest.raises(ValueError, match="header"):
        parse_series_csv("")


def test_parse_missing_columns_raises():
    with pytest.raises(ValueError, match="missing required columns"):
        parse_series_csv("frame,turbidity\n0,0.1")


def test_parse_no_data_rows_raises():
    with pytest.raises(ValueError, match="no data rows"):
        parse_series_csv(HEADER)


def test_parse_too_many_rows_raises():
    rows = [f"{i},0.1,10,0.1,0.0" for i in range(MAX_FRAMES + 1)]
    with pytest.raises(ValueError, match="maximum"):
        parse_series_csv(_csv(rows), max_rows=MAX_FRAMES)


def test_parse_non_numeric_raises():
    with pytest.raises(ValueError, match="non-numeric"):
        parse_series_csv(_csv(["0,abc,10,0.1,0.0"]))
