from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from hemovision.api.main import SeriesRequest
from hemovision.pipeline import parse_series_csv

_ANY_FLOAT = st.floats()  # includes NaN and +/- infinity
_HEADER = "frame,turbidity,variance,glcm_contrast,hue_delta"


@given(st.text(max_size=400))
@settings(max_examples=200)
def test_parse_csv_only_raises_value_error_on_text(text):
    try:
        parse_series_csv(text)
    except ValueError:
        pass


@given(
    st.lists(
        st.lists(st.one_of(_ANY_FLOAT, st.text(max_size=6)), min_size=0, max_size=7),
        max_size=25,
    )
)
@settings(max_examples=200)
def test_parse_csv_handles_ragged_and_non_finite_rows(rows):
    body = "\n".join(",".join(str(value) for value in row) for row in rows)
    try:
        parse_series_csv("\n".join([_HEADER, body]))
    except ValueError:
        pass


@given(
    st.lists(
        st.fixed_dictionaries(
            {
                "frame": _ANY_FLOAT,
                "turbidity": _ANY_FLOAT,
                "variance": _ANY_FLOAT,
                "glcm_contrast": _ANY_FLOAT,
                "hue_delta": _ANY_FLOAT,
            }
        ),
        max_size=12,
    )
)
@settings(max_examples=200)
def test_series_request_only_raises_validation_error(points):
    try:
        SeriesRequest(points=points)
    except ValidationError:
        pass
