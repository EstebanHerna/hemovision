"""Streamlit demo for the HemoVision blood-culture growth pipeline.

Upload a single-vial optical time series or generate one synthetically, then
run the end-to-end pipeline: turbidity curve, sigma-separation onset marker and
the growth/control classification with the baseline model's probability.
"""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from hemovision.classification.classifier import GrowthClassifier
from hemovision.pipeline import (
    AnalysisResult,
    analyze_record,
    load_default_model,
    parse_series_csv,
    record_from_columns,
)
from hemovision.synthetic.generator import (
    CONTROL_LABEL,
    GROWTH_LABEL,
    SyntheticConfig,
    VialSeries,
    generate_dataset,
)
from hemovision.training.train_baseline import VialRecord

ACCENT = "#0E7C7B"
GROWTH_COLOR = "#C2410C"
CONTROL_COLOR = "#15803D"
MUTED = "#667085"

CUSTOM_CSS = f"""
<style>
.block-container {{ max-width: 880px; padding-top: 2.5rem; }}
h1 {{ letter-spacing: -0.02em; font-weight: 700; }}
.hv-sub {{ color: {MUTED}; font-size: 0.95rem; margin-top: -0.4rem; }}
.hv-card {{ border: 1px solid #E4E7EC; border-radius: 12px; padding: 1.15rem 1.35rem;
    background: #FFFFFF; }}
.hv-badge {{ display: inline-block; padding: 0.25rem 0.7rem; border-radius: 999px;
    font-weight: 600; font-size: 0.8rem; color: #FFFFFF; }}
.stButton > button {{ border-radius: 10px; font-weight: 600;
    transition: transform 160ms cubic-bezier(0.23, 1, 0.32, 1); }}
.stButton > button:active {{ transform: scale(0.98); }}
</style>
"""


@st.cache_resource
def _model() -> GrowthClassifier:
    return load_default_model()


def _synthetic_record(label: str, onset: int, seed: int) -> tuple[VialRecord, VialSeries]:
    config = SyntheticConfig(
        n_vials_per_class=1, n_frames=16, onset_frame_min=onset, onset_frame_max=onset, seed=seed
    )
    dataset = generate_dataset(config)
    vial = dataset[0] if label == GROWTH_LABEL else dataset[-1]
    record = record_from_columns(
        vial.frames.tolist(),
        vial.turbidity.tolist(),
        vial.variance.tolist(),
        vial.glcm_contrast.tolist(),
        vial.hue_delta.tolist(),
        vial_id=vial.vial_id,
    )
    return record, vial


def _sidebar() -> tuple[VialRecord | None, float]:
    st.sidebar.header("Input")
    mode = st.sidebar.radio("Series source", ["Generate synthetic", "Upload CSV"])
    control_std = st.sidebar.slider("Control baseline std", 0.002, 0.05, 0.01, 0.001)
    if mode == "Generate synthetic":
        label = st.sidebar.selectbox("Class", [GROWTH_LABEL, CONTROL_LABEL])
        onset = st.sidebar.slider("True onset frame", 6, 10, 8)
        seed = st.sidebar.number_input("Seed", min_value=0, value=42, step=1)
        record, _ = _synthetic_record(label, int(onset), int(seed))
        return record, control_std
    upload = st.sidebar.file_uploader("Time-series CSV", type=["csv"])
    if upload is None:
        return None, control_std
    try:
        return parse_series_csv(upload.getvalue().decode("utf-8")), control_std
    except (ValueError, UnicodeDecodeError) as exc:
        st.sidebar.error(f"Invalid CSV: {exc}")
        return None, control_std


def _turbidity_chart(record: VialRecord, result: AnalysisResult) -> alt.LayerChart:
    frame = pd.DataFrame({"frame": record.frames, "turbidity": record.turbidity})
    line = (
        alt.Chart(frame)
        .mark_line(color=ACCENT, strokeWidth=2.5, point=alt.OverlayMarkDef(color=ACCENT, size=35))
        .encode(
            x=alt.X("frame:Q", title="Frame"),
            y=alt.Y("turbidity:Q", title="Relative turbidity"),
        )
    )
    if result.onset_frame is None:
        return alt.layer(line).properties(height=320)
    rule = (
        alt.Chart(pd.DataFrame({"onset": [result.onset_frame]}))
        .mark_rule(color=GROWTH_COLOR, strokeDash=[6, 4], strokeWidth=2)
        .encode(x="onset:Q")
    )
    return alt.layer(line, rule).properties(height=320)


def _result_card(result: AnalysisResult) -> None:
    is_growth = result.classification == GROWTH_LABEL
    color = GROWTH_COLOR if is_growth else CONTROL_COLOR
    onset = "not detected" if result.onset_frame is None else (
        f"frame {result.onset_frame} (~{result.onset_minutes:.0f} min)"
    )
    st.markdown(
        f"<div class='hv-card'>"
        f"<span class='hv-badge' style='background:{color}'>{result.classification.upper()}</span>"
        f"<p style='margin:0.75rem 0 0 0; font-size:0.9rem; color:{MUTED}'>"
        f"Model confidence <b style='color:#1F2933'>{result.confidence:.0%}</b> &nbsp;|&nbsp; "
        f"Onset {onset} &nbsp;|&nbsp; {result.n_frames} frames</p></div>",
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(page_title="HemoVision", page_icon=None, layout="centered")
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.title("HemoVision")
    st.markdown(
        "<p class='hv-sub'>Early visual detection of bacterial growth in blood cultures.</p>",
        unsafe_allow_html=True,
    )
    record, control_std = _sidebar()
    if record is None:
        st.info("Generate a synthetic series or upload a CSV from the sidebar to run the pipeline.")
        return
    result = analyze_record(record, _model(), control_std=control_std)
    _result_card(result)
    st.markdown("### Turbidity time series")
    st.altair_chart(_turbidity_chart(record, result), width="stretch")


if __name__ == "__main__":
    main()
