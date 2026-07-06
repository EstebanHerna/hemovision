import cv2
import numpy as np

from hemovision.capture.lab_import import capture_to_rows, load_frames, write_capture_csv
from hemovision.synthetic.generator import CSV_HEADER
from hemovision.training.train_baseline import load_vial_records


def _frames(n_frames):
    return [
        (float(i) * 30.0, np.full((40, 40, 3), max(0, 220 - i * 6), dtype=np.uint8))
        for i in range(n_frames)
    ]


def test_capture_to_rows_matches_schema_width():
    rows = capture_to_rows("saureus_rep1", _frames(3), label="growth")
    assert len(rows) == 3
    assert all(len(row) == len(CSV_HEADER) for row in rows)


def test_written_csv_has_dataset_header(tmp_path):
    rows = capture_to_rows("control_rep1", _frames(3), label="control")
    out = write_capture_csv(rows, tmp_path / "capture.csv")
    lines = out.read_text(encoding="utf-8").strip().splitlines()
    assert lines[0] == ",".join(CSV_HEADER)
    assert len(lines) == 1 + 3


def test_imported_csv_loads_into_training_records(tmp_path):
    rows = capture_to_rows("ecoli_rep1", _frames(4), label="growth")
    out = write_capture_csv(rows, tmp_path / "capture.csv")
    records = load_vial_records(out)
    assert len(records) == 1
    assert records[0].label == 1
    assert records[0].frames.size == 4


def test_load_frames_reads_png_sequence(tmp_path):
    for i in range(3):
        cv2.imwrite(str(tmp_path / f"{i:04d}.png"), np.full((30, 30, 3), 200, dtype=np.uint8))
    frames = load_frames(tmp_path, interval_minutes=30.0)
    assert len(frames) == 3
    assert frames[1][0] == 30.0
