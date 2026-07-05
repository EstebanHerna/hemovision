import cv2
import numpy as np
from typer.testing import CliRunner

from hemovision.cli import app

runner = CliRunner()


def _write_frames(directory, n_frames, drop):
    for i in range(n_frames):
        value = max(0, 220 - drop * i)
        frame = np.full((40, 40, 3), value, dtype=np.uint8)
        cv2.imwrite(str(directory / f"frame_{i:03d}.png"), frame)


class TestAnalyze:
    def test_growth_sequence_detected(self, tmp_path):
        _write_frames(tmp_path, n_frames=10, drop=12)
        result = runner.invoke(app, ["analyze", str(tmp_path), "--control-std", "0.003"])
        assert result.exit_code == 0
        assert "Growth" in result.stdout

    def test_not_a_directory_exits_one(self, tmp_path):
        result = runner.invoke(app, ["analyze", str(tmp_path / "missing")])
        assert result.exit_code == 1

    def test_no_frames_exits_one(self, tmp_path):
        result = runner.invoke(app, ["analyze", str(tmp_path)])
        assert result.exit_code == 1


class TestVersion:
    def test_version_prints_number(self):
        result = runner.invoke(app, ["version"])
        assert result.exit_code == 0
        assert "0.1.0" in result.stdout
