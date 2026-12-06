import pytest

from signers_pipeline.data import FEATURE_COUNT, LandmarkSample, load_csv


def _row(label: str = "A") -> list[str]:
    return ["0.5"] * FEATURE_COUNT + [label]


def test_load_csv_parses_features_and_label(tmp_path) -> None:
    csv_path = tmp_path / "landmarks.csv"
    csv_path.write_text("\n".join([",".join(_row("A")), ",".join(_row("B"))]) + "\n")

    samples = load_csv(csv_path)

    assert len(samples) == 2
    assert samples[0] == LandmarkSample(features=(0.5,) * FEATURE_COUNT, label="A")
    assert samples[1].label == "B"


def test_load_csv_rejects_wrong_column_count(tmp_path) -> None:
    csv_path = tmp_path / "bad.csv"
    csv_path.write_text("1,2,3\n")

    with pytest.raises(ValueError, match="expected"):
        load_csv(csv_path)
