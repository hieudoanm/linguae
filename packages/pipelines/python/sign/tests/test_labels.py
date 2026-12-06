from signers_pipeline.data import LABEL_COUNT, LABELS


def test_labels_are_the_24_static_asl_letters() -> None:
    assert LABEL_COUNT == 24
    assert LABELS == tuple("ABCDEFGHIKLMNOPQRSTUVWXY")
    assert "J" not in LABELS and "Z" not in LABELS
