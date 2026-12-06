"""Tests for the pure-Python feature transform (no MediaPipe needed)."""

from types import SimpleNamespace

import pytest

from signers_pipeline.data import FEATURE_COUNT, N_LANDMARKS
from signers_pipeline.features import HAND_CONNECTIONS, extract_features


def _hand() -> list[SimpleNamespace]:
    # A plausible 21-landmark hand: wrist at origin-ish, fingers extending +y.
    pts = [(0.5, 0.8, 0.0)]  # 0 wrist
    for i in range(1, 5):  # thumb
        pts.append((0.4 - i * 0.05, 0.75 - i * 0.05, 0.02 * i))
    for base in (5, 9, 13, 17):  # four fingers, two joints each
        pts.append((0.5 + (base - 5) * 0.04, 0.7, 0.0))
        pts.append((0.5 + (base - 5) * 0.04, 0.6 - (base // 5) * 0.05, 0.01))
        pts.append((0.5 + (base - 5) * 0.04, 0.5 - (base // 5) * 0.05, 0.02))
        pts.append((0.5 + (base - 5) * 0.04, 0.4 - (base // 5) * 0.05, 0.03))
    return [SimpleNamespace(x=x, y=y, z=z) for x, y, z in pts[:N_LANDMARKS]]


def test_feature_count_and_layout() -> None:
    feats = extract_features(_hand())
    assert len(feats) == FEATURE_COUNT == 126
    # First 63 are wrist-normalised landmark coords; wrist maps to 0.
    assert feats[0] == pytest.approx(0.0)
    assert feats[1] == pytest.approx(0.0)
    assert feats[2] == pytest.approx(0.0)


def test_scale_and_translation_invariance() -> None:
    hand = _hand()
    f1 = extract_features(hand)
    # Translate + scale all coords: wrist-normalised landmark coords are
    # invariant; raw bone vectors pick up the scale factor.
    scaled = [
        SimpleNamespace(x=lm.x * 2 + 0.1, y=lm.y * 2 - 0.3, z=lm.z * 2)
        for lm in hand
    ]
    f2 = extract_features(scaled)
    assert f2[:63] == pytest.approx(f1[:63], abs=1e-4)
    for a, b in zip(f1[63:], f2[63:]):
        assert b == pytest.approx(a * 2, rel=1e-4)


def test_connections_cover_all_landmarks() -> None:
    assert len(HAND_CONNECTIONS) == 21
    used = {i for pair in HAND_CONNECTIONS for i in pair}
    assert used == set(range(N_LANDMARKS))


def test_rejects_wrong_landmark_count() -> None:
    with pytest.raises(ValueError, match="21 landmarks"):
        extract_features(_hand()[:20])
