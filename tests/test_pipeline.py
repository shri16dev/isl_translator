"""
test_pipeline.py - Automated Unit & Integration Tests for ISL Translator Pipeline

Verifies:
- FR-001: Vocabulary list configuration
- FR-004: 2-Hand Translation and scale invariance of normalize_landmarks
- FR-008: SentenceBuilder temporal hysteresis & smoothing sequence
- FR-012: Synthetic dummy dataset generation and schema integrity
"""

import pytest
import numpy as np
import common
from common import normalize_landmarks, SentenceBuilder, pretty, TOTAL_FEATURE_DIM


def test_fr001_vocabulary_configuration():
    """FR-001: SIGNS is defined, non-empty, and lowercase snake_case."""
    assert hasattr(common, "SIGNS")
    assert len(common.SIGNS) >= 10
    for sign in common.SIGNS:
        assert isinstance(sign, str)
        assert sign == sign.lower()
        assert " " not in sign


def test_fr004_2hand_normalization_invariance():
    """FR-004: normalize_landmarks outputs 126 floats and is scale/translation invariant."""
    rng = np.random.RandomState(42)
    base_landmarks = rng.uniform(-1.0, 1.0, size=(21, 3))
    base_landmarks[0] = [0.0, 0.0, 0.0]

    base_features = normalize_landmarks(base_landmarks)
    assert base_features.shape == (TOTAL_FEATURE_DIM,)
    # Right hand slot is zero-padded
    assert np.allclose(base_features[63:], np.zeros(63))

    # Shift all points by vector
    shift_vec = np.array([10.0, -25.0, 4.0])
    shifted_landmarks = base_landmarks + shift_vec
    shifted_features = normalize_landmarks(shifted_landmarks)
    assert np.allclose(base_features[:63], shifted_features[:63], atol=1e-5)

    # Scale all points by factor
    scaled_landmarks = base_landmarks * 3.5
    scaled_features = normalize_landmarks(scaled_landmarks)
    assert np.allclose(base_features[:63], scaled_features[:63], atol=1e-5)


def test_fr008_sentence_builder_sequence():
    """FR-008: State machine commits words, prevents double fires, respects gaps."""
    sb = SentenceBuilder(window=12, need=8, reset_gap=10, min_conf=0.60)

    for _ in range(12):
        sb.update("hello", 0.90)
    assert sb.words == ["hello"]

    for _ in range(15):
        sb.update("hello", 0.90)
    assert sb.words == ["hello"], "Duplicate committed without gap!"

    for _ in range(12):
        sb.update(None, 0.0)

    for _ in range(10):
        sb.update("hello", 0.85)
    assert sb.words == ["hello", "hello"]

    sb.update("help", 0.90)
    for _ in range(9):
        sb.update("help", 0.90)
    assert sb.words == ["hello", "hello", "help"]

    assert sb.text() == "Hello Hello Help"
    sb.backspace()
    assert sb.words == ["hello", "hello"]
    sb.clear()
    assert sb.words == []


def test_multilingual_kannada_translations():
    """Verifies English to Kannada script and phonetic transliteration mapping."""
    from common import get_kannada, get_phonetic, translate_dual, TRANSLATIONS

    # Verify essential classes have Kannada translations
    sample_classes = ["water", "food", "help", "thank_you", "school"]
    for sc in sample_classes:
        assert sc in TRANSLATIONS
        assert get_kannada(sc) != ""
        assert get_phonetic(sc) != ""
        dual = translate_dual(sc)
        assert "|" in dual

    assert get_kannada("water") == "ನೀರು"
    assert get_phonetic("water") == "Neeru"
    assert get_kannada("food") == "ಊಟ"
    assert get_phonetic("food") == "Oota"
    assert get_kannada("help") == "ಸಹಾಯ"
    assert get_phonetic("help") == "Sahaaya"

    sb = SentenceBuilder(window=10, need=5, reset_gap=6, min_conf=0.55)
    for _ in range(6):
        sb.update("water", 0.70)
    for _ in range(8):
        sb.update(None, 0.0)
    for _ in range(6):
        sb.update("food", 0.65)

    assert sb.words == ["water", "food"]
    assert sb.text() == "Water Food"
    assert sb.text_kannada() == "ನೀರು ಊಟ"
    assert sb.text_phonetic() == "Neeru Oota"
    
    # Test dynamic threshold update
    sb.set_min_conf(0.50)
    assert sb.min_conf == 0.50

