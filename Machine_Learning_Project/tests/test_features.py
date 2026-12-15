"""Verify the fixed image feature dimensions documented in the report."""

import numpy as np
import pytest


def test_basic_image_feature_dimension():
    pytest.importorskip("skimage")
    from images.preprocessing import extract_features, feature_dimension

    assert feature_dimension() == 1796
    rgb = np.zeros((128, 128, 3), dtype=np.float32)
    assert extract_features(rgb).shape == (1796,)


def test_enhanced_image_feature_dimension():
    pytest.importorskip("cv2")
    pytest.importorskip("skimage")
    from images.feature_extraction import extract_features, feature_dimension

    assert feature_dimension() == 12068
    rgb = np.zeros((160, 160, 3), dtype=np.uint8)
    assert extract_features(rgb).shape == (12068,)
