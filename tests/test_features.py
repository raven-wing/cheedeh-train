"""Unit tests for features.py"""

import numpy as np
import pytest

from cheedeh_train.features import extract_all, extract_multichannel, get_feature_names


class TestExtractAll:
    """Tests for extract_all function."""

    def test_returns_correct_shape(self):
        """Should return (n_samples, 52) for 3-channel data."""
        X = np.random.randn(10, 3, 100)
        features = extract_all(X)
        assert features.shape == (10, 52)

    def test_requires_3_channels(self):
        """Should work with exactly 3 channels."""
        X = np.random.randn(5, 3, 100)
        features = extract_all(X)
        assert features.shape[1] == 52

    def test_no_nan_or_inf(self):
        """Should not produce NaN or inf values."""
        X = np.random.randn(10, 3, 100)
        features = extract_all(X)

        assert not np.any(np.isnan(features))
        assert not np.any(np.isinf(features))

    def test_handles_constant_signal(self):
        """Should handle constant signals without errors."""
        X = np.ones((5, 3, 100)) * 5.0  # constant signal
        features = extract_all(X)

        assert features.shape == (5, 52)
        assert not np.any(np.isnan(features))
        assert not np.any(np.isinf(features))

    def test_handles_zero_signal(self):
        """Should handle all-zero signals."""
        X = np.zeros((3, 3, 100))
        features = extract_all(X)

        assert features.shape == (3, 52)
        assert not np.any(np.isnan(features))
        assert not np.any(np.isinf(features))

    def test_different_n_points(self):
        """Should work with different number of time points."""
        for n_points in [50, 75, 100, 150, 200]:
            X = np.random.randn(5, 3, n_points)
            features = extract_all(X)
            assert features.shape == (5, 52)

    def test_deterministic(self):
        """Same input should produce same output."""
        X = np.random.randn(5, 3, 100)
        features1 = extract_all(X)
        features2 = extract_all(X)

        np.testing.assert_array_equal(features1, features2)


class TestExtractMultichannel:
    """Tests for extract_multichannel function."""

    def test_3_channels_equals_extract_all(self):
        """For 3 channels, should match extract_all output."""
        X = np.random.randn(10, 3, 100)
        features_all = extract_all(X)
        features_multi = extract_multichannel(X)

        np.testing.assert_array_equal(features_all, features_multi)

    def test_6_channels_double_features(self):
        """6 channels should produce 104 features (52 * 2)."""
        X = np.random.randn(10, 6, 100)
        features = extract_multichannel(X)
        assert features.shape == (10, 104)

    def test_9_channels_triple_features(self):
        """9 channels should produce 156 features (52 * 3)."""
        X = np.random.randn(10, 9, 100)
        features = extract_multichannel(X)
        assert features.shape == (10, 156)

    def test_requires_multiple_of_3(self):
        """Should raise error if n_channels is not multiple of 3."""
        X = np.random.randn(5, 4, 100)  # 4 channels - invalid

        with pytest.raises(ValueError, match="must be a multiple of 3"):
            extract_multichannel(X)

    def test_no_nan_or_inf(self):
        """Should not produce NaN or inf values."""
        X = np.random.randn(10, 9, 100)
        features = extract_multichannel(X)

        assert not np.any(np.isnan(features))
        assert not np.any(np.isinf(features))

    def test_handles_constant_signal(self):
        """Should handle constant signals without errors."""
        X = np.ones((5, 6, 100)) * 3.0
        features = extract_multichannel(X)

        assert features.shape == (5, 104)
        assert not np.any(np.isnan(features))

    def test_deterministic(self):
        """Same input should produce same output."""
        X = np.random.randn(5, 6, 100)
        features1 = extract_multichannel(X)
        features2 = extract_multichannel(X)

        np.testing.assert_array_equal(features1, features2)


class TestGetFeatureNames:
    """Tests for get_feature_names function."""

    def test_returns_52_names(self):
        """Should return 52 feature names for 3-channel data."""
        names = get_feature_names()
        assert len(names) == 52

    def test_all_names_are_strings(self):
        """All feature names should be strings."""
        names = get_feature_names()
        assert all(isinstance(name, str) for name in names)

    def test_all_names_unique(self):
        """All feature names should be unique."""
        names = get_feature_names()
        assert len(names) == len(set(names))

    def test_contains_expected_patterns(self):
        """Should contain expected feature name patterns."""
        names = get_feature_names()

        # Should have x, y, z prefixes
        assert any('x_' in name for name in names)
        assert any('y_' in name for name in names)
        assert any('z_' in name for name in names)

        # Should have statistical features
        assert any('mean' in name for name in names)
        assert any('std' in name for name in names)

        # Should have energy features
        assert any('energy' in name for name in names)

        # Should have magnitude features
        assert any('mag' in name for name in names)


class TestFeatureConsistency:
    """Tests for consistency between different feature extraction methods."""

    def test_multichannel_concatenates_correctly(self):
        """Multichannel should concatenate features in correct order."""
        # Create data with distinct patterns in each 3-channel group
        X = np.random.randn(5, 9, 100)

        # Extract with multichannel
        features_multi = extract_multichannel(X)

        # Extract each group separately
        features_group1 = extract_all(X[:, 0:3, :])
        features_group2 = extract_all(X[:, 3:6, :])
        features_group3 = extract_all(X[:, 6:9, :])

        # Should match concatenation
        features_concat = np.hstack([features_group1, features_group2, features_group3])
        np.testing.assert_array_almost_equal(features_multi, features_concat)

    def test_single_sample_vs_batch(self):
        """Single sample and batch should give same results per sample."""
        X_single = np.random.randn(1, 3, 100)
        X_batch = np.tile(X_single, (5, 1, 1))  # Repeat same sample 5 times

        features_single = extract_all(X_single)
        features_batch = extract_all(X_batch)

        # All rows should be identical
        for i in range(5):
            np.testing.assert_array_almost_equal(features_batch[i], features_single[0])
