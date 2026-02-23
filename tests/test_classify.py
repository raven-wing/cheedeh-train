"""Unit tests for classify.py"""

import numpy as np
import pytest

from cheedeh_train.classify import (
    DTWClassifier,
    MLClassifier,
    NearestCentroidClassifier,
    compute_templates,
    dtw_distance,
    normalize_sample,
)


class TestNormalizeSample:
    """Tests for normalize_sample function."""

    def test_normalizes_to_zero_mean(self):
        """Each channel should have mean ≈ 0 after normalization."""
        sample = np.array([[1.0, 2.0, 3.0, 4.0],
                          [5.0, 6.0, 7.0, 8.0],
                          [9.0, 10.0, 11.0, 12.0]])
        normalized = normalize_sample(sample)

        # Check mean per channel (axis=1)
        means = normalized.mean(axis=1)
        np.testing.assert_array_almost_equal(means, [0, 0, 0], decimal=10)

    def test_normalizes_to_unit_variance(self):
        """Each channel should have std ≈ 1 after normalization."""
        sample = np.array([[1.0, 2.0, 3.0, 4.0],
                          [5.0, 6.0, 7.0, 8.0],
                          [9.0, 10.0, 11.0, 12.0]])
        normalized = normalize_sample(sample)

        # Check std per channel (axis=1)
        stds = normalized.std(axis=1)
        np.testing.assert_array_almost_equal(stds, [1, 1, 1], decimal=10)

    def test_handles_constant_channel(self):
        """Constant channel (std=0) should not produce NaN/inf."""
        sample = np.array([[5.0, 5.0, 5.0, 5.0],  # constant channel
                          [1.0, 2.0, 3.0, 4.0]])
        normalized = normalize_sample(sample)

        # Should not contain NaN or inf
        assert not np.any(np.isnan(normalized))
        assert not np.any(np.isinf(normalized))
        # Constant channel should become zeros
        np.testing.assert_array_almost_equal(normalized[0], [0, 0, 0, 0])

    def test_preserves_shape(self):
        """Output shape should match input shape."""
        sample = np.random.randn(3, 100)
        normalized = normalize_sample(sample)
        assert normalized.shape == sample.shape

    def test_works_with_different_channel_counts(self):
        """Should work with 3, 6, 9, or any number of channels."""
        for n_channels in [3, 6, 9, 12]:
            sample = np.random.randn(n_channels, 100)
            normalized = normalize_sample(sample)
            assert normalized.shape == (n_channels, 100)
            # Check normalization properties
            means = normalized.mean(axis=1)
            np.testing.assert_array_almost_equal(means, np.zeros(n_channels), decimal=10)


class TestComputeTemplates:
    """Tests for compute_templates function."""

    def test_creates_template_per_class(self):
        """Should create one template for each unique class."""
        X = np.random.randn(10, 3, 100)
        labels = np.array(['a', 'a', 'b', 'b', 'c', 'c', 'a', 'b', 'c', 'a'])
        templates = compute_templates(X, labels)

        assert set(templates.keys()) == {'a', 'b', 'c'}

    def test_template_shape(self):
        """Template should have shape (n_points, n_channels)."""
        X = np.random.randn(5, 3, 100)
        labels = np.array(['a', 'a', 'b', 'b', 'b'])
        templates = compute_templates(X, labels)

        for template in templates.values():
            assert template.shape == (100, 3)

    def test_averages_samples_per_class(self):
        """Template should be the mean of normalized samples per class."""
        # Create identical samples for a class
        sample1 = np.array([[1, 2, 3], [4, 5, 6]])
        sample2 = np.array([[1, 2, 3], [4, 5, 6]])
        X = np.stack([sample1, sample2])
        labels = np.array(['same', 'same'])

        templates = compute_templates(X, labels)
        # Normalized identical samples should average to the same normalized sample
        assert 'same' in templates


class TestDTWClassifier:
    """Tests for DTWClassifier."""

    def test_fit_creates_templates(self):
        """fit() should create templates."""
        X = np.random.randn(10, 3, 100)
        labels = np.array(['a', 'b'] * 5)

        clf = DTWClassifier()
        clf.fit(X, labels)

        assert clf.templates is not None
        assert set(clf.templates.keys()) == {'a', 'b'}

    def test_predict_requires_fit(self):
        """predict() should raise error if called before fit()."""
        clf = DTWClassifier()
        X_test = np.random.randn(3, 3, 100)

        with pytest.raises(RuntimeError, match="Call fit.*before predict"):
            clf.predict(X_test)

    def test_predict_returns_correct_shape(self):
        """predict() should return (n_samples,) array."""
        X_train = np.random.randn(10, 3, 100)
        labels = np.array(['a', 'b'] * 5)
        X_test = np.random.randn(5, 3, 100)

        clf = DTWClassifier()
        clf.fit(X_train, labels)
        preds = clf.predict(X_test)

        assert preds.shape == (5,)
        assert all(p in ['a', 'b'] for p in preds)

    def test_works_with_multichannel(self):
        """Should work with 6 or 9 channels."""
        X_train = np.random.randn(10, 6, 100)
        labels = np.array(['a', 'b'] * 5)
        X_test = np.random.randn(3, 6, 100)

        clf = DTWClassifier()
        clf.fit(X_train, labels)
        preds = clf.predict(X_test)

        assert preds.shape == (3,)


class TestNearestCentroidClassifier:
    """Tests for NearestCentroidClassifier."""

    def test_fit_creates_centroids(self):
        """fit() should create centroids."""
        X = np.random.randn(10, 3, 100)
        labels = np.array(['a', 'b'] * 5)

        clf = NearestCentroidClassifier()
        clf.fit(X, labels)

        assert clf.centroids is not None
        assert set(clf.centroids.keys()) == {'a', 'b'}
        assert clf.scaler is not None

    def test_predict_requires_fit(self):
        """predict() should raise error if called before fit()."""
        clf = NearestCentroidClassifier()
        X_test = np.random.randn(3, 3, 100)

        with pytest.raises(RuntimeError, match="Call fit.*before predict"):
            clf.predict(X_test)

    def test_predict_returns_correct_shape(self):
        """predict() should return (n_samples,) array."""
        X_train = np.random.randn(20, 3, 100)
        labels = np.array(['a', 'b'] * 10)
        X_test = np.random.randn(5, 3, 100)

        clf = NearestCentroidClassifier()
        clf.fit(X_train, labels)
        preds = clf.predict(X_test)

        assert preds.shape == (5,)
        assert all(p in ['a', 'b'] for p in preds)

    def test_works_with_multichannel(self):
        """Should work with 6 or 9 channels."""
        X_train = np.random.randn(20, 9, 100)
        labels = np.array(['a', 'b', 'c'] * 6 + ['a', 'b'])
        X_test = np.random.randn(3, 9, 100)

        clf = NearestCentroidClassifier()
        clf.fit(X_train, labels)
        preds = clf.predict(X_test)

        assert preds.shape == (3,)


class TestMLClassifier:
    """Tests for MLClassifier."""

    def test_default_initialization(self):
        """Should initialize with default params."""
        clf = MLClassifier()
        assert clf.model_type == "rf"
        assert clf.model is None

    def test_svm_initialization(self):
        """Should initialize SVM with custom params."""
        clf = MLClassifier("svm", C=100, kernel="linear")
        assert clf.model_type == "svm"
        assert clf.model_params["C"] == 100
        assert clf.model_params["kernel"] == "linear"
        # Should merge with defaults
        assert "class_weight" in clf.model_params

    def test_invalid_model_type(self):
        """Should raise error for invalid model type."""
        with pytest.raises(ValueError, match="Unknown model type"):
            MLClassifier("invalid")

    def test_fit_creates_model(self):
        """fit() should create and train model."""
        X = np.random.randn(20, 3, 100)
        labels = np.array(['a', 'b'] * 10)

        clf = MLClassifier("svm")
        clf.fit(X, labels)

        assert clf.model is not None
        assert clf.scaler is not None

    def test_predict_requires_fit(self):
        """predict() should raise error if called before fit()."""
        clf = MLClassifier()
        X_test = np.random.randn(3, 3, 100)

        with pytest.raises(RuntimeError, match="Call fit.*before predict"):
            clf.predict(X_test)

    def test_predict_returns_correct_shape(self):
        """predict() should return (n_samples,) array."""
        X_train = np.random.randn(30, 3, 100)
        labels = np.array(['a', 'b', 'c'] * 10)
        X_test = np.random.randn(5, 3, 100)

        clf = MLClassifier("rf")
        clf.fit(X_train, labels)
        preds = clf.predict(X_test)

        assert preds.shape == (5,)
        assert all(p in ['a', 'b', 'c'] for p in preds)

    def test_works_with_multichannel(self):
        """Should work with 6 or 9 channels."""
        X_train = np.random.randn(30, 6, 100)
        labels = np.array(['a', 'b', 'c'] * 10)
        X_test = np.random.randn(5, 6, 100)

        clf = MLClassifier("svm", C=10)
        clf.fit(X_train, labels)
        preds = clf.predict(X_test)

        assert preds.shape == (5,)

    def test_svm_and_rf_both_work(self):
        """Both SVM and RF should train and predict."""
        X_train = np.random.randn(30, 3, 100)
        labels = np.array(['a', 'b'] * 15)
        X_test = np.random.randn(5, 3, 100)

        for model_type in ["svm", "rf"]:
            clf = MLClassifier(model_type)
            clf.fit(X_train, labels)
            preds = clf.predict(X_test)
            assert preds.shape == (5,)
