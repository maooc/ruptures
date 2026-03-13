"""Tests for CostPoisson and pw_poisson."""

import numpy as np
import pytest

from ruptures.costs import CostPoisson, cost_factory
from ruptures.datasets import pw_poisson
from ruptures.exceptions import NotEnoughPoints
from ruptures import Binseg


class TestCostPoisson:
    """Test suite for CostPoisson."""

    def test_1d_input(self):
        """Test CostPoisson with 1D input."""
        signal = np.array([1, 2, 3, 4, 5], dtype=int)
        cost = CostPoisson()
        cost.fit(signal)
        assert cost.signal.shape == (5, 1)

    def test_2d_input(self):
        """Test CostPoisson with 2D input."""
        signal = np.array([[1, 2], [3, 4], [5, 6], [7, 8]], dtype=int)
        cost = CostPoisson()
        cost.fit(signal)
        assert cost.signal.shape == (4, 2)

    def test_negative_values_error(self):
        """Test that negative values raise ValueError."""
        signal = np.array([1, -1, 3, 4, 5])
        cost = CostPoisson()
        with pytest.raises(ValueError, match="non-negative"):
            cost.fit(signal)

    def test_negative_values_error_2d(self):
        """Test that negative values in 2D input raise ValueError."""
        signal = np.array([[1, 2], [3, -4], [5, 6]])
        cost = CostPoisson()
        with pytest.raises(ValueError, match="non-negative"):
            cost.fit(signal)

    def test_not_enough_points(self):
        """Test NotEnoughPoints exception for short segments."""
        signal = np.array([1, 2, 3, 4, 5], dtype=int)
        cost = CostPoisson()
        cost.fit(signal)
        # min_size is 1, so segment of size 0 should raise
        with pytest.raises(NotEnoughPoints):
            cost.error(0, 0)

    def test_error_calculation_1d(self):
        """Test error calculation for 1D signal."""
        # All zeros - cost should be 0
        signal = np.zeros(10, dtype=int)
        cost = CostPoisson()
        cost.fit(signal)
        assert cost.error(0, 10) == 0.0

        # All ones - mean is 1, cost = n * 1 * (1 - log(1)) = n * 1 * 1 = n
        signal = np.ones(10, dtype=int)
        cost = CostPoisson()
        cost.fit(signal)
        expected = 10 * 1 * (1 - np.log(1))  # = 10
        assert np.isclose(cost.error(0, 10), expected)

    def test_error_calculation_2d(self):
        """Test error calculation for 2D signal."""
        # 2D signal with all zeros
        signal = np.zeros((10, 2), dtype=int)
        cost = CostPoisson()
        cost.fit(signal)
        assert cost.error(0, 10) == 0.0

    def test_sum_of_costs(self):
        """Test sum_of_costs method."""
        signal = np.array([1, 1, 1, 5, 5, 5, 10, 10, 10], dtype=int)
        cost = CostPoisson()
        cost.fit(signal)
        bkps = [3, 6, 9]
        soc = cost.sum_of_costs(bkps)
        assert isinstance(soc, float)

    def test_cost_factory(self):
        """Test that cost_factory can create CostPoisson."""
        cost = cost_factory("poisson")
        assert isinstance(cost, CostPoisson)

    def test_integration_with_binseg(self):
        """Test CostPoisson integration with Binseg algorithm."""
        signal, bkps = pw_poisson(n_samples=100, n_bkps=2, seed=42)
        algo = Binseg(model="poisson", min_size=5).fit(signal)
        predicted_bkps = algo.predict(n_bkps=2)
        assert len(predicted_bkps) == 3  # 2 bkps + end
        assert predicted_bkps[-1] == len(signal)


class TestPwPoisson:
    """Test suite for pw_poisson dataset generator."""

    def test_default_args(self):
        """Test pw_poisson with default arguments."""
        signal, bkps = pw_poisson()
        assert signal.shape == (200,)
        assert len(bkps) == 4  # 3 bkps + end
        assert bkps[-1] == 200
        assert signal.dtype == int
        assert np.all(signal >= 0)

    def test_custom_args(self):
        """Test pw_poisson with custom arguments."""
        signal, bkps = pw_poisson(n_samples=500, n_bkps=5, seed=123)
        assert signal.shape == (500,)
        assert len(bkps) == 6  # 5 bkps + end
        assert bkps[-1] == 500
        assert np.all(signal >= 0)

    def test_seed_reproducibility(self):
        """Test that same seed produces same results."""
        signal1, bkps1 = pw_poisson(n_samples=100, n_bkps=2, seed=42)
        signal2, bkps2 = pw_poisson(n_samples=100, n_bkps=2, seed=42)
        assert np.array_equal(signal1, signal2)
        assert bkps1 == bkps2

    def test_different_seeds(self):
        """Test that different seeds produce different results."""
        signal1, _ = pw_poisson(n_samples=100, n_bkps=2, seed=42)
        signal2, _ = pw_poisson(n_samples=100, n_bkps=2, seed=43)
        # Very unlikely to be exactly equal with different seeds
        assert not np.array_equal(signal1, signal2)

    def test_exported_from_ruptures(self):
        """Test that pw_poisson is exported from ruptures package."""
        from ruptures import pw_poisson as exported_pw_poisson

        signal, bkps = exported_pw_poisson(n_samples=50, n_bkps=1, seed=42)
        assert signal.shape == (50,)
        assert len(bkps) == 2
