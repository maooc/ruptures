"""Tests for CostPoisson and pw_poisson."""

import numpy as np
import pytest
from ruptures.costs import cost_factory
from ruptures.costs.costpoisson import CostPoisson
from ruptures.datasets import pw_poisson
from ruptures.exceptions import NotEnoughPoints


class TestCostPoisson:
    """Tests for CostPoisson cost function."""

    def test_model_name(self):
        """Test that model name is 'poisson'."""
        c = CostPoisson()
        assert c.model == "poisson"

    def test_factory(self):
        """Test that cost_factory can create CostPoisson."""
        c = cost_factory("poisson")
        assert isinstance(c, CostPoisson)
        assert c.model == "poisson"

    def test_fit_1d(self):
        """Test fit with 1D signal."""
        signal = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
        c = CostPoisson()
        result = c.fit(signal)
        assert result is c
        assert c.signal.shape == (10, 1)

    def test_fit_2d(self):
        """Test fit with 2D signal."""
        signal = np.array([[0, 1], [2, 3], [4, 5]])
        c = CostPoisson()
        result = c.fit(signal)
        assert result is c
        assert c.signal.shape == (3, 2)

    def test_fit_negative_1d(self):
        """Test that fit raises ValueError for negative values in 1D signal."""
        signal = np.array([0, 1, -1, 3])
        c = CostPoisson()
        with pytest.raises(ValueError) as excinfo:
            c.fit(signal)
        assert "non-negative" in str(excinfo.value).lower()

    def test_fit_negative_2d(self):
        """Test that fit raises ValueError for negative values in 2D signal."""
        signal = np.array([[0, 1], [2, -3], [4, 5]])
        c = CostPoisson()
        with pytest.raises(ValueError) as excinfo:
            c.fit(signal)
        assert "non-negative" in str(excinfo.value).lower()

    def test_error_normal_1d(self):
        """Test error calculation with normal 1D signal."""
        signal = np.array([1, 1, 1, 1, 1, 10, 10, 10, 10, 10])
        c = CostPoisson().fit(signal)
        
        cost = c.error(0, 5)
        assert isinstance(cost, float)
        
        cost2 = c.error(5, 10)
        assert isinstance(cost2, float)

    def test_error_normal_2d(self):
        """Test error calculation with normal 2D signal."""
        signal = np.array([[1, 2], [1, 2], [1, 2], [10, 20], [10, 20]])
        c = CostPoisson().fit(signal)
        
        cost = c.error(0, 3)
        assert isinstance(cost, float)
        
        cost2 = c.error(3, 5)
        assert isinstance(cost2, float)

    def test_error_zero_segment(self):
        """Test error calculation with all-zero segment."""
        signal = np.array([0, 0, 0, 0, 0])
        c = CostPoisson().fit(signal)
        
        cost = c.error(0, 5)
        assert cost == 0.0

    def test_error_not_enough_points(self):
        """Test that error raises NotEnoughPoints for too short segment."""
        signal = np.array([1, 2, 3, 4, 5])
        c = CostPoisson().fit(signal)
        
        c.min_size = 2
        with pytest.raises(NotEnoughPoints):
            c.error(0, 1)

    def test_error_min_size_1(self):
        """Test error with min_size=1 (default)."""
        signal = np.array([1, 2, 3, 4, 5])
        c = CostPoisson().fit(signal)
        
        cost = c.error(0, 1)
        assert isinstance(cost, float)

    def test_sum_of_costs(self):
        """Test sum_of_costs method."""
        signal = np.array([1, 1, 1, 10, 10, 10])
        c = CostPoisson().fit(signal)
        
        bkps = [3, 6]
        total_cost = c.sum_of_costs(bkps)
        assert isinstance(total_cost, float)


class TestPwPoisson:
    """Tests for pw_poisson dataset generator."""

    def test_default_args(self):
        """Test with default arguments."""
        signal, bkps = pw_poisson()
        assert signal.shape == (200, 1)
        assert len(bkps) == 4
        assert bkps[-1] == 200

    def test_custom_args(self):
        """Test with custom arguments."""
        signal, bkps = pw_poisson(n_samples=100, n_features=2, n_bkps=5)
        assert signal.shape == (100, 2)
        assert len(bkps) == 6
        assert bkps[-1] == 100

    def test_non_negative(self):
        """Test that all values are non-negative integers."""
        signal, _ = pw_poisson(n_samples=500, n_features=3, n_bkps=5)
        assert np.all(signal >= 0)
        assert signal.dtype == int

    def test_seed_reproducibility(self):
        """Test that same seed produces same results."""
        signal1, bkps1 = pw_poisson(n_samples=100, seed=42)
        signal2, bkps2 = pw_poisson(n_samples=100, seed=42)
        
        assert np.array_equal(signal1, signal2)
        assert bkps1 == bkps2

    def test_different_seeds(self):
        """Test that different seeds produce different results."""
        signal1, bkps1 = pw_poisson(n_samples=100, seed=1)
        signal2, bkps2 = pw_poisson(n_samples=100, seed=2)
        
        assert not np.array_equal(signal1, signal2)


class TestCostPoissonIntegration:
    """Integration tests for CostPoisson with pw_poisson."""

    def test_with_generated_data(self):
        """Test CostPoisson with pw_poisson generated data."""
        signal, bkps = pw_poisson(n_samples=200, n_bkps=3, seed=123)
        c = CostPoisson().fit(signal)
        
        c.error(0, 50)
        c.error(50, 100)
        c.error(100, 200)
        c.sum_of_costs(bkps)

    def test_with_2d_generated_data(self):
        """Test CostPoisson with 2D pw_poisson generated data."""
        signal, bkps = pw_poisson(n_samples=200, n_features=3, n_bkps=2, seed=456)
        c = CostPoisson().fit(signal)
        
        c.error(0, 100)
        c.error(100, 200)
        c.sum_of_costs(bkps)
