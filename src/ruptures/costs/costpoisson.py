r"""Poisson process changes (CostPoisson)"""

import numpy as np
from ruptures.base import BaseCost
from ruptures.costs import NotEnoughPoints


class CostPoisson(BaseCost):
    """Poisson process change."""

    model = "poisson"

    def __init__(self):
        """Initialize the object."""
        self.signal = None
        self.min_size = 1

    def fit(self, signal: np.ndarray) -> "CostPoisson":
        """Set parameters of the instance.

        Args:
            signal (array): signal of shape (n_samples,) or
                (n_samples, n_features)

        Returns:
            self

        Raises:
            ValueError: if the signal contains negative values
        """
        # Check for negative values
        if np.any(signal < 0):
            raise ValueError("Signal must contain non-negative values for Poisson cost function")
        
        if signal.ndim == 1:
            self.signal = signal.reshape(-1, 1)
        else:
            self.signal = signal
        self.n_samples, self.n_dims = self.signal.shape
        return self

    def error(self, start: int, end: int) -> float:
        """Return the approximation cost on the segment [start:end].

        Args:
            start (int): start of the segment
            end (int): end of the segment

        Returns:
            segment cost

        Raises:
            NotEnoughPoints: when the segment is too short (less than `min_size`
                samples).
        """
        if end - start < self.min_size:
            raise NotEnoughPoints
        sub = self.signal[start:end]
        
        # Calculate Poisson negative log-likelihood
        # The formula is: sum(k * log(lambda) - lambda) for each data point
        # We can ignore the constant term (sum of log(k!)) since it's independent of the segment
        lambda_hat = np.mean(sub, axis=0)
        # Avoid division by zero or log(0)
        lambda_hat = np.maximum(lambda_hat, 1e-10)
        log_likelihood = np.sum(sub * np.log(lambda_hat) - lambda_hat)
        # Return negative log-likelihood
        return -log_likelihood