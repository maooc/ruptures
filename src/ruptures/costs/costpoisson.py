"""Poisson process changes (CostPoisson)"""

import numpy as np
from numpy.typing import NDArray

from ruptures.base import BaseCost
from ruptures.costs import NotEnoughPoints


class CostPoisson(BaseCost):
    """Poisson process change for count data."""

    model = "poisson"

    def __init__(self):
        """Initialize the object."""
        self.signal = None
        self.min_size = 1

    def fit(self, signal: NDArray[np.int_]) -> "CostPoisson":
        """Set parameters of the instance.

        Args:
            signal (array): signal of shape (n_samples,) or
                (n_samples, n_features). Must contain non-negative integers.

        Returns:
            self

        Raises:
            ValueError: if signal contains negative values.
        """
        if signal.ndim == 1:
            self.signal = signal.reshape(-1, 1)
        else:
            self.signal = signal

        if np.any(self.signal < 0):
            raise ValueError("Signal must contain non-negative values for Poisson cost function. Found negative values in the signal.")

        self.n_samples, self.n_dims = self.signal.shape
        return self

    def error(self, start: int, end: int) -> float:
        """Return the approximation cost on the segment [start:end].

        The cost is computed as the negative log-likelihood of the Poisson
        model. For a segment with observations x_1, ..., x_n and
        MLE estimate lambda_hat = x_bar, the negative log-likelihood
        (ignoring constant terms) is:

        C = n * lambda_hat - sum(x_i) * log(lambda_hat)

        where n = end - start is the segment length.

        This can be rewritten as:

        C = n * x_bar - n * x_bar * log(x_bar)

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
        n = end - start

        cost = 0.0
        for dim in range(self.n_dims):
            segment = sub[:, dim]
            mean_val = segment.mean()
            if mean_val > 0:
                # Negative log-likelihood: n * mean - sum(x) * log(mean)
                # Since sum(x) = n * mean, this becomes:
                # n * mean - n * mean * log(mean) = n * mean * (1 - log(mean))
                cost += n * mean_val * (1.0 - np.log(mean_val))
            else:
                # If mean is 0, all values are 0
                # The cost is 0 since there's no variation
                cost += 0.0

        return cost
