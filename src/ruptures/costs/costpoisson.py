r"""Poisson cost function for count data."""

import numpy as np
from ruptures.base import BaseCost
from ruptures.costs import NotEnoughPoints


class CostPoisson(BaseCost):
    r"""Poisson cost function for count data.
    
    This cost function is suitable for non-negative integer count signals.
    It computes the negative log-likelihood of a Poisson distribution
    for each segment.
    """

    model = "poisson"

    def __init__(self):
        """Initialize the object."""
        self.signal = None
        self.min_size = 1

    def fit(self, signal: np.ndarray) -> "CostPoisson":
        """Set parameters of the instance.

        Args:
            signal (np.ndarray): array of shape (n_samples,) or (n_samples, n_features).
                Must contain non-negative integers (count data).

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
            raise ValueError(
                "Signal must contain non-negative values for Poisson cost function. "
                "Found negative values in the signal."
            )

        return self

    def error(self, start: int, end: int) -> float:
        """Return the approximation cost on the segment [start:end].

        Args:
            start (int): start of the segment
            end (int): end of the segment

        Returns:
            float: segment cost (negative log-likelihood)

        Raises:
            NotEnoughPoints: when the segment is too short (less than `min_size` samples).
        """
        if end - start < self.min_size:
            raise NotEnoughPoints

        sub = self.signal[start:end]
        n_samples = end - start
        
        segment_sum = sub.sum(axis=0)
        mean_val = segment_sum / n_samples
        
        cost = np.zeros(self.signal.shape[1])
        
        nonzero_mask = mean_val > 0
        cost[nonzero_mask] = (
            n_samples * mean_val[nonzero_mask] 
            - segment_sum[nonzero_mask] * np.log(mean_val[nonzero_mask])
        )
        
        return float(cost.sum())
