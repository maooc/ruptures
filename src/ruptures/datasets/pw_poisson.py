r"""Piecewise Poisson process (pw_poisson)"""

from itertools import cycle
from typing import Tuple, List, Optional

import numpy as np

from ruptures.utils import draw_bkps

def pw_poisson(n_samples: int = 200, n_bkps: int = 3, seed: Optional[int] = None) -> Tuple[np.ndarray, List[int]]:
    """Return a piecewise Poisson signal and the associated changepoints.

    Args:
        n_samples (int, optional): signal length
        n_bkps (int, optional): number of change points
        seed (int): random seed

    Returns:
        tuple: signal of shape (n_samples,), list of breakpoints
    """
    # breakpoints
    bkps = draw_bkps(n_samples, n_bkps, seed=seed)
    # we create the signal
    signal = np.zeros(n_samples, dtype=int)
    # Define different lambda values for each segment
    lambdas = [1, 5, 10, 2]
    rng = np.random.default_rng(seed=seed)
    start = 0
    for end, lam in zip(bkps, cycle(lambdas)):
        signal[start:end] = rng.poisson(lam, size=end - start)
        start = end

    return signal, bkps