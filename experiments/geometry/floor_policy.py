"""Window-level reliability from a fixed 30-step SENSE probe. No labels or learned anchors."""
from math import isfinite

def schedule(quality, limits):
    ratios = [quality[key] / limits[key] for key in ('rho', 'rho_diff')]
    if not all(isfinite(r) and r >= 0 for r in ratios):
        raise ValueError('Invalid normalized residual')
    q = max(ratios)
    if q <= 1:
        return q, (0.,)*8
    s = 1 - 1/q
    return q, tuple(0.05 * 4 ** (s * (2*k-9)/7) for k in range(1,9))
