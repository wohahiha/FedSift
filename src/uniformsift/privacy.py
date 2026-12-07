"""Gaussian zCDP helpers: rho for a target epsilon, the noise multiplier and the fixed-point sensitivity."""

import math

FIXED_POINT_SCALE = 2 ** 24
CLIENT_COUNT = 5
DELTA = 1e-5


def rho_for_epsilon(epsilon, delta=DELTA):
    """The largest zCDP parameter rho whose conversion to (epsilon, delta) stays within epsilon (rho* of Eq. (6))."""
    logarithm = math.log(1 / delta)
    return (math.sqrt(logarithm + epsilon) - math.sqrt(logarithm)) ** 2


def noise_multiplier(queries, rho):
    """The noise multiplier at which `queries` equal Gaussian releases, each spending 1 / (2 sigma^2), spend rho in
    total."""
    if queries <= 0 or rho <= 0:
        raise ValueError("Positive query count and rho are required")
    return math.sqrt(queries / (2 * rho))


def fixed_point_sensitivity(radius, dimensions):
    """The L2 sensitivity of a fixed-point sum: the radius plus one quantum per coordinate, since rounding can move each
    coordinate of two neighbouring sums apart by at most one quantum."""
    return radius + math.sqrt(dimensions) / FIXED_POINT_SCALE

