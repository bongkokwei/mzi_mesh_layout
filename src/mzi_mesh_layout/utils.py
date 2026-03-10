"""Utility functions for interferometer decomposition and analysis."""

import numpy as np
from scipy.linalg import qr


def custom_arctan(x1, x2):
    """Compute arctan(|x1/x2|), handling division by zero.

    Args:
        x1: Numerator (complex or real).
        x2: Denominator (complex or real).

    Returns:
        Angle in radians, or pi/2 if x2 == 0.
    """
    if x2 != 0:
        return np.arctan(abs(x1 / x2))
    else:
        return np.pi / 2


def custom_angle(x1, x2):
    """Compute the relative phase angle between two complex numbers.

    Args:
        x1: First complex number.
        x2: Second complex number.

    Returns:
        Phase difference in radians, or 0 if x2 == 0.
    """
    if x2 != 0:
        return np.angle(x1 / x2)
    else:
        return 0


def fidelity(U, U_exp):
    """Compute the fidelity between two unitary matrices.

    Args:
        U: Target unitary matrix.
        U_exp: Experimental/reconstructed unitary matrix.

    Returns:
        Complex fidelity value (take abs for scalar fidelity).
    """
    return np.trace(U.conj().T @ U_exp) / np.sqrt(
        U.shape[0] * np.trace(U_exp.conj().T @ U)
    )


def random_unitary(N):
    """Generate a Haar-random NxN unitary matrix.

    Uses QR decomposition of a random Gaussian matrix to produce
    a uniformly distributed unitary matrix.

    Args:
        N: Dimension of the unitary matrix.

    Returns:
        NxN complex unitary matrix.
    """
    X = (np.random.randn(N, N) + 1j * np.random.randn(N, N)) / np.sqrt(2)
    Q, R = qr(X)
    R = np.diag(np.divide(np.diag(R), np.abs(np.diag(R))))
    return Q @ R
