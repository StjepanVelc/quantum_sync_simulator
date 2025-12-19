import numpy as np


def normalize(state: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(state)
    return state / n if n != 0 else state


def bloch_coords(state: np.ndarray):
    """
    Bloch koordinate iz čistog qubit stanja |ψ>
    """
    a, b = state
    x = 2 * (a.conjugate() * b).real
    y = 2 * (a.conjugate() * b).imag
    z = (np.abs(a) ** 2 - np.abs(b) ** 2).real
    return x, y, z


def rotate_x(state, angle):
    U = np.array(
        [
            [np.cos(angle / 2), -1j * np.sin(angle / 2)],
            [-1j * np.sin(angle / 2), np.cos(angle / 2)],
        ],
        dtype=complex,
    )
    return normalize(U @ state)
