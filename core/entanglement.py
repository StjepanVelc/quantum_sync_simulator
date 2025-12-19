import numpy as np
from core.qubit import normalize

# Pauli / osnovne matrice
H = (1 / np.sqrt(2)) * np.array([[1, 1], [1, -1]], dtype=complex)
I = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)


def kron(a, b):
    return np.kron(a, b)


# Projektori
P0 = np.array([[1, 0], [0, 0]], dtype=complex)
P1 = np.array([[0, 0], [0, 1]], dtype=complex)

# CNOT
CNOT = kron(P0, I) + kron(P1, X)


def bell_pair():
    """
    Bell stanje |Φ+> = (|00> + |11>) / sqrt(2)
    """
    ket0 = np.array([1, 0], dtype=complex)
    ket00 = kron(ket0, ket0)

    psi = kron(H, I) @ ket00
    psi = CNOT @ psi
    return normalize(psi)


def reduced_states(psi):
    """
    Vrati reducirana stanja qubita A i B
    """
    rho = np.outer(psi, np.conj(psi))
    rhoA = np.trace(rho.reshape(2, 2, 2, 2), axis1=1, axis2=3)
    rhoB = np.trace(rho.reshape(2, 2, 2, 2), axis1=0, axis2=2)

    def pure_from_density(rho):
        vals, vecs = np.linalg.eigh(rho)
        return normalize(vecs[:, np.argmax(vals)])

    return pure_from_density(rhoA), pure_from_density(rhoB)


def entanglement_entropy(psi):
    """
    Von Neumann entropija reduciranog stanja
    """
    rho = np.outer(psi, np.conj(psi))
    rhoA = np.trace(rho.reshape(2, 2, 2, 2), axis1=1, axis2=3)

    eigvals = np.linalg.eigvalsh(rhoA)
    eigvals = eigvals[eigvals > 1e-12]  # numerička stabilnost

    return -np.sum(eigvals * np.log2(eigvals))


def dynamic_entangled_state(alpha):
    """
    |ψ(α)> = cos(α)|00> + sin(α)|11>
    """
    ket00 = np.array([1, 0, 0, 0], dtype=complex)
    ket11 = np.array([0, 0, 0, 1], dtype=complex)

    psi = np.cos(alpha) * ket00 + np.sin(alpha) * ket11
    return psi / np.linalg.norm(psi)
