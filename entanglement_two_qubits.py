import numpy as np

# Jednoqubitne kapije
H = (1/np.sqrt(2)) * np.array([[1, 1],
                               [1, -1]], dtype=complex)
I = np.eye(2, dtype=complex)
X = np.array([[0, 1],
              [1, 0]], dtype=complex)

# Tensor product (Kroneckerov)
def kron(a, b):
    return np.kron(a, b)

# Dvostruki prostor (4x4)
# CNOT = |0><0|⊗I + |1><1|⊗X
P0 = np.array([[1, 0], [0, 0]], dtype=complex)
P1 = np.array([[0, 0], [0, 1]], dtype=complex)
CNOT = kron(P0, I) + kron(P1, X)

# Početno stanje |00⟩
ket0 = np.array([1, 0], dtype=complex)
ket00 = kron(ket0, ket0)

# 1) Hadamard na prvom qubitu
U1 = kron(H, I)
psi1 = U1 @ ket00

# 2) CNOT (spregni ih)
psi2 = CNOT @ psi1

print("Spregnuto Bellovo stanje:")
print(np.round(psi2, 3))

# Provjeri normalizaciju
print("\nNorma =", np.round(np.linalg.norm(psi2), 3))

# Izračunaj gustoću i parcijalnu tracu (dekoherencija provjera)
rho = np.outer(psi2, np.conj(psi2))
rho_A = np.trace(rho.reshape(2, 2, 2, 2), axis1=1, axis2=3)
print("\nReducirana matrica jednog qubita (mješovita):")
print(np.round(rho_A, 3))
