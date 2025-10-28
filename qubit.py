"""
Kompleksniji Python primjer: dvostepeni kvantni sistem (qubit) sa vremenskom evolucijom,
density-matrix formalizmom, i crtanje Blochove sfere projekcije (2D prikaz).

Pisano za učenje — puno varijabli i objašnjenja.
Pokreni u Visual Studio Codeu (ili terminalu).
"""

import numpy as np
from numpy import kron
from numpy.linalg import eig, norm
from scipy.linalg import expm
import matplotlib.pyplot as plt
from typing import Tuple, Callable

# ---------------------------
# --- OSNOVNE KONSTANTE -----
# ---------------------------

# Fizikalne konstante (u jedinicama gdje je ħ = 1)
HBAR = 1.0  # Planckova konstanta podijeljena sa 2π, koristimo jedinice gdje ħ=1
PI = np.pi

# Numeričke tolerancije
EPS = 1e-12
TOL = 1e-9

# ---------------------------
# --- PAULIJEVI MATRICI ----
# ---------------------------

# Pauli matrice su osnovni operatori za qubit
sigma_x = np.array([[0, 1], [1, 0]], dtype=complex)
sigma_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
sigma_z = np.array([[1, 0], [0, -1]], dtype=complex)
identity_2 = np.eye(2, dtype=complex)

# Definiraj kratke alias varijable (samo da bude puno imen)
sx = sigma_x
sy = sigma_y
sz = sigma_z
I2 = identity_2

# ---------------------------
# --- POMOĆNE FUNKCIJE -----
# ---------------------------

def is_hermitian(mat: np.ndarray) -> bool:
    """Provjera da je matrica Hermitovska (H = H†)."""
    return np.allclose(mat, mat.conj().T, atol=1e-10)

def projective_measurement(state_vector: np.ndarray, basis: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    Izvede projektivno mjerenje stanja `state_vector` u ortonormiranom bazi `basis`.
    Vrati kolapsano stanje (vektor) i vjerojatnost ishoda.
    - basis: matrica sa stupcima = vektori stanja (n x n)
    """
    # projekcija na prvi vektor baze (primjer)
    proj_vec = basis[:, 0]
    amplitude = np.vdot(proj_vec, state_vector)  # inner product conj(proj)*state
    probability = np.abs(amplitude) ** 2
    if probability < EPS:
        # ako je vjerojatnost ~ 0, vraćamo original (ili neki fallback)
        collapsed = state_vector.copy()
    else:
        collapsed = amplitude * proj_vec / (np.abs(amplitude) + EPS)
    return collapsed, float(probability)

def prepare_basis_plus_minus() -> np.ndarray:
    """Vrati X-bazu (|+>, |->) kao matricu čiji su stupci vektori."""
    plus = (1/np.sqrt(2)) * np.array([1, 1], dtype=complex)
    minus = (1/np.sqrt(2)) * np.array([1, -1], dtype=complex)
    return np.column_stack((plus, minus))

def bloch_coords_from_state(state_vector: np.ndarray) -> Tuple[float, float, float]:
    """Pretvori pure state |ψ> u Blochove koordinate (x, y, z)."""
    # Pretpostavljamo da je state_vector normiran
    rho = np.outer(state_vector, np.conj(state_vector))  # |ψ><ψ|
    x = np.real(np.trace(rho @ sx))
    y = np.real(np.trace(rho @ sy))
    z = np.real(np.trace(rho @ sz))
    return float(x), float(y), float(z)

# ---------------------------
# --- HAMILTONIAN FUNKCIJE ---
# ---------------------------

def hamiltonian_static(delta: float, omega: float, phase: float = 0.0) -> np.ndarray:
    """
    Jednostavan dvostepeni Hamiltonian u rotirajućem okviru:
    H = - (delta/2) * sz + (omega/2) * (cos(phase) * sx + sin(phase) * sy)
    - delta: detuning (energijski pomak između energetskih nivoa)
    - omega: Rabi frekvencija (jačina drive-a)
    - phase: faza drive-a
    """
    term_detuning = -0.5 * delta * sz
    term_drive = 0.5 * omega * (np.cos(phase) * sx + np.sin(phase) * sy)
    H = term_detuning + term_drive
    return H

def hamiltonian_time_dependent(t: float, delta0: float, omega0: float,
                               envelope: Callable[[float], float],
                               phase: float = 0.0) -> np.ndarray:
    """
    Vremenski ovisan Hamiltonian gdje je omega(t) = omega0 * envelope(t).
    Envelope može biti, npr., Gaussian ili square pulse.
    """
    current_omega = omega0 * envelope(t)
    return hamiltonian_static(delta0, current_omega, phase=phase)

# ---------------------------
# --- VREMENSKA EVOLUCIJA ---
# ---------------------------

def time_evolution_operator(H: np.ndarray, t: float) -> np.ndarray:
    """
    Jednostavan eksponencijalni operator U(t) = exp(-i H t / ħ)
    koristeći scipy.linalg.expm (može biti numerički skup ako je t veliko).
    """
    if not is_hermitian(H):
        raise ValueError("Hamiltonian mora biti Hermitov.")
    U = expm(-1j * H * t / HBAR)
    return U

def propagate_state(state_initial: np.ndarray, H_func: Callable[[float], np.ndarray],
                    times: np.ndarray) -> np.ndarray:
    """
    Propagiraj stanje koristeći kratke vremenske korake (piecewise constant approx).
    Vrati matricu stanja za svaki vremenski korak (len(times) x dim).
    Napomena: ovo nije visoko precizan integrator, koristi se za učenje.
    """
    dim = state_initial.shape[0]
    trajectories = np.zeros((len(times), dim), dtype=complex)
    psi = state_initial.copy()
    trajectories[0, :] = psi
    for idx in range(1, len(times)):
        dt = times[idx] - times[idx - 1]
        tmid = 0.5 * (times[idx] + times[idx - 1])
        H_mid = H_func(tmid)
        U_dt = time_evolution_operator(H_mid, dt)
        psi = U_dt @ psi
        # renormaliziraj radi numerike
        psi = psi / (norm(psi) + EPS)
        trajectories[idx, :] = psi
    return trajectories

# ---------------------------
# --- DENSITY MATRIX & DECOHERENCE (PJEDNOSTAVNO) ---
# ---------------------------

def pure_state_to_density(state_vector: np.ndarray) -> np.ndarray:
    """Density matrix ρ = |ψ><ψ| za čisto stanje."""
    return np.outer(state_vector, np.conj(state_vector))

def lindblad_single_decay(rho: np.ndarray, L: np.ndarray, gamma: float) -> np.ndarray:
    """
    Lindblad superoperator L[rho] = gamma * (L rho L† - 0.5 {L†L, rho})
    Ovo je elementarni model za gubitak/relaksaciju.
    """
    term1 = L @ rho @ L.conj().T
    term2 = 0.5 * (L.conj().T @ L @ rho + rho @ L.conj().T @ L)
    return gamma * (term1 - term2)

def evolve_density_with_lindblad(rho0: np.ndarray, H_func: Callable[[float], np.ndarray],
                                 collapse_operators: list, gammas: list,
                                 times: np.ndarray) -> np.ndarray:
    """
    Jednostavna Euler integracija master jednadžbe:
    dρ/dt = -i [H, ρ] + sum_k L_k[ρ]
    Ovdje koristimo kratak dt Euler (radi edukacije).
    """
    dim = rho0.shape[0]
    traj = np.zeros((len(times), dim, dim), dtype=complex)
    rho = rho0.copy()
    traj[0, :, :] = rho
    for idx in range(1, len(times)):
        dt = times[idx] - times[idx - 1]
        tmid = 0.5 * (times[idx] + times[idx - 1])
        Hmid = H_func(tmid)
        commutator = -1j * (Hmid @ rho - rho @ Hmid)
        lindblad_sum = np.zeros_like(rho)
        for (L_op, gamma_val) in zip(collapse_operators, gammas):
            lindblad_sum += lindblad_single_decay(rho, L_op, gamma_val)
        # Euler step
        rho = rho + dt * (commutator + lindblad_sum)
        # Hermitian symmetrization (numerička stabilnost)
        rho = 0.5 * (rho + rho.conj().T)
        # Normaliziraj tr(rho) = 1
        tr = np.trace(rho)
        if np.abs(tr) < TOL:
            raise RuntimeError("Tr(rho) je blizu nule, numerička greška.")
        rho = rho / tr
        traj[idx, :, :] = rho
    return traj

# ---------------------------
# --- POMOĆNE: PULSOVI I ENVELOPE ---
# ---------------------------

def gaussian_envelope(sigma: float, t0: float) -> Callable[[float], float]:
    """Vrati funkciju envelope(t) = exp(- (t - t0)^2 / (2 sigma^2) )."""
    def env(t: float) -> float:
        return np.exp(-((t - t0) ** 2) / (2 * sigma ** 2))
    return env

def square_envelope(start: float, end: float) -> Callable[[float], float]:
    """Vrati step funkciju koja je 1 između start i end, inače 0."""
    def env(t: float) -> float:
        return 1.0 if (start <= t <= end) else 0.0
    return env

# ---------------------------
# --- POČETNI UVJETI ----------
# ---------------------------

# Standardne osnovne stanja: ground i excited
ket0 = np.array([1.0, 0.0], dtype=complex)  # |0>
ket1 = np.array([0.0, 1.0], dtype=complex)  # |1>

# Napravi početno stanje (superpozicija) - puno varijabli da čitaš
amp_a = 0.8 + 0.0j
amp_b = 0.6 * np.exp(1j * 0.3)  # apstraktna faza u komponenti
norm_factor = np.sqrt(np.abs(amp_a)**2 + np.abs(amp_b)**2) + EPS
psi_initial = (amp_a * ket0 + amp_b * ket1) / norm_factor

# Density matrix za početak (čisto stanje)
rho_initial = pure_state_to_density(psi_initial)

# ---------------------------
# --- PARAMETRI SIMULACIJE ---
# ---------------------------

# Hamiltonian parametri
delta_detuning = 0.5        # energetic detuning (units of frequency)
omega_rabi = 1.5            # Rabi frequency (drive strength)
drive_phase = 0.0           # faza drive-a (rad)

# Envelope i vremenski raspon
sigma_env = 2.0             # širina Gaussian pulsa
t_center = 5.0              # centar pulsa
envelope_func = gaussian_envelope(sigma=sigma_env, t0=t_center)

# Vrijeme simulacije
t_start = 0.0
t_end = 12.0
n_steps = 1201
time_array = np.linspace(t_start, t_end, n_steps)

# Collapse op i rate (relaksacija i dekoherencija pojednostavljeno)
# L = lowering operator = |0><1| (spontani emisijski proces)
lowering = np.array([[0., 1.], [0., 0.]], dtype=complex)
gamma_relax = 0.05  # relaksacija
gamma_dephasing = 0.02  # čista dekoherencija (modelirano preko sigma_z operatora)

# Collapse operator za dephasing (L = sz)
dephasing_operator = sz

# ---------------------------
# --- DEFINIRAJ H_FUNC ------
# ---------------------------

def H_t(t: float) -> np.ndarray:
    """Vremenski ovisan Hamiltonian korišten u simulacijama."""
    return hamiltonian_time_dependent(t, delta0=delta_detuning,
                                     omega0=omega_rabi,
                                     envelope=envelope_func,
                                     phase=drive_phase)

# Brze provjere i ispisi (pomoć pri čitanju)
if __name__ == "__main__":
    print("=== Provjere ===")
    H0 = hamiltonian_static(delta_detuning, omega_rabi, drive_phase)
    print("Dimenzije H0:", H0.shape)
    print("Hermitovost H0:", is_hermitian(H0))
    vals, vecs = eig(H0)
    print("Eigenvrijednosti H0:", np.round(vals, 5))

# ---------------------------
# --- POKRENI VREMENSKU EVOLUCIJU (state vector) ---
# ---------------------------

# Simulacija Schrödingerove evolucije (pure state) koristeći piecewise-constant approx
trajectories_psi = propagate_state(psi_initial, H_t, time_array)

# Izračunaj verovatnoće biti u |0> i |1> kroz vrijeme (iz amplitude)
prob_0 = np.abs(trajectories_psi @ np.array([1.0, 0.0], dtype=complex))**2
prob_1 = np.abs(trajectories_psi @ np.array([0.0, 1.0], dtype=complex))**2

# ---------------------------
# --- RAZVOJ DENSITY MATRICE SA LINDLAD-OM ---
# ---------------------------

collapse_ops = [lowering, dephasing_operator]
gammas = [gamma_relax, gamma_dephasing]

rho_traj = evolve_density_with_lindblad(rho_initial, H_t, collapse_ops, gammas, time_array)

# Ekstra: dobiti očekivanja sx, sy, sz iz density matrice
expect_sx = np.real([np.trace(rho_traj[i] @ sx) for i in range(len(time_array))])
expect_sy = np.real([np.trace(rho_traj[i] @ sy) for i in range(len(time_array))])
expect_sz = np.real([np.trace(rho_traj[i] @ sz) for i in range(len(time_array))])

# ---------------------------
# --- PLOTAJI I VIZUALIZACIJE ---
# ---------------------------

def plot_probabilities(t_arr: np.ndarray, p0: np.ndarray, p1: np.ndarray):
    """Plot verovatnoća bitka u |0> i |1> kroz vrijeme."""
    plt.figure(figsize=(9, 5))
    plt.plot(t_arr, p0, label="P(|0>) (state-vector)", linewidth=1.6)
    plt.plot(t_arr, p1, label="P(|1>) (state-vector)", linewidth=1.6)
    plt.xlabel("Vrijeme (arb. jedinice)")
    plt.ylabel("Vjerojatnost")
    plt.title("Vremenska evolucija verovatnoća - Schrödinger (pure state)")
    plt.legend()
    plt.grid(True)

def plot_expectations_bloch(t_arr: np.ndarray, ex_sx: np.ndarray,
                            ex_sy: np.ndarray, ex_sz: np.ndarray):
    """Plot očekivanja operatora (komponente Bloch-vektora) kroz vrijeme."""
    plt.figure(figsize=(9, 5))
    plt.plot(t_arr, ex_sx, label="<σ_x>", linewidth=1.2)
    plt.plot(t_arr, ex_sy, label="<σ_y>", linewidth=1.2)
    plt.plot(t_arr, ex_sz, label="<σ_z>", linewidth=1.2)
    plt.xlabel("Vrijeme (arb. jedinice)")
    plt.ylabel("Očekivanje")
    plt.title("Očekivanja Pauli operatora (Bloch koordinate) - density matrix")
    plt.legend()
    plt.grid(True)

def plot_bloch_trajectory(ex_sx: np.ndarray, ex_sy: np.ndarray, ex_sz: np.ndarray, skip:int = 20):
    """
    Jednostavan 2D prikaz projekcije Bloch-ove putanje.
    (3D vizualizacija zahtijeva više koda; ovdje radimo XY prikaz i boju za Z).
    """
    plt.figure(figsize=(6, 6))
    sc = plt.scatter(ex_sx[::skip], ex_sy[::skip], c=ex_sz[::skip], cmap='viridis', s=12)
    plt.xlabel("x = <σ_x>")
    plt.ylabel("y = <σ_y>")
    plt.title("Projekcija Bloch-ove putanje (XY), boja = <σ_z>")
    plt.colorbar(sc, label="<σ_z>")
    # Jedinični krug koji označava granicu čistih stanja
    theta = np.linspace(0, 2 * PI, 400)
    plt.plot(np.cos(theta), np.sin(theta), linestyle='--', linewidth=0.7, alpha=0.6)
    plt.axis('equal')
    plt.grid(True)

# Crtaj grafike
plot_probabilities(time_array, prob_0, prob_1)
plot_expectations_bloch(time_array, expect_sx, expect_sy, expect_sz)
plot_bloch_trajectory(expect_sx, expect_sy, expect_sz, skip=10)

# Prikaz figure-a
plt.show()

# ---------------------------
# --- PROBABILISTIČKO MJERENJE I KOLAPS ----
# ---------------------------

# Napravi X-bazu i izvrši jedno projektivno mjerenje na kraju simulacije
basis_x = prepare_basis_plus_minus()
final_state = trajectories_psi[-1, :]
collapsed_state, prob_outcome = projective_measurement(final_state, basis_x)

# Ispiši rezultate mjerenja
print("\n=== Mjerenje ===")
print("Stanje prije mjerenja (zadnji vektor):", np.round(final_state, 4))
print("Vjerojatnost ishoda na prvom vektoru X-baze:", prob_outcome)
print("Kolapsano stanje (nenormalizirano prikazano):", np.round(collapsed_state, 4))

# ---------------------------
# --- DODATNE INFORMACIJE I PREDLOZI ---
# ---------------------------

# Računanje eigenparova H(t) u nekoliko vremena (za uvid)
sample_times = [0.0, t_center, t_end]
print("\n=== Eigenvrijednosti H(t) za nekoliko t ===")
for ts in sample_times:
    Hs = H_t(ts)
    vals_s, vecs_s = eig(Hs)
    print(f"t = {ts:5.2f} -> eigenvrijednosti: {np.round(vals_s, 5)}")

# Dodatna demonstracija: usporedi trace(rho) i čistoću tr(rho^2)
purities = np.array([np.real(np.trace(rho_traj[i] @ rho_traj[i])) for i in range(len(time_array))])
min_purity = np.min(purities)
max_purity = np.max(purities)
print(f"\nPurity range kroz simulaciju: min={min_purity:.5f}, max={max_purity:.5f}")

# Spremi rezultate u datoteku (ako želiš)
save_flag = False
if save_flag:
    np.savez("qubit_simulation_results.npz", time_array=time_array,
             prob_0=prob_0, prob_1=prob_1, expect_sx=expect_sx,
             expect_sy=expect_sy, expect_sz=expect_sz, purities=purities)


