import multiprocessing
import numpy as np
import time
import matplotlib.pyplot as plt

def normalize(vec):
    n = np.linalg.norm(vec)
    return vec / n if n != 0 else vec

def bloch_coords_from_density(rho):
    sx = np.array([[0, 1], [1, 0]], dtype=complex)
    sy = np.array([[0, -1j], [1j, 0]], dtype=complex)
    sz = np.array([[1, 0], [0, -1]], dtype=complex)
    x = np.real(np.trace(rho @ sx))
    y = np.real(np.trace(rho @ sy))
    z = np.real(np.trace(rho @ sz))
    return x, y, z

def draw_bloch_sphere(ax, color='c'):
    u = np.linspace(0, 2*np.pi, 50)
    v = np.linspace(0, np.pi, 25)
    x = np.outer(np.cos(u), np.sin(v))
    y = np.outer(np.sin(u), np.sin(v))
    z = np.outer(np.ones_like(u), np.cos(v))
    ax.plot_surface(x, y, z, color=color, alpha=0.1, linewidth=0)
    ax.plot([-1, 1], [0, 0], [0, 0], 'k--', lw=0.7)
    ax.plot([0, 0], [-1, 1], [0, 0], 'k--', lw=0.7)
    ax.plot([0, 0], [0, 0], [-1, 1], 'k--', lw=0.7)

if __name__ == "__main__":
    manager = multiprocessing.Manager()
    shared_dict = manager.dict()
    stop_flag = multiprocessing.Value('b', False)

    # umjesto vlastitog simuliranja, ovo čita podatke iz "A" i "B"
    print("🧩 Pokrećem prikaz spregnutog Bell stanja (3D)...")

    plt.ion()
    fig = plt.figure(figsize=(7, 7))
    ax = fig.add_subplot(111, projection='3d')
    draw_bloch_sphere(ax)
    ax.set_title("Spregnuto stanje |ψ⟩ (Bell par)")
    ax.set_xlim([-1, 1]); ax.set_ylim([-1, 1]); ax.set_zlim([-1, 1])
    ax.set_xlabel('⟨σx⟩'); ax.set_ylabel('⟨σy⟩'); ax.set_zlabel('⟨σz⟩')
    point, = ax.plot([0], [0], [1], 'mo', markersize=9)

    try:
        for _ in range(300):
            time.sleep(0.05)
            # ako su dostupna stanja oba qubita
            if "A" in shared_dict and "B" in shared_dict:
                psiA = shared_dict["A"]
                psiB = shared_dict["B"]
                # spregnuto stanje (simetrična kombinacija)
                psi_ent = normalize((np.kron(psiA, psiB) + np.kron(psiB, psiA)) / np.sqrt(2))
                rho = np.outer(psi_ent, np.conj(psi_ent))
                # parcijalna traca za jedan qubit
                rho_A = np.trace(rho.reshape(2, 2, 2, 2), axis1=1, axis2=3)
                x, y, z = bloch_coords_from_density(rho_A)
                point.set_data([x], [y])
                point.set_3d_properties([z])
                plt.pause(0.01)
    except KeyboardInterrupt:
        pass
    finally:
        stop_flag.value = True
        plt.ioff()
        plt.show()
        print("🔚 Spregnuta vizualizacija završena.")