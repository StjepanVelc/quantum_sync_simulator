import multiprocessing
import numpy as np
import time
import matplotlib.pyplot as plt

# === BLOCH FUNKCIJE ==================================================

def normalize(vec):
    n = np.linalg.norm(vec)
    return vec / n if n != 0 else vec

def rotate(state, axis='x', angle=0.1):
    """Jednostavna rotacija kvantnog stanja."""
    if axis == 'x':
        U = np.array([[np.cos(angle/2), -1j*np.sin(angle/2)],
                      [-1j*np.sin(angle/2), np.cos(angle/2)]], dtype=complex)
    elif axis == 'y':
        U = np.array([[np.cos(angle/2), -np.sin(angle/2)],
                      [np.sin(angle/2), np.cos(angle/2)]], dtype=complex)
    elif axis == 'z':
        U = np.array([[np.exp(-1j*angle/2), 0],
                      [0, np.exp(1j*angle/2)]], dtype=complex)
    else:
        U = np.eye(2, dtype=complex)
    return normalize(U @ state)

def bloch_coords(state):
    """Izračunaj (x, y, z) Bloch-vektor iz vektora stanja."""
    sx = np.array([[0, 1], [1, 0]], dtype=complex)
    sy = np.array([[0, -1j], [1j, 0]], dtype=complex)
    sz = np.array([[1, 0], [0, -1]], dtype=complex)
    rho = np.outer(state, np.conj(state))
    x = np.real(np.trace(rho @ sx))
    y = np.real(np.trace(rho @ sy))
    z = np.real(np.trace(rho @ sz))
    return x, y, z

# === PROCESI ZA QUBITE ==============================================

def qubit_A(shared_dict, stop_flag):
    psi = np.array([1, 0], dtype=complex)
    while not stop_flag.value:
        psi = rotate(psi, axis='x', angle=0.15)
        shared_dict["A"] = psi
        time.sleep(0.05)

def qubit_B(shared_dict, stop_flag):
    psi = np.array([0, 1], dtype=complex)
    while not stop_flag.value:
        psi = rotate(psi, axis='z', angle=0.12)
        shared_dict["B"] = psi
        time.sleep(0.05)

# === FUNKCIJA ZA CRTANJE SFERE =====================================

def draw_bloch_sphere(ax, color):
    """Nacrta Bloch sferu i osne strelice."""
    u = np.linspace(0, 2*np.pi, 50)
    v = np.linspace(0, np.pi, 25)
    x = np.outer(np.cos(u), np.sin(v))
    y = np.outer(np.sin(u), np.sin(v))
    z = np.outer(np.ones_like(u), np.cos(v))
    ax.plot_surface(x, y, z, color=color, alpha=0.1, linewidth=0)
    # Osne linije
    ax.plot([-1, 1], [0, 0], [0, 0], 'k--', lw=0.8)
    ax.plot([0, 0], [-1, 1], [0, 0], 'k--', lw=0.8)
    ax.plot([0, 0], [0, 0], [-1, 1], 'k--', lw=0.8)

# === GLAVNI DIO ====================================================

if __name__ == "__main__":
    manager = multiprocessing.Manager()
    shared_dict = manager.dict()
    stop_flag = multiprocessing.Value('b', False)

    pA = multiprocessing.Process(target=qubit_A, args=(shared_dict, stop_flag))
    pB = multiprocessing.Process(target=qubit_B, args=(shared_dict, stop_flag))
    pA.start()
    pB.start()

    print("🌀 Pokrećem 3D vizualnu simulaciju kvantne spregnutosti...")

    plt.ion()
    fig = plt.figure(figsize=(12, 6))
    axA = fig.add_subplot(121, projection='3d')
    axB = fig.add_subplot(122, projection='3d')

    axA.set_title("Qubit A – Bloch Sphere")
    axB.set_title("Qubit B – Bloch Sphere")

    for ax in [axA, axB]:
        draw_bloch_sphere(ax, color='c')
        ax.set_xlim([-1, 1]); ax.set_ylim([-1, 1]); ax.set_zlim([-1, 1])
        ax.set_xlabel('⟨σx⟩'); ax.set_ylabel('⟨σy⟩'); ax.set_zlabel('⟨σz⟩')

    pointA, = axA.plot([0], [0], [1], 'bo', markersize=8)
    pointB, = axB.plot([0], [0], [1], 'ro', markersize=8)

    try:
        for _ in range(300):  # oko 15 sekundi
            time.sleep(0.05)
            if "A" in shared_dict and "B" in shared_dict:
                xA, yA, zA = bloch_coords(shared_dict["A"])
                xB, yB, zB = bloch_coords(shared_dict["B"])
                pointA.set_data([xA], [yA])
                pointA.set_3d_properties([zA])
                pointB.set_data([xB], [yB])
                pointB.set_3d_properties([zB])
                plt.pause(0.01)
    except KeyboardInterrupt:
        pass
    finally:
        stop_flag.value = True
        pA.join(); pB.join()
        plt.ioff(); plt.show()
        print("🔚 3D simulacija završena.")