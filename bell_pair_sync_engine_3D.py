import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from mpl_toolkits.mplot3d import Axes3D
import multiprocessing
import time

# ------------------- KVANTNE FUNKCIJE -------------------
def rotate(psi, axis='x', angle=0.1, phase=0.0):
    c, s = np.cos(angle/2), 1j*np.sin(angle/2)
    if axis == 'x':
        U = np.array([[c, -s], [-s, c]], dtype=complex)
    elif axis == 'y':
        U = np.array([[c, -s], [s, c]], dtype=complex)
    else:  # z
        U = np.array([[np.exp(-1j*angle/2), 0],
                      [0, np.exp(1j*angle/2)]], dtype=complex)
    return np.exp(1j*phase) * (U @ psi)

def bloch_coords(psi):
    a, b = psi
    x = 2 * (a.conjugate() * b).real
    y = 2 * (a.conjugate() * b).imag
    z = (np.abs(a)**2 - np.abs(b)**2).real
    return x, y, z

# ------------------- KVANTNI PROCESI -------------------
def qubit_A(shared, stop_flag):
    psi = np.array([1.0, 0.0], dtype=complex)
    t = 0.0
    while not stop_flag.value:
        phase = np.sin(t * 0.7)
        psi = rotate(psi, axis='x', angle=0.05 + 0.03*np.sin(t * 0.2), phase=phase)
        shared["A"] = [psi[0].real, psi[0].imag, psi[1].real, psi[1].imag]
        shared["phase_A"] = float(phase)
        time.sleep(0.02)
        t += 0.05

def qubit_B(shared, stop_flag):
    psi = np.array([1.0, 0.0], dtype=complex)
    t = 0.0
    while not stop_flag.value:
        phase = shared.get("phase_A", 0.0)
        psi = rotate(psi, axis='z', angle=0.05 + 0.02*np.sin(phase + t * 0.3), phase=phase)
        shared["B"] = [psi[0].real, psi[0].imag, psi[1].real, psi[1].imag]
        time.sleep(0.02)
        t += 0.05

# ------------------- CRTAJ BLOCH KUGLU -------------------
def draw_bloch(ax):
    u, v = np.mgrid[0:2*np.pi:60j, 0:np.pi:30j]
    x = np.cos(u)*np.sin(v)
    y = np.sin(u)*np.sin(v)
    z = np.cos(v)
    ax.plot_wireframe(x, y, z, color="gray", alpha=0.2)

# ------------------- GLAVNI PRIKAZ -------------------
def combined_quantum_dashboard(shared, stop_flag):
    fig = plt.figure(figsize=(10, 9))
    gs = fig.add_gridspec(4, 2, height_ratios=[2, 1, 0.3, 0.4])

    # Bloch kugle
    axA = fig.add_subplot(gs[0, 0], projection='3d')
    axB = fig.add_subplot(gs[0, 1], projection='3d')
    for ax in [axA, axB]:
        draw_bloch(ax)
        ax.set_xlim([-1, 1]); ax.set_ylim([-1, 1]); ax.set_zlim([-1, 1])
    axA.set_title("Qubit A")
    axB.set_title("Qubit B")

    pointA, = axA.plot([0], [0], [1], 'bo', markersize=8)
    pointB, = axB.plot([0], [0], [1], 'ro', markersize=8)

    # Donji graf - vjerojatnosti
    axP = fig.add_subplot(gs[1, :])
    axP.set_title("Real-time Measurement Probabilities")
    axP.set_xlabel("Vrijeme")
    axP.set_ylabel("P(|1⟩)")
    axP.set_ylim(0, 1)
    axP.grid(True)
    dataA, dataB, corr_data = [], [], []
    lineA, = axP.plot([], [], 'b-', label='Qubit A')
    lineB, = axP.plot([], [], 'r--', label='Qubit B')
    axP.legend()

    # Dno - prikaz kvantne spregnutosti
    axC = fig.add_subplot(gs[2, :])
    axC.axis('off')
    text_corr = axC.text(0.5, 0.5, "🧩 Entanglement Strength: 0.000",
                         ha='center', va='center', fontsize=13, fontweight='bold')

    # Heatmap spregnutosti
    axH = fig.add_subplot(gs[3, :])
    heat_data = np.zeros((1, 200))
    img = axH.imshow(heat_data, aspect='auto', cmap='plasma', vmin=0, vmax=1)
    axH.set_title("Entanglement Heatmap")
    axH.set_yticks([])
    axH.set_xticks([])

    def update(frame):
        if "A" in shared and "B" in shared:
            psiA = np.array(shared["A"][:2]) + 1j*np.array(shared["A"][2:])
            psiB = np.array(shared["B"][:2]) + 1j*np.array(shared["B"][2:])
            psiA /= np.linalg.norm(psiA) + 1e-12
            psiB /= np.linalg.norm(psiB) + 1e-12

            xA, yA, zA = bloch_coords(psiA)
            xB, yB, zB = bloch_coords(psiB)
            pointA.set_data([xA], [yA]); pointA.set_3d_properties([zA])
            pointB.set_data([xB], [yB]); pointB.set_3d_properties([zB])

            pA = np.abs(psiA[1])**2
            pB = np.abs(psiB[1])**2
            dataA.append(pA); dataB.append(pB)
            if len(dataA) > 200: dataA.pop(0); dataB.pop(0)
            lineA.set_data(np.arange(len(dataA)), dataA)
            lineB.set_data(np.arange(len(dataB)), dataB)
            axP.set_xlim(0, max(50, len(dataA)))

            # 🔹 Spregnutost
            corr = np.abs(np.vdot(psiA, psiB))
            corr_data.append(corr)
            if len(corr_data) > 200:
                corr_data.pop(0)
            heat_data[0, :len(corr_data)] = corr_data
            img.set_data(heat_data)
            text_corr.set_text(f"🧩 Entanglement Strength: {corr:.3f}")

        return pointA, pointB, lineA, lineB, text_corr, img

    ani = animation.FuncAnimation(fig, update, interval=80)
    plt.tight_layout()
    plt.show()

# ------------------- MAIN -------------------
if __name__ == "__main__":
    multiprocessing.freeze_support()
    manager = multiprocessing.Manager()
    shared = manager.dict()
    stop_flag = multiprocessing.Value('b', False)

    pA = multiprocessing.Process(target=qubit_A, args=(shared, stop_flag))
    pB = multiprocessing.Process(target=qubit_B, args=(shared, stop_flag))
    pA.start(); pB.start()

    combined_quantum_dashboard(shared, stop_flag)

    stop_flag.value = True
    pA.join(); pB.join()
    print("🔚 Simulacija završena.")