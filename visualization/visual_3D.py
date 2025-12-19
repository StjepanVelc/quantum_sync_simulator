import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from core.qubit import bloch_coords
from core.entanglement import (
    dynamic_entangled_state,
    reduced_states,
    entanglement_entropy,
)


def draw_bloch(ax, title):
    u = np.linspace(0, 2 * np.pi, 60)
    v = np.linspace(0, np.pi, 30)
    x = np.outer(np.cos(u), np.sin(v))
    y = np.outer(np.sin(u), np.sin(v))
    z = np.outer(np.ones_like(u), np.cos(v))

    ax.plot_surface(x, y, z, alpha=0.08, color="cyan")
    ax.plot([-1, 1], [0, 0], [0, 0], "k--")
    ax.plot([0, 0], [-1, 1], [0, 0], "k--")
    ax.plot([0, 0], [0, 0], [-1, 1], "k--")

    ax.set_xlim([-1, 1])
    ax.set_ylim([-1, 1])
    ax.set_zlim([-1, 1])
    ax.set_title(title)
    ax.set_xlabel("⟨σx⟩")
    ax.set_ylabel("⟨σy⟩")
    ax.set_zlabel("⟨σz⟩")


def animate_two_qubits():
    fig = plt.figure(figsize=(12, 6))
    axA = fig.add_subplot(121, projection="3d")
    axB = fig.add_subplot(122, projection="3d")

    draw_bloch(axA, "Qubit A")
    draw_bloch(axB, "Qubit B")

    pointA = axA.scatter(0, 0, 1, color="blue", s=60)
    pointB = axB.scatter(0, 0, 1, color="red", s=60)

    entropy_text = fig.text(0.5, 0.03, "", ha="center", fontsize=13, weight="bold")

    alpha = 0.0
    direction = 1

    def update(frame):
        nonlocal alpha, direction

        alpha += direction * 0.03
        if alpha > np.pi / 4 or alpha < 0:
            direction *= -1

        psi = dynamic_entangled_state(alpha)
        psiA, psiB = reduced_states(psi)

        xA, yA, zA = bloch_coords(psiA)
        xB, yB, zB = bloch_coords(psiB)

        pointA._offsets3d = ([xA], [yA], [zA])
        pointB._offsets3d = ([xB], [yB], [zB])

        S = entanglement_entropy(psi)
        entropy_text.set_text(f"α = {alpha:.2f}   |   Entanglement entropy S = {S:.3f}")

        return pointA, pointB, entropy_text

    # 🔴 OVO JE KLJUČNO
    ani = FuncAnimation(fig, update, interval=80, blit=False)

    plt.tight_layout()
    plt.show()

    # 🔒 sprječava GC (nije nužno, ali sigurno)
    return ani
