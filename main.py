from core.entanglement import bell_pair, reduced_states
from visualization.visual_3D import animate_two_qubits


def main():
    psi = bell_pair()
    psiA, psiB = reduced_states(psi)
    animate_two_qubits(psiA, psiB, psi)


if __name__ == "__main__":
    animate_two_qubits()
