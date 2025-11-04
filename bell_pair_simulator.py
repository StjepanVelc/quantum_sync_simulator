import multiprocessing
import numpy as np
import time

# -------------------
# POMOĆNE FUNKCIJE
# -------------------

def normalize(vec):
    norm = np.linalg.norm(vec)
    return vec / norm if norm != 0 else vec

# kvantna rotacija (jednostavna unitarna operacija)
def rotate(state, axis='x', angle=0.1):
    if axis == 'x':
        U = np.array([[np.cos(angle/2), -1j*np.sin(angle/2)],
                      [-1j*np.sin(angle/2), np.cos(angle/2)]], dtype=complex)
    elif axis == 'z':
        U = np.array([[np.exp(-1j*angle/2), 0],
                      [0, np.exp(1j*angle/2)]], dtype=complex)
    else:
        U = np.eye(2, dtype=complex)
    return normalize(U @ state)

# -------------------
# PROCES 1: QUBIT A
# -------------------
def qubit_A(shared_dict, stop_flag):
    psi = np.array([1, 0], dtype=complex)  # |0>
    while not stop_flag.value:
        psi = rotate(psi, axis='x', angle=0.15)
        shared_dict["A"] = psi
        time.sleep(0.2)  # brzina evolucije

# -------------------
# PROCES 2: QUBIT B
# -------------------
def qubit_B(shared_dict, stop_flag):
    psi = np.array([0, 1], dtype=complex)  # |1>
    while not stop_flag.value:
        psi = rotate(psi, axis='z', angle=0.1)
        shared_dict["B"] = psi
        time.sleep(0.2)

# -------------------
# GLAVNI PROCES
# -------------------
if __name__ == "__main__":
    manager = multiprocessing.Manager()
    shared_dict = manager.dict()
    stop_flag = multiprocessing.Value('b', False)

    # pokreni paralelno oba qubita
    procA = multiprocessing.Process(target=qubit_A, args=(shared_dict, stop_flag))
    procB = multiprocessing.Process(target=qubit_B, args=(shared_dict, stop_flag))
    procA.start()
    procB.start()

    print("🔗 Simulacija Bell para u toku...\n")

    try:
        for i in range(25):  # 5 sekundi (približno)
            time.sleep(0.2)

            # čitaj stanja
            if "A" in shared_dict and "B" in shared_dict:
                psiA = shared_dict["A"]
                psiB = shared_dict["B"]

                # aproksimacija spregnutog stanja
                bell = (np.kron(psiA, psiB) + np.kron(psiB, psiA)) / np.sqrt(2)
                prob = np.abs(bell)**2
                print(f"t={i*0.2:.1f}s -> |ψ_bell|² = {np.round(prob, 3)}")
    except KeyboardInterrupt:
        pass
    finally:
        stop_flag.value = True
        procA.join()
        procB.join()
        print("\n🧠 Eksperiment završen — kvantna spregnutost simulirana.")