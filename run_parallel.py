import multiprocessing
import subprocess

# funkcija koja pokreće .py fajl
def run_script(script_name):
    print(f"Pokrećem {script_name} ...")
    subprocess.run(["python", script_name])
    print(f"{script_name} završio rad.")

if __name__ == "__main__":
    # lista fajlova koje želiš paralelno pokrenuti
    scripts = ["qubit.py", "entanglement_two_qubits.py"]

    # napravi proces za svaki
    processes = []
    for s in scripts:
        p = multiprocessing.Process(target=run_script, args=(s,))
        processes.append(p)
        p.start()   # pokreni

    # čekaj da svi završe
    for p in processes:
        p.join()

    print("🎯 Svi eksperimenti završeni.")
