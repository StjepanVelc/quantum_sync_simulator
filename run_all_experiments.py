import subprocess
import time
import platform

scripts = [
    "qubit.py",
    "entanglement_two_qubits.py",
    "bell_pair_simulator_visual_3D.py",
    "bell_pair_entangled_3D.py"
]

def run_script_new_window(script):
    """Pokreće .py fajl u novom prozoru terminala."""
    system_os = platform.system()

    if system_os == "Windows":
        # CMD/PowerShell otvara novi prozor
        subprocess.Popen(["start", "cmd", "/k", f"python {script}"], shell=True)
    elif system_os == "Linux":
        # Na Linuxu koristi gnome-terminal
        subprocess.Popen(["gnome-terminal", "--", "python3", script])
    elif system_os == "Darwin":
        # macOS koristi Terminal.app
        subprocess.Popen(["open", "-a", "Terminal.app", script])
    else:
        print(f"⚠️ Nepoznat OS, ne mogu otvoriti novi terminal za {script}")
        subprocess.Popen(["python", script])

if __name__ == "__main__":
    print("\n🚀 Pokrećem sve eksperimente u zasebnim prozorima...\n")

    for script in scripts:
        run_script_new_window(script)
        time.sleep(0.5)  # mali odmak da se sve lijepo otvori

    print("🧠 Svi eksperimenti pokrenuti! Svaki ima svoj terminal prozor.")
    print("🔚 Kad završiš, samo zatvori prozore ručno ili pritisni CTRL+C.")