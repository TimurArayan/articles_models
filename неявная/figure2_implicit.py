
import numpy as np
import matplotlib.pyplot as plt
from math import pi, sqrt
import time
from implicit_solver import P_of_A, step_implicit_sigma

run_viscous_case = False
L = 10.0
A0 = pi * (0.005**2) 
rho = 1050.0 
mu = 4.0e-3 if run_viscous_case else 0.0
h = 0.0005 
E = 0.4e6 
nu = 0.5 
Pext = 0.0
beta = (sqrt(pi) * E * h) / ((1 - nu**2) * A0)
KR = 8.0 * pi * mu / rho

sigma = 0.5      
USE_FILTER = False

Nx = 400
dx = L / Nx 
x = (np.arange(Nx) + 0.5) * dx
dt = 1e-4
t_end = 1.6

profile_times = np.arange(0.1, 1.6, 0.2)

def Qin_gaussian_pulse(t):
    t0, tau, peak_flow = 0.05, 0.015, 1e-6
    return peak_flow * np.exp(-((t - t0) / tau)**2)


def run_simulation():
    U = np.zeros((2, Nx))
    U[0, :] = A0
    profiles = {} 
    t = 0.0
    save_idx = 0
    start_time = time.time()

    while t < t_end:

        if save_idx < len(profile_times) and t >= profile_times[save_idx]:
            profiles[f"{profile_times[save_idx]:.1f}s"] = U.copy()
            save_idx += 1

        Qin = Qin_gaussian_pulse(t + dt)
        U = step_implicit_sigma(U, Qin, dt, dx, sigma, beta, rho, Pext, A0, KR, apply_filter=USE_FILTER)
        t += dt
        print(t)

    print(f"Simulation done, time={time.time()-start_time:.2f}s")
    print(profiles)
    return profiles

def plot_results(profiles):

    plt.figure(figsize=(12, 6))
    if not profiles: return
    P_profiles = {t_str: P_of_A(U_prof[0, :], beta, A0, Pext) for t_str, U_prof in profiles.items()}
    P_peak = max(np.max(P) for P in P_profiles.values())

    for t_str, P in P_profiles.items():
        plt.plot(x, P / P_peak if P_peak > 0 else P, label=t_str)

    visc_str = "Viscous" if run_viscous_case else "Inviscid"

    title = f'Implicit Method (sigma={sigma})' + (' with Filter' if USE_FILTER else '') + f' — {visc_str}'

    plt.title(title)
    plt.xlabel("x (m)"); plt.ylabel("P / P_peak")
    plt.legend()
    plt.grid(True)
    plt.ylim(-0.1, 1.1)
    plt.tight_layout()
    plt.savefig(f"figure2_implicit.png", dpi=300)
    plt.show()
    print(f"Saved: figure2_implicit.png")

if __name__ == "__main__":
    profiles = run_simulation(); plot_results(profiles)
