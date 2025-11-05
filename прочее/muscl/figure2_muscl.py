import numpy as np
import matplotlib.pyplot as plt
from math import pi, sqrt
import os
from solver_muscl import *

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
KR = 8.0 * np.pi * mu / rho

Nx = 800
dx = L / Nx
x = (np.arange(Nx) + 0.5) * dx
CFL = 0.9
t_end = 1.6
profile_times = np.arange(0.1, 1.6, 0.2)

def Qin_gaussian_pulse(t):
    t0 = 0.05
    tau = 0.015
    peak_flow = 1e-6
    return peak_flow * np.exp(-((t - t0) / tau)**2)

def run_simulation():
    U = np.zeros((2, Nx))
    U[0, :] = A0
    t = 0.0
    profiles = {}
    save_idx = 0

    while t < t_end:
        if save_idx < len(profile_times) and t >= profile_times[save_idx]:
            profiles[f"{profile_times[save_idx]:.1f}s"] = U.copy()
            save_idx += 1

        u, c = wave_speed_state(U[0, :], U[1, :], beta, rho)
        smax = np.max(np.abs(u) + c)
        dt = CFL * dx / smax if smax > 1e-14 else 1e-6
        if t + dt > t_end:
            dt = t_end - t
        Qin = Qin_gaussian_pulse(t)
        U = step_RK3(U, Qin, dt, beta, rho, Pext, A0, dx, Nx, KR)
        U[0, :] = np.maximum(U[0, :], 1e-9)
        t += dt
        print(f"t = {t:.4f}")

    return profiles

def plot_results(profiles):
    plt.figure(figsize=(12, 7))
    P_profiles = {t_str: P_of_A(U_prof[0, :], A0, beta, Pext)
                  for t_str, U_prof in profiles.items()}
    P_peak = max(np.max(P) for P in P_profiles.values())
    if P_peak < 1e-6:
        P_peak = 1.0

    for t_str, P in P_profiles.items():
        plt.plot(x, P / P_peak, label=t_str)

    plt.xlabel("x (m)")
    plt.ylabel("P / P_peak")
    plt.title("Propagating Pulse")
    plt.grid(True)
    plt.legend()
    plt.ylim(-0.1, 1.1)
    plt.savefig("figure2.png")
    plt.show()

if __name__ == "__main__":
    profiles = run_simulation()
    plot_results(profiles)
