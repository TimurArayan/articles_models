import numpy as np
import matplotlib.pyplot as plt
from math import pi, sqrt
import os, time
from solver_moc import P_of_A, U_to_W, W_to_U, step_moc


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

Nx = 800
dx = L / (Nx - 1)
x = np.linspace(0, L, Nx)

CFL = 0.9
t_end = 1.6


profile_times = np.arange(0.1, 1.6, 0.2)

def Qin_gaussian_pulse(t):
    t0, tau, peak_flow = 0.05, 0.015, 1e-6
    return peak_flow * np.exp(-((t - t0) / tau)**2)

def run_moc_pulse():

    U = np.zeros((2, Nx))
    U[0, :] = A0
    profiles = {}
    t = 0.0
    i_save = 0
    t_start = time.time()

    while t < t_end:
        u = U[1, :] / np.maximum(U[0, :], 1e-16)
        c = np.sqrt((beta / (2.0 * rho)) * np.sqrt(np.maximum(U[0, :], 1e-16)))

        smax = np.max(np.abs(u) + c)
        dt = CFL * dx / smax

        if t + dt > t_end:
            dt = t_end - t

        U = step_moc(U, x, dt, beta, rho, KR, lambda: Qin_gaussian_pulse(t + dt), Pext)

        t += dt

        if i_save < len(profile_times) and t >= profile_times[i_save]:
            profiles[f"{profile_times[i_save]:.1f}s"] = U.copy(); i_save += 1

         
    print(f"Завершено за {time.time() - t_start:.2f}s")
    return profiles

def plot_profiles(profiles):
    plt.figure(figsize=(12, 6))
    P_profiles = {t_str: P_of_A(U_prof[0, :], beta, A0, Pext) for t_str, U_prof in profiles.items()}
    P_peak = max(np.max(P) for P in P_profiles.values())
    for t_str, P in P_profiles.items():
        plt.plot(x, P / P_peak, label=t_str)
    plt.xlabel("x (m)"); plt.ylabel("P / P_peak")
    plt.title(f"Inviscid Pulse Propagation (MoC)")
    plt.grid(True); plt.legend()
    plt.savefig("figure2_moc.png")
    plt.show()

if __name__ == "__main__":
    profiles = run_moc_pulse()
    plot_profiles(profiles)
