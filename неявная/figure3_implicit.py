import numpy as np
import matplotlib.pyplot as plt
from math import pi, sqrt
import time
from scipy.interpolate import CubicSpline
from implicit_solver import step_implicit_sigma, P_of_A, wave_speed_state


rho = 1060.0
mu = 4.0e-3
Pext = 0.0

L = 0.126
A0_cm2 = 0.220
A0 = A0_cm2 * 1e-4
h = 0.0003
E = 700e3
nu = 0.5
beta = (sqrt(pi) * h * E) / (A0 * (1 - nu**2))
KR = 8.0 * np.pi * mu / rho


R1 = 3.38e8
R2 = 1.78e9
C = 1.75e-10
Pven = 0.0


Nx = 200
dx = L / (Nx - 1)
x = np.linspace(0, L, Nx)

sigma = 0.5       
USE_FILTER = True
CFL = 1
dt_max = 1e-4

T_cycle = 1.1
t_end = 3 * T_cycle


time_frac_points = np.array([0.00, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35,
                             0.4, 0.45, 0.52, 0.55, 0.6, 0.67, 0.7, 0.75,
                             0.8, 0.85, 0.9, 0.95, 1, 1.05, 1.1])
flow_ml_s_points = np.array([4, 5, 10, 12.1, 11.8, 10.1, 9, 7.8,
                             6.07, 6.2, 6, 5.77, 5.15, 4.38, 4.42, 4.35,
                             4.25, 4.35, 4.2, 4.25, 4.22, 4.3, 4])
flow_m3_s_points = flow_ml_s_points * 1e-6
Qin_spline = CubicSpline(time_frac_points, flow_m3_s_points, bc_type='periodic')

def Qin_benchmark(t):
    t_in_cycle = t % T_cycle
    return Qin_spline(t_in_cycle)


def update_Pc(Pc, Q_L, dt):
    return Pc + (dt / C) * (Q_L - (Pc - Pven) / R2)


def run_simulation():
    U = np.zeros((2, Nx))
    U[0, :] = A0
    Pc = Pven

    t = 0.0
    step = 0
    t_start = time.time()

    history = {"t": [], "A": [], "Q": [], "P": []}

    while t < t_end - 1e-12:
        A_curr, Q_curr = U[0, :], U[1, :]
        u_curr, c_curr = wave_speed_state(A_curr, Q_curr, beta, rho)
        smax = np.max(np.abs(u_curr) + c_curr)
        dt = CFL * dx / smax if smax > 1e-12 else 1e-6
        dt = min(dt, dt_max)
        if t + dt > t_end:
            dt = t_end - t

        Qin = Qin_benchmark(t + dt)

        U = step_implicit_sigma(U, Qin, dt, dx, sigma, beta, rho, Pext, A0, KR, apply_filter=USE_FILTER)

        Q_L = U[1, -1]
        Pc = update_Pc(Pc, Q_L, dt)
        P_L = P_of_A(U[0, -1], beta, A0, Pext)
        P_target = Pc + Q_L * R1
        dP = P_target - P_L
        U[0, -1] += (dP / beta) * np.sqrt(A0)

        if t > (t_end - T_cycle):
            history["t"].append(t)
            history["A"].append(U[0, Nx // 2])
            history["Q"].append(U[1, Nx // 2])
            history["P"].append(P_of_A(U[0, Nx // 2], beta, A0, Pext))

        t += dt
        step += 1

        if step % 10 == 0:
            print(f"step {step:5d}, t={t:.4f}s, dt={dt:.2e}")

    print(f"Simulation finished in {time.time() - t_start:.2f}s")
    return history


def plot_results(hist):
    t = np.array(hist["t"]) - (t[-1] - T_cycle)
    A = np.array(hist["A"]) * 1e4
    Q = np.array(hist["Q"]) * 1e6
    P = np.array(hist["P"]) / 1000  

    fig, axs = plt.subplots(2, 2, figsize=(13, 11.8))
    fig.suptitle("Figure 3 — Carotid artery (Implicit σ-scheme)", fontsize=16)

    axs[0,0].plot(t_plot, P_mid)
    axs[0,0].set_title("(a) Pressure")
    axs[0,0].set_ylabel("P (kPa)")
    axs[0,0].grid(True)
    axs[0,0].set_ylim(10, 17)

    axs[0,1].plot(t_plot, delta_P)
    axs[0,1].set_title("(b) Pressure Difference")
    axs[0,1].set_ylabel("ΔP (kPa)")
    axs[0,1].grid(True)
    axs[0,1].set_ylim(-0.1, 0.7)

    axs[1,0].plot(t_plot, Q_mid)
    axs[1,0].set_title("(c) Flow")
    axs[1,0].set_ylabel("Q (ml/s)")
    axs[1,0].grid(True)
    axs[1,0].set_ylim(3.5, 12.5)

    axs[1,1].plot(t_plot,delta_r)
    axs[1,1].set_title("(d) Radius Change")
    axs[1,1].set_ylabel("Δr (mm)")
    axs[1,1].grid(True)
    axs[1,1].set_ylim(0, 0.2)

    for ax in axs.flat:
        ax.set_xlabel("t (s)"); ax.set_xlim(0, T_cycle)

    plt.tight_layout(rect = [0, 0.03, 1, 0.95])
    plt.savefig("figure3_implicit.png")
    plt.show()

if __name__ == "__main__":
    hist = run_simulation()
    plot_results(hist)
