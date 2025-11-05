import numpy as np
import matplotlib.pyplot as plt
from math import pi, sqrt
import time
from scipy.interpolate import CubicSpline
from solver_explicit import step_RK3, P_of_A, wave_speed_state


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
P_out_venous = 0.0

Nx = 200
dx = L / (Nx - 1)
x = np.linspace(0, L, Nx)


T_cycle = 1.1
t_end = T_cycle * 3
CFL = 1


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
    return Pc + (dt / C) * (Q_L - (Pc - P_out_venous) / R2)


def run_simulation_explicit():
    U = np.zeros((2, Nx))
    U[0, :] = A0
    U[1, :] = 0.0
    Pc = P_out_venous

    history = {'t': [], 'U': []}
    t = 0.0
    step = 0
    t_start = time.time()

    while t < t_end - 1e-12:
        A_curr, Q_curr = U[0, :], U[1, :]
        u_curr, c_curr = wave_speed_state(A_curr, Q_curr, beta, rho)
        smax = np.max(np.abs(u_curr) + c_curr)
        dt = CFL * dx / smax 
        if t + dt > t_end:
            dt = t_end - t

        Qin = Qin_benchmark(t)

        U = step_RK3(U, Qin, dt, beta, rho, Pext, A0, KR, dx)

        Q_L = U[1, -1]
        Pc = update_Pc(Pc, Q_L, dt)
        P_L = P_of_A(U[0, -1], beta, A0, Pext)
        P_target = Pc + Q_L * R1
        dP = P_target - P_L
        U[0, -1] += (dP / beta) * np.sqrt(A0)

        t += dt
        step += 1
        history['t'].append(t)
        history['U'].append(U.copy())

        
        print(f"step={step}, t={t:.4f}")

    print(f"Simulation finished in {time.time() - t_start:.2f}s")
    return history


def plot_figure3_results(history):
    times = np.array(history['t'])
    mask = times >= (t_end - T_cycle)
    t_plot = times[mask] - (t_end - T_cycle)
    U_frames = np.array(history['U'])[mask]

    P_mid = P_of_A(U_frames[:, 0, Nx//2], beta, A0, Pext) / 1000
    Q_mid = U_frames[:, 1, Nx//2] * 1e6
    delta_P = (P_of_A(U_frames[:, 0, 0], beta, A0) -
               P_of_A(U_frames[:, 0, -1], beta, A0)) / 1000
    r_mid_m = np.sqrt(U_frames[:, 0, Nx//2] / pi)
    delta_r = (r_mid_m - np.min(r_mid_m)) * 1000

    fig, axs = plt.subplots(2, 2, figsize=(13, 11.8))
    fig.suptitle("Results for Carotid Artery (Explicit RK3 Central)", fontsize=16)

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
    plt.savefig("figure3_moc.png")
    plt.show()

# -----------------------------
if __name__ == "__main__":
    hist = run_simulation_explicit()
    plot_figure3_results(hist)
