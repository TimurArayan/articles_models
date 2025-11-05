# figure5.py
import numpy as np
import matplotlib.pyplot as plt
import os, time
from math import pi
from solver_muscl import *

# ==============================================================================
# Параметры как под Рис. 5 статьи Kim & Tithof (2025)
# ==============================================================================
rho = 1060.0
mu = 4.0e-3
Qc_ml_per_s = 1.0
Qc = Qc_ml_per_s * 1e-6
TC = 0.4
L = 2.50
A0_cm2 = 3.22
A0 = A0_cm2 * 1e-4
beta = 1.87e6
Pext = 0.0

KR = 8.0 * np.pi * mu / rho

Nx = 400
dx = L / Nx
x = (np.arange(Nx) + 0.5) * dx
CFL = 0.8
t_end = 2.0
min_dt = 1e-8

sample_z_cm = [50, 100, 150, 200]
def zcm_to_index(z_cm):
    z_m = z_cm / 100.0
    idx = int(min(max(0, int(z_m / dx - 0.5)), Nx - 1))
    return idx
sample_idxs = [zcm_to_index(z) for z in sample_z_cm]

# ------------------------------------------------------------------------------
# Входной сигнал (синусоидальный импульс)
# ------------------------------------------------------------------------------
def Qin_article_fig5(t):
    #tmod = t % (2 * TC)
    if t <= 0.5 * TC:
        return Qc * np.sin(2.0 * pi * t / TC)
    else:
        return 0.0

# ------------------------------------------------------------------------------
# Основная симуляция
# ------------------------------------------------------------------------------
def run_simulation():
    U = np.zeros((2, Nx))
    U[0, :] = A0
    history = {'times': [], 'A_nodes': {z: [] for z in sample_z_cm},
               'P_nodes': {z: [] for z in sample_z_cm},
               'Q_nodes': {z: [] for z in sample_z_cm}}
    t = 0.0
    step = 0
    t_start = time.time()

    while t < t_end - 1e-12:
        A_curr, Q_curr = U[0, :], U[1, :]
        u_curr, c_curr = wave_speed_state(A_curr, Q_curr, beta, rho)
        smax = np.max(np.abs(u_curr) + c_curr)
        dt = CFL * dx / smax if smax > 1e-14 else 1e-6
        dt = max(dt, min_dt)
        if t + dt > t_end: dt = t_end - t

        Qin = Qin_article_fig5(t)
        U = step_RK3(U, Qin, dt, beta, rho, Pext, A0, dx, Nx, KR)
        t += dt
        step += 1
        print(t)
        if step % 20 == 0:
            history['times'].append(t)
            for zcm, idx in zip(sample_z_cm, sample_idxs):
                history['A_nodes'][zcm].append(U[0, idx])
                history['P_nodes'][zcm].append(P_of_A(U[0, idx], A0, beta, Pext))
                history['Q_nodes'][zcm].append(U[1, idx])

    print(f"Simulation finished in {time.time() - t_start:.2f}s")
    return history

# ------------------------------------------------------------------------------
# Построение графиков (A, P, Q)
# ------------------------------------------------------------------------------
def save_plots_fig5(history):
    times = history['times']

    # --- ГОРИЗОНТАЛЬНОЕ РАСПОЛОЖЕНИЕ ---
    fig, axs = plt.subplots(1, 3, figsize=(15, 4), sharey=False)

    # График A (Площадь)
    ax = axs[0]
    for zcm in sample_z_cm:
        ax.plot(times, np.array(history['A_nodes'][zcm]) * 1e4, label=f"z={zcm} cm")
    ax.set_title("Площадь A (см²)")
    ax.set_xlabel("t (с)")
    ax.legend(fontsize=8)
    ax.grid(True)

    # График P (Давление)
    ax = axs[1]
    for zcm in sample_z_cm:
        ax.plot(times, history['P_nodes'][zcm], label=f"z={zcm} cm")
    ax.set_title("Давление P (Па)")
    ax.set_xlabel("t (с)")
    ax.legend(fontsize=8)
    ax.grid(True)

    # График Q (Расход)
    ax = axs[2]
    for zcm in sample_z_cm:
        ax.plot(times, np.array(history['Q_nodes'][zcm]) * 1e6, label=f"z={zcm} cm")
    ax.set_title("Расход Q (мл/с)")
    ax.set_xlabel("t (с)")
    ax.legend(fontsize=8)
    ax.grid(True)

    plt.tight_layout()
    plt.savefig("figure5_non_period.png", dpi=300)
    plt.close()
    print("Графики сохранены как figure5.png")


# ------------------------------------------------------------------------------
# Запуск
# ------------------------------------------------------------------------------
if __name__ == "__main__":
    hist = run_simulation()
    save_plots_fig5(hist)
