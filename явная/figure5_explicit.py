# figure5_central.py
import numpy as np
import matplotlib.pyplot as plt
from math import pi
import time
from solver_explicit import step_RK3, P_of_A, wave_speed_state  # solver.py должен быть модулем с реализацией central RK3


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

CFL = 1        
t_end = 2.0
min_dt = 1e-8

sample_z_cm = [50, 100, 150, 200]
def zcm_to_index(z_cm):
    z_m = z_cm / 100.0
    idx = int(np.clip(int(z_m / dx - 0.5), 0, Nx-1))
    return idx
sample_idxs = [zcm_to_index(z) for z in sample_z_cm]


def Qin_article_fig5(t):
    tmod = t % (2 * TC)
    if t <= 0.5 * TC:
        return Qc * np.sin(2.0 * pi * t / TC)
    else:
        return 0.0




def run_simulation():
    U = np.zeros((2, Nx))
    U[0, :] = A0
    U[1, :] = 0.0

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
        if t + dt > t_end:
            dt = t_end - t

        Qin = Qin_article_fig5(t)
        
        U = step_RK3(U, Qin, dt, beta, rho, Pext, A0, KR, dx, apply_filter=False)

        t += dt
        step += 1

        if step % 20 == 0:
            history['times'].append(t)
            for zcm, idx in zip(sample_z_cm, sample_idxs):
                history['A_nodes'][zcm].append(U[0, idx])
                history['P_nodes'][zcm].append(P_of_A(U[0, idx], beta, A0, Pext))
                history['Q_nodes'][zcm].append(U[1, idx])

        if step % 1000 == 0:
            print(f"step {step}, t={t:.6f}s")

    print(f"Simulation finished in {time.time() - t_start:.2f}s")
    return history


def save_plots_fig5(history):
    times = history['times']

    fig, axs = plt.subplots(1, 3, figsize=(15, 4.5), sharex=True)

    # A (в см^2)
    ax = axs[0]
    for zcm in sample_z_cm:
        ax.plot(times, np.array(history['A_nodes'][zcm]) * 1e4, label=f"z={zcm} cm")
    ax.set_ylabel("A (cm$^2$)")
    ax.set_title("Площадь A")
    ax.grid(True); ax.legend()

    # P (Па)
    ax = axs[1]
    for zcm in sample_z_cm:
        ax.plot(times, history['P_nodes'][zcm], label=f"z={zcm} cm")
    ax.set_ylabel("P (Pa)")
    ax.set_title("Давление P")
    ax.grid(True); ax.legend()

    # Q (мл/с)
    ax = axs[2]
    for zcm in sample_z_cm:
        ax.plot(times, np.array(history['Q_nodes'][zcm]) * 1e6, label=f"z={zcm} cm")
    ax.set_ylabel("Q (ml/s)")
    ax.set_xlabel("t (s)")
    ax.set_title("Расход Q")
    ax.grid(True); ax.legend()

    plt.tight_layout()
    plt.savefig("figure5.png", dpi=300)
    plt.close()
    print("Saved: figure5.png")

# -----------------------
if __name__ == "__main__":
    hist = run_simulation()
    save_plots_fig5(hist)
