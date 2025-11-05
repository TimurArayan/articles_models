
import numpy as np
import matplotlib.pyplot as plt
import time
from math import pi
from solver_moc import step_moc, P_of_A  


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

Nx = 1000
x = (np.arange(Nx) + 0.5) * (L / Nx)
dx = x[1] - x[0]
CFL = 0.8
t_end = 2.0
min_dt = 1e-10

sample_z_cm = [50, 100, 150, 200]
def zcm_to_index(z_cm):
    z_m = z_cm / 100.0
    idx = int(np.clip(np.argmin(np.abs(x - z_m)), 0, Nx-1))
    return idx

sample_idxs = [zcm_to_index(z) for z in sample_z_cm]

def Qin_article_fig5(t):
    tmod = t % (2 * TC) 
    if tmod <= 0.5 * TC:
        return Qc * np.sin(2.0 * pi * tmod / TC)
    else:
        return 0.0


def run_moc_simulation():
    U = np.zeros((2, Nx))
    U[0, :] = A0  
    history = {'times': [], 'A_nodes': {z: [] for z in sample_z_cm},
               'P_nodes': {z: [] for z in sample_z_cm},
               'Q_nodes': {z: [] for z in sample_z_cm}}
    t = 0.0
    step = 0
    t_start = time.time()


    while t < t_end - 1e-12:
        A_curr = U[0, :]
        Q_curr = U[1, :]
        u_curr = Q_curr / np.maximum(A_curr, 1e-16)
        c_curr = np.sqrt((beta / (2.0 * rho)) * np.sqrt(np.maximum(A_curr, 1e-16)))
        smax = np.max(np.abs(u_curr) + c_curr)
        
        dt = CFL * dx / smax


        U = step_moc(U, x, dt, beta, rho, KR, lambda: Qin_article_fig5(t + dt), Pext)

        t += dt
        step += 1

        if step % 20 == 0:
            history['times'].append(t)
            for zcm, idx in zip(sample_z_cm, sample_idxs):
                A_val = U[0, idx]
                history['A_nodes'][zcm].append(A_val)
                history['P_nodes'][zcm].append(P_of_A(A_val, beta, A0, Pext))
                history['Q_nodes'][zcm].append(U[1, idx])

    print(f"MoC simulation finished in {time.time() - t_start:.2f}s, steps={step}")
    return history


def save_plots_fig5(history, outname="figure5_moc.png"):
    times = history['times']

    fig, axs = plt.subplots(1, 3, figsize=(15, 4), sharey=False)

    # A
    ax = axs[0]
    for zcm in sample_z_cm:
        ax.plot(times, np.array(history['A_nodes'][zcm]) * 1e4, label=f"z={zcm} cm")
    ax.set_title("Площадь A (см²)")
    ax.set_xlabel("t (с)")
    ax.legend(fontsize=8)
    ax.grid(True)

    # P
    ax = axs[1]
    for zcm in sample_z_cm:
        ax.plot(times, history['P_nodes'][zcm], label=f"z={zcm} cm")
    ax.set_title("Давление P (Па)")
    ax.set_xlabel("t (с)")
    ax.legend(fontsize=8)
    ax.grid(True)

    # Q
    ax = axs[2]
    for zcm in sample_z_cm:
        ax.plot(times, np.array(history['Q_nodes'][zcm]) * 1e6, label=f"z={zcm} cm")
    ax.set_title("Расход Q (мл/с)")
    ax.set_xlabel("t (с)")
    ax.legend(fontsize=8)
    ax.grid(True)

    plt.tight_layout()
    plt.savefig(outname, dpi=300)
    plt.close()
    print("Saved:", outname)


if __name__ == "__main__":
    hist = run_moc_simulation()
    save_plots_fig5(hist)
