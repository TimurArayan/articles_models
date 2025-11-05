
import numpy as np
import matplotlib.pyplot as plt
from math import pi
import time
from implicit_solver import step_implicit_sigma, P_of_A, wave_speed_state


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
KR = 8.0 * pi * mu / rho


sigma = 0.5       
USE_FILTER = False
CFL = 1        
dt_max = 1e-4    
t_end = 2.0

Nx = 200
dx = L / Nx
x = (np.arange(Nx) + 0.5) * dx

sample_z_cm = [50, 100, 150, 200]
sample_idxs = [int(np.clip(int(z / 100.0 / dx - 0.5), 0, Nx - 1)) for z in sample_z_cm]



def Qin_article_fig5(t):
    tmod = t % (2 * TC)
    if tmod <= 0.5 * TC:
        return Qc * np.sin(2.0 * pi * tmod / TC)
    else:
        return 0.0



def run_simulation():
    U = np.zeros((2, Nx))
    U[0, :] = A0

    
    history = {'times': [], 'A_nodes': {}, 'P_nodes': {}, 'Q_nodes': {}}
    for z in sample_z_cm:
        history['A_nodes'][z] = []
        history['P_nodes'][z] = []
        history['Q_nodes'][z] = []

    t = 0.0
    step = 0
    t_start = time.time()

    while t < t_end - 1e-12:
        
        A_curr, Q_curr = U[0, :], U[1, :]
        u_curr, c_curr = wave_speed_state(A_curr, Q_curr, beta, rho)
        smax = np.max(np.abs(u_curr) + c_curr)
        dt = 0.5 * dx / smax if smax > 1e-12 else 1e-6
        

        dt = min(dt, dt_max)

        if t + dt > t_end:
            dt = t_end - t

        
        Qin = Qin_article_fig5(t + dt)

        
        U = step_implicit_sigma(U, Qin, dt, dx, sigma, beta, rho, Pext, A0, KR, apply_filter=USE_FILTER)

     
        t += dt
        step += 1
      
        if step % 5 == 0:
            history['times'].append(t)
            for zcm, idx in zip(sample_z_cm, sample_idxs):
                history['A_nodes'][zcm].append(U[0, idx])
                history['P_nodes'][zcm].append(P_of_A(U[0, idx], beta, A0, Pext))
                history['Q_nodes'][zcm].append(U[1, idx])

        if step % 50 == 0:
            print(f"step {step:5d}, t={t:.4f}s, dt={dt:.2e}")

    print(f"Simulation finished in {time.time() - t_start:.2f}s")
    return history



def save_plots_fig5(history):
    times = history['times']
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.5), sharex=True)

    for zcm in sample_z_cm:
        axs[0].plot(times, np.array(history['A_nodes'][zcm]) * 1e4, label=f"z={zcm} cm")
        axs[1].plot(times, history['P_nodes'][zcm], label=f"z={zcm} cm")
        axs[2].plot(times, np.array(history['Q_nodes'][zcm]) * 1e6, label=f"z={zcm} cm")

    axs[0].set_ylabel("A (cm$^2$)")
    axs[0].set_title("Площадь A")
    axs[0].legend()
    axs[0].grid(True)

    axs[1].set_ylabel("P (Pa)")
    axs[1].set_title("Давление P")
    axs[1].legend()
    axs[1].grid(True)

    axs[2].set_ylabel("Q (ml/s)")
    axs[2].set_title("Расход Q")
    axs[2].legend()
    axs[2].grid(True)
    axs[2].set_xlabel("t (s)")

    title = f'Implicit Method (σ={sigma}) + Filter, CFL={CFL}'
    fig.suptitle(title, fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig("figure5_implicit.png", dpi=300)
    plt.close()
    print("Saved: figure5_implicit.png")


if __name__ == "__main__":
    hist = run_simulation()
    save_plots_fig5(hist)
