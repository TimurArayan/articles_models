# figure3_muscl.py
import numpy as np
import matplotlib.pyplot as plt
from math import pi, sqrt
import os
import time
from figure3_muscl_solver import * # Импортируем из НОВОГО правильного решателя

# ==============================================================================
# ПАРАМЕТРЫ, СКОПИРОВАННЫЕ ИЗ ВАШЕГО РАБОЧЕГО MoC-кода
# ==============================================================================
rho = 1060.0; mu = 4.0e-3; Pext = 0.0
L = 0.126; A0_cm2 = 0.220; A0 = A0_cm2 * 1e-4
h = 0.0003; E = 700e3; nu = 0.5
beta = (sqrt(pi) * h * E) / (A0 * (1 - nu**2))
KR = 8.0 * np.pi * mu / rho
R1 = 3.38e8; R2 = 1.78e9; C = 1.75e-10; P_out_venous = 0.0
rd = sqrt(A0/pi)

# Настройки симуляции
Nx=100; dx=L/Nx; T_cycle=0.835; t_end=T_cycle*8; CFL=0.8

# Входной поток
time_frac_points = np.array([0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.8, 1.0]) * T_cycle
flow_ml_s_points = np.array([2.0, 6.0, 12.5, 11.0, 8.0, 4.0, 3.0, 3.2, 2.5, 2.0])
flow_m3_s_points = flow_ml_s_points * 1e-6
def Qin_benchmark(t): t_in_cycle=t%T_cycle; return np.interp(t_in_cycle,time_frac_points,flow_m3_s_points)

# ==============================================================================
# ОСНОВНОЙ ЦИКЛ
# ==============================================================================
def run_simulation():
    U = np.zeros((2, Nx)); U[0,:] = A0; Pc = P_out_venous
    history = {'t': [], 'U': []}; t = 0.0; t_start = time.time()
    while t < t_end:
        u,c=wave_speed_state(U[0,:],U[1,:],beta,rho);smax=np.max(np.abs(u)+c);dt=CFL*dx/smax if smax>1e-14 else 1e-6
        if t+dt>t_end: dt=t_end-t
        
        Qin=Qin_benchmark(t)
        U=step_RK3(U,Qin,Pc,dt,beta,rho,A0,Pext,dx,KR,R1)
        U[0,:]=np.maximum(U[0,:],1e-9)
        Q_out=U[1,-1]; Pc=Pc+(dt/C)*(Q_out-(Pc-P_out_venous)/R2)
        
        t+=dt; history['t'].append(t); history['U'].append(U.copy())
        print(f"t = {t:.4f} s")
    print(f"Симуляция MUSCL завершена за {time.time()-t_start:.2f}s")
    return history

# ==============================================================================
# ПОСТРОЕНИЕ ГРАФИКОВ
# ==============================================================================
def plot_figure3_results(history):
    times=np.array(history['t']); mask=times>=(t_end-T_cycle); t_plot=times[mask]-(t_end-T_cycle)
    sort_idx=np.argsort(t_plot); t_plot=t_plot[sort_idx]
    U_frames=np.array(history['U'])[mask][sort_idx]

    P_mid=P_of_A(U_frames[:,0,Nx//2],beta,A0,Pext)/1000; Q_mid=U_frames[:,1,Nx//2]*1e6
    P_in=P_of_A(U_frames[:,0,0],beta,A0,Pext); P_out=P_of_A(U_frames[:,0,-1],beta,A0,Pext); delta_P=(P_in-P_out)/1000
    A_mid=U_frames[:,0,Nx//2]; r_mid_m=np.sqrt(A_mid/pi); r_min_m=np.min(r_mid_m); delta_r=(r_mid_m-r_min_m)*1000
    
    fig,axs=plt.subplots(2,2,figsize=(14,10)); fig.suptitle("Results for Carotid Artery (MUSCL, FINAL)",fontsize=16)
    axs[0,0].plot(t_plot,P_mid); axs[0,0].set_title("(a) Pressure"); axs[0,0].set_ylabel("P (kPa)"); axs[0,0].grid(True)
    axs[0,1].plot(t_plot,delta_P); axs[0,1].set_title("(b) Pressure Difference"); axs[0,1].set_ylabel("ΔP (kPa)"); axs[0,1].grid(True)
    axs[1,0].plot(t_plot,Q_mid); axs[1,0].set_title("(c) Flow"); axs[1,0].set_ylabel("Q (ml/s)"); axs[1,0].grid(True)
    axs[1,1].plot(t_plot,delta_r); axs[1,1].set_title("(d) Radius Change"); axs[1,1].set_ylabel("Δr (mm)"); axs[1,1].grid(True)
    for ax in axs.flat: ax.set_xlabel("t (s)"); ax.set_xlim(0, T_cycle)
    plt.tight_layout(rect=[0,0.03,1,0.95]); os.makedirs("results_fig3_muscl",exist_ok=True)
    plt.savefig("figure3_muscl.png"); plt.show()

if __name__ == "__main__":
    hist = run_simulation()
    plot_figure3_results(hist)
    print("Готово.")
