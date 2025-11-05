# figure3_moc.py
import numpy as np
import matplotlib.pyplot as plt
from math import pi, sqrt
import os
import time
from scipy.optimize import fsolve
from scipy.interpolate import CubicSpline

###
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

rd = sqrt(A0/pi) 


Nx = 100
dx = L / (Nx-1)
x = np.linspace(0, L, Nx)

#T_cycle = 0.835
T_cycle = 1.1
t_end = T_cycle * 3
CFL = 0.8


time_frac_points = np.array([0.00, 0.05, 0.1, 0.15, 
    0.2, 0.25, 0.3, 0.35, 
    0.4, 0.45, 0.52, 0.55,
    0.6, 0.67, 0.7, 0.75,
    0.8, 0.85, 0.9, 0.95,
    1, 1.05, 1.1])
    

flow_ml_s_points = np.array([4, 5, 10, 12.1, 
    11.8, 10.1, 9, 7.8, 
    6.07, 6.2, 6, 5.77,
    5.15, 4.38, 4.42, 4.35,
    4.25, 4.35, 4.2, 4.25,
    4.22, 4.3, 4])
    

flow_m3_s_points = flow_ml_s_points * 1e-6

def Qin_benchmark(t):
    t_in_cycle = t % T_cycle
    #return np.interp(t_in_cycle, time_frac_points, flow_m3_s_points)
    return CubicSpline(time_frac_points, flow_m3_s_points, bc_type='periodic')(t_in_cycle)



def P_of_A(A):
    return Pext + beta * (np.sqrt(np.maximum(A, 1e-16)) - np.sqrt(A0))

def wave_speed_state(A, Q):
    A_safe = np.maximum(A, 1e-16)
    u = Q / A_safe
    c = np.sqrt((beta / (2 * rho)) * np.sqrt(A_safe))
    return u, c

def U_to_W(A, Q):
    u, c = wave_speed_state(A, Q)
    return u + 4 * c, u -4 * c

def W_to_U(W1,W2):
    u = (W1 + W2) / 2.0
    c = (W1 - W2) / 8.0
    c_safe = np.maximum(c, 0)
    A = ((c_safe ** 2 * 2 * rho) / beta) ** 2
    Q = A * u
    return A, Q


def inlet_BC_moc(U_internal, Qin, A_guess):
    u_int, c_int = wave_speed_state(U_internal[0], U_internal[1])
    W2_inside = u_int - 4.0 * c_int

    def eq(A_arr):
        u, c = wave_speed_state(A_arr[0], Qin)
        return (u - 4 * c) - W2_inside

    sol, _, succ, _ = fsolve(eq, [A_guess], full_output = True)

    if succ and sol[0] > 0:
        return np.array([sol[0],Qin])

    return U_internal

def outlet_BC_wk_moc(U_internal, Pc_new, A_guess):
    u_int, c_int = wave_speed_state(U_internal[0], U_internal[1])
    W1_from_inside = u_int + 4.0 * c_int

    def eq(A_arr):
        A = A_arr[0]
        _, c = wave_speed_state(A, 0)
        u = W1_from_inside - 4 * c
        Q = u * A
        P = P_of_A(A)
        return P - Pc_new - Q * R1

    sol, _, succ, _ = fsolve(eq, [A_guess], full_output = True)

    if succ and sol[0] > 0:
        A_new = sol[0]
        _, c_new = wave_speed_state(A_new, 0)
        u_new = W1_from_inside - 4 * c_new
        return np.array([A_new,u_new * A_new])

    return U_internal


def run_simulation_moc():
    U = np.zeros((2, Nx))
    U[0, :] = A0            
    Pc = P_out_venous        
    history = {'t': [], 'U': []}
    t = 0.0
    t_start = time.time()

    while t < t_end:
        u_curr, c_curr = wave_speed_state(U[0, :], U[1, :])
        smax = np.max(np.abs(u_curr) + c_curr)
        dt = CFL * dx / smax if smax > 1e-14 else 1e-6
        if t + dt > t_end:
            dt = t_end - t

        W1_old, W2_old = U_to_W(U[0, :], U[1, :])
        x_dep1 = x - (u_curr + c_curr) * dt
        x_dep2 = x - (u_curr - c_curr) * dt
        W1_interp = np.interp(x_dep1, x, W1_old)
        W2_interp = np.interp(x_dep2, x, W2_old)
        A_new, Q_new = W_to_U(W1_interp, W2_interp)

        U_temp = np.vstack([A_new, Q_new])

        if KR > 0:
            Q_visc = U_temp[1, :] / (1 + dt * KR / np.maximum(U_temp[0, :], 1e-9))
            U_temp[1, :] = Q_visc

        Qin = Qin_benchmark(t)  
        U_temp[:, 0] = inlet_BC_moc(U_temp[:, 1], Qin, U_temp[0, 0])
        Q_L = U_temp[1, -1]
        Pc_new = Pc + (dt / C) * (Q_L - (Pc - P_out_venous) / R2)
        U_temp[:, -1] = outlet_BC_wk_moc(U_temp[:, -2], Pc_new, U_temp[0, -1])
        Pc = Pc_new

      
        U = U_temp
        t += dt
        history['t'].append(t)
        history['U'].append(U.copy())

        if int(t / dt) % 500 == 0:
            print(f"t = {t:.4f} s")


    print(f"Симуляция MoC завершена за {time.time() - t_start:.2f}s")
    return history



def plot_figure3_results(history):

    times = np.array(history['t'])
    mask = times >= (t_end - T_cycle)
    #mask = times <= T_cycle
    t_plot = times[mask] - (t_end - T_cycle)
    sort_idx = np.argsort(t_plot)
    t_plot = t_plot[sort_idx]
    U_frames = np.array(history['U'])[mask][sort_idx]

    P_mid = P_of_A(U_frames[:, 0, Nx // 2]) / 1000
    Q_mid = U_frames[:, 1, Nx // 2] * 1e6
    P_in = P_of_A(U_frames[:, 0, 0])
    P_out = P_of_A(U_frames[:, 0, -1])
    delta_P = (P_in - P_out) / 1000
    r_mid_m = np.sqrt(U_frames[:, 0, Nx // 2] / pi)
    r_min_m = np.min(r_mid_m)
    delta_r = (r_mid_m - r_min_m) * 1000
    
    fig,axs=plt.subplots(2,2,figsize=(13,11.8))
    fig.suptitle("Results for Carotid Artery (MoC, CORRECTED)",fontsize=16)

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

if __name__=="__main__":
    hist=run_simulation_moc()
    plot_figure3_results(hist)
    print("Готово.")
