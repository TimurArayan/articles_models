# solver.py
import numpy as np
from math import sqrt
from scipy.optimize import fsolve

# -----------------------------------------------------------------------------
# Основные функции модели
# -----------------------------------------------------------------------------
def P_of_A(A, A0, beta, Pext=0.0):
    A_safe = np.maximum(A, 1e-16)
    return Pext + beta * (np.sqrt(A_safe) - np.sqrt(A0))

def wave_speed_state(A, Q, beta, rho):
    A_safe = np.maximum(A, 1e-16)
    u = Q / A_safe
    c = np.sqrt((beta / (2.0 * rho)) * np.sqrt(A_safe))
    return u, c

def flux_AQ_state(A, Q, beta, rho, Pext, A0):
    A_safe = np.maximum(A, 1e-16)
    u = Q / A_safe
    P = P_of_A(A_safe, A0, beta, Pext)
    F0 = Q
    F1 = Q * u + A_safe * P / rho
    return np.array([F0, F1])

# -----------------------------------------------------------------------------
# Ограничитель и реконструкция MUSCL
# -----------------------------------------------------------------------------
def minmod_vec(a, b):
    s = np.sign(a) + np.sign(b)
    res = np.where(s == 2, np.minimum(a, b), 0.0)
    return np.where(s == -2, np.maximum(a, b), res)

def muscl_reconstruct(U):
    nvar, nx = U.shape
    UL, UR = np.zeros((nvar, nx + 1)), np.zeros((nvar, nx + 1))
    sigma = np.zeros_like(U)
    sigma[:, 1:-1] = minmod_vec(U[:, 1:-1] - U[:, 0:-2],
                                U[:, 2:] - U[:, 1:-1])
    UL[:, 1:-1] = U[:, 0:-1] + 0.5 * sigma[:, 0:-1]
    UR[:, 1:-1] = U[:, 1:] - 0.5 * sigma[:, 1:]
    UL[:, 0], UR[:, 0] = U[:, 0], U[:, 0]
    UL[:, -1], UR[:, -1] = U[:, -1], U[:, -1]
    return UL, UR

# -----------------------------------------------------------------------------
# Численный поток (Rusanov)
# -----------------------------------------------------------------------------
def rusanov_flux_state(UL, UR, beta, rho, Pext, A0):
    Fl = flux_AQ_state(UL[0], UL[1], beta, rho, Pext, A0)
    Fr = flux_AQ_state(UR[0], UR[1], beta, rho, Pext, A0)
    u_l, c_l = wave_speed_state(UL[0], UL[1], beta, rho)
    u_r, c_r = wave_speed_state(UR[0], UR[1], beta, rho)
    smax = max(abs(u_l - c_l), abs(u_l + c_l),
               abs(u_r - c_r), abs(u_r + c_r))
    return 0.5 * (Fl + Fr) - 0.5 * smax * (UR - UL)

# -----------------------------------------------------------------------------
# Граничные условия
# -----------------------------------------------------------------------------
def inlet_characteristic_BC(U_current, Qin, beta, rho):
    A_i0, Q_i0 = U_current[0, 0], U_current[1, 0]
    u_i0, c_i0 = wave_speed_state(A_i0, Q_i0, beta, rho)
    W2 = u_i0 - 4.0 * c_i0

    def eq_for_A_inlet(A_arr):
        A = A_arr[0]
        if A <= 0: return 1e9
        u = Qin / A
        _, c = wave_speed_state(A, Qin, beta, rho)
        return u - 4.0 * c - W2

    A_new, _, success, _ = fsolve(eq_for_A_inlet, [A_i0], full_output=True)
    if success and A_new[0] > 0:
        return np.array([A_new[0], Qin])
    return U_current[:, 0].copy()

def compute_interface_fluxes(U, Qin, beta, rho, Pext, A0, dx, Nx):
    UL_rec, UR_rec = muscl_reconstruct(U)
    UL_rec[:, 0] = inlet_characteristic_BC(U, Qin, beta, rho)
    UR_rec[:, -1] = U[:, -1]
    Fif = np.zeros((2, Nx + 1))
    for i in range(Nx + 1):
        Fif[:, i] = rusanov_flux_state(UL_rec[:, i], UR_rec[:, i],
                                       beta, rho, Pext, A0)
    return Fif

# -----------------------------------------------------------------------------
# Правая часть и шаг по времени
# -----------------------------------------------------------------------------
def rhs(U, Qin, beta, rho, Pext, A0, dx, Nx, KR):
    Fif = compute_interface_fluxes(U, Qin, beta, rho, Pext, A0, dx, Nx)
    r = -(Fif[:, 1:] - Fif[:, :-1]) / dx
    u = U[1, :] / np.maximum(U[0, :], 1e-16)
    r[1, :] += -KR * u
    return r

def step_RK3(U, Qin, dt, beta, rho, Pext, A0, dx, Nx, KR):
    k1 = rhs(U, Qin, beta, rho, Pext, A0, dx, Nx, KR)
    U1 = U + dt * k1
    k2 = rhs(U1, Qin, beta, rho, Pext, A0, dx, Nx, KR)
    U2 = 0.75 * U + 0.25 * (U1 + dt * k2)
    k3 = rhs(U2, Qin, beta, rho, Pext, A0, dx, Nx, KR)
    return (1.0 / 3.0) * U + (2.0 / 3.0) * (U2 + dt * k3)
