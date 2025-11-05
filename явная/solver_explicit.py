import numpy as np
from math import pi, sqrt
from scipy.optimize import fsolve


def P_of_A(A, beta, A0, Pext=0.0):
    A_safe = np.maximum(A, 1e-16)
    return Pext + beta * (np.sqrt(A_safe) - np.sqrt(A0))

def flux_AQ_state(A, Q, beta, rho, Pext, A0):
    A_safe = np.maximum(A, 1e-16)
    u = Q / A_safe
    P = P_of_A(A_safe, beta, A0, Pext)
    F0 = Q
    F1 = Q * u + A_safe * P / rho
    return np.array([F0, F1])

def wave_speed_state(A, Q, beta, rho):
    A_safe = np.maximum(A, 1e-16)
    u = Q / A_safe
    c = np.sqrt((beta / (2.0 * rho)) * np.sqrt(A_safe))
    return u, c


def inlet_characteristic_BC(U_current, Qin, beta, rho, A0):
    A_i0, Q_i0 = U_current[0, 0], U_current[1, 0]
    u_i0, c_i0 = wave_speed_state(A_i0, Q_i0, beta, rho)
    W2_inside = u_i0 - 4.0 * c_i0

    def eq_for_A_inlet(A_arr):
        A = A_arr[0]
        if A <= 0:
            return 1e9
        u = Qin / A
        _, c = wave_speed_state(A, Qin, beta, rho)
        return u - 4.0 * c - W2_inside

    A_new, _, success, _ = fsolve(eq_for_A_inlet, [A_i0], full_output=True)
    if success and A_new[0] > 0:
        return np.array([A_new[0], Qin])
    return U_current[:, 0].copy()


def rhs_central(U, Qin, beta, rho, Pext, A0, KR, dx):
    Nx = U.shape[1]
    Uext = np.zeros((2, Nx + 2))
    Uext[:, 1:-1] = U

    Uext[:, 0] = inlet_characteristic_BC(U, Qin, beta, rho, A0)
    Uext[:, -1] = U[:, -1]

    F = np.zeros_like(Uext)
    for i in range(Uext.shape[1]):
        F[:, i] = flux_AQ_state(Uext[0, i], Uext[1, i], beta, rho, Pext, A0)

    dF = (F[:, 2:] - F[:, :-2]) / (2.0 * dx)
    r = -dF

    A = U[0, :]
    Q = U[1, :]
    u = Q / np.maximum(A, 1e-16)
    r[1, :] += -KR * u

    return r


def step_RK3(U, Qin, dt, beta, rho, Pext, A0, KR, dx, apply_filter=False):
    k1 = rhs_central(U, Qin, beta, rho, Pext, A0, KR, dx)
    U1 = U + dt * k1
    k2 = rhs_central(U1, Qin, beta, rho, Pext, A0, KR, dx)
    U2 = 0.75 * U + 0.25 * (U1 + dt * k2)
    k3 = rhs_central(U2, Qin, beta, rho, Pext, A0, KR, dx)
    Unew = (1.0 / 3.0) * U + (2.0 / 3.0) * (U2 + dt * k3)

    if apply_filter:
        Uf = Unew.copy()
        Uf[:, 1:-1] = 0.05 * Unew[:, 0:-2] + 0.9 * Unew[:, 1:-1] + 0.05 * Unew[:, 2:]
        return Uf
    return Unew
