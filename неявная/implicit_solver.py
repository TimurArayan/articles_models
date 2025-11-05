import numpy as np
from math import pi, sqrt
from scipy.optimize import fsolve, root



def P_of_A(A, beta, A0, Pext=0.0):
    A_safe = np.maximum(A, 1e-16)
    return Pext + beta * (np.sqrt(A_safe) - np.sqrt(A0))


def F_vec(U, beta, rho, A0, Pext=0.0, alpha=1.0):
    A, Q = U[0], U[1]
    A_safe = np.maximum(A, 1e-16)
    P = P_of_A(A_safe, beta, A0, Pext)
    return np.array([Q, alpha * Q**2 / A_safe + A * P / rho])


def S_vec(U, KR):
    A, Q = U[0], U[1]
    A_safe = np.maximum(A, 1e-16)
    return np.array([0, -KR * Q / A_safe])


def wave_speed_state(A, Q, beta, rho):
    A_safe = np.maximum(A, 1e-16)
    u = Q / A_safe
    c = np.sqrt((beta / (2.0 * rho)) * np.sqrt(A_safe))
    return u, c



def inlet_characteristic_BC(U_old_boundary, U_old_internal, Qin, beta, rho, A0):
    u_int, c_int = wave_speed_state(U_old_internal[0], U_old_internal[1], beta, rho)
    W2_from_inside = u_int - 4.0 * c_int

    def equation_for_A(A_inlet_arr):
        A_inlet = A_inlet_arr[0]
        if A_inlet <= 1e-9:
            return 1e12
        u_inlet = Qin / A_inlet
        _, c_inlet = wave_speed_state(A_inlet, Qin, beta, rho)
        return (u_inlet - 4.0 * c_inlet) - W2_from_inside

    A_new, _, success, _ = fsolve(equation_for_A, [U_old_boundary[0]], full_output=True)
    if success and A_new[0] > 0:
        return np.array([A_new[0], Qin])
    return U_old_boundary


from newton import solve_newton

def step_implicit_sigma(U_old, Qin, dt, dx, sigma, beta, rho, Pext, A0, KR, apply_filter=False):
    Nx = U_old.shape[1]
    U_inlet_target = inlet_characteristic_BC(U_old[:, 0], U_old[:, 1], Qin, beta, rho, A0)


    if sigma == 0:
        R_old = np.zeros_like(U_old)
        for i in range(1, Nx - 1):
            F_ip1 = F_vec(U_old[:, i + 1], beta, rho, A0, Pext)
            F_im1 = F_vec(U_old[:, i - 1], beta, rho, A0, Pext)
            R_old[:, i] = -(F_ip1 - F_im1) / (2 * dx) + S_vec(U_old[:, i], KR)


        U_new = U_old + dt * R_old

        U_new[:, 0] = U_inlet_target
        U_new[:, -1] = U_new[:, -2]

        if apply_filter:
            Uf = U_new.copy()
            Uf[:, 1:-1] = 0.05 * U_new[:, 0:-2] + 0.9 * U_new[:, 1:-1] + 0.05 * U_new[:, 2:]
            return Uf

        return U_new

  
    R_old = np.zeros_like(U_old)
    if sigma < 1.0:
        for i in range(1, Nx - 1):
            F_ip1 = F_vec(U_old[:, i + 1], beta, rho, A0, Pext)
            F_im1 = F_vec(U_old[:, i - 1], beta, rho, A0, Pext)
            R_old[:, i] = -(F_ip1 - F_im1) / (2 * dx) + S_vec(U_old[:, i], KR)

   
    U_new = solve_newton(
        U_old=U_old,
        R_old=R_old,
        inlet_BC=U_inlet_target,
        dt=dt, dx=dx, sigma=sigma,
        beta=beta, rho=rho, Pext=Pext, A0=A0, KR=KR,
        F_vec=F_vec, S_vec=S_vec, P_of_A_func=P_of_A,
        max_iter=10, tol=1e-8
    )


    if apply_filter:
        Uf = U_new.copy()
        Uf[:, 1:-1] = 0.05 * U_new[:, 0:-2] + 0.9 * U_new[:, 1:-1] + 0.05 * U_new[:, 2:]
        return Uf

    return U_new


