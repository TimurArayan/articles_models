import numpy as np
from numpy.linalg import solve, norm



def dPdA_of_A(A, beta):
    return 0.5 * beta / np.sqrt(np.maximum(A, 1e-16))

def J_F(U, beta, rho, A0, Pext=0.0, alpha=1.0, P_of_A_func=None):
    A, Q = U[0], U[1]
    A_safe = np.maximum(A, 1e-16)
    if P_of_A_func is None:
        P = 0.0
    else:
        P = P_of_A_func(A_safe, beta, A0, Pext)
    u = Q / A_safe
    dP_dA = dPdA_of_A(A_safe, beta)

    J = np.zeros((2, 2))
    J[0, 1] = 1.0
    J[1, 0] = -alpha * u**2 + (P + A_safe * dP_dA) / rho
    J[1, 1] = 2 * alpha * u
    return J

def J_S(U, KR):
    A, Q = U[0], U[1]
    A_safe = np.maximum(A, 1e-16)
    u = Q / A_safe

    J = np.zeros((2, 2))
    J[1, 0] = KR * u / A_safe
    J[1, 1] = -KR / A_safe
    return J



def solve_newton(U_old, R_old, inlet_BC, dt, dx, sigma, beta, rho, Pext, A0, KR,
                 F_vec, S_vec, P_of_A_func, max_iter=10, tol=1e-8, verbose=False):

    Nx = U_old.shape[1]
    U_guess = U_old.copy()

    for k in range(max_iter):
        
        R_guess = np.zeros_like(U_guess)
        for i in range(1, Nx - 1):
            F_ip1 = F_vec(U_guess[:, i + 1], beta, rho, A0, Pext)
            F_im1 = F_vec(U_guess[:, i - 1], beta, rho, A0, Pext)
            R_guess[:, i] = -(F_ip1 - F_im1) / (2 * dx) + S_vec(U_guess[:, i], KR)

        G = U_guess - U_old - dt * ((1 - sigma) * R_old + sigma * R_guess)


        G[:, 0] = U_guess[:, 0] - inlet_BC
        G[:, -1] = U_guess[:, -1] - U_guess[:, -2]
        G_flat = G.flatten()

        J_G = np.zeros((2 * Nx, 2 * Nx))
        for i in range(1, Nx - 1):
            idx = 2 * i

            J_G[idx:idx + 2, idx:idx + 2] = np.eye(2) - dt * sigma * J_S(U_guess[:, i], KR)
          
            alpha_J = dt * sigma / (2 * dx)
            J_G[idx:idx + 2, idx - 2:idx] = alpha_J * J_F(U_guess[:, i - 1], beta, rho, A0, Pext, P_of_A_func=P_of_A_func)
            J_G[idx:idx + 2, idx + 2:idx + 4] = -alpha_J * J_F(U_guess[:, i + 1], beta, rho, A0, Pext, P_of_A_func=P_of_A_func)

     
        J_G[0:2, :] = 0.0
        J_G[0, 0] = 1.0
        J_G[1, 1] = 1.0
        J_G[-2:, :] = 0.0
        J_G[-2, -4] = -1.0
        J_G[-2, -2] = 1.0
        J_G[-1, -3] = -1.0
        J_G[-1, -1] = 1.0

        
        try:
            delta_U_flat = solve(J_G, -G_flat)
        except np.linalg.LinAlgError:
            print("Jacobian is singular — aborting Newton step.")
            return U_old


        #delta = delta_U_flat.reshape(2, Nx)
        #lam = 1.0
        #G_norm = norm(G_flat)
        #for ls in range(8):
        #    U_trial = U_guess + lam * delta

        U_guess += delta_U_flat.reshape(2, Nx)
        res_norm = norm(delta_U_flat)

        if verbose:
            print(f"Newton iter {k+1}, ||ΔU|| = {res_norm:.3e}")

        if res_norm < tol:
            break

    return U_guess
