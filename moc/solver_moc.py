
import numpy as np
from math import sqrt, pi

-------------------------------------------------------------

def P_of_A(A, beta, A0, Pext=0.0):
    A_safe = np.maximum(A, 1e-16)
    return Pext + beta * (np.sqrt(A_safe) - np.sqrt(A0))


def U_to_W(A, Q, beta, rho):
    A_safe = np.maximum(A, 1e-16)
    u = Q / A_safe
    c = np.sqrt((beta / (2.0 * rho)) * np.sqrt(A_safe))
    return u + 4.0 * c, u - 4.0 * c


def W_to_U(W1, W2, beta, rho):
    u = (W1 + W2) / 2.0
    c = (W1 - W2) / 8.0
    c_safe = np.maximum(c, 0.0)
    A = ((2.0 * rho * c_safe**2) / beta)**2
    Q = A * u
    return A, Q



def step_moc(U, x, dt, beta, rho, KR, Qin, Pext=0.0):


    Nx = len(x)

 
    A = U[0, :]
    Q = U[1, :]
    u = Q / np.maximum(A, 1e-16)
    c = np.sqrt((beta / (2.0 * rho)) * np.sqrt(np.maximum(A, 1e-16)))

    W1_old, W2_old = U_to_W(A, Q, beta, rho)



    x_departure1 = x - (u + c) * dt
    x_departure2 = x - (u - c) * dt


    W1_new = np.interp(x_departure1, x, W1_old)
    W2_new = np.interp(x_departure2, x, W2_old)


    Qin_now = Qin()
    u_inlet = Qin_now / np.maximum(A[0], 1e-16)
    c_inlet = np.sqrt((beta / (2.0 * rho)) * np.sqrt(np.maximum(A[0], 1e-16)))
    W1_new[0] = u_inlet + 4.0 * c_inlet

    W2_new[-1] = W2_new[-2]

    A_new, Q_new = W_to_U(W1_new, W2_new, beta, rho)


    if KR > 0.0:
        Q_new *= np.exp(-dt * KR / np.maximum(A_new, 1e-16))

    return np.vstack([A_new, Q_new])
