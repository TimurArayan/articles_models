# figure_muscl_solver.py
import numpy as np
from math import pi, sqrt
from scipy.optimize import fsolve

# --- Физические функции (строго по статьям) ---
def P_of_A(A, beta, Ad, Pd):
    # ПРАВИЛЬНАЯ ФОРМУЛА: Давление относительно диастолического
    return Pd + beta * (np.sqrt(np.maximum(A, 1e-16)) - np.sqrt(Ad))

def wave_speed_state(A, Q, beta, rho):
    A_safe = np.maximum(A, 1e-16); u = Q / A_safe
    c = np.sqrt((beta / (2.0 * rho)) * np.sqrt(A_safe)); return u, c

def flux_AQ_state(A, Q, beta, rho, Ad, Pd):
    u, _ = wave_speed_state(A, Q, beta, rho); P = P_of_A(A, beta, Ad, Pd)
    return np.array([Q, Q * u + A * P / rho])

# --- MUSCL и Rusanov ---
def minmod_vec(a,b): s=np.sign(a)+np.sign(b); res=np.where(s==2,np.minimum(a,b),0.0); return np.where(s==-2,np.maximum(a,b),res)
def muscl_reconstruct(U_ext):
    nvar, nx_ext = U_ext.shape; UL, UR = np.zeros((nvar, nx_ext-1)), np.zeros((nvar, nx_ext-1))
    sigma = np.zeros_like(U_ext); sigma[:, 1:-1] = minmod_vec(U_ext[:, 1:-1] - U_ext[:, 0:-2], U_ext[:, 2:] - U_ext[:, 1:-1])
    UL[:, :] = U_ext[:, :-1] + 0.5 * sigma[:, :-1]; UR[:, :] = U_ext[:, 1:] - 0.5 * sigma[:, 1:]; return UL, UR

def rusanov_flux_state(UL, UR, beta, rho, Ad, Pd):
    Fl,Fr=flux_AQ_state(UL[0],UL[1],beta,rho,Ad,Pd),flux_AQ_state(UR[0],UR[1],beta,rho,Ad,Pd)
    (u_l,c_l)=wave_speed_state(UL[0],UL[1],beta,rho); (u_r,c_r)=wave_speed_state(UR[0],UR[1],beta,rho)
    smax=max(abs(u_l-c_l),abs(u_l+c_l),abs(u_r-c_r),abs(u_r+c_r)); return 0.5*(Fl+Fr)-0.5*smax*(UR-UL)

# --- Граничные условия ---
def inlet_characteristic_BC(U_internal, Qin, beta, rho, A_guess):
    u_int,c_int=wave_speed_state(U_internal[0],U_internal[1],beta,rho); W2_inside=u_int-4.0*c_int
    def eq(A_arr): u=Qin/A_arr[0]; _,c=wave_speed_state(A_arr[0],Qin,beta,rho); return (u-4*c)-W2_inside
    sol,_,succ,_=fsolve(eq,[A_guess],full_output=True)
    if succ and sol[0]>0: return np.array([sol[0],Qin])
    return U_internal

def outlet_windkessel_BC(U_internal, Pc, R1, beta, rho, Ad, Pd, A_guess):
    u_int,c_int=wave_speed_state(U_internal[0],U_internal[1],beta,rho); W1_from_inside=u_int+4.0*c_int
    def eq(A_arr): A=A_arr[0]; _,c=wave_speed_state(A,0,beta,rho); u=W1_from_inside-4*c; Q=u*A; P=P_of_A(A,beta,Ad,Pd); return P-Pc-R1*Q
    sol,_,succ,_=fsolve(eq,[A_guess],full_output=True)
    if succ and sol[0]>0: A_new=sol[0]; _,c_new=wave_speed_state(A_new,0,beta,rho); u_new=W1_from_inside-4*c_new; return np.array([A_new,u_new*A_new])
    return U_internal

# --- Правая часть и шаг по времени ---
def rhs(U, Qin, Pc, beta, rho, Ad, Pd, dx, KR, R1):
    Nx = U.shape[1]; U_ext = np.zeros((2, Nx + 2)); U_ext[:, 1:-1] = U
    U_ext[:, 0] = inlet_characteristic_BC(U[:, 0], Qin, beta, rho, U[0, 0])
    U_ext[:, -1] = outlet_windkessel_BC(U[:, -1], Pc, R1, beta, rho, Ad, Pd, U[0, -1])
    UL_ext, UR_ext = muscl_reconstruct(U_ext)
    Fif = np.zeros((2, Nx + 1))
    for i in range(Nx + 1): Fif[:, i] = rusanov_flux_state(UL_ext[:, i], UR_ext[:, i], beta, rho, Ad, Pd)
    r = -(Fif[:, 1:] - Fif[:, :-1]) / dx
    u = U[1, :] / np.maximum(U[0, :], 1e-16); r[1, :] += -KR * u; return r

def step_RK3(U, Qin, Pc, dt, beta, rho, Ad, Pd, dx, KR, R1):
    k1 = rhs(U, Qin, Pc, beta, rho, Ad, Pd, dx, KR, R1)
    U1 = U + dt * k1
    k2 = rhs(U1, Qin, Pc, beta, rho, Ad, Pd, dx, KR, R1)
    U2 = 0.75 * U + 0.25 * (U1 + dt * k2)
    k3 = rhs(U2, Qin, Pc, beta, rho, Ad, Pd, dx, KR, R1)
    return (1.0 / 3.0) * U + (2.0 / 3.0) * (U2 + dt * k3)
