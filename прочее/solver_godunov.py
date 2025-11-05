# solver_godunov.py
import numpy as np
from math import sqrt

# -----------------------------------------------------------------------------
# Основные функции модели (остаются как в MUSCL)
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
# Численный поток (Rusanov) - остается как в MUSCL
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
# Метод Годунова
# -----------------------------------------------------------------------------
def step_godunov(U, Qin, dt, beta, rho, Pext, A0, dx, Nx, KR):
    """
    Один шаг метода Годунова (1-й порядок, кусочно-постоянная реконструкция)
    """
    # 1. Вычисление потоков на всех границах
    fluxes = np.zeros((2, Nx + 1))
    
    for i in range(Nx + 1):
        if i == 0:
            # Левая граница - входное условие
            UL = np.array([A0, Qin])  # На входе задаем расход
            UR = U[:, 0]              # Первая ячейка
        elif i == Nx:
            # Правая граница - неотражающее условие
            UL = U[:, -1]             # Последняя ячейка
            UR = U[:, -1]             # Копируем для неотражающего
        else:
            # Внутренние границы - кусочно-постоянная реконструкция
            UL = U[:, i-1]            # Значение из левой ячейки
            UR = U[:, i]              # Значение из правой ячейки
        
        # Вычисляем поток на границе
        fluxes[:, i] = rusanov_flux_state(UL, UR, beta, rho, Pext, A0)
    
    # 2. Конечно-разностное обновление
    U_new = U - (dt / dx) * (fluxes[:, 1:] - fluxes[:, :-1])
    
    # 3. Учет трения (вязкости)
    u = U_new[1, :] / np.maximum(U_new[0, :], 1e-16)
    U_new[1, :] -= dt * KR * u
    
    # 4. Защита от отрицательных площадей
    U_new[0, :] = np.maximum(U_new[0, :], 1e-9)
    
    return U_new

# -----------------------------------------------------------------------------
# Простой явный Эйлер (для сравнения)
# -----------------------------------------------------------------------------
def step_euler(U, Qin, dt, beta, rho, Pext, A0, dx, Nx, KR):
    """
    Простой явный метод Эйлера для сравнения с Годуновым
    """
    # Вычисляем правую часть
    fluxes = np.zeros((2, Nx + 1))
    
    for i in range(Nx + 1):
        if i == 0:
            UL = np.array([A0, Qin])
            UR = U[:, 0]
        elif i == Nx:
            UL = U[:, -1]
            UR = U[:, -1]
        else:
            UL = U[:, i-1]
            UR = U[:, i]
        
        fluxes[:, i] = rusanov_flux_state(UL, UR, beta, rho, Pext, A0)
    
    # Конечно-разностное обновление
    dUdt = -(fluxes[:, 1:] - fluxes[:, :-1]) / dx
    
    # Учет трения
    u = U[1, :] / np.maximum(U[0, :], 1e-16)
    dUdt[1, :] -= KR * u
    
    # Шаг Эйлера
    U_new = U + dt * dUdt
    U_new[0, :] = np.maximum(U_new[0, :], 1e-9)
    
    return U_new