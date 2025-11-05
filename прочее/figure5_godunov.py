# figure5_godunov.py
import numpy as np
import matplotlib.pyplot as plt
import os, time
from math import pi
from solver_godunov import *

# ==============================================================================
# Параметры как под Рис. 5 статьи Kim & Tithof (2025)
# ==============================================================================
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

KR = 8.0 * np.pi * mu / rho

# Сетка (можно взять более грубую для Годунова)
Nx = 200  # Уменьшил с 400 для скорости
dx = L / Nx
x = (np.arange(Nx) + 0.5) * dx
CFL = 0.5  # Более консервативный CFL для Годунова
t_end = 2.0
min_dt = 1e-8

# Точки наблюдения
sample_z_cm = [50, 100, 150, 200]
def zcm_to_index(z_cm):
    z_m = z_cm / 100.0
    idx = int(min(max(0, int(z_m / dx - 0.5)), Nx - 1))
    return idx
sample_idxs = [zcm_to_index(z) for z in sample_z_cm]

# ------------------------------------------------------------------------------
# Входной сигнал (синусоидальный импульс)
# ------------------------------------------------------------------------------
def Qin_article_fig5(t):
    if t <= 0.5 * TC:
        return Qc * np.sin(2.0 * pi * t / TC)
    else:
        return 0.0

# ------------------------------------------------------------------------------
# Основная симуляция методом Годунова
# ------------------------------------------------------------------------------
def run_godunov_simulation():
    U = np.zeros((2, Nx))
    U[0, :] = A0  # Начальная площадь
    
    history = {'times': [], 'A_nodes': {z: [] for z in sample_z_cm},
               'P_nodes': {z: [] for z in sample_z_cm},
               'Q_nodes': {z: [] for z in sample_z_cm}}
    
    t = 0.0
    step = 0
    t_start = time.time()

    while t < t_end:
        # Вычисление шага по времени
        A_curr, Q_curr = U[0, :], U[1, :]
        u_curr, c_curr = wave_speed_state(A_curr, Q_curr, beta, rho)
        smax = np.max(np.abs(u_curr) + c_curr)
        dt = CFL * dx / smax if smax > 1e-14 else 1e-6
        dt = max(dt, min_dt)
        
        # Корректировка последнего шага
        if t + dt > t_end:
            dt = t_end - t
        
        # Текущий входной расход
        Qin = Qin_article_fig5(t)
        
        # Шаг методом Годунова
        U = step_godunov(U, Qin, dt, beta, rho, Pext, A0, dx, Nx, KR)
        
        t += dt
        step += 1
        
        # Сохранение истории каждые N шагов
        if step % 20 == 0:
            history['times'].append(t)
            for zcm, idx in zip(sample_z_cm, sample_idxs):
                history['A_nodes'][zcm].append(U[0, idx])
                history['P_nodes'][zcm].append(P_of_A(U[0, idx], A0, beta, Pext))
                history['Q_nodes'][zcm].append(U[1, idx])
        
        if step % 100 == 0:
            print(f"t = {t:.4f}, шаг = {step}")

    print(f"Симуляция Годунова завершена за {time.time() - t_start:.2f} сек, шагов = {step}")
    return history

# ------------------------------------------------------------------------------
# Построение графиков
# ------------------------------------------------------------------------------
def save_godunov_plots(history):
    times = history['times']

    fig, axs = plt.subplots(1, 3, figsize=(15, 4), sharey=False)

    # График A (Площадь)
    ax = axs[0]
    for zcm in sample_z_cm:
        ax.plot(times, np.array(history['A_nodes'][zcm]) * 1e4, label=f"z={zcm} см")
    ax.set_title("Площадь A (см²) - Метод Годунова")
    ax.set_xlabel("t (с)")
    ax.legend(fontsize=8)
    ax.grid(True)

    # График P (Давление)
    ax = axs[1]
    for zcm in sample_z_cm:
        ax.plot(times, history['P_nodes'][zcm], label=f"z={zcm} см")
    ax.set_title("Давление P (Па) - Метод Годунова")
    ax.set_xlabel("t (с)")
    ax.legend(fontsize=8)
    ax.grid(True)

    # График Q (Расход)
    ax = axs[2]
    for zcm in sample_z_cm:
        ax.plot(times, np.array(history['Q_nodes'][zcm]) * 1e6, label=f"z={zcm} см")
    ax.set_title("Расход Q (мл/с) - Метод Годунова")
    ax.set_xlabel("t (с)")
    ax.legend(fontsize=8)
    ax.grid(True)

    plt.tight_layout()
    plt.savefig("figure5_godunov.png", dpi=300)
    plt.close()
    print("Графики сохранены как figure5_godunov.png")

# ------------------------------------------------------------------------------
# Сравнительные графики (если есть результаты MUSCL)
# ------------------------------------------------------------------------------
def plot_comparison(godunov_history, muscl_history=None):
    """Сравнение методов Годунова и MUSCL"""
    plt.figure(figsize=(12, 8))
    
    # Сравнение в точке z=100 см
    zcm = 100
    
    if muscl_history is not None:
        plt.subplot(2, 2, 1)
        plt.plot(godunov_history['times'], np.array(godunov_history['A_nodes'][zcm]) * 1e4, 
                'b-', label='Годунова', linewidth=2)
        plt.plot(muscl_history['times'], np.array(muscl_history['A_nodes'][zcm]) * 1e4, 
                'r--', label='MUSCL', linewidth=2)
        plt.title(f"Площадь A (z={zcm} см)")
        plt.xlabel("t (с)")
        plt.ylabel("A (см²)")
        plt.legend()
        plt.grid(True)
        
        plt.subplot(2, 2, 2)
        plt.plot(godunov_history['times'], godunov_history['P_nodes'][zcm], 
                'b-', label='Годунова', linewidth=2)
        plt.plot(muscl_history['times'], muscl_history['P_nodes'][zcm], 
                'r--', label='MUSCL', linewidth=2)
        plt.title(f"Давление P (z={zcm} см)")
        plt.xlabel("t (с)")
        plt.ylabel("P (Па)")
        plt.legend()
        plt.grid(True)
    
    # Только Годунова для всех точек
    plt.subplot(2, 2, 3)
    for zcm in sample_z_cm:
        plt.plot(godunov_history['times'], np.array(godunov_history['A_nodes'][zcm]) * 1e4, 
                label=f"z={zcm} см")
    plt.title("Годунова: Площадь во всех точках")
    plt.xlabel("t (с)")
    plt.ylabel("A (см²)")
    plt.legend(fontsize=8)
    plt.grid(True)
    
    plt.subplot(2, 2, 4)
    for zcm in sample_z_cm:
        plt.plot(godunov_history['times'], np.array(godunov_history['Q_nodes'][zcm]) * 1e6, 
                label=f"z={zcm} см")
    plt.title("Годунова: Расход во всех точках")
    plt.xlabel("t (с)")
    plt.ylabel("Q (мл/с)")
    plt.legend(fontsize=8)
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig("comparison_godunov_muscl.png", dpi=300)
    plt.close()
    print("Сравнительные графики сохранены")

# ------------------------------------------------------------------------------
# Запуск
# ------------------------------------------------------------------------------
if __name__ == "__main__":
    print("Запуск симуляции методом Годунова...")
    hist_godunov = run_godunov_simulation()
    save_godunov_plots(hist_godunov)
    
    # Если есть результаты MUSCL, можно сделать сравнение
    # plot_comparison(hist_godunov, muscl_history)