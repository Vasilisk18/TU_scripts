import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import solve_continuous_are
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


def solve_care(A, B, Q, R=None):
    """
    Решение уравнения Риккати (аналог функции care в MATLAB).
    Возвращает матрицу P и матрицу усиления G = R^{-1} * B^T * P.
    """
    if R is None:
        R = np.eye(B.shape[1])

    P = solve_continuous_are(A, B, Q, R)
    G = np.linalg.inv(R) @ B.T @ P
    return P, G


def ideal_system(t, X, A_cl):
    """
    Правая часть ОДУ для идеальной системы:
    dX/dt = (A - B * G) * X
    """
    return A_cl @ X


def inertia_system(t, X, A_cl):
    """
    Правая часть ОДУ для системы с инерционностью:
    dX/dt = (A - B * G) * X
    """
    return A_cl @ X


def nonlin_sys_cc(t, X, FB):
    """
    Нелинейная система управления (маятник на тележке).
    Вычисляет правую часть системы дифференциальных уравнений.

    Параметры:
        t  - текущее время
        X  - вектор состояния [x1, x2, x3, x4]
        FB - матрица обратной связи
    """
    # Физические параметры системы
    Kf  = 1.72579
    Ks  = 4.48706
    m   = 0.127
    Ip  = 1.2e-3
    lp  = 0.1778
    M   = 1.2061
    Beq = 5.40
    Bp  = 2.4e-3
    g   = 9.8

    # Управляющее воздействие
    U = FB @ X

    F = np.zeros(4)

    # Знаменатель
    den = (lp**2 * m**2 * np.cos(X[1])**2
           - (Ip + lp**2 * m) * (m + M))

    # Кинематические уравнения
    F[0] = X[2]
    F[1] = X[3]

    # Динамические уравнения
    common_term = ((Beq + Kf * Ks) * X[2]
                   - Kf * U
                   + X[3]**2 * lp * m * np.sin(X[1]))

    F[2] = ((Ip + lp**2 * m) * common_term
            + lp * m * np.cos(X[1]) * (Bp * X[3] - g * lp * m * np.sin(X[1])))
    F[2] /= den

    F[3] = (lp * m * np.cos(X[1]) * common_term
            + (m + M) * (Bp * X[3] - g * lp * m * np.sin(X[1])))
    F[3] /= den

    return F


def boat_control_driver():
    """
    Главная функция:
    - Моделирует идеальную и инерционную системы управления.
    - Строит графики сравнения состояний и управления.
    """

    # Временной горизонт и количество точек
    TIME  = 10.0
    count = 201
    t_span = (0.0, TIME)
    t_eval = np.linspace(0.0, TIME, count)

    # ----------------------------------------------------------------
    # Идеальная система (2-го порядка)
    # ----------------------------------------------------------------

    A_ideal = np.array([[0.0, 1.0],
                        [0.0, 1.0]])

    B_ideal = np.array([[0.0],
                        [1.0]])

    Q_ideal = np.array([[1.0, 0.0],
                        [0.0, 0.0]])

    nx_ideal = A_ideal.shape[0]

    # Решение уравнения Риккати и вычисление матрицы усиления
    _, G_ideal = solve_care(A_ideal, B_ideal, Q_ideal)

    # Замкнутая матрица системы
    A_cl_ideal = A_ideal - B_ideal @ G_ideal

    # Начальные условия
    X0_ideal = np.zeros(nx_ideal)
    X0_ideal[0] = 0.2

    # Интегрирование ОДУ
    sol_ideal = solve_ivp(
        fun=lambda t, X: ideal_system(t, X, A_cl_ideal),
        t_span=t_span,
        y0=X0_ideal,
        t_eval=t_eval,
        method='RK45',
        rtol=1e-5,
        atol=1e-5
    )

    tticks_ideal  = sol_ideal.t
    xticks_ideal  = sol_ideal.y.T          # форма (count, nx)

    # Вычисление управления u(t) = -G * x(t)
    uticks_ideal = -(G_ideal @ xticks_ideal.T).flatten()

    # ----------------------------------------------------------------
    # Инерционная система (3-го порядка)
    # ----------------------------------------------------------------

    A_inertia = np.array([[0.0, 1.0, 0.0],
                          [0.0, 1.0, 1.0],
                          [0.0, 0.0, 0.0]])

    B_inertia = np.array([[0.0],
                          [0.0],
                          [1.0]])

    Q_inertia = np.array([[1.0, 0.0, 0.0],
                          [0.0, 0.0, 0.0],
                          [0.0, 0.0, 1.0]])

    nx_inertia = A_inertia.shape[0]

    # Решение уравнения Риккати и вычисление матрицы усиления
    _, G_inertia = solve_care(A_inertia, B_inertia, Q_inertia)

    # Замкнутая матрица системы
    A_cl_inertia = A_inertia - B_inertia @ G_inertia

    # Начальные условия
    X0_inertia = np.zeros(nx_inertia)
    X0_inertia[0] = 0.6

    # Интегрирование ОДУ
    sol_inertia = solve_ivp(
        fun=lambda t, X: inertia_system(t, X, A_cl_inertia),
        t_span=t_span,
        y0=X0_inertia,
        t_eval=t_eval,
        method='RK45',
        rtol=1e-5,
        atol=1e-5
    )

    tticks_inertia = sol_inertia.t
    xticks_inertia = sol_inertia.y.T      # форма (count, nx)

    # ----------------------------------------------------------------
    # Построение графиков
    # ----------------------------------------------------------------

    fig = plt.figure(figsize=(10, 9))
    gs  = gridspec.GridSpec(3, 1, hspace=0.45)

    # --- График x1(t) ---
    ax1 = fig.add_subplot(gs[0])
    ax1.plot(tticks_ideal,   xticks_ideal[:, 0],   'b',
             linewidth=2.0, label='Идеальная система')
    ax1.plot(tticks_inertia, xticks_inertia[:, 0], 'r',
             linewidth=2.0, label='Инерционная система')
    ax1.grid(True)
    ax1.legend()
    ax1.set_xlabel('t', fontsize=12, fontweight='bold')
    ax1.set_ylabel('x₁(t)', fontsize=12, fontweight='bold')
    ax1.set_title(f'x₁⁰ = {X0_ideal[0]:.3f}')

    # --- График x2(t) ---
    ax2 = fig.add_subplot(gs[1])
    ax2.plot(tticks_ideal,   xticks_ideal[:, 1],   'b',
             linewidth=2.0, label='Идеальная система')
    ax2.plot(tticks_inertia, xticks_inertia[:, 1], 'r',
             linewidth=2.0, label='Инерционная система')
    ax2.grid(True)
    ax2.legend()
    ax2.set_xlabel('t', fontsize=12, fontweight='bold')
    ax2.set_ylabel('x₂(t)', fontsize=12, fontweight='bold')
    ax2.set_title(f'x₂⁰ = {X0_ideal[1]:.3f}')

    # --- График u(t) ---
    ax3 = fig.add_subplot(gs[2])
    ax3.plot(tticks_ideal,   uticks_ideal,          'b',
             linewidth=2.0, label='Идеальная система')
    ax3.plot(tticks_inertia, xticks_inertia[:, 2],  'r',
             linewidth=2.0, label='Инерционная система')
    ax3.grid(True)
    ax3.legend()
    ax3.set_xlabel('t', fontsize=12, fontweight='bold')
    ax3.set_ylabel('u(t)', fontsize=12, fontweight='bold')
    ax3.set_title(f'x₃⁰ = {X0_inertia[2]:.3f}')

    plt.savefig('boat_control.png', dpi=150, bbox_inches='tight')
    plt.show()


# ====================================================================
# Точка входа
# ====================================================================
if __name__ == '__main__':
    boat_control_driver()