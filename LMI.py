import numpy as np
from scipy.linalg import eig
import cvxpy as cp
import warnings


def continuous_system_stability_test():
    """
    Проверка устойчивости непрерывной линейной системы
        x' = A * x
    с использованием линейных матричных неравенств (LMI).

    Система устойчива, если существует симметричная положительно определенная
    матрица X такая, что:
        A' * X + X * A < 0  (строго)
        X > 0
    """

    # ----------------------------------------------------------------
    # Матрица системы
    # ----------------------------------------------------------------

    A = np.array([[-4.2386, -0.2026, 0.7193],
                  [2.6649, -2.8342, 0.0175],
                  [0.0344, 0.0005, -3.1772]])

    nx = A.shape[0]

    print("=" * 70)
    print("АНАЛИЗ УСТОЙЧИВОСТИ НЕПРЕРЫВНОЙ СИСТЕМЫ x' = A*x")
    print("=" * 70)

    print("\nМатрица системы A:")
    print(A)

    # ----------------------------------------------------------------
    # Решение LMI с помощью CVXPY
    # ----------------------------------------------------------------

    print("\n" + "-" * 70)
    print("Решение линейного матричного неравенства (LMI):")
    print("-" * 70)

    # Переменная: симметричная матрица X
    X = cp.Variable((nx, nx), symmetric=True)

    # Ограничения:
    # 1. A'*X + X*A < -0.001*I  (строгое условие Ляпунова)
    # 2. X > 0  (положительная определенность)

    eps = 0.001  # малый параметр для строгого неравенства
    constraints = [
        A.T @ X + X @ A << -eps * np.eye(nx),  # << означает строгое неравенство
        X >> np.zeros((nx, nx))  # >> означает положительно определено
    ]

    # Целевая функция (можно минимизировать trace(X) для нормализации)
    objective = cp.Minimize(cp.trace(X))

    # Формирование и решение задачи
    problem = cp.Problem(objective, constraints)

    with warnings.catch_warnings():
        warnings.filterwarnings('ignore')
        # Решение с использованием SDP-солвера
        problem.solve(solver=cp.SCS, verbose=False)

    # ----------------------------------------------------------------
    # Проверка статуса решения
    # ----------------------------------------------------------------

    print(f"\nСтатус решения: {problem.status}")

    if problem.status == cp.OPTIMAL or problem.status == 'optimal':
        print("✓ LMI УДОВЛЕТВОРЕНО - система УСТОЙЧИВА")

        print("\nМатрица X (решение уравнения Ляпунова):")
        X_val = X.value
        print(X_val)

        # Проверка положительной определенности
        eigvals_X = np.linalg.eigvals(X_val)
        print(f"\nСобственные значения X:")
        print(eigvals_X)
        print(f"Min eigenvalue of X: {np.min(eigvals_X):.6e}")

        # Проверка условия Ляпунова
        lyapunov_residual = A.T @ X_val + X_val @ A
        eigvals_lyap = np.linalg.eigvals(lyapunov_residual)
        print(f"\nСобственные значения (A'*X + X*A):")
        print(eigvals_lyap)
        print(f"Max eigenvalue of (A'*X + X*A): {np.max(eigvals_lyap):.6e}")
        print(f"(должно быть < -eps = -{eps})")

    elif problem.status == cp.INFEASIBLE or problem.status == 'infeasible':
        print("✗ LMI НЕ УДОВЛЕТВОРЕНО - система НЕУСТОЙЧИВА")
        X_val = None

    else:
        print(f"⚠ Ошибка при решении: {problem.status}")
        X_val = None

    # ----------------------------------------------------------------
    # Анализ собственных значений матрицы A
    # ----------------------------------------------------------------

    print("\n" + "-" * 70)
    print("Анализ собственных значений матрицы A:")
    print("-" * 70)

    eigvals_A, eigvecs_A = eig(A)

    print("\nСобственные значения λ_i(A):")
    for i, lam in enumerate(eigvals_A):
        if np.isreal(lam):
            print(f"  λ_{i + 1} = {lam.real:.6f}")
        else:
            print(f"  λ_{i + 1} = {lam.real:.6f} ± j{abs(lam.imag):.6f}")

    # Критерий устойчивости: все собственные значения имеют отрицательную
    # действительную часть
    max_real_part = np.max(np.real(eigvals_A))
    print(f"\nМаксимальная действительная часть: {max_real_part:.6f}")

    if max_real_part < 0:
        print("✓ ВСЕ СОБСТВЕННЫЕ ЗНАЧЕНИЯ ИМЕЮТ ОТРИЦАТЕЛЬНУЮ ДЕЙСТВИТЕЛЬНУЮ ЧАСТЬ")
        print("  => Система УСТОЙЧИВА (в смысле Ляпунова)")
    else:
        print("✗ ЕСТЬ СОБСТВЕННЫЕ ЗНАЧЕНИЯ С ПОЛОЖИТЕЛЬНОЙ ДЕЙСТВИТЕЛЬНОЙ ЧАСТЬЮ")
        print("  => Система НЕУСТОЙЧИВА")

    print("\n" + "=" * 70)

    return X_val, eigvals_A


# ====================================================================
# Точка входа
# ====================================================================
if __name__ == '__main__':
    X_solution, eigenvalues = continuous_system_stability_test()