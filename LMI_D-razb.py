import numpy as np
from scipy.linalg import eig
import cvxpy as cp
import warnings


def continuous_system_d_stability_test():
    """
    Проверка устойчивости непрерывной линейной системы
        x' = A * x
    с использованием LMI-критериев, заданных в виде:
        L1 + M1 * z + M1' * z* < 0
        L2 + M2 * z + M2' * z* < 0

    где z = A*X, а X - симметричная положительно определенная матрица
    (решение обобщенного уравнения Ляпунова).
    """

    # ----------------------------------------------------------------
    # Матрица системы
    # ----------------------------------------------------------------

    A = np.array([[-4.2386, -0.2026, 0.7193],
                  [2.6649, -2.8342, 0.0175],
                  [0.0344, 0.0005, -3.1772]])

    nx = A.shape[0]

    # ----------------------------------------------------------------
    # Параметры LMI-критериев
    # ----------------------------------------------------------------

    L1 = np.array([[4.0]])  # Преобразуем скаляр в матрицу 1x1
    M1 = np.array([[1.0]])  # Преобразуем скаляр в матрицу 1x1

    L2 = np.array([[-9.0, 3.0],
                   [3.0, -1.0]])
    M2 = np.array([[0.0, 1.0],
                   [0.0, 0.0]])

    print("=" * 70)
    print("АНАЛИЗ D-УСТОЙЧИВОСТИ НЕПРЕРЫВНОЙ СИСТЕМЫ x' = A*x")
    print("=" * 70)

    print("\nМатрица системы A:")
    print(A)

    print("\n" + "-" * 70)
    print("Параметры LMI-критериев:")
    print("-" * 70)
    print(f"\nL1 = {L1.item()}")
    print(f"M1 = {M1.item()}")
    print("\nL2 =")
    print(L2)
    print("\nM2 =")
    print(M2)

    # ----------------------------------------------------------------
    # Решение LMI с помощью CVXPY
    # ----------------------------------------------------------------

    print("\n" + "-" * 70)
    print("Решение линейного матричного неравенства (LMI):")
    print("-" * 70)

    # Переменная: симметричная матрица X
    X = cp.Variable((nx, nx), symmetric=True)

    # Ограничения LMI:
    # 1. kron(L1, X) + kron(M1, A*X) + kron(M1', X*A') < -eps*I
    # 2. kron(L2, X) + kron(M2, A*X) + kron(M2', X*A') < 0
    # 3. X > 0

    eps = 0.001

    # Первое LMI (размер: nx × nx)
    lmi1 = cp.kron(L1, X) + cp.kron(M1, A @ X) + cp.kron(M1.T, X @ A.T)

    # Второе LMI (размер: 2*nx × 2*nx)
    lmi2 = cp.kron(L2, X) + cp.kron(M2, A @ X) + cp.kron(M2.T, X @ A.T)

    # Размерность идентификации для правильного ограничения
    n1 = lmi1.shape[0]
    n2 = lmi2.shape[0]

    constraints = [
        lmi1 << -eps * np.eye(n1),  # первое LMI (строгое)
        lmi2 << np.zeros((n2, n2)),  # второе LMI
        X >> np.zeros((nx, nx))  # X > 0
    ]

    # Целевая функция (минимизация trace(X) для нормализации)
    objective = cp.Minimize(cp.trace(X))

    # Формирование и решение задачи
    problem = cp.Problem(objective, constraints)

    with warnings.catch_warnings():
        warnings.filterwarnings('ignore')
        # Решение с использованием SDP-солвера
        try:
            problem.solve(solver=cp.SCS, verbose=False, max_iters=10000)
        except Exception as e:
            print(f"Ошибка SCS: {e}")
            # Резервный вариант с другим солвером
            try:
                problem.solve(solver=cp.CVXOPT, verbose=False)
            except Exception as e2:
                print(f"Ошибка CVXOPT: {e2}")
                problem.solve(verbose=False)

    # ----------------------------------------------------------------
    # Проверка статуса решения
    # ----------------------------------------------------------------

    print(f"\nСтатус решения: {problem.status}")

    if problem.status == cp.OPTIMAL or problem.status == 'optimal':
        print("✓ LMI УДОВЛЕТВОРЕНО - система D-УСТОЙЧИВА")

        print("\nМатрица X (решение обобщенного уравнения Ляпунова):")
        X_val = X.value
        print(X_val)

        # Проверка положительной определенности X
        eigvals_X = np.linalg.eigvals(X_val)
        print(f"\nСобственные значения X:")
        for i, ev in enumerate(eigvals_X):
            print(f"  λ_{i + 1}(X) = {ev.real:.6e}")
        print(f"Min eigenvalue of X: {np.min(np.real(eigvals_X)):.6e}")

        # Проверка первого LMI: kron(L1, X) + kron(M1, A*X) + kron(M1', X*A') < 0
        print(f"\nПроверка первого LMI:")
        lmi1_check = np.kron(L1, X_val) + \
                     np.kron(M1, A @ X_val) + \
                     np.kron(M1.T, X_val @ A.T)
        eigvals_lmi1 = np.linalg.eigvals(lmi1_check)
        print(f"  Max eigenvalue of LMI1: {np.max(np.real(eigvals_lmi1)):.6e}")
        print(f"  (должно быть < -eps = -{eps})")

        # Проверка второго LMI
        print(f"\nПроверка второго LMI:")
        lmi2_check = np.kron(L2, X_val) + \
                     np.kron(M2, A @ X_val) + \
                     np.kron(M2.T, X_val @ A.T)
        eigvals_lmi2 = np.linalg.eigvals(lmi2_check)
        print(f"  Max eigenvalue of LMI2: {np.max(np.real(eigvals_lmi2)):.6e}")
        print(f"  (должно быть < 0)")

    elif problem.status == cp.INFEASIBLE or problem.status == 'infeasible':
        print("✗ LMI НЕ УДОВЛЕТВОРЕНО - система НЕ D-УСТОЙЧИВА")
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
        if np.abs(lam.imag) < 1e-10:
            print(f"  λ_{i + 1} = {lam.real:.6f}")
        else:
            print(f"  λ_{i + 1} = {lam.real:.6f} + j{abs(lam.imag):.6f}")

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
    X_solution, eigenvalues = continuous_system_d_stability_test()