import numpy as np
from scipy.linalg import eig
import cvxpy as cp
import warnings


def d_stabilizing_control_design():
    """
    Проектирование D-стабилизирующего управления для системы
        x' = A * x + B * u
    с обратной связью по состоянию:
        u = G * x

    Матрица замкнутой системы Ac = A + B*G должна быть D-устойчивой
    согласно LMI-критериям:
        L1 + M1 * z + M1' * z* < 0
        L2 + M2 * z + M2' * z* < 0
    где z = A*X + B*Z

    Используется преобразование переменных: Y = X^{-1}, Z = G * X
    """

    # ----------------------------------------------------------------
    # Матрицы системы
    # ----------------------------------------------------------------

    A = np.array([[-4.2386, -0.2026, 0.7193],
                  [2.6649, -2.8342, 0.0175],
                  [0.0344, 0.0005, -3.1772]])

    B = np.array([[0.0],
                  [0.0],
                  [1.0]])

    nx = A.shape[0]  # размерность состояния
    nu = B.shape[1]  # размерность управления

    print("=" * 70)
    print("ПРОЕКТИРОВАНИЕ D-СТАБИЛИЗИРУЮЩЕГО УПРАВЛЕНИЯ")
    print("=" * 70)

    print("\nМатрица системы A:")
    print(A)
    print("\nМатрица управления B:")
    print(B)

    print(f"\nРазмерность состояния: nx = {nx}")
    print(f"Размерность управления: nu = {nu}")

    # ----------------------------------------------------------------
    # Параметры LMI-критериев
    # ----------------------------------------------------------------

    L1 = np.array([[4.0]])  # Скаляр как матрица 1x1
    M1 = np.array([[1.0]])  # Скаляр как матрица 1x1

    L2 = np.array([[-9.0, 3.0],
                   [3.0, -1.0]])
    M2 = np.array([[0.0, 1.0],
                   [0.0, 0.0]])

    print("\n" + "-" * 70)
    print("Параметры LMI-критериев D-устойчивости:")
    print("-" * 70)
    print(f"\nL1 = {L1.item()}")
    print(f"M1 = {M1.item()}")
    print("\nL2 =")
    print(L2)
    print("\nM2 =")
    print(M2)

    # ----------------------------------------------------------------
    # Анализ устойчивости разомкнутой системы
    # ----------------------------------------------------------------

    print("\n" + "-" * 70)
    print("Анализ разомкнутой системы x' = A*x:")
    print("-" * 70)

    eigvals_A, _ = eig(A)
    print("\nСобственные значения матрицы A:")
    for i, lam in enumerate(eigvals_A):
        if np.abs(lam.imag) < 1e-10:
            print(f"  λ_{i + 1} = {lam.real:.6f}")
        else:
            print(f"  λ_{i + 1} = {lam.real:.6f} + j{abs(lam.imag):.6f}")

    max_real_A = np.max(np.real(eigvals_A))
    if max_real_A >= 0:
        print(f"\n⚠ Разомкнутая система НЕУСТОЙЧИВА (max Re(λ) = {max_real_A:.6f})")
    else:
        print(f"\n✓ Разомкнутая система устойчива")

    # ----------------------------------------------------------------
    # Решение LMI для синтеза D-стабилизирующего управления
    # ----------------------------------------------------------------

    print("\n" + "-" * 70)
    print("Решение LMI для синтеза D-стабилизирующего управления:")
    print("-" * 70)

    # Переменные:
    # X - симметричная положительно определенная матрица (nx × nx)
    # Z - матрица (nu × nx), содержит параметры управления (Z = G*X)
    X = cp.Variable((nx, nx), symmetric=True)
    Z = cp.Variable((nu, nx))

    eps = 0.001

    # Вспомогательная переменная для удобства
    AX_BZ = A @ X + B @ Z  # A*X + B*Z
    XAT_ZBT = X @ A.T + Z.T @ B.T  # X*A' + Z'*B'

    # LMI-ограничения:
    # kron(L1, X) + kron(M1, A*X + B*Z) + kron(M1', X*A' + Z'*B') < -eps*I
    # kron(L2, X) + kron(M2, A*X + B*Z) + kron(M2', X*A' + Z'*B') < 0

    lmi1 = cp.kron(L1, X) + cp.kron(M1, AX_BZ) + cp.kron(M1.T, XAT_ZBT)
    lmi2 = cp.kron(L2, X) + cp.kron(M2, AX_BZ) + cp.kron(M2.T, XAT_ZBT)

    n1 = lmi1.shape[0]
    n2 = lmi2.shape[0]

    constraints = [
        lmi1 << -eps * np.eye(n1),  # Первое LMI (строгое)
        lmi2 << np.zeros((n2, n2)),  # Второе LMI
        X >> np.zeros((nx, nx))  # X > 0 (положительная определенность)
    ]

    # Целевая функция (минимизация trace(X))
    objective = cp.Minimize(cp.trace(X))

    # Формирование и решение задачи
    problem = cp.Problem(objective, constraints)

    with warnings.catch_warnings():
        warnings.filterwarnings('ignore')
        try:
            problem.solve(solver=cp.SCS, verbose=False, max_iters=10000)
        except Exception as e:
            print(f"Ошибка SCS: {e}")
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
        print("✓ LMI УДОВЛЕТВОРЕНО - D-стабилизирующее управление найдено\n")

        # Получение значений матриц
        X_val = X.value
        Z_val = Z.value

        print("Матрица X (решение Ляпунова):")
        print(X_val)

        print("\nМатрица Z (параметры управления, Z = G*X):")
        print(Z_val)

        # Вычисление матрицы усиления G = Z * inv(X)
        X_inv = np.linalg.inv(X_val)
        G = Z_val @ X_inv

        print("\nМатрица усиления управления G = Z * X^{-1}:")
        print(G)

        # -------- Проверка решения --------

        print("\n" + "-" * 70)
        print("Проверка решения:")
        print("-" * 70)

        # Проверка первого LMI
        print("\nПроверка первого LMI:")
        lmi1_check = (np.kron(L1, X_val) +
                      np.kron(M1, A @ X_val + B @ Z_val) +
                      np.kron(M1.T, X_val @ A.T + Z_val.T @ B.T))
        eigvals_lmi1 = np.linalg.eigvals(lmi1_check)
        max_eig_lmi1 = np.max(np.real(eigvals_lmi1))
        print(f"  Максимальное собственное значение: {max_eig_lmi1:.6e}")
        print(f"  (должно быть < -eps = -{eps})")
        if max_eig_lmi1 < -eps + 1e-6:  # с малым допуском
            print("  ✓ Первое LMI-ограничение удовлетворено")
        else:
            print("  ✗ Первое LMI-ограничение НЕ удовлетворено")

        # Проверка второго LMI
        print("\nПроверка второго LMI:")
        lmi2_check = (np.kron(L2, X_val) +
                      np.kron(M2, A @ X_val + B @ Z_val) +
                      np.kron(M2.T, X_val @ A.T + Z_val.T @ B.T))
        eigvals_lmi2 = np.linalg.eigvals(lmi2_check)
        max_eig_lmi2 = np.max(np.real(eigvals_lmi2))
        print(f"  Максимальное собственное значение: {max_eig_lmi2:.6e}")
        print(f"  (должно быть < 0)")
        if max_eig_lmi2 < 1e-6:  # с допуском на ошибки округления
            print("  ✓ Второе LMI-ограничение удовлетворено")
        else:
            print("  ✗ Второе LMI-ограничение НЕ удовлетворено")

        # Проверка положительной определенности X
        eigvals_X = np.linalg.eigvals(X_val)
        min_eig_X = np.min(np.real(eigvals_X))
        print(f"\nМинимальное собственное значение X: {min_eig_X:.6e}")
        if min_eig_X > 0:
            print("✓ X положительно определена")
        else:
            print("✗ X не положительно определена")

        # -------- Анализ замкнутой системы --------

        print("\n" + "-" * 70)
        print("Анализ замкнутой системы x' = (A + B*G) * x:")
        print("-" * 70)

        A_cl = A + B @ G  # Замкнутая система

        print("\nМатрица замкнутой системы A_cl = A + B*G:")
        print(A_cl)

        eigvals_cl, _ = eig(A_cl)

        print("\nСобственные значения замкнутой системы:")
        for i, lam in enumerate(eigvals_cl):
            if np.abs(lam.imag) < 1e-10:
                print(f"  λ_{i + 1} = {lam.real:.6f}")
            else:
                print(f"  λ_{i + 1} = {lam.real:.6f} + j{abs(lam.imag):.6f}")

        max_real_cl = np.max(np.real(eigvals_cl))
        print(f"\nМаксимальная действительная часть: {max_real_cl:.6f}")

        if max_real_cl < 0:
            print("✓ ЗАМКНУТАЯ СИСТЕМА D-УСТОЙЧИВА")
            print(f"  (все собственные значения имеют отрицательную действительную часть)")
        else:
            print("✗ ЗАМКНУТАЯ СИСТЕМА НЕУСТОЙЧИВА")

    elif problem.status == cp.INFEASIBLE or problem.status == 'infeasible':
        print("✗ LMI НЕ УДОВЛЕТВОРЕНО - управление не найдено")
        print("  Система не может быть D-стабилизирована с помощью линейной обратной связи")
        G = None

    else:
        print(f"⚠ Ошибка при решении: {problem.status}")
        G = None

    print("\n" + "=" * 70)

    return G


# ====================================================================
# Точка входа
# ====================================================================
if __name__ == '__main__':
    G_optimal = d_stabilizing_control_design()