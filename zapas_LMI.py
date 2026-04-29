import numpy as np
from scipy.linalg import eig
import cvxpy as cp
import warnings


def stabilizing_control_design_with_factor():
    """
    Проектирование стабилизирующего управления для системы
        x' = A * x + B * u
    с обратной связью по состоянию:
        u = G * x

    Управление должно обеспечить, чтобы все собственные значения
    замкнутой системы находились в области Re(λ) < -alpha.

    Используется LMI-подход с демпфирующим коэффициентом alpha:
        Y*A' + A*Y + Z'*B' + B*Z + 2*alpha*Y < -eps*I
        Y > 0
    """

    # ----------------------------------------------------------------
    # Матрицы системы
    # ----------------------------------------------------------------

    A = np.array([[1.0, -1.0],
                  [1.0, 1.0]])

    B = np.array([[0.0],
                  [1.0]])

    # Минимальная действительная часть собственных значений
    alpha = 1.0

    nx = A.shape[0]  # размерность состояния
    nu = B.shape[1]  # размерность управления

    print("=" * 70)
    print("ПРОЕКТИРОВАНИЕ СТАБИЛИЗИРУЮЩЕГО УПРАВЛЕНИЯ С ДЕМПФИРУЮЩИМ ФАКТОРОМ")
    print("=" * 70)

    print("\nМатрица системы A:")
    print(A)
    print("\nМатрица управления B:")
    print(B)

    print(f"\nРазмерность состояния: nx = {nx}")
    print(f"Размерность управления: nu = {nu}")
    print(f"\nДемпфирующий коэффициент (минимальная граница Re(λ)): α = {alpha}")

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
        if max_real_A >= -alpha:
            print(f"⚠ Однако Re(λ) >= -{alpha}, требуется увеличение демпфирования")

    # ----------------------------------------------------------------
    # Решение LMI для синтеза управления
    # ----------------------------------------------------------------

    print("\n" + "-" * 70)
    print("Решение LMI для синтеза управления с демпфирующим фактором:")
    print("-" * 70)

    # Переменные:
    # Y - симметричная положительно определенная матрица (nx × nx)
    # Z - матрица (nu × nx), содержит параметры управления
    Y = cp.Variable((nx, nx), symmetric=True)
    Z = cp.Variable((nu, nx))

    eps = 0.01

    # LMI-ограничение с демпфирующим фактором:
    # Y*A' + A*Y + Z'*B' + B*Z + 2*alpha*Y < -eps*I
    # Это гарантирует, что все Re(λᵢ(A + B*G)) < -alpha
    lmi = Y @ A.T + A @ Y + Z.T @ B.T + B @ Z + 2 * alpha * Y

    constraints = [
        lmi << -eps * np.eye(nx),  # LMI-ограничение (строгое)
        Y >> np.zeros((nx, nx))  # Y > 0 (положительная определенность)
    ]

    # Целевая функция (минимизация trace(Y))
    objective = cp.Minimize(cp.trace(Y))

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
        print("✓ LMI УДОВЛЕТВОРЕНО - управление найдено успешно\n")

        # Получение значений матриц
        Y_val = Y.value
        Z_val = Z.value

        print("Матрица Y (решение Ляпунова):")
        print(Y_val)

        print("\nМатрица Z (параметры управления):")
        print(Z_val)

        # Вычисление матрицы усиления G = Z * inv(Y)
        Y_inv = np.linalg.inv(Y_val)
        G = Z_val @ Y_inv

        print("\nМатрица усиления управления G = Z * Y^{-1}:")
        print(G)

        # -------- Проверка решения --------

        print("\n" + "-" * 70)
        print("Проверка решения:")
        print("-" * 70)

        # Проверка LMI
        lmi_check = (Y_val @ A.T + A @ Y_val +
                     Z_val.T @ B.T + B @ Z_val +
                     2 * alpha * Y_val)
        eigvals_lmi = np.linalg.eigvals(lmi_check)
        max_eig_lmi = np.max(np.real(eigvals_lmi))
        print(f"\nМаксимальное собственное значение LMI: {max_eig_lmi:.6e}")
        print(f"(должно быть < -eps = -{eps})")

        if max_eig_lmi < -eps + 1e-6:  # с допуском на ошибки округления
            print("✓ LMI-ограничение удовлетворено")
        else:
            print("✗ LMI-ограничение НЕ удовлетворено")

        # Проверка положительной определенности Y
        eigvals_Y = np.linalg.eigvals(Y_val)
        min_eig_Y = np.min(np.real(eigvals_Y))
        print(f"\nМинимальное собственное значение Y: {min_eig_Y:.6e}")
        if min_eig_Y > 0:
            print("✓ Y положительно определена")
        else:
            print("✗ Y не положительно определена")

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
        print(f"Требуемая граница (max Re(λ)): -{alpha} = {-alpha:.6f}")

        if max_real_cl < -alpha + 1e-6:  # с допуском
            print(f"✓ ВСЕ СОБСТВЕННЫЕ ЗНАЧЕНИЯ НАХОДЯТСЯ В ОБЛАСТИ Re(λ) < -{alpha}")
            print(f"  (демпфирующий фактор обеспечен)")
        elif max_real_cl < 0:
            print(f"⚠ СИСТЕМА УСТОЙЧИВА, НО ДЕМПФИРОВАНИЕ НЕДОСТАТОЧНО")
            print(f"  Re(λ_max) = {max_real_cl:.6f} > -{alpha}")
            print(f"  Требуется увеличить α или снизить требуемый порог")
        else:
            print(f"✗ СИСТЕМА НЕУСТОЙЧИВА")

        # -------- Статистика --------

        print("\n" + "-" * 70)
        print("Анализ показателей качества:")
        print("-" * 70)

        # Норма матрицы усиления
        G_norm = np.linalg.norm(G)
        print(f"\nНорма матрицы усиления ||G||_2: {G_norm:.6f}")

        # Демпфирующее отношение (для сравнения)
        print(f"\nДемпфирующий коэффициент α: {alpha}")
        print(f"Достигнутая граница Re(λ): {max_real_cl:.6f}")
        print(f"Запас: {-max_real_cl - alpha:.6f}")

    elif problem.status == cp.INFEASIBLE or problem.status == 'infeasible':
        print("✗ LMI НЕ УДОВЛЕТВОРЕНО - управление не найдено")
        print(f"  Невозможно обеспечить Re(λ) < -{alpha} с помощью линейной обратной связи")
        print(f"  Рекомендация: снизьте значение α или измените матрицы A и B")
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
    G_optimal = stabilizing_control_design_with_factor()