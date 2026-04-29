import numpy as np
from scipy.linalg import solve_continuous_are
import warnings


def compute_complex_radius():
    """
    Вычисление комплексного радиуса робастной устойчивости
    с использованием двоичного поиска и алгебраического уравнения Риккати.

    Система:
        x' = A*x + B*w
        z = C*x

    Ищется минимальный параметр c такой, что система является
    H-infinity устойчивой с уровнем c.
    """

    # ----------------------------------------------------------------
    # Задание матриц системы
    # ----------------------------------------------------------------

    A = np.array([[-1.0, 0.0],
                  [2.0, -2.0]])

    B = np.array([[1.0],
                  [0.0]])

    C = np.array([[0.0, 1.0]])

    print("=" * 80)
    print("ВЫЧИСЛЕНИЕ КОМПЛЕКСНОГО РАДИУСА РОБАСТНОЙ УСТОЙЧИВОСТИ")
    print("=" * 80)

    print("\nМатрицы системы:")
    print("\nA =")
    print(A)
    print("\nB =")
    print(B)
    print("\nC =")
    print(C)

    # ----------------------------------------------------------------
    # Параметры двоичного поиска
    # ----------------------------------------------------------------

    a = 1e-3  # левая граница отрезка
    b = 100.0  # правая граница отрезка
    eps = 1e-6  # требуемая точность
    max_iter = 100  # максимальное число итераций

    nx = A.shape[0]
    nz = C.shape[0]

    print("\n" + "-" * 80)
    print("Параметры поиска:")
    print("-" * 80)
    print(f"Левая граница (a):     {a:.6e}")
    print(f"Правая граница (b):    {b:.6e}")
    print(f"Требуемая точность:    {eps:.6e}")
    print(f"Максимум итераций:     {max_iter}")

    # ----------------------------------------------------------------
    # Печать заголовка таблицы
    # ----------------------------------------------------------------

    print("\n" + "-" * 90)
    print("|" + " " * 88 + "|")
    print("|" + " " * 20 + "ДВОИЧНЫЙ ПОИСК КОМПЛЕКСНОГО РАДИУСА" + " " * 32 + "|")
    print("|" + " " * 88 + "|")
    print("-" * 90)
    print(f"| {'шаг':^4} | {'a (левая)':^18} | {'b (правая)':^18} | {'c (середина)':^18} | {'Статус':^15} |")
    print("-" * 90)

    # ----------------------------------------------------------------
    # Двоичный поиск
    # ----------------------------------------------------------------

    iteration = 0
    for iteration in range(1, max_iter + 1):

        # Вычисляем середину отрезка
        c = 0.5 * (a + b)

        # Попытка решить алгебраическое уравнение Риккати H-infinity
        try:
            # Матрица Q для уравнения Риккати: Q = C'*C
            Q = C.T @ C

            # Матрица R для уравнения Риккати: R = c^2 * I - B'*B
            # Перепишем как стандартное уравнение: A'*X + X*A - X*B*R^{-1}*B'*X + Q = 0
            R_matrix = c ** 2 * np.eye(B.shape[1]) - B.T @ B

            # Проверяем, положительно ли определена R
            eigvals_R = np.linalg.eigvals(R_matrix)
            min_eig_R = np.min(np.real(eigvals_R))

            if min_eig_R <= 0:
                # R не положительно определена - система неустойчива
                status = "Неустойчива"
                a = c
                X = None
            else:
                # Решаем уравнение Риккати
                with warnings.catch_warnings():
                    warnings.filterwarnings('ignore')
                    X = solve_continuous_are(
                        A, B @ np.linalg.inv(R_matrix) @ B.T,
                        Q, np.eye(B.shape[1])
                    )

                # Проверяем, что X положительно определена
                eigvals_X = np.linalg.eigvals(X)
                min_eig_X = np.min(np.real(eigvals_X))

                if min_eig_X > 0:
                    # Решение найдено - система устойчива
                    status = "Устойчива ✓"
                    b = c
                else:
                    # X не положительно определена
                    status = "Неустойчива"
                    a = c
                    X = None

        except np.linalg.LinAlgError:
            # Ошибка при решении - система неустойчива
            status = "Ошибка решения"
            a = c
            X = None
        except Exception as e:
            status = f"Исключение"
            a = c
            X = None

        # -------- Печать статуса итерации --------

        print(f"| {iteration:^4d} | {a:^18.6e} | {b:^18.6e} | {c:^18.6e} | {status:^15} |")

        # -------- Проверка критерия останова --------

        if abs(b - a) < eps:
            print("-" * 90)
            print(f"\n✓ СХОДИМОСТЬ ДОСТИГНУТА за {iteration} итераций")
            break

    else:
        print("-" * 90)
        print(f"\n⚠ Максимальное число итераций достигнуто ({max_iter})")

    # ----------------------------------------------------------------
    # Вывод результатов
    # ----------------------------------------------------------------

    print("\n" + "=" * 80)
    print("РЕЗУЛЬТАТЫ ВЫЧИСЛЕНИЯ")
    print("=" * 80)

    c_final = 0.5 * (a + b)

    print(f"\nКомплексный радиус робастной устойчивости: r = {c_final:.10e}")
    print(f"\nДиапазон поиска:")
    print(f"  Левая граница (a):  {a:.10e}")
    print(f"  Правая граница (b): {b:.10e}")
    print(f"  Ширина интервала:   {b - a:.10e}")
    print(f"\nТребуемая точность:  {eps:.10e}")
    print(f"Достигнутая точность: {abs(b - a):.10e}")

    # -------- Верификация финального решения --------

    print("\n" + "-" * 80)
    print("ВЕРИФИКАЦИЯ ФИНАЛЬНОГО РЕШЕНИЯ")
    print("-" * 80)

    try:
        Q = C.T @ C
        R_matrix = c_final ** 2 * np.eye(B.shape[1]) - B.T @ B
        eigvals_R = np.linalg.eigvals(R_matrix)
        min_eig_R = np.min(np.real(eigvals_R))

        print(f"\nМинимальное собственное значение R (c² - B'B): {min_eig_R:.6e}")

        if min_eig_R > 0:
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore')
                X_final = solve_continuous_are(
                    A, B @ np.linalg.inv(R_matrix) @ B.T,
                    Q, np.eye(B.shape[1])
                )

            eigvals_X = np.linalg.eigvals(X_final)
            min_eig_X = np.min(np.real(eigvals_X))

            print(f"Минимальное собственное значение X: {min_eig_X:.6e}")

            if min_eig_X > 0:
                print("\n✓ Решение X положительно определено")
                print(f"✓ Система H-infinity устойчива с уровнем γ = {c_final:.6e}")

                # Матрица замкнутой системы
                A_cl = A - B @ np.linalg.inv(R_matrix) @ B.T @ X_final

                eigvals_cl = np.linalg.eigvals(A_cl)
                max_real_cl = np.max(np.real(eigvals_cl))

                print(f"\nСобственные значения замкнутой системы:")
                for i, lam in enumerate(eigvals_cl):
                    if np.abs(lam.imag) < 1e-10:
                        print(f"  λ_{i + 1} = {lam.real:.6f}")
                    else:
                        print(f"  λ_{i + 1} = {lam.real:.6f} + j{abs(lam.imag):.6f}")

                print(f"\nМаксимальная действительная часть: {max_real_cl:.6f}")
                if max_real_cl < 0:
                    print("✓ Замкнутая система асимптотически устойчива")
                else:
                    print("⚠ Замкнутая система может быть неустойчивой")

            else:
                print("\n✗ Решение X не положительно определено")
        else:
            print("\n✗ Матрица R не положительно определена")

    except Exception as e:
        print(f"\n⚠ Ошибка при верификации: {e}")

    print("\n" + "=" * 80)

    return c_final


# ====================================================================
# Точка входа
# ====================================================================
if __name__ == '__main__':
    radius = compute_complex_radius()