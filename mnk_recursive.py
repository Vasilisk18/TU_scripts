import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


def ols_estimation_2():
    """
    Реализация рекуррентного МНК-оценивания параметров квадратичной зависимости.
    Модель: y = a*x^2 + b*x + c + шум(0, 0.2)

    Алгоритм последовательно обновляет оценку параметров по мере
    поступления новых наблюдений.
    """

    # ----------------------------------------------------------------
    # Генерация данных
    # ----------------------------------------------------------------

    count = 200
    xlst = np.linspace(0.0, 9.0, count + 1)
    ylst = np.array([
        2 + 0.5 * x - 0.1 * x ** 2 + np.random.normal(0.0, 0.2)
        for x in xlst
    ])

    # ----------------------------------------------------------------
    # Построение матрицы наблюдений
    # Каждая строка: [x^2, x, 1]
    # ----------------------------------------------------------------

    CM = np.zeros((count + 1, 3))
    for k in range(count):
        CM[k, :] = [xlst[k] ** 2, xlst[k], 1.0]

    # ----------------------------------------------------------------
    # Рекуррентный МНК
    # Инициализация по первым 3 точкам
    # ----------------------------------------------------------------

    # alst[:,k] — оценка параметров [a, b, c] на шаге k
    alst = np.zeros((3, count + 1))

    # Начальная матрица H0 = CM[0:3]^T * CM[0:3]
    H0 = CM[0:3, :].T @ CM[0:3, :]

    # Начальная оценка параметров по 3 точкам
    x0 = np.linalg.inv(H0.T @ H0) @ H0.T @ ylst[0:3]
    alst[:, 2] = x0

    # Рекуррентное обновление начиная с 4-й точки (индекс 3)
    for k in range(3, count):
        cm_k = CM[k, :].reshape(3, 1)  # столбец [x^2, x, 1]^T

        # Обновление матрицы информации
        H0 = H0 + cm_k @ cm_k.T

        # Невязка: разность измерения и предсказания текущей моделью
        innovation = ylst[k] - CM[k, :] @ x0

        # Обновление оценки параметров
        x0 = x0 + np.linalg.inv(H0) @ cm_k.flatten() * innovation
        alst[:, k] = x0

    # ----------------------------------------------------------------
    # Вывод финальной оценки параметров
    # ----------------------------------------------------------------

    final_params = alst[:, -2]  # аналог alst(:, end-1) в MATLAB
    print("=" * 50)
    print("Финальная МНК-оценка параметров:")
    print(f"  a (при x²) = {final_params[0]:.6f}  (истинное: -0.1)")
    print(f"  b (при x)  = {final_params[1]:.6f}  (истинное:  0.5)")
    print(f"  c (своб.)  = {final_params[2]:.6f}  (истинное:  2.0)")
    print("=" * 50)

    # ----------------------------------------------------------------
    # График 1: Сходимость оценок параметров
    # ----------------------------------------------------------------

    idx = np.arange(30, count)  # аналог idx = 30 : count в MATLAB

    fig1 = plt.figure(figsize=(10, 8))
    gs = gridspec.GridSpec(3, 1, hspace=0.45)

    labels = ['aₖ', 'bₖ', 'cₖ']
    true_vals = [-0.1, 0.5, 2.0]
    colors_ref = ['r', 'g', 'b']

    for i in range(3):
        ax = fig1.add_subplot(gs[i])
        ax.plot(idx, alst[i, idx], 'k', linewidth=2.0,
                label=f'Оценка {labels[i]}')
        ax.axhline(true_vals[i], color=colors_ref[i],
                   linewidth=1.5, linestyle='--',
                   label=f'Истинное = {true_vals[i]}')
        ax.set_xlabel('k', fontsize=12, fontweight='bold')
        ax.set_ylabel(labels[i], fontsize=12, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True)

    fig1.suptitle('Сходимость рекуррентного МНК', fontsize=13)
    plt.savefig('ols_convergence.png', dpi=150, bbox_inches='tight')

    # ----------------------------------------------------------------
    # График 2: Данные vs модель
    # ----------------------------------------------------------------

    zlst = np.array([
        np.dot(final_params, [x ** 2, x, 1.0])
        for x in xlst
    ])

    # Плавная кривая для визуализации
    x_fine = np.linspace(xlst.min(), xlst.max(), 500)
    z_fine = np.polyval(final_params, x_fine)

    fig2, ax2 = plt.subplots(figsize=(9, 5))
    ax2.plot(x_fine, z_fine, 'k', linewidth=2.0, label='Модель МНК')
    ax2.plot(xlst, ylst, '*r', markersize=5, label='Данные с шумом')
    ax2.set_xlabel('x', fontsize=12, fontweight='bold')
    ax2.set_ylabel('y', fontsize=12, fontweight='bold')
    ax2.set_title(
        f'МНК: y = {final_params[0]:.4f}·x² '
        f'+ {final_params[1]:.4f}·x '
        f'+ {final_params[2]:.4f}'
    )
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig('ols_fit.png', dpi=150, bbox_inches='tight')
    plt.show()

    return final_params


# ====================================================================
# Точка входа
# ====================================================================
if __name__ == '__main__':
    ols_estimation_2()